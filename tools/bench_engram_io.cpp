// Standalone CPU-only Engram storage & gather microbenchmark (Wave 0 baseline).
// Zero SynapseAI/HPU dependency; uses O_DIRECT on read-only raw safetensors so production Page Cache is untouched.
#include "g2m/engram.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define G2M_BENCH_HAS_IO_URING 1
#endif
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct LatencyStats {
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

LatencyStats compute_stats(std::vector<double> samples) {
    LatencyStats st{};
    if (samples.empty()) return st;
    std::sort(samples.begin(), samples.end());
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    st.mean_us = sum / double(samples.size());
    auto pct = [&](double p) {
        const size_t idx = std::min(samples.size() - 1, size_t(std::floor(p * double(samples.size() - 1))));
        return samples[idx];
    };
    st.p50_us = pct(0.50);
    st.p95_us = pct(0.95);
    st.p99_us = pct(0.99);
    st.max_us = samples.back();
    return st;
}

uint64_t read_self_io_read_bytes() {
    std::ifstream f("/proc/self/io");
    if (!f) return 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("read_bytes:", 0) == 0) {
            return std::strtoull(line.c_str() + 11, nullptr, 10);
        }
    }
    return 0;
}

ssize_t pread_exact(int fd, void* dst, size_t n, off_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off + off_t(got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return ssize_t(got);
        got += size_t(r);
    }
    return ssize_t(got);
}

uint32_t probe_block_size(int fd) {
#if defined(__linux__) && defined(BLKSSZGET)
    int ss = 0;
    if (::ioctl(fd, BLKSSZGET, &ss) == 0 && ss >= 512 && (ss & (ss - 1)) == 0) {
        return uint32_t(ss);
    }
#else
    (void)fd;
#endif
    return 512;
}

void* alloc_aligned(size_t align, size_t size) {
    void* p = nullptr;
    if (::posix_memalign(&p, std::max<size_t>(align, sizeof(void*)), size) != 0) return nullptr;
    std::memset(p, 0, size);
    return p;
}

double sample_mincore_ratio(const std::string& path, size_t n_windows = 64, size_t win_bytes = 1ull << 20) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1.0;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return -1.0;
    }
    const size_t fsz = size_t(st.st_size);
    const long ps_l = ::sysconf(_SC_PAGESIZE);
    const size_t ps = ps_l > 0 ? size_t(ps_l) : 4096;
    void* map = ::mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        return -1.0;
    }
    size_t resident = 0;
    size_t total = 0;
    std::vector<unsigned char> vec((win_bytes + ps - 1) / ps);
    for (size_t i = 0; i < n_windows; ++i) {
        const size_t max_off = (fsz > win_bytes) ? (fsz - win_bytes) : 0;
        const size_t off = ((max_off / n_windows) * i) & ~(ps - 1);
        const size_t len = std::min(win_bytes, fsz - off);
        if (len < ps) continue;
        if (::mincore(static_cast<uint8_t*>(map) + off, len, vec.data()) == 0) {
            const size_t np = (len + ps - 1) / ps;
            for (size_t p = 0; p < np; ++p) resident += (vec[p] & 1u);
            total += np;
        }
    }
    ::munmap(map, fsz);
    ::close(fd);
    return total > 0 ? double(resident) / double(total) : 0.0;
}

struct ShardOffsets {
    std::string path;
    uint64_t size = 0;
    uint64_t w_off = 0;
    uint64_t s_off = 0;
    uint64_t rows = 0;
};

ShardOffsets parse_safetensors_engram_offsets(const std::string& ckpt_dir, int layer_id) {
    ShardOffsets out;
    std::ifstream idx_f(ckpt_dir + "/model.safetensors.index.json");
    if (!idx_f) throw std::runtime_error("cannot open model.safetensors.index.json");
    nlohmann::json idx_j;
    idx_f >> idx_j;
    const std::string wkey = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string skey = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    out.path = ckpt_dir + "/" + idx_j.at("weight_map").at(wkey).get<std::string>();
    const int fd = ::open(out.path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + out.path);
    struct stat st{};
    ::fstat(fd, &st);
    out.size = uint64_t(st.st_size);
    uint64_t hlen = 0;
    if (pread_exact(fd, &hlen, 8, 0) != 8) {
        ::close(fd);
        throw std::runtime_error("short read safetensors header len");
    }
    std::string hstr(hlen, '\0');
    if (pread_exact(fd, hstr.data(), size_t(hlen), 8) != ssize_t(hlen)) {
        ::close(fd);
        throw std::runtime_error("short read safetensors header json");
    }
    ::close(fd);
    const auto j = nlohmann::json::parse(hstr);
    const uint64_t base = 8 + hlen;
    out.w_off = base + j.at(wkey).at("data_offsets").at(0).get<uint64_t>();
    out.s_off = base + j.at(skey).at("data_offsets").at(0).get<uint64_t>();
    out.rows = j.at(wkey).at("shape").at(0).get<uint64_t>();
    return out;
}

#if defined(G2M_BENCH_HAS_IO_URING)
struct RawIoUring {
    int ring_fd = -1;
    void* sq_ptr = nullptr;
    size_t sq_map_len = 0;
    void* cq_ptr = nullptr;
    size_t cq_map_len = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_map_len = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    uint32_t q_entries = 0;

    ~RawIoUring() { close(); }

    bool init(uint32_t entries, int* err_out = nullptr) {
        io_uring_params p{};
        ring_fd = int(::syscall(__NR_io_uring_setup, entries, &p));
        if (ring_fd < 0) {
            if (err_out) *err_out = errno;
            return false;
        }
        q_entries = p.sq_entries;
        sq_map_len = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_len = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_map_len > sq_map_len) sq_map_len = cq_map_len;
            cq_map_len = sq_map_len;
        }
        sq_ptr = ::mmap(nullptr, sq_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            if (err_out) *err_out = errno;
            sq_ptr = nullptr;
            close();
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                if (err_out) *err_out = errno;
                cq_ptr = nullptr;
                close();
                return false;
            }
        }
        sqes_map_len = p.sq_entries * sizeof(io_uring_sqe);
        void* sp = ::mmap(nullptr, sqes_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sp == MAP_FAILED) {
            if (err_out) *err_out = errno;
            close();
            return false;
        }
        sqes = static_cast<io_uring_sqe*>(sp);
        auto* sqb = static_cast<uint8_t*>(sq_ptr);
        auto* cqb = static_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes = reinterpret_cast<io_uring_cqe*>(cqb + p.cq_off.cqes);
        return true;
    }

    void close() {
        if (sqes) { ::munmap(sqes, sqes_map_len); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_map_len);
        if (sq_ptr) ::munmap(sq_ptr, sq_map_len);
        sq_ptr = nullptr;
        cq_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }

    void submit_read(uint64_t user_data, int fd, void* buf, uint32_t len, uint64_t off) {
        const uint32_t tail = *sq_tail;
        const uint32_t idx = tail & *sq_mask;
        auto& sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = off;
        sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(buf));
        sqe.len = len;
        sqe.user_data = user_data;
        sq_array[idx] = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    }

    int enter(uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
        while (true) {
            const long r = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0);
            if (r < 0 && errno == EINTR) continue;
            return int(r);
        }
    }

    bool pop_cqe(io_uring_cqe& out) {
        const uint32_t head = *cq_head;
        const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) return false;
        out = cqes[head & *cq_mask];
        __atomic_store_n(cq_head, head + 1, __ATOMIC_RELEASE);
        return true;
    }
};
#endif

// Zipfian sampler using exact CDF binary search over K=65536 head buckets + uniform tail.
std::vector<int32_t> build_zipf_tokens(size_t total_tokens, uint32_t vocab_size, double s = 1.05, uint64_t seed = 42) {
    const size_t n_voc = std::max<size_t>(1, vocab_size);
    std::vector<double> cdf(n_voc);
    double acc = 0.0;
    for (size_t i = 0; i < n_voc; ++i) {
        acc += 1.0 / std::pow(double(i + 1), s);
        cdf[i] = acc;
    }
    for (double& v : cdf) v /= acc;
    std::vector<int32_t> toks(total_tokens);
    for (size_t i = 0; i < total_tokens; ++i) {
        const double u = double(splitmix64(seed + i) >> 11) * (1.0 / 9007199254740992.0);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        int32_t rank = int32_t(std::distance(cdf.begin(), it));
        // Scramble rank deterministically so token IDs spread across vocab, avoiding image token 129264.
        int32_t tid = int32_t(splitmix64(uint64_t(rank) + 0x12345ULL) % n_voc);
        if (tid == g2m::EngramTable::kImageTokenId) tid = (tid + 1) % int32_t(n_voc);
        toks[i] = tid;
    }
    return toks;
}

struct BenchConfig {
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string meta_path = "/dev/shm/g2m/engram_meta.bin";
    std::string pack_path;
    double cache_gb = 0.0;
    std::string io_engine = "auto";
    std::string direct_io = "auto";
    int io_qd = 0;
    bool fill_empty = true;
    bool promote = true;
    bool async_admit = true;
    bool sim_replicated = false;
    std::string raw_file;
    std::string json_out;
    bool skip_raw = false;
    bool skip_engram = false;
    bool skip_cold_emul = false;
    double seq_gib = 2.0;
    size_t rand_ops = 4096;
    // Real-corpus & multi-rank simulation options
    std::string warm_tokens_file;
    size_t warm_max_tokens = 0;
    int warm_passes = 1;
    bool warm_fast = false;
    std::string test_tokens_file;
    std::string test_lens = "16384,32768";
    int chunk_size = 256;
    bool test_repeat_pass = false;
    int sim_ranks = 1;
    bool analyze_overlap = false;
};

std::vector<int32_t> load_tokens_i32(const std::string& path, size_t max_tokens = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open token file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("invalid token file size: " + path);
    size_t n = size_t(sz / 4);
    if (max_tokens > 0 && n > max_tokens) n = max_tokens;
    std::vector<int32_t> out(n);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * 4));
    return out;
}

std::vector<int> parse_int_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

struct SharedSimBarrier {
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> arrived{0};
    std::atomic<uint64_t> total_io_reads{0};
    std::atomic<uint64_t> total_io_bytes{0};
    std::atomic<uint64_t> total_io_errors{0};
    std::atomic<uint64_t> total_os_read_bytes{0};
    std::atomic<uint64_t> total_dedup_saved{0};
    std::atomic<uint64_t> total_sf_coalesced{0};
    std::atomic<uint64_t> total_sf_timeouts{0};
    std::atomic<uint64_t> rank_wall_us[16]{};

    void wait(int n_ranks) {
        const uint64_t ep = epoch.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n_ranks) {
            arrived.store(0, std::memory_order_relaxed);
            epoch.fetch_add(1, std::memory_order_release);
        } else {
            while (epoch.load(std::memory_order_acquire) == ep) {
                __asm__ __volatile__("pause" ::: "memory");
            }
        }
    }
};

struct CacheTotals {
    uint64_t used_slots = 0;
    uint64_t total_slots = 0;
    uint64_t total_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cold_skips = 0;
    uint64_t admissions = 0;
    uint64_t evictions = 0;
    uint64_t rejections = 0;
    uint64_t sf_coalesced = 0;
    uint64_t sf_timeouts = 0;
};

CacheTotals sum_caches(g2m::TinyLfuRowCache* const caches[2]) {
    CacheTotals t{};
    for (int i = 0; i < 2; ++i) {
        if (!caches[i] || !caches[i]->ready()) continue;
        const auto s = caches[i]->stats();
        t.used_slots += s.used_slots;
        t.total_slots += caches[i]->total_slots();
        t.total_bytes += caches[i]->total_bytes();
        t.hits += s.hits;
        t.misses += s.misses;
        t.cold_skips += s.cold_skips;
        t.admissions += s.admissions;
        t.evictions += s.evictions;
        t.rejections += s.rejections;
        t.sf_coalesced += s.sf_coalesced;
        t.sf_timeouts += s.sf_timeouts;
    }
    return t;
}

void prewarm_extent_if_needed(const std::string& path, uint64_t off, uint64_t len) {
    if (len == 0) return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    const long ps_l = ::sysconf(_SC_PAGESIZE);
    const size_t ps = ps_l > 0 ? size_t(ps_l) : 4096;
    const uint64_t aoff = off & ~uint64_t(ps - 1);
    const size_t alen = size_t((off + len - aoff + ps - 1) & ~uint64_t(ps - 1));
    void* map = ::mmap(nullptr, alen, PROT_READ, MAP_SHARED, fd, off_t(aoff));
    bool need = true;
    if (map != MAP_FAILED) {
        constexpr size_t kWin = 1ull << 20;
        constexpr size_t kN = 64;
        size_t res = 0, tot = 0;
        std::vector<unsigned char> vec((kWin + ps - 1) / ps);
        for (size_t i = 0; i < kN; ++i) {
            const size_t max_o = (alen > kWin) ? (alen - kWin) : 0;
            const size_t wo = ((max_o / kN) * i) & ~(ps - 1);
            const size_t wl = std::min(kWin, alen - wo);
            if (wl < ps) continue;
            if (::mincore(static_cast<uint8_t*>(map) + wo, wl, vec.data()) == 0) {
                const size_t np = (wl + ps - 1) / ps;
                for (size_t p = 0; p < np; ++p) res += (vec[p] & 1u);
                tot += np;
            }
        }
        ::munmap(map, alen);
        if (tot > 0 && double(res) / double(tot) >= 0.99) need = false;
    }
    if (need) {
        constexpr size_t kChunk = 4ull << 20;
        const size_t n_chunks = (size_t(len) + kChunk - 1) / kChunk;
        std::atomic<size_t> next_c{0};
        std::vector<std::thread> thrs;
        const auto t0 = SteadyClock::now();
        for (int t = 0; t < 4; ++t) {
            thrs.emplace_back([&]() {
                std::vector<uint8_t> buf(kChunk);
                while (true) {
                    const size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                    if (ci >= n_chunks) break;
                    const uint64_t co = off + uint64_t(ci) * kChunk;
                    const size_t cn = std::min<size_t>(kChunk, size_t(off + len - co));
                    (void)pread_exact(fd, buf.data(), cn, off_t(co));
                }
            });
        }
        for (auto& th : thrs) th.join();
        const double sec = std::chrono::duration<double>(SteadyClock::now() - t0).count();
        std::printf("  [prewarm promoted extent] %.2f GiB in %.2fs (%.2f GiB/s)\n",
                    double(len) / double(1ull << 30), sec,
                    (double(len) / double(1ull << 30)) / std::max(1e-6, sec));
    }
    ::close(fd);
}

int run_corpus_bench(const BenchConfig& cfg, nlohmann::ordered_json& report) {
    const std::vector<int> lens = parse_int_csv(cfg.test_lens);
    const std::vector<int32_t> test_toks = load_tokens_i32(cfg.test_tokens_file);
    std::vector<int32_t> warm_toks;
    if (!cfg.warm_tokens_file.empty()) {
        warm_toks = load_tokens_i32(cfg.warm_tokens_file, cfg.warm_max_tokens);
    }

    const uint64_t total_budget = uint64_t(std::max(0.0, cfg.cache_gb) * double(1ull << 30));
    if (total_budget == 0) {
        std::fprintf(stderr, "FATAL: --test-tokens-file requires --engram-cache-gb > 0\n");
        return 2;
    }
    const bool use_shared = (cfg.sim_ranks > 1);
    uint64_t soffs[2] = {0, 0}, sbytes[2] = {0, 0};
    if (!cfg.pack_path.empty()) {
        const int pfd = ::open(cfg.pack_path.c_str(), O_RDONLY);
        if (pfd >= 0) {
            g2m::G2epHeader hdr{};
            if (pread_exact(pfd, &hdr, sizeof(hdr), 0) == ssize_t(sizeof(hdr)) && g2m::g2ep_valid_header(hdr)) {
                soffs[0] = hdr.shard_offset[0];
                soffs[1] = hdr.shard_offset[1];
                sbytes[0] = hdr.shard_bytes[0];
                sbytes[1] = hdr.shard_bytes[1];
            }
            ::close(pfd);
        }
    } else {
        const auto o0 = parse_safetensors_engram_offsets(cfg.ckpt_dir, 1);
        const auto o1 = parse_safetensors_engram_offsets(cfg.ckpt_dir, 14);
        sbytes[0] = o0.size;
        sbytes[1] = o1.size;
    }
    const auto plan = g2m::plan_engram_tiers(total_budget, sbytes[0], sbytes[1], cfg.promote);
    g2m::TinyLfuRowCache owned_c[2];
    g2m::TinyLfuRowCache* cptrs[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        if (plan.promote[i]) {
            if (!cfg.pack_path.empty()) prewarm_extent_if_needed(cfg.pack_path, soffs[i], sbytes[i]);
            continue;
        }
        if (!owned_c[i].init(plan.cache_budget[i], g2m::kG2epRowBytes, use_shared, cfg.fill_empty)) {
            std::fprintf(stderr, "FATAL: TinyLfuRowCache::init failed for budget=%llu\n",
                         static_cast<unsigned long long>(plan.cache_budget[i]));
            return 1;
        }
        cptrs[i] = &owned_c[i];
    }
    const uint64_t actual_cache_b = (cptrs[0] ? cptrs[0]->total_bytes() : 0ull) +
                                    (cptrs[1] ? cptrs[1]->total_bytes() : 0ull);
    const uint64_t actual_slots = (cptrs[0] ? cptrs[0]->total_slots() : 0ull) +
                                  (cptrs[1] ? cptrs[1]->total_slots() : 0ull);
    std::printf("=== Corpus Bench: cache=%.2f GiB (actual=%.2f GiB, slots=%llu, promoted=[%d,%d]) fill_empty=%d async_admit=%d sim_ranks=%d replicated=%d chunk=%d qd=%d io=%s direct=%s warm=%zu(x%d,fast=%d) test=%zu ===\n",
                cfg.cache_gb,
                double(actual_cache_b) / double(1ull << 30),
                static_cast<unsigned long long>(actual_slots),
                int(plan.promote[0]), int(plan.promote[1]),
                int(cfg.fill_empty), int(cfg.async_admit), cfg.sim_ranks, int(cfg.sim_replicated), cfg.chunk_size, cfg.io_qd,
                cfg.io_engine.c_str(), cfg.direct_io.c_str(),
                warm_toks.size(), cfg.warm_passes, int(cfg.warm_fast), test_toks.size());

    report["corpus"]["cache_gb"] = cfg.cache_gb;
    report["corpus"]["actual_cache_bytes"] = actual_cache_b;
    report["corpus"]["total_slots"] = actual_slots;
    report["corpus"]["promoted_l1"] = plan.promote[0];
    report["corpus"]["promoted_l14"] = plan.promote[1];
    report["corpus"]["fill_empty"] = cfg.fill_empty;
    report["corpus"]["async_admit"] = cfg.async_admit;
    report["corpus"]["sim_ranks"] = cfg.sim_ranks;
    report["corpus"]["sim_replicated"] = cfg.sim_replicated;
    report["corpus"]["chunk_size"] = cfg.chunk_size;
    report["corpus"]["io_qd"] = cfg.io_qd;
    report["corpus"]["warm_tokens"] = warm_toks.size();
    report["corpus"]["warm_passes"] = cfg.warm_passes;
    report["corpus"]["test_file"] = cfg.test_tokens_file;

    // Optional theoretical n-gram overlap analysis (per order: 2-gram, 3-gram, 4-gram)
    if (cfg.analyze_overlap && !warm_toks.empty()) {
        g2m::EngramConfig acfg;
        acfg.pack_path = cfg.pack_path;
        acfg.cache_gb = 0.0;
        g2m::EngramTable atab(cfg.meta_path, cfg.ckpt_dir, acfg);
        std::vector<int32_t> whist, thist;
        atab.push_tokens(whist, 0, warm_toks.data(), int(warm_toks.size()));
        atab.push_tokens(thist, 0, test_toks.data(), int(test_toks.size()));
        const int tlen = std::min<int>(int(test_toks.size()), 32768);
        std::vector<int64_t> wh(size_t(4096) * 24), th(size_t(tlen) * 24);
        nlohmann::ordered_json ovj;
        for (int li = 0; li < 2; ++li) {
            std::unordered_set<uint32_t> wset[3];
            for (int o = 0; o < 3; ++o) wset[o].reserve(2000000);
            for (int pos = 0; pos < int(warm_toks.size()); pos += 4096) {
                const int n = std::min(4096, int(warm_toks.size()) - pos);
                atab.compute_hashes(li, whist, pos, n, wh.data());
                for (int s = 0; s < n; ++s) {
                    const int64_t* r = wh.data() + size_t(s) * 24;
                    for (int o = 0; o < 3; ++o) {
                        for (int h = 0; h < 8; ++h) {
                            const int64_t id = r[o * 8 + h];
                            if (id >= 0) wset[o].insert(uint32_t(id));
                        }
                    }
                }
            }
            atab.compute_hashes(li, thist, 0, tlen, th.data());
            uint64_t hit_o[3]{}, tot_o[3]{};
            for (int s = 0; s < tlen; ++s) {
                const int64_t* r = th.data() + size_t(s) * 24;
                for (int o = 0; o < 3; ++o) {
                    for (int h = 0; h < 8; ++h) {
                        const int64_t id = r[o * 8 + h];
                        if (id < 0) continue;
                        ++tot_o[o];
                        if (wset[o].count(uint32_t(id))) ++hit_o[o];
                    }
                }
            }
            const double h2 = tot_o[0] ? 100.0 * double(hit_o[0]) / double(tot_o[0]) : 0.0;
            const double h3 = tot_o[1] ? 100.0 * double(hit_o[1]) / double(tot_o[1]) : 0.0;
            const double h4 = tot_o[2] ? 100.0 * double(hit_o[2]) / double(tot_o[2]) : 0.0;
            const uint64_t ht = hit_o[0] + hit_o[1] + hit_o[2];
            const uint64_t tt = tot_o[0] + tot_o[1] + tot_o[2];
            const double hall = tt ? 100.0 * double(ht) / double(tt) : 0.0;
            std::printf("  [overlap L%u vs %zu warm toks -> %d test toks] 2g=%.2f%% 3g=%.2f%% 4g=%.2f%% | ALL=%.2f%% | uniq_warm=(%zu,%zu,%zu)\n",
                        atab.meta().layer_ids[li], warm_toks.size(), tlen, h2, h3, h4, hall,
                        wset[0].size(), wset[1].size(), wset[2].size());
            const std::string lk = "l" + std::to_string(atab.meta().layer_ids[li]);
            ovj[lk] = {{"2g_pct", h2}, {"3g_pct", h3}, {"4g_pct", h4}, {"all_pct", hall},
                       {"uniq_2g", wset[0].size()}, {"uniq_3g", wset[1].size()}, {"uniq_4g", wset[2].size()}};
        }
        report["corpus"]["overlap"] = std::move(ovj);
    }

    // Genuine warmup through TinyLfuRowCache admission/eviction logic
    if (!warm_toks.empty() && cfg.warm_passes > 0) {
        g2m::EngramConfig wcfg;
        wcfg.pack_path = cfg.pack_path;
        wcfg.cache_gb = cfg.cache_gb;
        wcfg.cache_share = use_shared;
        wcfg.io_engine = cfg.warm_fast ? "pread" : cfg.io_engine;
        wcfg.direct_io = cfg.warm_fast ? "off" : cfg.direct_io;
        wcfg.io_qd = cfg.io_qd;
        wcfg.io_world_size = 1;
        wcfg.fill_empty_slots = cfg.fill_empty;
        wcfg.whole_table_promote = cfg.promote;
        wcfg.async_admit = cfg.async_admit;
        wcfg.shared_caches[0] = cptrs[0];
        wcfg.shared_caches[1] = cptrs[1];
        g2m::EngramTable wtab(cfg.meta_path, cfg.ckpt_dir, wcfg);

        const auto wt0 = SteadyClock::now();
        constexpr int kWarmChunk = 1024;
        std::vector<int32_t> hist;
        std::vector<int64_t> h0(kWarmChunk * 24), h1(kWarmChunk * 24);
        std::vector<uint16_t> dst(kWarmChunk * 6144);
        for (int pass = 0; pass < cfg.warm_passes; ++pass) {
            hist.clear();
            wtab.push_tokens(hist, 0, warm_toks.data(), int(warm_toks.size()));
            for (size_t pos = 0; pos < warm_toks.size(); pos += kWarmChunk) {
                const int n = int(std::min<size_t>(kWarmChunk, warm_toks.size() - pos));
                wtab.compute_hashes(0, hist, int(pos), n, h0.data());
                wtab.compute_hashes(1, hist, int(pos), n, h1.data());
                wtab.gather_bf16(0, h0.data(), n, dst.data());
                wtab.gather_bf16(1, h1.data(), n, dst.data());
            }
        }
        wtab.flush_pending_admits();
        const double wsec = std::chrono::duration<double>(SteadyClock::now() - wt0).count();
        const auto ct = sum_caches(cptrs);
        const uint64_t tot_lk = ct.hits + ct.misses;
        std::printf("  [warm done in %.2fs] used=%llu/%llu (%.2f%%) hits=%llu misses=%llu (%.2f%%) cold_skips=%llu admits=%llu evicts=%llu\n",
                    wsec,
                    static_cast<unsigned long long>(ct.used_slots),
                    static_cast<unsigned long long>(ct.total_slots),
                    ct.total_slots ? 100.0 * double(ct.used_slots) / double(ct.total_slots) : 0.0,
                    static_cast<unsigned long long>(ct.hits),
                    static_cast<unsigned long long>(ct.misses),
                    tot_lk ? 100.0 * double(ct.hits) / double(tot_lk) : 0.0,
                    static_cast<unsigned long long>(ct.cold_skips),
                    static_cast<unsigned long long>(ct.admissions),
                    static_cast<unsigned long long>(ct.evictions));
        report["corpus"]["warm_stats"] = {
            {"seconds", wsec}, {"used_slots", ct.used_slots}, {"total_slots", ct.total_slots},
            {"hits", ct.hits}, {"misses", ct.misses}, {"cold_skips", ct.cold_skips},
            {"admissions", ct.admissions}, {"evictions", ct.evictions}
        };
    }

    // Timed unseen-document benchmark: single-process OR multi-rank MAP_SHARED simulation
    const int n_passes = cfg.test_repeat_pass ? 2 : 1;
    report["corpus"]["results"] = nlohmann::ordered_json::array();

    if (cfg.sim_ranks <= 1) {
        g2m::EngramConfig tcfg;
        tcfg.pack_path = cfg.pack_path;
        tcfg.cache_gb = cfg.cache_gb;
        tcfg.cache_share = false;
        tcfg.io_engine = cfg.io_engine;
        tcfg.direct_io = cfg.direct_io;
        tcfg.io_qd = cfg.io_qd;
        tcfg.io_world_size = 1;
        tcfg.fill_empty_slots = cfg.fill_empty;
        tcfg.whole_table_promote = cfg.promote;
        tcfg.async_admit = cfg.async_admit;
        tcfg.shared_caches[0] = cptrs[0];
        tcfg.shared_caches[1] = cptrs[1];
        g2m::EngramTable tab(cfg.meta_path, cfg.ckpt_dir, tcfg);
        const auto init_st = tab.runtime_stats();
        std::printf("  [io cfg] engine=%s direct=%d align=%uB eff_qd=%d io_threads=%d fbuf=%d ffile=%d\n",
                    init_st.using_uring ? "uring" : "pread", int(init_st.direct_io),
                    init_st.direct_align, init_st.effective_io_qd, init_st.effective_io_threads,
                    int(init_st.using_fixed_buffers), int(init_st.using_fixed_files));
        const int cs = std::max(1, cfg.chunk_size);
        std::vector<int32_t> hist;
        tab.push_tokens(hist, 0, test_toks.data(), int(test_toks.size()));
        std::vector<int64_t> h0(size_t(cs) * 24), h1(size_t(cs) * 24);
        std::vector<uint16_t> dst(size_t(cs) * 6144);

        for (int len : lens) {
            const int use_len = std::min<int>(len, int(test_toks.size()));
            for (int p = 0; p < n_passes; ++p) {
                const auto c0 = sum_caches(cptrs);
                const auto s0 = tab.runtime_stats();
                const uint64_t os0 = read_self_io_read_bytes();
                std::vector<double> lats;
                lats.reserve(size_t((use_len + cs - 1) / cs));
                const auto t_all0 = SteadyClock::now();
                for (int pos = 0; pos < use_len; pos += cs) {
                    const int n = std::min(cs, use_len - pos);
                    tab.compute_hashes(0, hist, pos, n, h0.data());
                    tab.compute_hashes(1, hist, pos, n, h1.data());
                    const auto tc0 = SteadyClock::now();
                    tab.gather_bf16(0, h0.data(), n, dst.data());
                    tab.gather_bf16(1, h1.data(), n, dst.data());
                    lats.push_back(elapsed_us(tc0, SteadyClock::now()));
                }
                const double total_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t_all0).count();
                tab.flush_pending_admits();
                const uint64_t os1 = read_self_io_read_bytes();
                const auto s1 = tab.runtime_stats();
                const auto c1 = sum_caches(cptrs);
                const uint64_t dh = c1.hits - c0.hits;
                const uint64_t dm = c1.misses - c0.misses;
                const double hr = (dh + dm) ? 100.0 * double(dh) / double(dh + dm) : 0.0;
                const double tok_s = double(use_len) / std::max(1e-9, total_ms / 1000.0);
                const double io_mib = double(os1 - os0) / 1048576.0;
                const double req_mib = double(s1.io_bytes - s0.io_bytes) / 1048576.0;
                const auto ls = compute_stats(lats);
                std::printf("  [L=%5d p%d chunk=%4d] used=%5.1f%% | hit=%5.2f%% skips=%llu admits=%llu evicts=%llu dedup=%llu | io=%llu (%.2fMiB, os=%.2fMiB) | mean=%8.1f p50=%8.1f p95=%8.1f p99=%8.1f us | total=%8.2f ms | %9.1f tok/s\n",
                            use_len, p + 1, cs,
                            c1.total_slots ? 100.0 * double(c1.used_slots) / double(c1.total_slots) : 0.0,
                            hr,
                            static_cast<unsigned long long>(c1.cold_skips - c0.cold_skips),
                            static_cast<unsigned long long>(c1.admissions - c0.admissions),
                            static_cast<unsigned long long>(c1.evictions - c0.evictions),
                            static_cast<unsigned long long>(s1.dedup_saved_rows - s0.dedup_saved_rows),
                            static_cast<unsigned long long>(s1.io_reads - s0.io_reads),
                            req_mib, io_mib, ls.mean_us, ls.p50_us, ls.p95_us, ls.p99_us, total_ms, tok_s);
                report["corpus"]["results"].push_back({
                    {"len", use_len}, {"pass", p + 1}, {"chunk", cs},
                    {"used_pct", c1.total_slots ? 100.0 * double(c1.used_slots) / double(c1.total_slots) : 0.0},
                    {"hit_pct", hr}, {"hits", dh}, {"misses", dm},
                    {"cold_skips", c1.cold_skips - c0.cold_skips},
                    {"admissions", c1.admissions - c0.admissions},
                    {"evictions", c1.evictions - c0.evictions},
                    {"dedup_saved", s1.dedup_saved_rows - s0.dedup_saved_rows},
                    {"io_reads", s1.io_reads - s0.io_reads},
                    {"req_io_mib", req_mib}, {"os_read_mib", io_mib},
                    {"mean_us", ls.mean_us}, {"p50_us", ls.p50_us}, {"p95_us", ls.p95_us}, {"p99_us", ls.p99_us},
                    {"total_ms", total_ms}, {"tok_s", tok_s},
                    {"using_uring", s1.using_uring}, {"direct_io", s1.direct_io},
                    {"direct_align", s1.direct_align}, {"effective_io_qd", s1.effective_io_qd},
                    {"effective_io_threads", s1.effective_io_threads},
                    {"fixed_buffers", s1.using_fixed_buffers},
                    {"fixed_files", s1.using_fixed_files},
                    {"io_coalesced_reqs", s1.io_coalesced_reqs - s0.io_coalesced_reqs}
                });
            }
        }
    } else {
        const int nr = std::min(16, cfg.sim_ranks);
        const int cs = std::max(1, cfg.chunk_size);
        const int macro = cfg.sim_replicated ? cs : (nr * cs);
        for (int len : lens) {
            const int use_len = std::min<int>(len, int(test_toks.size()));
            const int aligned_len = (use_len / macro) * macro;
            if (aligned_len <= 0) continue;
            for (int p = 0; p < n_passes; ++p) {
                void* sm = ::mmap(nullptr, sizeof(SharedSimBarrier), PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_ANONYMOUS, -1, 0);
                auto* bar = new (sm) SharedSimBarrier{};
                const auto c0 = sum_caches(cptrs);
                std::vector<pid_t> pids;
                pids.reserve(size_t(nr));
                for (int r = 0; r < nr; ++r) {
                    const pid_t pid = ::fork();
                    if (pid < 0) {
                        std::perror("fork");
                        ::munmap(sm, sizeof(SharedSimBarrier));
                        return 1;
                    }
                    if (pid == 0) {
                        g2m::EngramConfig rcfg;
                        rcfg.pack_path = cfg.pack_path;
                        rcfg.cache_gb = cfg.cache_gb;
                        rcfg.cache_share = true;
                        rcfg.io_engine = cfg.io_engine;
                        rcfg.direct_io = cfg.direct_io;
                        rcfg.io_qd = cfg.io_qd;
                        rcfg.io_world_size = nr;
                        rcfg.fill_empty_slots = cfg.fill_empty;
                        rcfg.whole_table_promote = cfg.promote;
                        rcfg.async_admit = cfg.async_admit;
                        rcfg.shared_caches[0] = cptrs[0];
                        rcfg.shared_caches[1] = cptrs[1];
                        g2m::EngramTable rtab(cfg.meta_path, cfg.ckpt_dir, rcfg);
                        const auto rst0 = rtab.runtime_stats();
                        if (r == 0) {
                            std::printf("  [SIM%dr%s io cfg] engine=%s direct=%d align=%uB eff_qd=%d io_threads=%d\n",
                                        nr, cfg.sim_replicated ? " REP" : "",
                                        rst0.using_uring ? "uring" : "pread", int(rst0.direct_io),
                                        rst0.direct_align, rst0.effective_io_qd, rst0.effective_io_threads);
                        }
                        std::vector<int32_t> hist;
                        rtab.push_tokens(hist, 0, test_toks.data(), aligned_len);
                        std::vector<int64_t> h0(size_t(cs) * 24), h1(size_t(cs) * 24);
                        std::vector<uint16_t> dst(size_t(cs) * 6144);
                        const uint64_t os0 = read_self_io_read_bytes();
                        bar->wait(nr);
                        const auto t0 = SteadyClock::now();
                        for (int mpos = 0; mpos < aligned_len; mpos += macro) {
                            const int pos = cfg.sim_replicated ? mpos : (mpos + r * cs);
                            rtab.compute_hashes(0, hist, pos, cs, h0.data());
                            rtab.compute_hashes(1, hist, pos, cs, h1.data());
                            rtab.gather_bf16(0, h0.data(), cs, dst.data());
                            rtab.gather_bf16(1, h1.data(), cs, dst.data());
                            bar->wait(nr);
                        }
                        const uint64_t wall_us = uint64_t(elapsed_us(t0, SteadyClock::now()));
                        rtab.flush_pending_admits();
                        const uint64_t os1 = read_self_io_read_bytes();
                        const auto rs = rtab.runtime_stats();
                        bar->rank_wall_us[r].store(wall_us, std::memory_order_relaxed);
                        bar->total_io_reads.fetch_add(rs.io_reads, std::memory_order_relaxed);
                        bar->total_io_bytes.fetch_add(rs.io_bytes, std::memory_order_relaxed);
                        bar->total_io_errors.fetch_add(rs.io_errors, std::memory_order_relaxed);
                        bar->total_os_read_bytes.fetch_add(os1 - os0, std::memory_order_relaxed);
                        bar->total_dedup_saved.fetch_add(rs.dedup_saved_rows, std::memory_order_relaxed);
                        ::_exit(0);
                    }
                    pids.push_back(pid);
                }
                for (pid_t pid : pids) {
                    int st = 0;
                    ::waitpid(pid, &st, 0);
                }
                uint64_t max_us = 0;
                for (int r = 0; r < nr; ++r) max_us = std::max(max_us, bar->rank_wall_us[r].load());
                const double total_ms = double(max_us) / 1000.0;
                const auto c1 = sum_caches(cptrs);
                const uint64_t dh = c1.hits - c0.hits;
                const uint64_t dm = c1.misses - c0.misses;
                const double hr = (dh + dm) ? 100.0 * double(dh) / double(dh + dm) : 0.0;
                const double tok_s = double(aligned_len) / std::max(1e-9, total_ms / 1000.0);
                const double req_mib = double(bar->total_io_bytes.load()) / 1048576.0;
                const double os_mib = double(bar->total_os_read_bytes.load()) / 1048576.0;
                std::printf("  [SIM%dr L=%5d p%d chunk=%4d qd=%3d] used=%5.1f%% | hit=%5.2f%% skips=%llu admits=%llu evicts=%llu sf=%llu(to=%llu) dedup=%llu | io=%llu (%.2fMiB, os=%.2fMiB, err=%llu) | wall=%8.2f ms | %9.1f tok/s\n",
                            nr, aligned_len, p + 1, cs, cfg.io_qd,
                            c1.total_slots ? 100.0 * double(c1.used_slots) / double(c1.total_slots) : 0.0,
                            hr,
                            static_cast<unsigned long long>(c1.cold_skips - c0.cold_skips),
                            static_cast<unsigned long long>(c1.admissions - c0.admissions),
                            static_cast<unsigned long long>(c1.evictions - c0.evictions),
                            static_cast<unsigned long long>(c1.sf_coalesced - c0.sf_coalesced),
                            static_cast<unsigned long long>(c1.sf_timeouts - c0.sf_timeouts),
                            static_cast<unsigned long long>(bar->total_dedup_saved.load()),
                            static_cast<unsigned long long>(bar->total_io_reads.load()),
                            req_mib, os_mib,
                            static_cast<unsigned long long>(bar->total_io_errors.load()),
                            total_ms, tok_s);
                report["corpus"]["results"].push_back({
                    {"sim_ranks", nr}, {"len", aligned_len}, {"pass", p + 1}, {"chunk", cs}, {"io_qd", cfg.io_qd},
                    {"used_pct", c1.total_slots ? 100.0 * double(c1.used_slots) / double(c1.total_slots) : 0.0},
                    {"hit_pct", hr}, {"hits", dh}, {"misses", dm},
                    {"cold_skips", c1.cold_skips - c0.cold_skips},
                    {"admissions", c1.admissions - c0.admissions},
                    {"evictions", c1.evictions - c0.evictions},
                    {"sf_coalesced", c1.sf_coalesced - c0.sf_coalesced},
                    {"sf_timeouts", c1.sf_timeouts - c0.sf_timeouts},
                    {"dedup_saved", bar->total_dedup_saved.load()},
                    {"io_reads", bar->total_io_reads.load()},
                    {"io_errors", bar->total_io_errors.load()},
                    {"req_io_mib", req_mib}, {"os_read_mib", os_mib},
                    {"total_ms", total_ms}, {"tok_s", tok_s}
                });
                ::munmap(sm, sizeof(SharedSimBarrier));
            }
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) cfg.ckpt_dir = argv[++i];
        else if (a == "--engram-meta" && i + 1 < argc) cfg.meta_path = argv[++i];
        else if (a == "--engram-pack" && i + 1 < argc) cfg.pack_path = argv[++i];
        else if (a == "--engram-cache-gb" && i + 1 < argc) cfg.cache_gb = std::atof(argv[++i]);
        else if (a == "--engram-io-engine" && i + 1 < argc) cfg.io_engine = argv[++i];
        else if (a == "--engram-direct-io" && i + 1 < argc) cfg.direct_io = argv[++i];
        else if (a == "--engram-io-qd" && i + 1 < argc) cfg.io_qd = std::atoi(argv[++i]);
        else if (a == "--engram-fill-empty" && i + 1 < argc) cfg.fill_empty = (std::atoi(argv[++i]) != 0);
        else if (a == "--engram-promote" && i + 1 < argc) cfg.promote = (std::atoi(argv[++i]) != 0);
        else if (a == "--engram-async-admit" && i + 1 < argc) cfg.async_admit = (std::atoi(argv[++i]) != 0);
        else if (a == "--raw-file" && i + 1 < argc) cfg.raw_file = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) cfg.json_out = argv[++i];
        else if (a == "--skip-raw") cfg.skip_raw = true;
        else if (a == "--skip-engram") cfg.skip_engram = true;
        else if (a == "--skip-cold-emul") cfg.skip_cold_emul = true;
        else if (a == "--seq-gib" && i + 1 < argc) cfg.seq_gib = std::atof(argv[++i]);
        else if (a == "--rand-ops" && i + 1 < argc) cfg.rand_ops = size_t(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--warm-tokens-file" && i + 1 < argc) cfg.warm_tokens_file = argv[++i];
        else if (a == "--warm-max-tokens" && i + 1 < argc) cfg.warm_max_tokens = size_t(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--warm-passes" && i + 1 < argc) cfg.warm_passes = std::atoi(argv[++i]);
        else if (a == "--warm-fast") cfg.warm_fast = true;
        else if (a == "--test-tokens-file" && i + 1 < argc) cfg.test_tokens_file = argv[++i];
        else if (a == "--test-lens" && i + 1 < argc) cfg.test_lens = argv[++i];
        else if (a == "--chunk-size" && i + 1 < argc) cfg.chunk_size = std::atoi(argv[++i]);
        else if (a == "--test-repeat-pass") cfg.test_repeat_pass = true;
        else if (a == "--sim-ranks" && i + 1 < argc) cfg.sim_ranks = std::atoi(argv[++i]);
        else if (a == "--sim-replicated") cfg.sim_replicated = true;
        else if (a == "--analyze-overlap") cfg.analyze_overlap = true;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--ckpt DIR] [--engram-meta PATH] [--engram-pack PATH] [--engram-cache-gb F] [--engram-io-engine auto|uring|pread] [--engram-direct-io auto|on|off] [--engram-io-qd N] [--engram-fill-empty 0|1] [--warm-tokens-file PATH] [--warm-max-tokens N] [--warm-passes N] [--warm-fast] [--test-tokens-file PATH] [--test-lens 16384,32768] [--chunk-size N] [--test-repeat-pass] [--sim-ranks N] [--sim-replicated] [--analyze-overlap] [--raw-file PATH] [--skip-raw] [--skip-engram] [--seq-gib F] [--rand-ops N] [--json-out PATH]\n", argv[0]);
            return 0;
        }
    }
    if (cfg.raw_file.empty()) {
        cfg.raw_file = cfg.ckpt_dir + "/model-00047-of-00048.safetensors";
    }

    nlohmann::ordered_json report;
    report["ckpt_dir"] = cfg.ckpt_dir;
    report["raw_file"] = cfg.raw_file;

    if (!cfg.test_tokens_file.empty()) {
        const int rc = run_corpus_bench(cfg, report);
        if (!cfg.json_out.empty()) {
            std::ofstream out(cfg.json_out);
            out << report.dump(2) << "\n";
            std::printf("\nWrote JSON report: %s\n", cfg.json_out.c_str());
        }
        return rc;
    }

    // -------------------------------------------------------------------------
    // Part A: Raw O_DIRECT Storage Benchmark (0 impact on production Page Cache!)
    // -------------------------------------------------------------------------
    if (!cfg.skip_raw) {
        std::printf("=== Part A: Raw O_DIRECT Storage Benchmark (%s) ===\n", cfg.raw_file.c_str());
        const int fd = ::open(cfg.raw_file.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) {
            std::printf("[WARN] open(O_DIRECT) failed (%s), skipping raw benchmark\n", std::strerror(errno));
            report["raw"]["error"] = std::strerror(errno);
        } else {
            struct stat st{};
            ::fstat(fd, &st);
            const uint64_t fsz = uint64_t(st.st_size);
            const uint32_t blk_min = probe_block_size(fd);
            report["raw"]["file_size_bytes"] = fsz;
            report["raw"]["logical_block_size"] = blk_min;
            std::printf("file_size=%.2f GiB, logical_block_size=%u B\n", double(fsz) / double(1ull << 30), blk_min);

            // Sequential read: 1T and 4T, 4 MiB O_DIRECT blocks
            const uint64_t seq_bytes = std::min<uint64_t>(fsz & ~4095ull, uint64_t(cfg.seq_gib * double(1ull << 30)) & ~4095ull);
            constexpr size_t kSeqBlk = 4ull << 20;
            for (int nthr : {1, 4}) {
                const size_t n_blocks = size_t(seq_bytes / kSeqBlk);
                if (n_blocks == 0) continue;
                std::atomic<size_t> next_blk{0};
                std::atomic<uint64_t> bytes_read{0};
                std::vector<std::thread> thrs;
                const auto t0 = SteadyClock::now();
                for (int t = 0; t < nthr; ++t) {
                    thrs.emplace_back([&]() {
                        void* buf = alloc_aligned(4096, kSeqBlk);
                        while (true) {
                            const size_t idx = next_blk.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n_blocks) break;
                            const ssize_t r = pread_exact(fd, buf, kSeqBlk, off_t(idx * kSeqBlk));
                            if (r > 0) bytes_read.fetch_add(uint64_t(r), std::memory_order_relaxed);
                        }
                        std::free(buf);
                    });
                }
                for (auto& th : thrs) th.join();
                const auto t1 = SteadyClock::now();
                const double sec = std::chrono::duration<double>(t1 - t0).count();
                const double gib_s = (double(bytes_read.load()) / double(1ull << 30)) / std::max(1e-9, sec);
                std::printf("  seq_odirect_%dT (4MiB): %.2f GiB/s (%.2f GiB in %.3fs)\n",
                            nthr, gib_s, double(bytes_read.load()) / double(1ull << 30), sec);
                report["raw"]["seq_odirect_" + std::to_string(nthr) + "T_gibs"] = gib_s;
            }

            // Random read: 512B and 4096B across first min(fsz, 64 GiB)
            const uint64_t rand_span = std::min<uint64_t>(fsz, 64ull << 30);
            for (uint32_t bs : {512u, 4096u}) {
                // Probe support first
                void* pbuf = alloc_aligned(std::max<uint32_t>(4096u, bs), bs);
                const ssize_t pr = ::pread(fd, pbuf, bs, 0);
                std::free(pbuf);
                if (pr != ssize_t(bs)) {
                    std::printf("  rand_%uB O_DIRECT: unsupported (%s)\n", bs, std::strerror(errno));
                    continue;
                }
                const uint64_t n_slots = rand_span / bs;
                std::vector<uint64_t> offs(cfg.rand_ops);
                for (size_t i = 0; i < cfg.rand_ops; ++i) {
                    offs[i] = (splitmix64(0xbeef0000ULL + bs + i * 17ULL) % n_slots) * bs;
                }
                const std::string bkey = "rand_" + std::to_string(bs) + "B";

                // pread 1T & 8T
                for (int nthr : {1, 8}) {
                    std::vector<double> lats(cfg.rand_ops, 0.0);
                    std::atomic<size_t> next_op{0};
                    std::atomic<size_t> errors{0};
                    std::vector<std::thread> thrs;
                    const auto t0 = SteadyClock::now();
                    for (int t = 0; t < nthr; ++t) {
                        thrs.emplace_back([&]() {
                            void* buf = alloc_aligned(std::max<uint32_t>(4096u, bs), bs);
                            while (true) {
                                const size_t i = next_op.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cfg.rand_ops) break;
                                const auto s0 = SteadyClock::now();
                                const ssize_t r = pread_exact(fd, buf, bs, off_t(offs[i]));
                                const auto s1 = SteadyClock::now();
                                if (r != ssize_t(bs)) errors.fetch_add(1, std::memory_order_relaxed);
                                lats[i] = elapsed_us(s0, s1);
                            }
                            std::free(buf);
                        });
                    }
                    for (auto& th : thrs) th.join();
                    const auto t1 = SteadyClock::now();
                    const double sec = std::chrono::duration<double>(t1 - t0).count();
                    const double iops = double(cfg.rand_ops) / std::max(1e-9, sec);
                    const auto ls = compute_stats(lats);
                    std::printf("  %s pread_%dT: %.0f IOPS | mean=%.1f p50=%.1f p95=%.1f p99=%.1f us (err=%zu)\n",
                                bkey.c_str(), nthr, iops, ls.mean_us, ls.p50_us, ls.p95_us, ls.p99_us, errors.load());
                    report["raw"][bkey]["pread_" + std::to_string(nthr) + "T"] = {
                        {"iops", iops}, {"mean_us", ls.mean_us}, {"p50_us", ls.p50_us}, {"p95_us", ls.p95_us}, {"p99_us", ls.p99_us}, {"errors", errors.load()}
                    };
                }

#if defined(G2M_BENCH_HAS_IO_URING)
                for (uint32_t qd : {1u, 8u, 64u, 256u}) {
                    RawIoUring ring;
                    int uerr = 0;
                    if (!ring.init(qd, &uerr)) {
                        std::printf("  %s io_uring_qd%u: setup failed (%s)\n", bkey.c_str(), qd, std::strerror(uerr));
                        report["raw"][bkey]["uring_error"] = std::strerror(uerr);
                        break;
                    }
                    const uint32_t slot_stride = std::max<uint32_t>(4096u, bs);
                    uint8_t* bufs = static_cast<uint8_t*>(alloc_aligned(4096, size_t(qd) * slot_stride));
                    std::vector<uint32_t> free_slots(qd);
                    std::iota(free_slots.begin(), free_slots.end(), 0u);
                    std::vector<SteadyClock::time_point> start_tp(qd);
                    std::vector<double> lats;
                    lats.reserve(cfg.rand_ops);
                    size_t issued = 0, done = 0, errors = 0;
                    const auto t0 = SteadyClock::now();
                    while (done < cfg.rand_ops) {
                        uint32_t submitted = 0;
                        while (issued < cfg.rand_ops && !free_slots.empty()) {
                            const uint32_t s = free_slots.back();
                            free_slots.pop_back();
                            start_tp[s] = SteadyClock::now();
                            ring.submit_read(s, fd, bufs + size_t(s) * slot_stride, bs, offs[issued]);
                            ++issued;
                            ++submitted;
                        }
                        ring.enter(submitted, 1, IORING_ENTER_GETEVENTS);
                        io_uring_cqe cqe{};
                        while (ring.pop_cqe(cqe)) {
                            const uint32_t s = uint32_t(cqe.user_data);
                            lats.push_back(elapsed_us(start_tp[s], SteadyClock::now()));
                            if (cqe.res != int32_t(bs)) ++errors;
                            free_slots.push_back(s);
                            ++done;
                        }
                    }
                    const auto t1 = SteadyClock::now();
                    std::free(bufs);
                    const double sec = std::chrono::duration<double>(t1 - t0).count();
                    const double iops = double(cfg.rand_ops) / std::max(1e-9, sec);
                    const auto ls = compute_stats(lats);
                    std::printf("  %s uring_qd%u: %.0f IOPS | mean=%.1f p50=%.1f p95=%.1f p99=%.1f us (err=%zu)\n",
                                bkey.c_str(), qd, iops, ls.mean_us, ls.p50_us, ls.p95_us, ls.p99_us, errors);
                    report["raw"][bkey]["uring_qd" + std::to_string(qd)] = {
                        {"iops", iops}, {"mean_us", ls.mean_us}, {"p50_us", ls.p50_us}, {"p95_us", ls.p95_us}, {"p99_us", ls.p99_us}, {"errors", errors}
                    };
                }
#endif
            }
            ::close(fd);
        }
    }

    // -------------------------------------------------------------------------
    // Part B: Current EngramTable Baseline (Warm Page Cache + Emulated Cold O_DIRECT)
    // -------------------------------------------------------------------------
    if (!cfg.skip_engram) {
        std::printf("\n=== Part B: Current EngramTable Baseline ===\n");
        const auto off_l1 = parse_safetensors_engram_offsets(cfg.ckpt_dir, 1);
        const auto off_l14 = parse_safetensors_engram_offsets(cfg.ckpt_dir, 14);
        const double res_l1 = sample_mincore_ratio(off_l1.path);
        const double res_l14 = sample_mincore_ratio(off_l14.path);
        std::printf("mincore sampled residency: L1=%.2f%% (%s), L14=%.2f%% (%s)\n",
                    res_l1 * 100.0, off_l1.path.c_str(), res_l14 * 100.0, off_l14.path.c_str());
        report["engram"]["mincore_l1"] = res_l1;
        report["engram"]["mincore_l14"] = res_l14;

        g2m::EngramConfig ecfg;
        ecfg.pack_path = cfg.pack_path;
        ecfg.cache_gb = cfg.cache_gb;
        ecfg.io_engine = cfg.io_engine;
        ecfg.direct_io = cfg.direct_io;
        ecfg.io_qd = cfg.io_qd;
        g2m::EngramTable table(cfg.meta_path, cfg.ckpt_dir, ecfg);
        std::printf("EngramTable mode: fmt=%s cache_gb=%.2f io=%s direct=%s qd=%d avx512=%d\n",
                    cfg.pack_path.empty() ? "raw" : "g2ep0001", cfg.cache_gb,
                    table.runtime_stats().using_uring ? "uring" : "pread",
                    table.runtime_stats().direct_io ? "on" : "off",
                    cfg.io_qd, int(table.runtime_stats().using_avx512));
        const uint32_t vocab = table.meta().vocab_size;

        // Helper to measure EngramTable::gather_bf16 across batches
        auto run_table_case = [&](const std::string& name, const std::vector<int32_t>& toks, int seqlen, int steps, bool repeat_same) {
            std::vector<int32_t> hist;
            std::vector<int64_t> h0(size_t(seqlen) * 24), h1(size_t(seqlen) * 24);
            std::vector<uint16_t> dst(size_t(seqlen) * 6144);
            // Warmup hashes + optional 1st pass if repeat_same
            int pos = 0;
            if (repeat_same) {
                for (int st = 0; st < steps; ++st) {
                    const int32_t* tp = toks.data() + size_t(st * seqlen) % (toks.size() - seqlen);
                    table.push_tokens(hist, pos, tp, seqlen);
                    table.compute_hashes(0, hist, pos, seqlen, h0.data());
                    table.compute_hashes(1, hist, pos, seqlen, h1.data());
                    table.gather_bf16(0, h0.data(), seqlen, dst.data());
                    table.gather_bf16(1, h1.data(), seqlen, dst.data());
                    pos += seqlen;
                }
                pos = 0;
                hist.clear();
            }
            const uint64_t io0 = read_self_io_read_bytes();
            std::vector<double> lats;
            lats.reserve(size_t(steps));
            const auto t_all0 = SteadyClock::now();
            for (int st = 0; st < steps; ++st) {
                const int32_t* tp = toks.data() + size_t(st * seqlen) % (toks.size() - seqlen);
                table.push_tokens(hist, pos, tp, seqlen);
                table.compute_hashes(0, hist, pos, seqlen, h0.data());
                table.compute_hashes(1, hist, pos, seqlen, h1.data());
                const auto t0 = SteadyClock::now();
                table.gather_bf16(0, h0.data(), seqlen, dst.data());
                table.gather_bf16(1, h1.data(), seqlen, dst.data());
                const auto t1 = SteadyClock::now();
                lats.push_back(elapsed_us(t0, t1));
                pos += seqlen;
            }
            const auto t_all1 = SteadyClock::now();
            const uint64_t io1 = read_self_io_read_bytes();
            const double total_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
            const double total_toks = double(steps) * double(seqlen);
            const double tok_s = total_toks / std::max(1e-9, total_ms / 1000.0);
            const double read_mb = double(io1 - io0) / 1048576.0;
            const auto ls = compute_stats(lats);
            std::printf("  %-32s seq=%3d steps=%3d | mean=%7.1f p50=%7.1f p95=%7.1f p99=%7.1f us | total=%7.1f ms | %9.1f tok/s | io=%.2f MiB\n",
                        name.c_str(), seqlen, steps, ls.mean_us, ls.p50_us, ls.p95_us, ls.p99_us, total_ms, tok_s, read_mb);
            report["engram"][name] = {
                {"seqlen", seqlen}, {"steps", steps}, {"mean_us", ls.mean_us}, {"p50_us", ls.p50_us},
                {"p95_us", ls.p95_us}, {"p99_us", ls.p99_us}, {"total_ms", total_ms}, {"tok_s", tok_s}, {"read_bytes", io1 - io0}
            };
        };

        const auto zipf_toks = build_zipf_tokens(16384, vocab, 1.05, 42);
        run_table_case("c1_decode_zipf", zipf_toks, 1, 512, false);
        run_table_case("c64_decode_zipf", zipf_toks, 64, 64, false);
        run_table_case("prefill_256_zipf_8k", zipf_toks, 256, 32, false);
        run_table_case("prefill_256_multiturn_repeat", zipf_toks, 256, 32, true);
        {
            const auto st = table.runtime_stats();
            const uint64_t tot = st.cache_hits + st.cache_misses;
            const double hr = tot > 0 ? (100.0 * double(st.cache_hits) / double(tot)) : 0.0;
            std::printf("  [stats] hits=%llu misses=%llu (%.1f%%) cold_skips=%llu admits=%llu evicts=%llu dedup_saved=%llu io_reads=%llu io_bytes=%.2fMiB\n",
                        static_cast<unsigned long long>(st.cache_hits),
                        static_cast<unsigned long long>(st.cache_misses), hr,
                        static_cast<unsigned long long>(st.cache_cold_skips),
                        static_cast<unsigned long long>(st.cache_admissions),
                        static_cast<unsigned long long>(st.cache_evictions),
                        static_cast<unsigned long long>(st.dedup_saved_rows),
                        static_cast<unsigned long long>(st.io_reads),
                        double(st.io_bytes) / 1048576.0);
            report["engram"]["stats"] = {
                {"hits", st.cache_hits}, {"misses", st.cache_misses}, {"hit_rate", hr},
                {"cold_skips", st.cache_cold_skips}, {"admissions", st.cache_admissions},
                {"evictions", st.cache_evictions}, {"dedup_saved_rows", st.dedup_saved_rows},
                {"io_reads", st.io_reads}, {"io_bytes", st.io_bytes},
                {"using_uring", st.using_uring}, {"direct_io", st.direct_io}, {"using_avx512", st.using_avx512}
            };
        }

        // Emulated cold raw safetensors O_DIRECT (2 separate reads/row, 0 eviction of live Page Cache!)
        const int fd1 = cfg.skip_cold_emul ? -1 : ::open(off_l1.path.c_str(), O_RDONLY | O_DIRECT);
        const int fd14 = cfg.skip_cold_emul ? -1 : ::open(off_l14.path.c_str(), O_RDONLY | O_DIRECT);
        if (fd1 >= 0 && fd14 >= 0) {
            const uint32_t align = probe_block_size(fd1);
            auto run_cold_raw = [&](const std::string& name, int seqlen, int steps, int nthr, uint32_t read_align) {
                std::vector<int32_t> hist;
                std::vector<int64_t> h0(size_t(seqlen) * 24), h1(size_t(seqlen) * 24);
                std::vector<double> lats;
                lats.reserve(size_t(steps));
                uint64_t total_disk_bytes = 0;
                const uint64_t io0 = read_self_io_read_bytes();
                int pos = 0;
                for (int st = 0; st < steps; ++st) {
                    const int32_t* tp = zipf_toks.data() + size_t(st * seqlen) % (zipf_toks.size() - seqlen);
                    table.push_tokens(hist, pos, tp, seqlen);
                    table.compute_hashes(0, hist, pos, seqlen, h0.data());
                    table.compute_hashes(1, hist, pos, seqlen, h1.data());
                    const auto t0 = SteadyClock::now();
                    auto read_layer = [&](int fd, const ShardOffsets& so, const int64_t* hashes) {
                        const int total = seqlen * 24;
                        std::vector<std::thread> thrs;
                        std::atomic<uint64_t> bytes_acc{0};
                        const int use_thr = (seqlen < 2) ? 1 : nthr;
                        auto worker = [&](int tid) {
                            const int i0 = (total * tid) / use_thr;
                            const int i1 = (total * (tid + 1)) / use_thr;
                            const size_t bufsz = std::max<size_t>(4096, size_t(read_align) * 2);
                            void* buf = alloc_aligned(4096, bufsz);
                            for (int i = i0; i < i1; ++i) {
                                if (hashes[i] < 0) continue;
                                const uint64_t rid = uint64_t(hashes[i]);
                                // Weight read
                                const uint64_t wa = (so.w_off + rid * 256) & ~uint64_t(read_align - 1);
                                const size_t wlen = (((so.w_off + rid * 256 + 256) + read_align - 1) & ~uint64_t(read_align - 1)) - wa;
                                (void)pread_exact(fd, buf, wlen, off_t(wa));
                                // Scale read
                                const uint64_t sa = (so.s_off + rid * 8) & ~uint64_t(read_align - 1);
                                const size_t slen = (((so.s_off + rid * 8 + 8) + read_align - 1) & ~uint64_t(read_align - 1)) - sa;
                                (void)pread_exact(fd, buf, slen, off_t(sa));
                                bytes_acc.fetch_add(wlen + slen, std::memory_order_relaxed);
                            }
                            std::free(buf);
                        };
                        if (use_thr == 1) {
                            worker(0);
                        } else {
                            for (int t = 0; t < use_thr; ++t) thrs.emplace_back(worker, t);
                            for (auto& th : thrs) th.join();
                        }
                        total_disk_bytes += bytes_acc.load();
                    };
                    read_layer(fd1, off_l1, h0.data());
                    read_layer(fd14, off_l14, h1.data());
                    const auto t1 = SteadyClock::now();
                    lats.push_back(elapsed_us(t0, t1));
                    pos += seqlen;
                }
                const uint64_t io1 = read_self_io_read_bytes();
                const auto ls = compute_stats(lats);
                const double total_ms = std::accumulate(lats.begin(), lats.end(), 0.0) / 1000.0;
                const double tok_s = double(steps * seqlen) / std::max(1e-9, total_ms / 1000.0);
                std::printf("  %-32s align=%4uB seq=%3d steps=%3d | mean=%8.1f p50=%8.1f p95=%8.1f p99=%8.1f us | %7.1f tok/s | req_io=%.2f MiB (os=%.2f MiB)\n",
                            name.c_str(), read_align, seqlen, steps, ls.mean_us, ls.p50_us, ls.p95_us, ls.p99_us,
                            tok_s, double(total_disk_bytes) / 1048576.0, double(io1 - io0) / 1048576.0);
                report["engram"][name + "_" + std::to_string(read_align) + "B"] = {
                    {"align", read_align}, {"seqlen", seqlen}, {"steps", steps},
                    {"mean_us", ls.mean_us}, {"p50_us", ls.p50_us}, {"p95_us", ls.p95_us}, {"p99_us", ls.p99_us},
                    {"tok_s", tok_s}, {"req_io_bytes", total_disk_bytes}, {"os_read_bytes", io1 - io0}
                };
            };
            run_cold_raw("c1_cold_raw_odirect", 1, 128, 1, 4096);
            if (align <= 512) run_cold_raw("c1_cold_raw_odirect", 1, 128, 1, 512);
            run_cold_raw("prefill_256_cold_raw_odirect", 256, 4, 8, 4096);
            if (align <= 512) run_cold_raw("prefill_256_cold_raw_odirect", 256, 4, 8, 512);
        }
        if (fd1 >= 0) ::close(fd1);
        if (fd14 >= 0) ::close(fd14);
    }

    if (!cfg.json_out.empty()) {
        std::ofstream out(cfg.json_out);
        out << report.dump(2) << "\n";
        std::printf("\nWrote JSON report: %s\n", cfg.json_out.c_str());
    }
    return 0;
}
