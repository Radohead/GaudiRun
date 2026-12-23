// L0 CPU full-matrix bit-exact test for EngramTable:
//   {raw, g2ep_p1, g2ep_p2} x {pread, uring} x {buffered, O_DIRECT} x {legacy_32m, tinylfu_priv, tinylfu_shm_fork}
// Plus explicit kImageTokenId (129264) DEAD=-1 across chunk & Prefill->Decode boundaries!
#include "g2m/engram.hpp"
#include "g2m/engram_pack_format.hpp"
#include "g2m/tinylfu_row_cache.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); } } while (0)

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void write_safetensors_shard(const std::string& path, int lid, uint64_t rows, uint64_t seed) {
    std::vector<uint8_t> w(rows * 256), s(rows * 8);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(splitmix64(seed + i) & 0xffu);
    for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(splitmix64(seed + 1000003ull + i) & 0xffu);
    const std::string wk = "layers." + std::to_string(lid) + ".engram.embed.weight";
    const std::string sk = "layers." + std::to_string(lid) + ".engram.embed.scale";
    nlohmann::ordered_json hdr;
    hdr[wk] = {{"dtype", "F8_E4M3"}, {"shape", {rows, 256}}, {"data_offsets", {0, w.size()}}};
    hdr[sk] = {{"dtype", "F8_E8M0"}, {"shape", {rows, 8}}, {"data_offsets", {w.size(), w.size() + s.size()}}};
    std::string hstr = hdr.dump();
    const uint64_t hlen = hstr.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), std::streamsize(hstr.size()));
    f.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size()));
    f.write(reinterpret_cast<const char*>(s.data()), std::streamsize(s.size()));
}

void write_engram_meta(const std::string& path, uint32_t vocab, uint64_t rows0, uint64_t rows1) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'G', '2', 'E', 'M', '0', '0', '0', '1'};
    f.write(magic, 8);
    const uint32_t hdr[6] = {vocab, vocab, 0u, 2u, 4u, 8u};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    const uint32_t lids[2] = {1u, 14u};
    const uint64_t nemb[2] = {rows0, rows1};
    f.write(reinterpret_cast<const char*>(lids), sizeof(lids));
    f.write(reinterpret_cast<const char*>(nemb), sizeof(nemb));
    std::vector<int32_t> tmap(vocab);
    for (uint32_t i = 0; i < vocab; ++i) tmap[i] = int32_t(i);
    f.write(reinterpret_cast<const char*>(tmap.data()), std::streamsize(tmap.size() * sizeof(int32_t)));
    int64_t primes[2][3][8]{}, offsets[2][24]{}, mults[2][4]{};
    for (int l = 0; l < 2; ++l) {
        const int64_t cap = int64_t((l == 0 ? rows0 : rows1) / 24);
        int64_t off = 0;
        for (int n = 0; n < 3; ++n) {
            for (int h = 0; h < 8; ++h) {
                primes[l][n][h] = cap - (n * 3 + h);
                offsets[l][n * 8 + h] = off;
                off += primes[l][n][h];
            }
        }
        mults[l][0] = 1000003ll;
        mults[l][1] = 2000003ll;
        mults[l][2] = 3000017ll;
        mults[l][3] = 4000037ll;
    }
    f.write(reinterpret_cast<const char*>(primes), sizeof(primes));
    f.write(reinterpret_cast<const char*>(offsets), sizeof(offsets));
    f.write(reinterpret_cast<const char*>(mults), sizeof(mults));
}

void write_index_json(const std::string& path) {
    nlohmann::ordered_json j;
    j["metadata"] = {{"total_size", 0}};
    j["weight_map"] = {
        {"layers.1.engram.embed.weight", "model-00047-of-00048.safetensors"},
        {"layers.1.engram.embed.scale", "model-00047-of-00048.safetensors"},
        {"layers.14.engram.embed.weight", "model-00048-of-00048.safetensors"},
        {"layers.14.engram.embed.scale", "model-00048-of-00048.safetensors"},
    };
    std::ofstream f(path, std::ios::trunc);
    f << j.dump(2) << "\n";
}

std::vector<uint16_t> run_workload(const g2m::EngramTable& tbl, const std::vector<int32_t>& tokens) {
    std::vector<int32_t> hist;
    std::vector<uint16_t> out(tokens.size() * 2 * 6144, 0);
    // Run chunked prefill + image DEAD crossings + decode transitions!
    const std::vector<std::pair<int, int>> chunks = {{0, 31}, {31, 17}, {48, 64}, {112, 20}};
    for (auto [st, len] : chunks) {
        if (size_t(st + len) > tokens.size()) break;
        tbl.push_tokens(hist, st, tokens.data() + st, len);
        tbl.lookup_tokens_bf16(0, hist, st, len, out.data() + size_t(st) * 6144);
        tbl.lookup_tokens_bf16(1, hist, st, len, out.data() + (tokens.size() + size_t(st)) * 6144);
    }
    for (size_t p = 132; p < tokens.size(); ++p) {
        tbl.push_tokens(hist, int(p), tokens.data() + p, 1);
        tbl.lookup_tokens_bf16(0, hist, int(p), 1, out.data() + p * 6144);
        tbl.lookup_tokens_bf16(1, hist, int(p), 1, out.data() + (tokens.size() + p) * 6144);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string packer = (argc > 1) ? argv[1] : "./build/g2m_pack_engram";
    const std::string tmpdir = "/tmp/g2m_test_tiered_" + std::to_string(::getpid());
    std::filesystem::remove_all(tmpdir);
    std::filesystem::create_directories(tmpdir);

    const uint32_t kVocab = 130000;
    const uint64_t kRows0 = 8111;
    const uint64_t kRows1 = 8209;
    const std::string meta_path = tmpdir + "/engram_meta.bin";
    write_engram_meta(meta_path, kVocab, kRows0, kRows1);
    write_safetensors_shard(tmpdir + "/model-00047-of-00048.safetensors", 1, kRows0, 0x3333ull);
    write_safetensors_shard(tmpdir + "/model-00048-of-00048.safetensors", 14, kRows1, 0x4444ull);
    write_index_json(tmpdir + "/model.safetensors.index.json");

    const std::string p1 = tmpdir + "/p1.g2ep";
    const std::string p2 = tmpdir + "/p2.g2ep";
    CHECK(std::system((packer + " --ckpt " + tmpdir + " --engram-meta " + meta_path + " --out " + p1 + " --layout dense264 --verify 512").c_str()) == 0);
    CHECK(std::system((packer + " --ckpt " + tmpdir + " --engram-meta " + meta_path + " --out " + p2 + " --layout block4k --verify 512").c_str()) == 0);

    std::vector<int32_t> tokens;
    tokens.reserve(160);
    for (int i = 0; i < 160; ++i) {
        if (i == 30 || i == 31 || i == 47 || i == 111 || i == 131 || i == 145) {
            tokens.push_back(g2m::EngramTable::kImageTokenId);
        } else {
            tokens.push_back(int32_t(100 + (i % 13)));
        }
    }

    // Ground truth baseline: raw + legacy 32 MiB
    std::vector<uint16_t> ref;
    {
        g2m::EngramTable tbl(meta_path, tmpdir);
        ref = run_workload(tbl, tokens);
        // Verify DEAD slots are strictly zero
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == g2m::EngramTable::kImageTokenId) {
                for (int l = 0; l < 2; ++l) {
                    const uint16_t* r = ref.data() + (size_t(l) * tokens.size() + i) * 6144;
                    for (int k = 0; k < 6144; ++k) CHECK(r[k] == 0);
                }
            }
        }
    }

    // Full matrix!
    const std::vector<std::pair<const char*, std::string>> formats = {
        {"raw", ""}, {"g2ep_p1", p1}, {"g2ep_p2", p2}
    };
    const std::vector<const char*> engines = {"pread", "uring"};
    const std::vector<const char*> directs = {"off", "auto"};
    const std::vector<std::pair<const char*, double>> caches = {
        {"legacy_32m", 0.0}, {"tinylfu_priv", 0.008}
    };

    int passed = 0;
    for (const auto& [fname, fpath] : formats) {
        for (const char* eng : engines) {
            for (const char* dio : directs) {
                for (const auto& [cname, cgb] : caches) {
                    if (cgb == 0.0 && (std::string(eng) != "pread" || std::string(dio) != "off")) continue;
                    g2m::EngramConfig cfg;
                    cfg.pack_path = fpath;
                    cfg.cache_gb = cgb;
                    cfg.whole_table_promote = false;
                    cfg.io_engine = eng;
                    cfg.direct_io = dio;
                    cfg.io_qd = 32;
                    g2m::EngramTable tbl(meta_path, tmpdir, cfg);
                    // Run twice to exercise both cold misses AND cache hits + admissions!
                    const auto out1 = run_workload(tbl, tokens);
                    const auto out2 = run_workload(tbl, tokens);
                    CHECK(out1 == ref);
                    CHECK(out2 == ref);
                    const auto st = tbl.runtime_stats();
                    CHECK(st.dedup_saved_rows > 0);
                    if (cgb > 0.0) CHECK(st.cache_hits > 0 || st.cache_misses > 0 || st.promoted_bytes > 0);
                    tbl.flush_pending_admits();
                    std::printf("[PASS] fmt=%-7s eng=%-5s dio=%-4s cache=%-12s hits=%llu miss=%llu dedup=%llu uring=%d\n",
                                fname, eng, dio, cname,
                                static_cast<unsigned long long>(st.cache_hits),
                                static_cast<unsigned long long>(st.cache_misses),
                                static_cast<unsigned long long>(st.dedup_saved_rows),
                                int(st.using_uring));
                    ++passed;
                }
            }
        }
    }

    // Multi-process fork() MAP_SHARED TinyLfuRowCache + G2EP0001 P1 + io_uring + O_DIRECT auto!
    {
        g2m::TinyLfuRowCache sc[2];
        CHECK(sc[0].init(4ull << 20, g2m::kG2epRowBytes, true));
        CHECK(sc[1].init(4ull << 20, g2m::kG2epRowBytes, true));
        std::vector<pid_t> pids;
        for (int r = 0; r < 4; ++r) {
            const pid_t pid = ::fork();
            CHECK(pid >= 0);
            if (pid == 0) {
                g2m::EngramConfig cfg;
                cfg.pack_path = p1;
                cfg.cache_gb = 0.008;
                cfg.cache_share = true;
                cfg.whole_table_promote = false;
                cfg.io_engine = "uring";
                cfg.direct_io = "auto";
                cfg.shared_caches[0] = &sc[0];
                cfg.shared_caches[1] = &sc[1];
                g2m::EngramTable tbl(meta_path, tmpdir, cfg);
                for (int it = 0; it < 3; ++it) {
                    const auto out = run_workload(tbl, tokens);
                    if (out != ref) ::_exit(9);
                }
                tbl.flush_pending_admits();
                ::_exit(0);
            }
            pids.push_back(pid);
        }
        for (pid_t pid : pids) {
            int status = 0;
            CHECK(::waitpid(pid, &status, 0) == pid);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        const auto s0 = sc[0].stats();
        std::printf("[PASS] fmt=g2ep_p1 eng=uring dio=auto cache=tinylfu_shm_fork (4 procs) hits=%llu miss=%llu\n",
                    static_cast<unsigned long long>(s0.hits), static_cast<unsigned long long>(s0.misses));
        CHECK(s0.hits > 0);
        ++passed;
    }

    // Case 17: P0-3 Whole-Table Promotion (L1 ~2.04 MiB promoted resident, L14 ~2.07 MiB gets remaining ~1.46 MiB cache).
    {
        g2m::EngramConfig cfg;
        cfg.pack_path = p1;
        cfg.cache_gb = 3.5 / 1024.0;
        cfg.io_engine = "uring";
        cfg.direct_io = "auto";
        cfg.whole_table_promote = true;
        cfg.async_admit = true;
        g2m::EngramTable tbl(meta_path, tmpdir, cfg);
        const auto out1 = run_workload(tbl, tokens);
        const auto out2 = run_workload(tbl, tokens);
        tbl.flush_pending_admits();
        CHECK(out1 == ref);
        CHECK(out2 == ref);
        const auto st = tbl.runtime_stats();
        CHECK(st.shard_resident[0] == true);
        CHECK(st.shard_resident[1] == false);
        CHECK(st.promoted_bytes > 0);
        std::printf("[PASS] case=whole_table_promote_l1 resident=[%d,%d] promoted_bytes=%llu cache_bytes=%llu\n",
                    int(st.shard_resident[0]), int(st.shard_resident[1]),
                    static_cast<unsigned long long>(st.promoted_bytes),
                    static_cast<unsigned long long>(st.cache_bytes));
        ++passed;
    }

    // Case 18: P0-1 + P0-2 4-proc replicated singleflight + async_admit bit-exact parity.
    {
        g2m::TinyLfuRowCache sc[2];
        CHECK(sc[0].init(4ull << 20, g2m::kG2epRowBytes, true));
        CHECK(sc[1].init(4ull << 20, g2m::kG2epRowBytes, true));
        struct SyncBar {
            std::atomic<int> arrived{0};
            std::atomic<uint64_t> epoch{0};
            void wait(int n) {
                const uint64_t ep = epoch.load(std::memory_order_acquire);
                if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                    arrived.store(0, std::memory_order_relaxed);
                    epoch.fetch_add(1, std::memory_order_release);
                } else {
                    while (epoch.load(std::memory_order_acquire) == ep) {
#if defined(__x86_64__)
                        __asm__ __volatile__("pause" ::: "memory");
#endif
                    }
                }
            }
        };
        void* sm = ::mmap(nullptr, sizeof(SyncBar), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        CHECK(sm != MAP_FAILED);
        auto* bar = new (sm) SyncBar{};
        std::vector<pid_t> pids;
        for (int r = 0; r < 4; ++r) {
            const pid_t pid = ::fork();
            CHECK(pid >= 0);
            if (pid == 0) {
                g2m::EngramConfig cfg;
                cfg.pack_path = p1;
                cfg.cache_gb = 0.008;
                cfg.cache_share = true;
                cfg.whole_table_promote = false;
                cfg.async_admit = true;
                cfg.io_engine = "uring";
                cfg.direct_io = "auto";
                cfg.shared_caches[0] = &sc[0];
                cfg.shared_caches[1] = &sc[1];
                g2m::EngramTable tbl(meta_path, tmpdir, cfg);
                bar->wait(4);
                const auto out = run_workload(tbl, tokens);
                tbl.flush_pending_admits();
                if (out != ref) ::_exit(12);
                ::_exit(0);
            }
            pids.push_back(pid);
        }
        for (pid_t pid : pids) {
            int status = 0;
            CHECK(::waitpid(pid, &status, 0) == pid);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        ::munmap(sm, sizeof(SyncBar));
        const auto s0 = sc[0].stats();
        std::printf("[PASS] case=sf_4proc_replicated_async_admit sf_coalesced=%llu sf_timeouts=%llu hits=%llu miss=%llu\n",
                    static_cast<unsigned long long>(s0.sf_coalesced),
                    static_cast<unsigned long long>(s0.sf_timeouts),
                    static_cast<unsigned long long>(s0.hits),
                    static_cast<unsigned long long>(s0.misses));
        CHECK(s0.sf_coalesced > 0);
        CHECK(s0.sf_timeouts == 0);
        ++passed;
    }

    // Case 19: W3.5 S2 mlock/keeper full-residency zero-syscall mmap direct read (cache_gb == 0.0)
    // across {raw, g2ep_p1, g2ep_p2}, partial 1-shard residency, and 4-proc fork()!
    {
        for (const auto& [fname, fpath] : formats) {
            g2m::EngramConfig cfg;
            cfg.pack_path = fpath;
            cfg.cache_gb = 0.0;
            cfg.residency_locked[0] = true;
            cfg.residency_locked[1] = true;
            g2m::EngramTable tbl(meta_path, tmpdir, cfg);
            const auto out1 = run_workload(tbl, tokens);
            const auto out2 = run_workload(tbl, tokens);
            CHECK(out1 == ref);
            CHECK(out2 == ref);
            const auto st = tbl.runtime_stats();
            CHECK(!st.using_tinylfu);
            CHECK(st.shard_resident[0] == true);
            CHECK(st.shard_resident[1] == true);
            CHECK(st.io_reads == 0);
            CHECK(st.io_bytes == 0);
            CHECK(st.cache_bytes == 0);
            CHECK(st.promoted_bytes > 0);
            CHECK(st.dedup_saved_rows > 0);
            std::printf("[PASS] case=mlock_resident_mmap fmt=%-7s resident=[%d,%d] io_reads=%llu promoted_bytes=%llu dedup=%llu\n",
                        fname, int(st.shard_resident[0]), int(st.shard_resident[1]),
                        static_cast<unsigned long long>(st.io_reads),
                        static_cast<unsigned long long>(st.promoted_bytes),
                        static_cast<unsigned long long>(st.dedup_saved_rows));
            ++passed;
        }
        // Partial residency: L1 locked-resident, L14 legacy fallback (bit-exact parity!)
        {
            g2m::EngramConfig cfg;
            cfg.pack_path = p1;
            cfg.cache_gb = 0.0;
            cfg.residency_locked[0] = true;
            cfg.residency_locked[1] = false;
            g2m::EngramTable tbl(meta_path, tmpdir, cfg);
            const auto out = run_workload(tbl, tokens);
            CHECK(out == ref);
            const auto st = tbl.runtime_stats();
            CHECK(!st.using_tinylfu);
            CHECK(st.shard_resident[0] == true);
            CHECK(st.shard_resident[1] == false);
            CHECK(st.promoted_bytes > 0);
            CHECK(st.cache_bytes > 0);
            std::printf("[PASS] case=mlock_resident_partial resident=[%d,%d] promoted_bytes=%llu cache_bytes=%llu\n",
                        int(st.shard_resident[0]), int(st.shard_resident[1]),
                        static_cast<unsigned long long>(st.promoted_bytes),
                        static_cast<unsigned long long>(st.cache_bytes));
            ++passed;
        }
        // 4-proc fork() MAP_SHARED zero-syscall read safety (both raw safetensors and g2ep_p1)
        for (const auto& [fname, fpath] : std::vector<std::pair<const char*, std::string>>{{"raw", ""}, {"g2ep_p1", p1}}) {
            std::vector<pid_t> pids;
            for (int r = 0; r < 4; ++r) {
                const pid_t pid = ::fork();
                CHECK(pid >= 0);
                if (pid == 0) {
                    g2m::EngramConfig cfg;
                    cfg.pack_path = fpath;
                    cfg.cache_gb = 0.0;
                    cfg.residency_locked[0] = true;
                    cfg.residency_locked[1] = true;
                    g2m::EngramTable tbl(meta_path, tmpdir, cfg);
                    for (int it = 0; it < 3; ++it) {
                        const auto out = run_workload(tbl, tokens);
                        if (out != ref) ::_exit(19);
                    }
                    const auto st = tbl.runtime_stats();
                    if (!st.shard_resident[0] || !st.shard_resident[1] || st.io_reads != 0 || st.io_bytes != 0) {
                        ::_exit(20);
                    }
                    ::_exit(0);
                }
                pids.push_back(pid);
            }
            for (pid_t pid : pids) {
                int status = 0;
                CHECK(::waitpid(pid, &status, 0) == pid);
                CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            }
            std::printf("[PASS] case=mlock_resident_mmap_fork4 fmt=%-7s (4 procs, 0 syscalls, 0-bit-diff)\n", fname);
            ++passed;
        }
    }

    std::filesystem::remove_all(tmpdir);
    std::printf("[ALL PASS] test_engram_tiered (%d matrix cases 0-bit-diff!)\n", passed);
    return 0;
}
