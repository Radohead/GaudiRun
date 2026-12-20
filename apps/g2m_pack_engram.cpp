// Offline streaming packer: DeepSeek-V4.1-Flash safetensors Engram tables -> G2EP0001 single file.
// Zero SynapseAI dependency; streams 64K-row chunks (~16 MiB weight + 512 KiB scale) and atomically renames.
#include "g2m/engram_pack_format.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kChunkRows = 65536;  // 16 MiB weight + 512 KiB scale per chunk

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool pread_full(int fd, void* dst, size_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += size_t(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, size_t n, uint64_t off) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t put = 0;
    while (put < n) {
        const ssize_t w = ::pwrite(fd, p + put, n - put, off_t(off + put));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        put += size_t(w);
    }
    return true;
}

bool read_meta_layer_info(const std::string& meta_path, uint32_t layer_ids[2], uint64_t num_emb[2]) {
    const int fd = ::open(meta_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char magic[8]{};
    uint32_t hdr[6]{};
    const bool ok = pread_full(fd, magic, 8, 0) &&
                    std::memcmp(magic, "G2EM0001", 8) == 0 &&
                    pread_full(fd, hdr, sizeof(hdr), 8) &&
                    hdr[3] == 2 &&
                    pread_full(fd, layer_ids, 8, 32) &&
                    pread_full(fd, num_emb, 16, 40);
    ::close(fd);
    return ok;
}

struct SrcShard {
    std::string path;
    int fd = -1;
    uint64_t file_size = 0;
    uint64_t w_off = 0;
    uint64_t s_off = 0;
    uint64_t rows = 0;
};

bool open_src_shard(const std::string& ckpt_dir, const nlohmann::json& wm, uint32_t lid, uint64_t expected_rows,
                    SrcShard& out, std::string& err) {
    const std::string wkey = "layers." + std::to_string(lid) + ".engram.embed.weight";
    const std::string skey = "layers." + std::to_string(lid) + ".engram.embed.scale";
    if (!wm.contains(wkey)) {
        err = "missing weight_map key " + wkey;
        return false;
    }
    out.path = ckpt_dir + "/" + wm.at(wkey).get<std::string>();
    out.fd = ::open(out.path.c_str(), O_RDONLY);
    if (out.fd < 0) {
        err = "cannot open " + out.path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(out.fd, &st) != 0) {
        err = "fstat failed for " + out.path;
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    out.file_size = uint64_t(st.st_size);
    uint64_t hlen = 0;
    if (!pread_full(out.fd, &hlen, 8, 0) || hlen == 0 || hlen > (64ull << 20)) {
        err = "bad safetensors header len in " + out.path;
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    std::string hstr(size_t(hlen), '\0');
    if (!pread_full(out.fd, hstr.data(), size_t(hlen), 8)) {
        err = "short read safetensors header in " + out.path;
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    const auto j = nlohmann::json::parse(hstr);
    const uint64_t base = 8 + hlen;
    out.w_off = base + j.at(wkey).at("data_offsets").at(0).get<uint64_t>();
    out.s_off = base + j.at(skey).at("data_offsets").at(0).get<uint64_t>();
    out.rows = j.at(wkey).at("shape").at(0).get<uint64_t>();
    if (expected_rows != 0 && out.rows != expected_rows) {
        err = "row count mismatch for layer " + std::to_string(lid) + ": shard=" + std::to_string(out.rows) +
              " meta=" + std::to_string(expected_rows);
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string meta_path = "/dev/shm/g2m/engram_meta.bin";
    std::string out_path;
    std::string layout_str = "dense264";
    uint64_t verify_n = 4096;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt_dir = argv[++i];
        else if (a == "--engram-meta" && i + 1 < argc) meta_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--layout" && i + 1 < argc) layout_str = argv[++i];
        else if (a == "--verify" && i + 1 < argc) verify_n = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s --ckpt DIR --engram-meta PATH --out PATH [--layout dense264|block4k] [--verify N]\n", argv[0]);
            return 0;
        }
    }
    if (out_path.empty()) {
        std::fprintf(stderr, "FATAL: --out PATH is required\n");
        return 2;
    }
    uint32_t layout_kind = g2m::kG2epLayoutDense264;
    if (layout_str == "dense264" || layout_str == "p1") {
        layout_kind = g2m::kG2epLayoutDense264;
    } else if (layout_str == "block4k" || layout_str == "p2") {
        layout_kind = g2m::kG2epLayoutBlock4k15;
    } else {
        std::fprintf(stderr, "FATAL: invalid --layout '%s' (expected dense264|block4k)\n", layout_str.c_str());
        return 2;
    }

    uint32_t layer_ids[2] = {1, 14};
    uint64_t meta_rows[2] = {0, 0};
    if (!read_meta_layer_info(meta_path, layer_ids, meta_rows)) {
        std::fprintf(stderr, "FATAL: failed to read G2EM0001 meta from %s\n", meta_path.c_str());
        return 1;
    }

    std::ifstream idx_f(ckpt_dir + "/model.safetensors.index.json");
    if (!idx_f) {
        std::fprintf(stderr, "FATAL: cannot open model.safetensors.index.json in %s\n", ckpt_dir.c_str());
        return 1;
    }
    nlohmann::json idx_j;
    idx_f >> idx_j;
    const auto& wm = idx_j.at("weight_map");

    SrcShard src[2];
    std::string err;
    for (int i = 0; i < 2; ++i) {
        if (!open_src_shard(ckpt_dir, wm, layer_ids[i], meta_rows[i], src[i], err)) {
            std::fprintf(stderr, "FATAL: %s\n", err.c_str());
            return 1;
        }
    }

    g2m::G2epHeader hdr{};
    std::memcpy(hdr.magic, g2m::kG2epMagic, 8);
    hdr.version = g2m::kG2epVersion;
    hdr.layout_kind = layout_kind;
    hdr.n_layers = 2;
    hdr.row_bytes = g2m::kG2epRowBytes;
    hdr.layer_ids[0] = layer_ids[0];
    hdr.layer_ids[1] = layer_ids[1];
    hdr.num_embeddings[0] = src[0].rows;
    hdr.num_embeddings[1] = src[1].rows;
    hdr.shard_bytes[0] = g2m::g2ep_shard_bytes(layout_kind, src[0].rows);
    hdr.shard_bytes[1] = g2m::g2ep_shard_bytes(layout_kind, src[1].rows);
    hdr.shard_offset[0] = 4096;
    hdr.shard_offset[1] = g2m::g2ep_align_up_4k(hdr.shard_offset[0] + hdr.shard_bytes[0]);
    hdr.src_file_size[0] = src[0].file_size;
    hdr.src_file_size[1] = src[1].file_size;

    const std::string tmp_path = out_path + ".tmp";
    const int ofd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) {
        std::fprintf(stderr, "FATAL: cannot create %s: %s\n", tmp_path.c_str(), std::strerror(errno));
        return 1;
    }

    if (!pwrite_full(ofd, &hdr, sizeof(hdr), 0)) {
        std::fprintf(stderr, "FATAL: failed writing header to %s\n", tmp_path.c_str());
        ::close(ofd);
        ::unlink(tmp_path.c_str());
        return 1;
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> wbuf(size_t(kChunkRows) * 256);
    std::vector<uint8_t> sbuf(size_t(kChunkRows) * 8);
    // Output buffer handles both DENSE_264 and BLOCK4K_15ROWS (aligned multiple of 15 for block4k!).
    const uint64_t step_rows = (layout_kind == g2m::kG2epLayoutBlock4k15) ? (4368ull * 15ull) : kChunkRows;  // 65520 rows = 4368 4K blocks
    const uint64_t max_out_bytes = g2m::g2ep_shard_bytes(layout_kind, step_rows);
    std::vector<uint8_t> obuf(size_t(max_out_bytes), 0);

    for (int i = 0; i < 2; ++i) {
        const auto tl0 = std::chrono::steady_clock::now();
        uint64_t row = 0;
        uint64_t out_pos = hdr.shard_offset[i];
        uint64_t last_pct = 0;
        std::printf("[pack] layer %u: %llu rows -> off=%llu (%.2f GiB, layout=%s)\n",
                    layer_ids[i],
                    static_cast<unsigned long long>(src[i].rows),
                    static_cast<unsigned long long>(hdr.shard_offset[i]),
                    double(hdr.shard_bytes[i]) / double(1ull << 30),
                    layout_str.c_str());
        std::fflush(stdout);
        while (row < src[i].rows) {
            const uint64_t n = std::min<uint64_t>(step_rows, src[i].rows - row);
            if (!pread_full(src[i].fd, wbuf.data(), size_t(n * 256), src[i].w_off + row * 256) ||
                !pread_full(src[i].fd, sbuf.data(), size_t(n * 8), src[i].s_off + row * 8)) {
                std::fprintf(stderr, "FATAL: short read layer %u row %llu\n", layer_ids[i], static_cast<unsigned long long>(row));
                ::close(ofd);
                ::unlink(tmp_path.c_str());
                return 1;
            }
            uint64_t out_nbytes = 0;
            if (layout_kind == g2m::kG2epLayoutDense264) {
                for (uint64_t r = 0; r < n; ++r) {
                    uint8_t* dst = obuf.data() + r * 264;
                    std::memcpy(dst, wbuf.data() + r * 256, 256);
                    std::memcpy(dst + 256, sbuf.data() + r * 8, 8);
                }
                out_nbytes = n * 264;
            } else {
                const uint64_t n_blks = (n + 14ull) / 15ull;
                out_nbytes = n_blks * 4096ull;
                std::memset(obuf.data(), 0, size_t(out_nbytes));
                for (uint64_t r = 0; r < n; ++r) {
                    const uint64_t b = r / 15ull;
                    const uint64_t rem = r % 15ull;
                    uint8_t* dst = obuf.data() + b * 4096ull + rem * 264ull;
                    std::memcpy(dst, wbuf.data() + r * 256, 256);
                    std::memcpy(dst + 256, sbuf.data() + r * 8, 8);
                }
            }
            if (!pwrite_full(ofd, obuf.data(), size_t(out_nbytes), out_pos)) {
                std::fprintf(stderr, "FATAL: write failed layer %u row %llu: %s\n",
                             layer_ids[i], static_cast<unsigned long long>(row), std::strerror(errno));
                ::close(ofd);
                ::unlink(tmp_path.c_str());
                return 1;
            }
            out_pos += out_nbytes;
            row += n;
            const uint64_t pct = (row * 100ull) / src[i].rows;
            if (pct >= last_pct + 10 || row == src[i].rows) {
                last_pct = pct;
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
                const double gbs = (double(row * 264) / double(1ull << 30)) / std::max(1e-6, sec);
                std::printf("  layer %u: %3llu%% (%llu/%llu) %.2f GiB/s\n",
                            layer_ids[i], static_cast<unsigned long long>(pct),
                            static_cast<unsigned long long>(row),
                            static_cast<unsigned long long>(src[i].rows), gbs);
                std::fflush(stdout);
            }
        }
    }

    // Pad between shard 0 end and shard 1 start is implicitly zeroed by pwrite; ensure final file length is exact.
    const uint64_t total_file_bytes = hdr.shard_offset[1] + hdr.shard_bytes[1];
    if (::ftruncate(ofd, off_t(total_file_bytes)) != 0) {
        std::fprintf(stderr, "FATAL: ftruncate failed: %s\n", std::strerror(errno));
        ::close(ofd);
        ::unlink(tmp_path.c_str());
        return 1;
    }

    // Spot-check verification BEFORE atomic rename!
    if (verify_n > 0) {
        uint8_t src_row[264]{}, dst_row[264]{};
        for (int i = 0; i < 2; ++i) {
            for (uint64_t k = 0; k < verify_n; ++k) {
                uint64_t rid = (k == 0) ? 0 : (k == 1 ? src[i].rows - 1 : (splitmix64(uint64_t(i) * 1000003ull + k) % src[i].rows));
                const uint64_t off = g2m::g2ep_row_offset(layout_kind, hdr.shard_offset[i], rid);
                if (!pread_full(src[i].fd, src_row, 256, src[i].w_off + rid * 256) ||
                    !pread_full(src[i].fd, src_row + 256, 8, src[i].s_off + rid * 8) ||
                    !pread_full(ofd, dst_row, 264, off) ||
                    std::memcmp(src_row, dst_row, 264) != 0) {
                    std::fprintf(stderr, "FATAL: verify mismatch at layer %u row %llu!\n",
                                 layer_ids[i], static_cast<unsigned long long>(rid));
                    ::close(ofd);
                    ::unlink(tmp_path.c_str());
                    return 1;
                }
            }
        }
        std::printf("[pack] verify PASS: %llu random+boundary rows/layer byte-exact\n",
                    static_cast<unsigned long long>(verify_n));
    }

    if (::fsync(ofd) != 0) {
        std::fprintf(stderr, "WARNING: fsync failed (%s)\n", std::strerror(errno));
    }
    ::close(ofd);
    for (int i = 0; i < 2; ++i) ::close(src[i].fd);

    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::fprintf(stderr, "FATAL: rename %s -> %s failed: %s\n",
                     tmp_path.c_str(), out_path.c_str(), std::strerror(errno));
        return 1;
    }
    const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[pack] DONE: %s (%.2f GiB, %.1fs)\n", out_path.c_str(), double(total_file_bytes) / double(1ull << 30), tot_s);
    return 0;
}
