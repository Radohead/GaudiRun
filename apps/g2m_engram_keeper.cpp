// apps/g2m_engram_keeper.cpp
// Standalone Engram host-table residency keeper daemon (DeepSeek-V4.1-Flash layers 1 & 14).
// ZERO SynapseAI/HPU dependency: links ONLY g2m_serving + Threads::Threads + rt.
//
// Responsibilities:
//   1. Resolve the 2 Engram host-table byte extents (either from a G2EP0001 pack or from the
//      safetensors shards referenced by model.safetensors.index.json).
//   2. Hand them to g2m::HostTableResidency (mlock / prewarm / periodic rewarm).
//   3. Publish <state-dir>/ready.json atomically so the serving process can detect the keeper.
//   4. Notify systemd (NOTIFY_SOCKET) and idle until SIGINT/SIGTERM.
#include "g2m/host_table_residency.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;

constexpr const char* kDefaultCkpt = "/mnt/dsv41/DeepSeek-V4.1-Flash";
constexpr const char* kDefaultMeta = "/dev/shm/g2m/engram_meta.bin";
constexpr const char* kDefaultStateDir = "/tmp/g2m-engram-keeper";
constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

}  // namespace

void keeper_on_signal(int) { g_stop = 1; }

namespace {

struct Options {
    std::string ckpt = kDefaultCkpt;
    std::string engram_meta = kDefaultMeta;
    std::string engram_pack;
    double reserve_gb = 32.0;
    double min_residency = 0.95;
    std::string mode = "mlock-strict";
    std::string state_dir = kDefaultStateDir;
    double check_interval_sec = 60.0;
};

void print_usage(std::FILE* out) {
    std::fprintf(out,
                 "g2m_engram_keeper - Engram host-table residency keeper daemon\n"
                 "\n"
                 "Usage: g2m_engram_keeper [options]\n"
                 "\n"
                 "  --ckpt DIR               Checkpoint directory (default %s)\n"
                 "  --engram-meta PATH       G2EM0001 engram metadata (default %s)\n"
                 "  --engram-pack PATH       Optional G2EP0001 pack; when set, extents come from its header\n"
                 "  --reserve-gb N           Host RAM reserve in GiB (default 32)\n"
                 "  --min-residency F        Minimum resident ratio before rewarm (default 0.95)\n"
                 "  --mode MODE              mlock-strict | mlock | prewarm (default mlock-strict)\n"
                 "  --state-dir DIR          Keeper state directory (default %s)\n"
                 "  --check-interval-sec F   Residency check period in seconds (default 60.0)\n"
                 "  --help                   Show this help and exit\n",
                 kDefaultCkpt, kDefaultMeta, kDefaultStateDir);
}

// ---------------------------------------------------------------- low-level io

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

bool write_all(int fd, const std::string& body) {
    size_t off = 0;
    while (off < body.size()) {
        const ssize_t w = ::write(fd, body.data() + off, body.size() - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += size_t(w);
    }
    return true;
}

std::string iso8601_utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    ::gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buf);
}

// ---------------------------------------------------------------- process identity

std::string read_boot_id() {
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    if (!f) return {};
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

// /proc/<pid>/stat field 22 (starttime) == token index 19 after the last ") ".
bool read_process_start(int64_t pid, uint64_t& out) {
    if (pid <= 0) return false;
    std::ifstream f("/proc/" + std::to_string(pid) + "/stat");
    if (!f) return false;
    std::string line;
    if (!std::getline(f, line)) return false;
    const size_t rp = line.rfind(") ");
    if (rp == std::string::npos) return false;
    size_t pos = rp + 2;
    int idx = 0;
    while (pos < line.size()) {
        while (pos < line.size() && line[pos] == ' ') ++pos;
        if (pos >= line.size()) break;
        size_t end = pos;
        while (end < line.size() && line[end] != ' ') ++end;
        if (idx == 19) {
            out = std::strtoull(line.substr(pos, end - pos).c_str(), nullptr, 10);
            return true;
        }
        ++idx;
        pos = end;
    }
    return false;
}

// True when <state-dir>/ready.json describes a keeper that is still alive on this boot.
bool live_keeper_present(const std::string& ready_path, const std::string& my_boot_id, std::string& detail) {
    std::ifstream f(ready_path);
    if (!f) return false;
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception&) {
        return false;  // corrupt / truncated -> stale
    }
    if (!j.is_object()) return false;
    const auto pid_it = j.find("pid");
    const auto bid_it = j.find("boot_id");
    const auto ps_it = j.find("process_start");
    if (pid_it == j.end() || bid_it == j.end() || ps_it == j.end()) return false;
    if (!pid_it->is_number_integer() || !bid_it->is_string() || !ps_it->is_number_integer()) return false;
    const int64_t pid = pid_it->get<int64_t>();
    const std::string bid = bid_it->get<std::string>();
    const uint64_t ps = ps_it->get<uint64_t>();
    if (pid <= 0 || bid != my_boot_id) return false;
    uint64_t cur = 0;
    if (!read_process_start(pid, cur)) return false;
    if (cur != ps) return false;
    detail = "pid=" + std::to_string(pid) + " process_start=" + std::to_string(ps);
    return true;
}

// ---------------------------------------------------------------- extent resolution

bool read_engram_layer_ids(const std::string& path, uint32_t out[2], std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open engram meta " + path + ": " + std::strerror(errno);
        return false;
    }
    char magic[8];
    uint32_t hdr[6];
    uint32_t lids[2];
    const bool ok = pread_full(fd, magic, sizeof(magic), 0) &&
                    pread_full(fd, hdr, sizeof(hdr), 8) &&
                    pread_full(fd, lids, sizeof(lids), 8 + sizeof(hdr));
    ::close(fd);
    if (!ok) {
        err = "short read on engram meta " + path;
        return false;
    }
    if (std::memcmp(magic, "G2EM0001", 8) != 0) {
        err = "bad magic in engram meta " + path + " (expected G2EM0001)";
        return false;
    }
    out[0] = lids[0];
    out[1] = lids[1];
    return true;
}

struct PackHeader {
    uint32_t version = 0;
    uint32_t layout_kind = 0;
    uint32_t n_layers = 0;
    uint32_t row_bytes = 0;
    uint32_t layer_ids[2] = {0, 0};
    uint64_t num_embeddings[2] = {0, 0};
    uint64_t shard_offset[2] = {0, 0};
    uint64_t shard_bytes[2] = {0, 0};
    uint64_t src_file_size[2] = {0, 0};
};

// G2EP0001 4096-byte header, fields laid out sequentially after the 8-byte magic.
bool read_pack_header(const std::string& path, PackHeader& h, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open engram pack " + path + ": " + std::strerror(errno);
        return false;
    }
    std::array<uint8_t, 4096> buf{};
    const bool ok = pread_full(fd, buf.data(), buf.size(), 0);
    ::close(fd);
    if (!ok) {
        err = "short read on engram pack header " + path;
        return false;
    }
    if (std::memcmp(buf.data(), "G2EP0001", 8) != 0) {
        err = "bad magic in engram pack " + path + " (expected G2EP0001)";
        return false;
    }
    size_t off = 8;
    auto u32 = [&](uint32_t& v) {
        std::memcpy(&v, buf.data() + off, 4);
        off += 4;
    };
    auto u64 = [&](uint64_t& v) {
        std::memcpy(&v, buf.data() + off, 8);
        off += 8;
    };
    u32(h.version);
    u32(h.layout_kind);
    u32(h.n_layers);
    u32(h.row_bytes);
    u32(h.layer_ids[0]);
    u32(h.layer_ids[1]);
    u64(h.num_embeddings[0]);
    u64(h.num_embeddings[1]);
    u64(h.shard_offset[0]);
    u64(h.shard_offset[1]);
    u64(h.shard_bytes[0]);
    u64(h.shard_bytes[1]);
    u64(h.src_file_size[0]);
    u64(h.src_file_size[1]);

    if (h.version != 1) {
        err = "engram pack " + path + ": unsupported version " + std::to_string(h.version);
        return false;
    }
    if (h.n_layers != 2) {
        err = "engram pack " + path + ": n_layers=" + std::to_string(h.n_layers) + " (expected 2)";
        return false;
    }
    if (h.row_bytes != 264) {
        err = "engram pack " + path + ": row_bytes=" + std::to_string(h.row_bytes) + " (expected 264)";
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (h.shard_bytes[i] == 0) {
            err = "engram pack " + path + ": shard_bytes[" + std::to_string(i) + "] == 0";
            return false;
        }
    }
    return true;
}

bool safetensors_tensor_range(const nlohmann::json& hdr,
                              const std::string& key,
                              uint64_t data_base,
                              uint64_t& off,
                              uint64_t& end,
                              std::string& err) {
    const auto it = hdr.find(key);
    if (it == hdr.end()) {
        err = "missing tensor " + key;
        return false;
    }
    const auto doff_it = it->find("data_offsets");
    if (doff_it == it->end() || !doff_it->is_array() || doff_it->size() != 2) {
        err = "bad data_offsets for " + key;
        return false;
    }
    off = data_base + doff_it->at(0).get<uint64_t>();
    end = data_base + doff_it->at(1).get<uint64_t>();
    if (end <= off) {
        err = "empty byte range for " + key;
        return false;
    }
    return true;
}

// One merged extent per layer covering [min(w_off, s_off), max(w_end, s_end)).
// In DeepSeek-V4.1-Flash `embed.scale` immediately follows `embed.weight`, so this is exactly
// [w_off, s_off + s_bytes) with zero padding.
bool resolve_safetensors_extents(const std::string& ckpt,
                                 const uint32_t layer_ids[2],
                                 std::vector<g2m::HostTableExtent>& out,
                                 std::string& err) {
    const std::string idx_path = ckpt + "/model.safetensors.index.json";
    std::ifstream idx_f(idx_path);
    if (!idx_f) {
        err = "cannot open " + idx_path;
        return false;
    }
    nlohmann::json idx_j;
    try {
        idx_f >> idx_j;
    } catch (const std::exception& e) {
        err = "cannot parse " + idx_path + ": " + e.what();
        return false;
    }
    const auto wm_it = idx_j.find("weight_map");
    if (wm_it == idx_j.end() || !wm_it->is_object()) {
        err = idx_path + ": missing weight_map";
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        const std::string lid = std::to_string(layer_ids[i]);
        const std::string wkey = "layers." + lid + ".engram.embed.weight";
        const std::string skey = "layers." + lid + ".engram.embed.scale";
        const auto sh_it = wm_it->find(wkey);
        if (sh_it == wm_it->end() || !sh_it->is_string()) {
            err = idx_path + ": weight_map has no entry for " + wkey;
            return false;
        }
        const std::string shard_path = ckpt + "/" + sh_it->get<std::string>();
        const int fd = ::open(shard_path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open shard " + shard_path + ": " + std::strerror(errno);
            return false;
        }
        uint64_t hlen = 0;
        if (!pread_full(fd, &hlen, 8, 0) || hlen == 0 || hlen > (64ull << 20)) {
            ::close(fd);
            err = "bad safetensors header length in " + shard_path;
            return false;
        }
        std::string hstr(size_t(hlen), '\0');
        if (!pread_full(fd, hstr.data(), size_t(hlen), 8)) {
            ::close(fd);
            err = "short read on safetensors header in " + shard_path;
            return false;
        }
        ::close(fd);

        nlohmann::json hdr;
        try {
            hdr = nlohmann::json::parse(hstr);
        } catch (const std::exception& e) {
            err = "cannot parse safetensors header in " + shard_path + ": " + e.what();
            return false;
        }
        const uint64_t data_base = 8 + hlen;
        uint64_t w_off = 0, w_end = 0, s_off = 0, s_end = 0;
        if (!safetensors_tensor_range(hdr, wkey, data_base, w_off, w_end, err) ||
            !safetensors_tensor_range(hdr, skey, data_base, s_off, s_end, err)) {
            err = shard_path + ": " + err;
            return false;
        }
        const uint64_t lo = std::min(w_off, s_off);
        const uint64_t hi = std::max(w_end, s_end);
        const uint64_t span = hi - lo;
        const uint64_t covered = (w_end - w_off) + (s_end - s_off);
        const uint64_t gap = (span > covered) ? (span - covered) : 0;
        if (gap != 0) {
            std::fprintf(stderr,
                         "g2m_engram_keeper: warning: layer %s weight/scale are non-contiguous "
                         "(%llu gap bytes merged into one extent)\n",
                         lid.c_str(), static_cast<unsigned long long>(gap));
        }
        g2m::HostTableExtent e;
        e.path = shard_path;
        e.offset = lo;
        e.length = hi - lo;
        e.label = "l" + lid;
        out.push_back(std::move(e));
    }
    return true;
}

bool resolve_pack_extents(const std::string& pack_path,
                          std::vector<g2m::HostTableExtent>& out,
                          std::string& err) {
    PackHeader h;
    if (!read_pack_header(pack_path, h, err)) return false;
    for (int i = 0; i < 2; ++i) {
        g2m::HostTableExtent e;
        e.path = pack_path;
        e.offset = h.shard_offset[i];
        e.length = h.shard_bytes[i];
        e.label = "l" + std::to_string(h.layer_ids[i]);
        out.push_back(std::move(e));
    }
    return true;
}

// ---------------------------------------------------------------- ready.json

bool write_ready_json(const std::string& state_dir, const std::string& body, std::string& err) {
    const std::string tmp = state_dir + "/ready.tmp";
    const std::string dst = state_dir + "/ready.json";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err = "cannot create " + tmp + ": " + std::strerror(errno);
        return false;
    }
    if (!write_all(fd, body)) {
        err = "write failed on " + tmp + ": " + std::strerror(errno);
        ::close(fd);
        (void)::unlink(tmp.c_str());
        return false;
    }
    if (::fsync(fd) != 0) {
        err = "fsync failed on " + tmp + ": " + std::strerror(errno);
        ::close(fd);
        (void)::unlink(tmp.c_str());
        return false;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), dst.c_str()) != 0) {
        err = "rename " + tmp + " -> " + dst + " failed: " + std::strerror(errno);
        (void)::unlink(tmp.c_str());
        return false;
    }
    const int dfd = ::open(state_dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

// ---------------------------------------------------------------- systemd notify

void notify_systemd_ready() {
    const char* sock = std::getenv("NOTIFY_SOCKET");
    if (!sock || !*sock) return;
    const std::string path(sock);
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    socklen_t len = 0;
    if (path[0] == '@') {
        // Abstract namespace: leading '@' maps to a NUL byte.
        if (path.size() > sizeof(addr.sun_path)) return;
        addr.sun_path[0] = '\0';
        std::memcpy(addr.sun_path + 1, path.data() + 1, path.size() - 1);
        len = socklen_t(offsetof(struct sockaddr_un, sun_path) + path.size());
    } else {
        if (path.size() >= sizeof(addr.sun_path)) return;
        std::memcpy(addr.sun_path, path.data(), path.size());
        len = socklen_t(offsetof(struct sockaddr_un, sun_path) + path.size() + 1);
    }
    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    static constexpr char kMsg[] = "READY=1";
    (void)::sendto(fd, kMsg, sizeof(kMsg) - 1, 0, reinterpret_cast<struct sockaddr*>(&addr), len);
    ::close(fd);
}

// ---------------------------------------------------------------- cli

bool parse_args(int argc, char** argv, Options& o, bool& want_help, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string val;
        bool has_val = false;
        if (a.rfind("--", 0) == 0) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                val = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_val = true;
            }
        }
        auto need = [&](const char* name) -> bool {
            if (has_val) return true;
            if (i + 1 >= argc) {
                err = std::string("missing value for ") + name;
                return false;
            }
            val = argv[++i];
            return true;
        };
        if (a == "--help" || a == "-h") {
            want_help = true;
            return true;
        } else if (a == "--ckpt") {
            if (!need("--ckpt")) return false;
            o.ckpt = val;
        } else if (a == "--engram-meta") {
            if (!need("--engram-meta")) return false;
            o.engram_meta = val;
        } else if (a == "--engram-pack") {
            if (!need("--engram-pack")) return false;
            o.engram_pack = val;
        } else if (a == "--reserve-gb") {
            if (!need("--reserve-gb")) return false;
            o.reserve_gb = std::strtod(val.c_str(), nullptr);
        } else if (a == "--min-residency") {
            if (!need("--min-residency")) return false;
            o.min_residency = std::strtod(val.c_str(), nullptr);
        } else if (a == "--mode") {
            if (!need("--mode")) return false;
            o.mode = val;
        } else if (a == "--state-dir") {
            if (!need("--state-dir")) return false;
            o.state_dir = val;
        } else if (a == "--check-interval-sec") {
            if (!need("--check-interval-sec")) return false;
            o.check_interval_sec = std::strtod(val.c_str(), nullptr);
        } else {
            err = "unknown argument: " + a;
            return false;
        }
    }
    if (o.reserve_gb < 0.0) {
        err = "--reserve-gb must be >= 0";
        return false;
    }
    if (o.min_residency < 0.0 || o.min_residency > 1.0) {
        err = "--min-residency must be within [0, 1]";
        return false;
    }
    if (o.check_interval_sec <= 0.0) {
        err = "--check-interval-sec must be > 0";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    bool want_help = false;
    std::string err;
    if (!parse_args(argc, argv, opt, want_help, err)) {
        std::fprintf(stderr, "g2m_engram_keeper: %s\n", err.c_str());
        print_usage(stderr);
        return 2;
    }
    if (want_help) {
        print_usage(stdout);
        return 0;
    }

    g2m::ResidencyMode rmode{};
    if (!g2m::parse_residency_mode(opt.mode, rmode)) {
        std::fprintf(stderr, "g2m_engram_keeper: invalid --mode '%s' (mlock-strict|mlock|prewarm)\n",
                     opt.mode.c_str());
        return 2;
    }

    // 1. State directory.
    {
        std::error_code ec;
        std::filesystem::create_directories(opt.state_dir, ec);
        std::error_code ec2;
        if (!std::filesystem::is_directory(opt.state_dir, ec2)) {
            const std::string why = ec ? ec.message() : ec2.message();
            std::fprintf(stderr, "g2m_engram_keeper: cannot create state dir %s: %s\n",
                         opt.state_dir.c_str(), why.c_str());
            return 1;
        }
    }
    const std::string ready_path = opt.state_dir + "/ready.json";

    // 2. Refuse to clobber a live keeper.
    const std::string boot_id = read_boot_id();
    if (boot_id.empty()) {
        std::fprintf(stderr, "g2m_engram_keeper: cannot read /proc/sys/kernel/random/boot_id\n");
        return 1;
    }
    uint64_t process_start = 0;
    if (!read_process_start(int64_t(::getpid()), process_start)) {
        std::fprintf(stderr, "g2m_engram_keeper: cannot read own /proc/%ld/stat starttime\n",
                     static_cast<long>(::getpid()));
        return 1;
    }
    {
        std::string detail;
        if (live_keeper_present(ready_path, boot_id, detail)) {
            std::fprintf(stderr,
                         "g2m_engram_keeper: refusing to overwrite live keeper at %s (%s)\n",
                         ready_path.c_str(), detail.c_str());
            return 1;
        }
        if (::unlink(ready_path.c_str()) != 0 && errno != ENOENT) {
            std::fprintf(stderr, "g2m_engram_keeper: cannot remove stale %s: %s\n",
                         ready_path.c_str(), std::strerror(errno));
            return 1;
        }
    }

    // 3. Resolve the 2 host-table extents.
    std::vector<g2m::HostTableExtent> extents;
    extents.reserve(2);
    if (!opt.engram_pack.empty()) {
        if (!resolve_pack_extents(opt.engram_pack, extents, err)) {
            std::fprintf(stderr, "g2m_engram_keeper: %s\n", err.c_str());
            return 1;
        }
    } else {
        uint32_t layer_ids[2] = {0, 0};
        if (!read_engram_layer_ids(opt.engram_meta, layer_ids, err)) {
            std::fprintf(stderr, "g2m_engram_keeper: %s\n", err.c_str());
            return 1;
        }
        if (!resolve_safetensors_extents(opt.ckpt, layer_ids, extents, err)) {
            std::fprintf(stderr, "g2m_engram_keeper: %s\n", err.c_str());
            return 1;
        }
    }
    if (extents.size() != 2) {
        std::fprintf(stderr, "g2m_engram_keeper: expected 2 extents, resolved %zu\n", extents.size());
        return 1;
    }

    // 4. Signal handling.
    {
        struct sigaction sa{};
        sa.sa_handler = keeper_on_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        ::sigaction(SIGINT, &sa, nullptr);
        ::sigaction(SIGTERM, &sa, nullptr);
    }

    // 5. Start residency.
    g2m::HostTableResidencyConfig cfg{};
    cfg.mode = rmode;
    cfg.reserve_bytes = uint64_t(opt.reserve_gb * double(kGiB));
    cfg.min_residency = opt.min_residency;
    cfg.check_interval_sec = opt.check_interval_sec;

    g2m::HostTableResidency residency;
    if (!residency.start(extents, cfg, &err)) {
        std::fprintf(stderr, "g2m_engram_keeper: residency start failed: %s\n", err.c_str());
        return 1;
    }
    const g2m::HostTableResidencyStats st = residency.stats();

    // 6. Publish ready.json atomically.
    nlohmann::json j;
    j["schema"] = 1;
    j["pid"] = int64_t(::getpid());
    j["boot_id"] = boot_id;
    j["process_start"] = process_start;
    j["ckpt"] = opt.ckpt;
    j["engram_pack"] = opt.engram_pack;
    j["mode"] = opt.mode;
    j["total_bytes"] = st.total_bytes;
    j["locked_bytes"] = st.locked_bytes;
    j["reused_locked_bytes"] = st.reused_locked_bytes;
    j["resident_ratio"] = st.resident_ratio;
    j["prewarm_seconds"] = st.prewarm_seconds;
    j["keeper_detected"] = st.keeper_detected;
    j["ready_at"] = iso8601_utc_now();
    nlohmann::json ex = nlohmann::json::array();
    for (const auto& e : extents) {
        ex.push_back(nlohmann::json{{"path", e.path},
                                    {"offset", e.offset},
                                    {"length", e.length},
                                    {"label", e.label}});
    }
    j["extents"] = std::move(ex);

    if (!write_ready_json(opt.state_dir, j.dump(2) + "\n", err)) {
        std::fprintf(stderr, "g2m_engram_keeper: %s\n", err.c_str());
        residency.stop();
        return 1;
    }

    // 7. systemd readiness notification.
    notify_systemd_ready();

    // 8. Ready banner + idle loop.
    std::printf("g2m_engram_keeper ready: pid=%ld mode=%s extents=%zu total=%.2fGiB locked=%.2fGiB "
                "reused=%.2fGiB resident=%.4f prewarm=%.2fs keeper_detected=%d state=%s\n",
                static_cast<long>(::getpid()), opt.mode.c_str(), extents.size(),
                double(st.total_bytes) / double(kGiB), double(st.locked_bytes) / double(kGiB),
                double(st.reused_locked_bytes) / double(kGiB), st.resident_ratio, st.prewarm_seconds,
                int(st.keeper_detected), ready_path.c_str());
    std::fflush(stdout);

    while (g_stop == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    // 9. Clean shutdown.
    (void)::unlink(ready_path.c_str());
    residency.stop();
    return 0;
}
