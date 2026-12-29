#include "g2m/weights.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace g2m {

namespace {
constexpr uint64_t kReaders = 8;
constexpr uint64_t kAlign = 256;

uint64_t align_up(uint64_t x) { return (x + kAlign - 1) & ~(kAlign - 1); }

DType parse_dtype(const std::string& s) {
    if (s == "f8") return DType::F8;
    if (s == "bf16") return DType::BF16;
    if (s == "f32") return DType::F32;
    if (s == "f16") return DType::F16;
    if (s == "i32") return DType::I32;
    if (s == "i8") return DType::I8;
    if (s == "u8") return DType::U8;
    throw std::runtime_error("g2w: unknown dtype " + s);
}

struct Fd {
    int fd = -1;
    explicit Fd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY)) {
        if (fd < 0) throw std::runtime_error("g2w: cannot open " + path + ": " + std::strerror(errno));
    }
    ~Fd() { if (fd >= 0) ::close(fd); }
    void read_exact(void* dst, uint64_t bytes, uint64_t offset) const {
        auto* p = static_cast<char*>(dst);
        while (bytes) {
            const ssize_t n = ::pread(fd, p, bytes, static_cast<off_t>(offset));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("g2w: pread failed: ") + std::strerror(errno));
            }
            if (n == 0) throw std::runtime_error("g2w: unexpected EOF");
            p += n;
            bytes -= uint64_t(n);
            offset += uint64_t(n);
        }
    }
    void read_parallel(void* dst, uint64_t bytes, uint64_t offset) const {
        if (bytes < (4ull << 20)) {
            read_exact(dst, bytes, offset);
            return;
        }
        const uint64_t piece = (bytes + kReaders - 1) / kReaders;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t r = 0; r < kReaders && r * piece < bytes; ++r) {
            readers.emplace_back([&, r] {
                try {
                    const uint64_t a = r * piece;
                    const uint64_t len = std::min(piece, bytes - a);
                    read_exact(static_cast<char*>(dst) + a, len, offset + a);
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
    }
};

struct ParsedG2w {
    std::string header;
    std::string format;
    uint64_t data_start = 0;
    uint64_t data_bytes = 0;
    std::map<std::string, WeightEntry> entries;
};

ParsedG2w parse_g2w_header(const std::string& path) {
    Fd f(path);
    char magic[16];
    f.read_exact(magic, 16, 0);
    const bool is_g2mw = (std::memcmp(magic, "G2MW0001", 8) == 0);
    const bool is_g2ew = (std::memcmp(magic, "G2EW0001", 8) == 0);
    if (!is_g2mw && !is_g2ew)
        throw std::runtime_error("g2w: bad magic in " + path);
    uint64_t n = 0;
    std::memcpy(&n, magic + 8, 8);
    if (n > (64u << 20)) throw std::runtime_error("g2w: header too large");
    ParsedG2w out;
    out.header.resize(n);
    f.read_exact(out.header.data(), n, 16);
    const auto j = nlohmann::json::parse(out.header);
    out.format = j.at("format").get<std::string>();
    if (out.format != "g2m-weights-1" && out.format != "g2e-weights-1" && out.format != "g2m-weights-2")
        throw std::runtime_error("g2w: unsupported format " + out.format);
    out.data_start = j.at("data_start").get<uint64_t>();
    out.data_bytes = j.at("data_bytes").get<uint64_t>();
    for (const auto& [name, t] : j.at("tensors").items()) {
        WeightEntry e;
        e.name = name;
        e.dtype = parse_dtype(t.at("dtype").get<std::string>());
        e.shape = t.at("shape").get<std::vector<uint64_t>>();
        e.offset = t.at("offset").get<uint64_t>();
        e.bytes = t.at("bytes").get<uint64_t>();
        e.file_offset_a = e.offset;
        e.bytes_a = e.bytes;
        uint64_t elems = 1;
        for (auto d : e.shape) elems *= d;
        if (elems * dtype_bytes(e.dtype) != e.bytes || (e.offset % 128) != 0 || e.offset + e.bytes > out.data_bytes)
            throw std::runtime_error("g2w: inconsistent entry " + name);
        out.entries.emplace(name, std::move(e));
    }
    return out;
}

struct RoMmap {
    int fd = -1;
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    explicit RoMmap(const std::string& p) {
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("g2w: open failed: " + p + " (" + std::strerror(errno) + ")");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("g2w: fstat failed: " + p);
        }
        len = size_t(st.st_size);
        void* m = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("g2w: mmap failed: " + p + " (" + std::strerror(errno) + ")");
        }
        ptr = static_cast<const uint8_t*>(m);
    }
    ~RoMmap() {
        if (ptr) ::munmap(const_cast<uint8_t*>(ptr), len);
        if (fd >= 0) ::close(fd);
    }
    RoMmap(const RoMmap&) = delete;
    RoMmap& operator=(const RoMmap&) = delete;
};

int parse_layer_moe_idx(const std::string& name) {
    if (name.size() > 8 && name[0] == 'l' && name[1] >= '0' && name[1] <= '9') {
        const size_t dot = name.find('.');
        if (dot != std::string::npos) {
            const std::string rest = name.substr(dot);
            if (rest == ".moe.w13.w" || rest == ".moe.w13.s" || rest == ".moe.w2.w" || rest == ".moe.w2.s") {
                return std::atoi(name.substr(1, dot - 1).c_str());
            }
        }
    }
    return -1;
}

int parse_mtp_moe_idx(const std::string& name) {
    if (name.size() > 10 && name.compare(0, 3, "mtp") == 0 && name[3] >= '0' && name[3] <= '9') {
        const size_t dot = name.find('.');
        if (dot != std::string::npos) {
            const std::string rest = name.substr(dot);
            if (rest == ".moe.w13.w" || rest == ".moe.w13.s" || rest == ".moe.w2.w" || rest == ".moe.w2.s") {
                return std::atoi(name.substr(3, dot - 3).c_str());
            }
        }
    }
    return -1;
}
}  // namespace

WeightPack::WeightPack(std::string path) : path_(std::move(path)) {
    auto p = parse_g2w_header(path_);
    header_ = std::move(p.header);
    format_ = std::move(p.format);
    data_start_ = p.data_start;
    data_bytes_ = p.data_bytes;
    entries_ = std::move(p.entries);
}

WeightPack::WeightPack(std::string path_a, std::string path_b)
    : path_(std::move(path_a)), path_b_(std::move(path_b)), merged_(true) {
    auto pa = parse_g2w_header(path_);
    auto pb = parse_g2w_header(path_b_);
    header_ = std::move(pa.header);
    format_ = std::move(pa.format);
    data_start_ = pa.data_start;
    data_start_b_ = pb.data_start;

    uint64_t cur_off = 0;
    for (const auto& [name, ea] : pa.entries) {
        const auto itb = pb.entries.find(name);
        if (itb == pb.entries.end())
            throw std::runtime_error("g2w merge: missing tensor " + name + " in " + path_b_);
        const auto& eb = itb->second;
        if (ea.dtype != eb.dtype || ea.shape.size() != eb.shape.size() || ea.shape.empty())
            throw std::runtime_error("g2w merge: dtype/rank mismatch for " + name);
        for (size_t d = 1; d < ea.shape.size(); ++d) {
            if (ea.shape[d] != eb.shape[d])
                throw std::runtime_error("g2w merge: inner shape mismatch for " + name);
        }
        cur_off = align_up(cur_off);
        WeightEntry em;
        em.name = name;
        em.dtype = ea.dtype;
        em.shape = ea.shape;
        em.shape[0] = ea.shape[0] + eb.shape[0];
        em.offset = cur_off;
        em.bytes = ea.bytes + eb.bytes;
        em.file_offset_a = ea.file_offset_a;
        em.bytes_a = ea.bytes_a;
        em.file_offset_b = eb.file_offset_a;
        em.bytes_b = eb.bytes_a;
        cur_off += em.bytes;
        entries_.emplace(name, std::move(em));
    }
    data_bytes_ = align_up(cur_off);
}

WeightPack::~WeightPack() = default;

void WeightPack::set_ep4_permutation(int rank,
                                     std::vector<std::string> ep8_paths,
                                     std::vector<std::vector<int>> perm_by_layer,
                                     int e_loc,
                                     int world_size) {
    if (ep8_paths.empty())
        throw std::invalid_argument("g2w ep_perm: expected non-empty shard paths");
    if (world_size <= 0 || (world_size & (world_size - 1)) != 0)
        throw std::invalid_argument("g2w ep_perm: unsupported world_size");
    ep8_shards_.clear();
    ep8_shards_.reserve(ep8_paths.size());
    for (const auto& p : ep8_paths) {
        auto parsed = parse_g2w_header(p);
        ShardMeta sm;
        sm.path = p;
        sm.data_start = parsed.data_start;
        sm.entries = std::move(parsed.entries);
        ep8_shards_.push_back(std::move(sm));
    }
    ep_num_shards_ = uint64_t(ep8_shards_.size());
    ep_experts_per_shard_ = 0;
    for (const auto& [name, ent] : ep8_shards_[0].entries) {
        if (parse_layer_moe_idx(name) >= 0 && !ent.shape.empty() && ent.shape[0] > 0) {
            ep_experts_per_shard_ = ent.shape[0];
            break;
        }
    }
    if (ep_experts_per_shard_ == 0)
        throw std::invalid_argument("g2w ep_perm: could not infer experts per shard from shard 0");
    ep_total_experts_ = ep_num_shards_ * ep_experts_per_shard_;
    const int base_e_loc = int(ep_total_experts_ / uint64_t(world_size));
    if (rank < 0 || rank >= world_size)
        throw std::invalid_argument("g2w ep_perm: invalid rank");
    if (e_loc < base_e_loc || e_loc > int(ep_total_experts_))
        throw std::invalid_argument("g2w ep_perm: invalid e_loc");
    for (const auto& pl : perm_by_layer) {
        if (int(pl.size()) != world_size * e_loc)
            throw std::invalid_argument("g2w ep_perm: layer perm size mismatch with world_size * e_loc");
    }
    ep4_rank_ = rank;
    ep4_e_loc_ = e_loc;
    ep4_perm_ = std::move(perm_by_layer);
    ep4_permuted_ = true;
    if (ep4_e_loc_ != base_e_loc) {
        for (auto& [name, ent] : entries_) {
            const int layer = parse_layer_moe_idx(name);
            if (layer >= 0 && layer < int(ep4_perm_.size()) && !ent.shape.empty() && ent.shape[0] == uint64_t(base_e_loc)) {
                const uint64_t bytes_per_e = ent.bytes / uint64_t(base_e_loc);
                ent.shape[0] = uint64_t(ep4_e_loc_);
                ent.bytes = bytes_per_e * uint64_t(ep4_e_loc_);
            }
        }
    }
}

void WeightPack::set_tp_moe_slice(int tp_rank,
                                  int tp_world,
                                  std::vector<std::string> ep8_paths,
                                  bool pad_w13_256) {
    if (ep8_paths.empty())
        throw std::invalid_argument("g2w tp_moe: expected non-empty shard paths");
    if (tp_world <= 0 || (tp_world & (tp_world - 1)) != 0)
        throw std::invalid_argument("g2w tp_moe: unsupported tp_world");
    if (tp_rank < 0 || tp_rank >= tp_world)
        throw std::invalid_argument("g2w tp_moe: invalid tp_rank");
    ep8_shards_.clear();
    ep8_shards_.reserve(ep8_paths.size());
    for (const auto& p : ep8_paths) {
        auto parsed = parse_g2w_header(p);
        ShardMeta sm;
        sm.path = p;
        sm.data_start = parsed.data_start;
        sm.entries = std::move(parsed.entries);
        ep8_shards_.push_back(std::move(sm));
    }
    ep_num_shards_ = uint64_t(ep8_shards_.size());
    ep_experts_per_shard_ = 0;
    for (const auto& [name, ent] : ep8_shards_[0].entries) {
        if (parse_layer_moe_idx(name) >= 0 && !ent.shape.empty() && ent.shape[0] > 0) {
            ep_experts_per_shard_ = ent.shape[0];
            break;
        }
    }
    if (ep_experts_per_shard_ == 0)
        throw std::invalid_argument("g2w tp_moe: could not infer experts per shard from shard 0");
    ep_total_experts_ = ep_num_shards_ * ep_experts_per_shard_;
    ep4_permuted_ = false;
    tp_moe_sliced_ = true;
    tp_moe_rank_ = tp_rank;
    tp_moe_world_ = tp_world;
    tp_moe_pad_w13_256_ = pad_w13_256;
    for (auto& [name, ent] : entries_) {
        const int layer = parse_layer_moe_idx(name);
        if (layer < 0 || ent.shape.size() != 3) continue;
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        if (rest == ".moe.w13.w" || rest == ".moe.w13.s") {
            const uint64_t dst_cols_raw = ent.shape[2] / uint64_t(tp_world);
            const uint64_t dst_cols = pad_w13_256 ? align_up(dst_cols_raw) : dst_cols_raw;
            ent.shape[0] = ep_total_experts_;
            ent.shape[2] = dst_cols;
            ent.bytes = ent.shape[0] * ent.shape[1] * ent.shape[2];
        } else if (rest == ".moe.w2.w" || rest == ".moe.w2.s") {
            const uint64_t dst_rows = ent.shape[1] / uint64_t(tp_world);
            ent.shape[0] = ep_total_experts_;
            ent.shape[1] = dst_rows;
            ent.bytes = ent.shape[0] * ent.shape[1] * ent.shape[2];
        }
    }
}

void WeightPack::set_mtp_tp_moe_slice(int tp_rank,
                                      int tp_world,
                                      std::vector<std::string> ep8_paths,
                                      bool pad_w13_256) {
    if (ep8_paths.size() != 8)
        throw std::invalid_argument("g2w mtp_tp_moe: expected exactly 8 EP8 shard paths");
    if (tp_world != 4 && tp_world != 8)
        throw std::invalid_argument("g2w mtp_tp_moe: unsupported tp_world (expected 4 or 8)");
    if (tp_rank < 0 || tp_rank >= tp_world)
        throw std::invalid_argument("g2w mtp_tp_moe: invalid tp_rank");
    std::vector<ShardMeta> shards;
    shards.reserve(ep8_paths.size());
    for (const auto& p : ep8_paths) {
        auto parsed = parse_g2w_header(p);
        ShardMeta sm;
        sm.path = p;
        sm.data_start = parsed.data_start;
        sm.entries = std::move(parsed.entries);
        shards.push_back(std::move(sm));
    }
    uint64_t exp_per_shard = 0;
    for (const auto& [name, ent] : shards[0].entries) {
        if (parse_mtp_moe_idx(name) < 0) continue;
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        if (rest == ".moe.w13.w" && ent.shape.size() == 3 && ent.shape[0] > 0) {
            exp_per_shard = ent.shape[0];
            break;
        }
    }
    if (exp_per_shard == 0)
        throw std::invalid_argument("g2w mtp_tp_moe: could not infer mtp experts per shard from .moe.w13.w in shard 0");

    // Fail-closed validation across all shards AND primary entries_ BEFORE mutating state!
    std::unordered_set<std::string> sliced_names;
    for (const auto& [name, ent] : entries_) {
        if (parse_mtp_moe_idx(name) < 0) continue;
        const auto it0 = shards[0].entries.find(name);
        if (it0 == shards[0].entries.end())
            throw std::invalid_argument("g2w mtp_tp_moe: primary tensor missing in shard 0: " + name);
        const auto& ent0 = it0->second;
        if (ent.dtype != ent0.dtype || ent.shape.size() != 3 || ent0.shape.size() != 3 ||
            ent0.shape[0] != exp_per_shard || ent.shape[1] != ent0.shape[1] || ent.shape[2] != ent0.shape[2]) {
            throw std::invalid_argument("g2w mtp_tp_moe: primary vs shard 0 shape/dtype mismatch for " + name);
        }
        sliced_names.insert(name);
    }
    if (sliced_names.empty())
        throw std::invalid_argument("g2w mtp_tp_moe: no mtp*.moe.* tensors present in primary pack");
    for (const auto& [name, ent0] : shards[0].entries) {
        if (parse_mtp_moe_idx(name) < 0) continue;
        if (ent0.shape.size() != 3 || ent0.shape[0] != exp_per_shard)
            throw std::invalid_argument("g2w mtp_tp_moe: invalid shape in shard 0 for " + name);
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        if (rest == ".moe.w13.w" || rest == ".moe.w13.s") {
            if ((ent0.shape[2] % uint64_t(tp_world)) != 0ull)
                throw std::invalid_argument("g2w mtp_tp_moe: w13 cols not divisible by tp_world for " + name);
        } else if (rest == ".moe.w2.w" || rest == ".moe.w2.s") {
            if ((ent0.shape[1] % uint64_t(tp_world)) != 0ull)
                throw std::invalid_argument("g2w mtp_tp_moe: w2 rows not divisible by tp_world for " + name);
        }
        for (size_t s = 1; s < shards.size(); ++s) {
            const auto it = shards[s].entries.find(name);
            if (it == shards[s].entries.end() || it->second.dtype != ent0.dtype || it->second.shape != ent0.shape) {
                throw std::invalid_argument("g2w mtp_tp_moe: shard " + std::to_string(s) +
                                            " shape/dtype mismatch for " + name);
            }
        }
    }

    const uint64_t total_exp = uint64_t(shards.size()) * exp_per_shard;
    mtp_ep8_shards_ = std::move(shards);
    mtp_sliced_names_ = std::move(sliced_names);
    mtp_ep_num_shards_ = uint64_t(mtp_ep8_shards_.size());
    mtp_ep_experts_per_shard_ = exp_per_shard;
    mtp_ep_total_experts_ = total_exp;
    mtp_tp_moe_sliced_ = true;
    mtp_tp_moe_rank_ = tp_rank;
    mtp_tp_moe_world_ = tp_world;
    mtp_tp_moe_pad_w13_256_ = pad_w13_256;

    for (const auto& name : mtp_sliced_names_) {
        auto& ent = entries_.at(name);
        const auto& se0 = mtp_ep8_shards_[0].entries.at(name);
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        if (rest == ".moe.w13.w" || rest == ".moe.w13.s") {
            const uint64_t dst_cols_raw = se0.shape[2] / uint64_t(tp_world);
            const uint64_t dst_cols = pad_w13_256 ? align_up(dst_cols_raw) : dst_cols_raw;
            ent.shape = {total_exp, se0.shape[1], dst_cols};
            ent.bytes = ent.shape[0] * ent.shape[1] * ent.shape[2] * dtype_bytes(ent.dtype);
        } else if (rest == ".moe.w2.w" || rest == ".moe.w2.s") {
            const uint64_t dst_rows = se0.shape[1] / uint64_t(tp_world);
            ent.shape = {total_exp, dst_rows, se0.shape[2]};
            ent.bytes = ent.shape[0] * ent.shape[1] * ent.shape[2] * dtype_bytes(ent.dtype);
        }
    }
}

const WeightEntry& WeightPack::at(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) throw std::out_of_range("g2w: missing tensor " + name);
    return it->second;
}

void WeightPack::check(const std::string& name, DType dtype, const std::vector<uint64_t>& shape) const {
    const auto& e = at(name);
    if (e.dtype != dtype || e.shape != shape)
        throw std::invalid_argument("g2w: tensor mismatch for " + name);
}

#ifndef G2M_CPU_ONLY
const DeviceBuffer& WeightPack::arena() const {
    if (!arena_) throw std::logic_error("g2w: weights not uploaded yet");
    return *arena_;
}

uint64_t WeightPack::addr(const std::string& name) const {
    const auto& e = at(name);
    if (!e.in_hbm) throw std::logic_error("g2w: tensor not uploaded to HBM: " + name);
    return arena().address() + e.offset;
}

UploadStats WeightPack::upload(const Device& device, const Stream& stream, uint64_t chunk) {
    if (merged_ || ep4_permuted_ || tp_moe_sliced_ || mtp_tp_moe_sliced_ || !tensor_slices_.empty()) {
        return upload_filtered(device, stream, [](const std::string&) { return true; }, chunk);
    }
    const auto t0 = std::chrono::steady_clock::now();
    arena_ = std::make_unique<DeviceBuffer>(device, data_bytes_);
    Fd f(path_);
    (void)posix_fadvise(f.fd, static_cast<off_t>(data_start_), static_cast<off_t>(data_bytes_), POSIX_FADV_SEQUENTIAL);
    HostBuffer staging[2] = {HostBuffer(device, chunk), HostBuffer(device, chunk)};
    Event copied[2] = {Event(device), Event(device)};
    for (uint64_t done = 0, i = 0; done < data_bytes_; done += chunk, ++i) {
        const uint64_t n = std::min(chunk, data_bytes_ - done);
        auto& buf = staging[i & 1];
        auto& ev = copied[i & 1];
        if (ev.recorded()) ev.synchronize();
        f.read_parallel(buf.data(), n, data_start_ + done);
        stream.upload(buf, 0, *arena_, done, n);
        ev.record(stream);
    }
    stream.synchronize();
    for (auto& kv : entries_) {
        kv.second.offset = kv.second.file_offset_a;
        kv.second.in_hbm = true;
    }
    UploadStats s;
    s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.gib = double(data_bytes_) / double(1ull << 30);
    return s;
}

UploadStats WeightPack::upload_filtered(const Device& device,
                                        const Stream& stream,
                                        const std::function<bool(const std::string&)>& keep_fn,
                                        uint64_t chunk,
                                        bool group_expert_layers,
                                        const std::function<std::pair<int, int>(const std::string&)>& sort_key_fn) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<WeightEntry*> kept;
    kept.reserve(entries_.size());
    for (auto& kv : entries_) {
        kv.second.in_hbm = false;
        if (keep_fn(kv.first)) kept.push_back(&kv.second);
    }
    if (sort_key_fn) {
        std::sort(kept.begin(), kept.end(), [&](const WeightEntry* a, const WeightEntry* b) {
            const auto ka = sort_key_fn(a->name);
            const auto kb = sort_key_fn(b->name);
            if (ka != kb) return ka < kb;
            return a->file_offset_a < b->file_offset_a;
        });
    } else if (group_expert_layers) {
        auto moe_key = [](const std::string& name) -> std::pair<int, int> {
            if (name.size() > 8 && name[0] == 'l' && name[1] >= '0' && name[1] <= '9') {
                const size_t dot = name.find('.');
                if (dot != std::string::npos) {
                    const int layer = std::atoi(name.substr(1, dot - 1).c_str());
                    const std::string rest = name.substr(dot);
                    if (rest == ".moe.w13.w") return {0, layer};
                    if (rest == ".moe.w13.s") return {1, layer};
                    if (rest == ".moe.w2.w")  return {2, layer};
                    if (rest == ".moe.w2.s")  return {3, layer};
                }
            }
            return {4, 0};
        };
        std::sort(kept.begin(), kept.end(), [&](const WeightEntry* a, const WeightEntry* b) {
            const auto ka = moe_key(a->name);
            const auto kb = moe_key(b->name);
            if (ka != kb) return ka < kb;
            return a->file_offset_a < b->file_offset_a;
        });
    } else {
        std::sort(kept.begin(), kept.end(), [](const WeightEntry* a, const WeightEntry* b) {
            return a->file_offset_a < b->file_offset_a;
        });
    }

    uint64_t total_bytes = 0;
    for (auto* e : kept) {
        total_bytes = align_up(total_bytes);
        e->offset = total_bytes;
        total_bytes += e->bytes;
    }
    total_bytes = align_up(std::max<uint64_t>(total_bytes, kAlign));
    arena_ = std::make_unique<DeviceBuffer>(device, total_bytes);

    Fd fa(path_);
    std::unique_ptr<Fd> fb;
    if (merged_) fb = std::make_unique<Fd>(path_b_);
    std::vector<std::unique_ptr<Fd>> ep8_fds;
    if (ep4_permuted_) {
        ep8_fds.reserve(ep8_shards_.size());
        for (const auto& sm : ep8_shards_) ep8_fds.push_back(std::make_unique<Fd>(sm.path));
    }
    std::vector<std::unique_ptr<RoMmap>> tp_mmaps;
    if (tp_moe_sliced_) {
        tp_mmaps.reserve(ep8_shards_.size());
        for (const auto& sm : ep8_shards_) tp_mmaps.push_back(std::make_unique<RoMmap>(sm.path));
    }
    std::vector<std::unique_ptr<RoMmap>> mtp_tp_mmaps;
    if (mtp_tp_moe_sliced_) {
        mtp_tp_mmaps.reserve(mtp_ep8_shards_.size());
        for (const auto& sm : mtp_ep8_shards_) mtp_tp_mmaps.push_back(std::make_unique<RoMmap>(sm.path));
    }

    const uint64_t st_cap = std::min<uint64_t>(chunk, std::max<uint64_t>(total_bytes, 4ull << 20));
    HostBuffer staging[2] = {HostBuffer(device, st_cap), HostBuffer(device, st_cap)};
    Event copied[2] = {Event(device), Event(device)};
    uint64_t seq = 0;

    auto stream_segment = [&](const Fd& fd, uint64_t file_off, uint64_t hbm_off, uint64_t nbytes) {
        for (uint64_t done = 0; done < nbytes; ) {
            const uint64_t n = std::min(st_cap, nbytes - done);
            auto& buf = staging[seq & 1];
            auto& ev = copied[seq & 1];
            if (ev.recorded()) ev.synchronize();
            fd.read_parallel(buf.data(), n, file_off + done);
            stream.upload(buf, 0, *arena_, hbm_off + done, n);
            ev.record(stream);
            ++seq;
            done += n;
        }
    };

    auto read_permuted_experts = [&](const std::string& name, int layer, uint64_t le_begin, uint64_t le_count,
                                     uint64_t bytes_per_e, void* dst) {
        const auto& perm = ep4_perm_[size_t(layer)];
        const uint64_t nthreads = std::min<uint64_t>(kReaders, le_count);
        const uint64_t piece = (le_count + nthreads - 1) / nthreads;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < nthreads && t * piece < le_count; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min(le_count, a + piece);
                    for (uint64_t i = a; i < b; ++i) {
                        const uint64_t le = le_begin + i;
                        const int orig_e = perm[size_t(ep4_rank_ * ep4_e_loc_ + int(le))];
                        const int sh = orig_e / int(ep_experts_per_shard_);
                        const int se = orig_e % int(ep_experts_per_shard_);
                        const auto& sm = ep8_shards_[size_t(sh)];
                        const auto& se_ent = sm.entries.at(name);
                        const uint64_t off = sm.data_start + se_ent.file_offset_a + uint64_t(se) * bytes_per_e;
                        ep8_fds[size_t(sh)]->read_exact(static_cast<char*>(dst) + i * bytes_per_e, bytes_per_e, off);
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
    };

    auto read_tp_moe_experts = [&](const std::string& name, uint64_t e_begin, uint64_t e_count, void* dst) {
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        const bool is_w13 = (rest == ".moe.w13.w" || rest == ".moe.w13.s");
        const auto& se0 = ep8_shards_[0].entries.at(name);
        const uint64_t src_rows = se0.shape[1];
        const uint64_t src_cols = se0.shape[2];
        const uint64_t src_exp_bytes = src_rows * src_cols;
        const uint64_t dst_rows = is_w13 ? src_rows : (src_rows / uint64_t(tp_moe_world_));
        const uint64_t dst_cols_raw = is_w13 ? (src_cols / uint64_t(tp_moe_world_)) : src_cols;
        const uint64_t dst_cols = (is_w13 && tp_moe_pad_w13_256_) ? align_up(dst_cols_raw) : dst_cols_raw;
        const uint64_t dst_exp_bytes = dst_rows * dst_cols;
        const uint64_t row_off = is_w13 ? 0ull : (uint64_t(tp_moe_rank_) * dst_rows);
        const uint64_t col_off = is_w13 ? (uint64_t(tp_moe_rank_) * dst_cols_raw) : 0ull;
        const uint64_t nthreads = std::min<uint64_t>(kReaders, e_count);
        const uint64_t piece = (e_count + nthreads - 1) / nthreads;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < nthreads && t * piece < e_count; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min(e_count, a + piece);
                    for (uint64_t i = a; i < b; ++i) {
                        const uint64_t orig_e = e_begin + i;
                        const size_t sh = size_t(orig_e / ep_experts_per_shard_);
                        const uint64_t se = orig_e % ep_experts_per_shard_;
                        const auto& sm = ep8_shards_[sh];
                        const auto& se_ent = sm.entries.at(name);
                        const uint8_t* src_e = tp_mmaps[sh]->ptr + sm.data_start + se_ent.file_offset_a + se * src_exp_bytes;
                        uint8_t* dst_e = static_cast<uint8_t*>(dst) + i * dst_exp_bytes;
                        if (is_w13) {
                            const uint64_t pad_b = dst_cols - dst_cols_raw;
                            for (uint64_t r = 0; r < dst_rows; ++r) {
                                std::memcpy(dst_e + r * dst_cols, src_e + r * src_cols + col_off, dst_cols_raw);
                                if (pad_b > 0) std::memset(dst_e + r * dst_cols + dst_cols_raw, 0, pad_b);
                            }
                        } else {
                            std::memcpy(dst_e, src_e + row_off * src_cols, dst_exp_bytes);
                        }
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
    };

    auto read_mtp_tp_moe_experts = [&](const std::string& name, uint64_t e_begin, uint64_t e_count, void* dst) {
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        const bool is_w13 = (rest == ".moe.w13.w" || rest == ".moe.w13.s");
        const auto& se0 = mtp_ep8_shards_[0].entries.at(name);
        const uint64_t elem_b = dtype_bytes(se0.dtype);
        const uint64_t src_rows = se0.shape[1];
        const uint64_t src_cols_elems = se0.shape[2];
        const uint64_t dst_rows = is_w13 ? src_rows : (src_rows / uint64_t(mtp_tp_moe_world_));
        const uint64_t dst_cols_raw_elems = is_w13 ? (src_cols_elems / uint64_t(mtp_tp_moe_world_)) : src_cols_elems;
        const uint64_t dst_cols_elems = (is_w13 && mtp_tp_moe_pad_w13_256_) ? align_up(dst_cols_raw_elems) : dst_cols_raw_elems;
        const uint64_t src_cols = src_cols_elems * elem_b;
        const uint64_t src_exp_bytes = src_rows * src_cols;
        const uint64_t dst_cols_raw = dst_cols_raw_elems * elem_b;
        const uint64_t dst_cols = dst_cols_elems * elem_b;
        const uint64_t dst_exp_bytes = dst_rows * dst_cols;
        const uint64_t row_off = is_w13 ? 0ull : (uint64_t(mtp_tp_moe_rank_) * dst_rows);
        const uint64_t col_off = is_w13 ? (uint64_t(mtp_tp_moe_rank_) * dst_cols_raw) : 0ull;
        const uint64_t nthreads = std::min<uint64_t>(kReaders, e_count);
        const uint64_t piece = (e_count + nthreads - 1) / nthreads;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < nthreads && t * piece < e_count; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min(e_count, a + piece);
                    for (uint64_t i = a; i < b; ++i) {
                        const uint64_t orig_e = e_begin + i;
                        const size_t sh = size_t(orig_e / mtp_ep_experts_per_shard_);
                        const uint64_t se = orig_e % mtp_ep_experts_per_shard_;
                        const auto& sm = mtp_ep8_shards_[sh];
                        const auto& se_ent = sm.entries.at(name);
                        const uint8_t* src_e = mtp_tp_mmaps[sh]->ptr + sm.data_start + se_ent.file_offset_a + se * src_exp_bytes;
                        uint8_t* dst_e = static_cast<uint8_t*>(dst) + i * dst_exp_bytes;
                        if (is_w13) {
                            const uint64_t pad_b = dst_cols - dst_cols_raw;
                            for (uint64_t r = 0; r < dst_rows; ++r) {
                                std::memcpy(dst_e + r * dst_cols, src_e + r * src_cols + col_off, dst_cols_raw);
                                if (pad_b > 0) std::memset(dst_e + r * dst_cols + dst_cols_raw, 0, pad_b);
                            }
                        } else {
                            std::memcpy(dst_e, src_e + row_off * src_cols, dst_exp_bytes);
                        }
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
    };

    std::unique_ptr<RoMmap> slice_mm;
    for (auto* e : kept) {
        const int tp_layer = tp_moe_sliced_ ? parse_layer_moe_idx(e->name) : -1;
        const int layer = ep4_permuted_ ? parse_layer_moe_idx(e->name) : -1;
        const uint64_t el = uint64_t(ep4_e_loc_);
        if (mtp_tp_moe_sliced_ && mtp_sliced_names_.count(e->name) != 0) {
            const uint64_t bytes_per_e = e->bytes / mtp_ep_total_experts_;
            const uint64_t chunk_e = std::max<uint64_t>(1ull, st_cap / bytes_per_e);
            for (uint64_t le = 0; le < mtp_ep_total_experts_; ) {
                const uint64_t cnt = std::min<uint64_t>(chunk_e, mtp_ep_total_experts_ - le);
                const uint64_t n = cnt * bytes_per_e;
                auto& buf = staging[seq & 1];
                auto& ev = copied[seq & 1];
                if (ev.recorded()) ev.synchronize();
                read_mtp_tp_moe_experts(e->name, le, cnt, buf.data());
                stream.upload(buf, 0, *arena_, e->offset + le * bytes_per_e, n);
                ev.record(stream);
                ++seq;
                le += cnt;
            }
        } else if (tp_layer >= 0 && !e->shape.empty() && e->shape[0] == ep_total_experts_) {
            const uint64_t bytes_per_e = e->bytes / ep_total_experts_;
            const uint64_t chunk_e = std::max<uint64_t>(1ull, st_cap / bytes_per_e);
            for (uint64_t le = 0; le < ep_total_experts_; ) {
                const uint64_t cnt = std::min<uint64_t>(chunk_e, ep_total_experts_ - le);
                const uint64_t n = cnt * bytes_per_e;
                auto& buf = staging[seq & 1];
                auto& ev = copied[seq & 1];
                if (ev.recorded()) ev.synchronize();
                read_tp_moe_experts(e->name, le, cnt, buf.data());
                stream.upload(buf, 0, *arena_, e->offset + le * bytes_per_e, n);
                ev.record(stream);
                ++seq;
                le += cnt;
            }
        } else if (layer >= 0 && layer < int(ep4_perm_.size()) && !e->shape.empty() && e->shape[0] == el) {
            const uint64_t bytes_per_e = e->bytes / el;
            const uint64_t chunk_e = std::max<uint64_t>(1ull, st_cap / bytes_per_e);
            for (uint64_t le = 0; le < el; ) {
                const uint64_t cnt = std::min<uint64_t>(chunk_e, el - le);
                const uint64_t n = cnt * bytes_per_e;
                auto& buf = staging[seq & 1];
                auto& ev = copied[seq & 1];
                if (ev.recorded()) ev.synchronize();
                read_permuted_experts(e->name, layer, le, cnt, bytes_per_e, buf.data());
                stream.upload(buf, 0, *arena_, e->offset + le * bytes_per_e, n);
                ev.record(stream);
                ++seq;
                le += cnt;
            }
        } else if (tensor_slices_.count(e->name) != 0) {
            const auto& spec = tensor_slices_.at(e->name);
            const auto& orig_shape = orig_shapes_.at(e->name);
            const int rank_d = int(orig_shape.size());
            const int ax = (spec.axis < 0) ? (rank_d - 1) : spec.axis;
            uint64_t outer = 1;
            for (int d = 0; d < ax; ++d) outer *= orig_shape[size_t(d)];
            const uint64_t src_dim = orig_shape[size_t(ax)];
            const uint64_t dst_dim = e->shape[size_t(ax)];
            uint64_t inner = dtype_bytes(e->dtype);
            for (int d = ax + 1; d < rank_d; ++d) inner *= orig_shape[size_t(d)];
            const uint64_t src_row_b = src_dim * inner;
            const uint64_t dst_row_b = dst_dim * inner;
            const uint64_t copy_b = spec.count * inner;
            const uint64_t pad_b = dst_row_b - copy_b;
            const uint64_t off_b = spec.offset * inner;
            const uint64_t base_file = data_start_ + e->file_offset_a;
            const uint64_t rows_per_chunk = std::max<uint64_t>(1ull, st_cap / dst_row_b);
            if (!slice_mm) slice_mm = std::make_unique<RoMmap>(path_);
            for (uint64_t r0 = 0; r0 < outer; ) {
                const uint64_t rcnt = std::min<uint64_t>(rows_per_chunk, outer - r0);
                const uint64_t n = rcnt * dst_row_b;
                auto& buf = staging[seq & 1];
                auto& ev = copied[seq & 1];
                if (ev.recorded()) ev.synchronize();
                uint8_t* dst_p = static_cast<uint8_t*>(buf.data());
                const uint64_t nt = std::min<uint64_t>(kReaders, rcnt);
                const uint64_t piece = (rcnt + nt - 1) / nt;
                std::vector<std::thread> ths;
                for (uint64_t t = 0; t < nt && t * piece < rcnt; ++t) {
                    ths.emplace_back([&, t] {
                        const uint64_t a = t * piece;
                        const uint64_t b = std::min(rcnt, a + piece);
                        for (uint64_t i = a; i < b; ++i) {
                            const uint8_t* src_r = slice_mm->ptr + base_file + (r0 + i) * src_row_b + off_b;
                            uint8_t* dst_r = dst_p + i * dst_row_b;
                            std::memcpy(dst_r, src_r, copy_b);
                            if (pad_b > 0) std::memset(dst_r + copy_b, 0, pad_b);
                        }
                    });
                }
                for (auto& th : ths) th.join();
                stream.upload(buf, 0, *arena_, e->offset + r0 * dst_row_b, n);
                ev.record(stream);
                ++seq;
                r0 += rcnt;
            }
        } else {
            stream_segment(fa, data_start_ + e->file_offset_a, e->offset, e->bytes_a);
            if (merged_ && e->bytes_b > 0) {
                stream_segment(*fb, data_start_b_ + e->file_offset_b, e->offset + e->bytes_a, e->bytes_b);
            }
        }
        e->in_hbm = true;
    }
    stream.synchronize();

    UploadStats s;
    s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.gib = double(total_bytes) / double(1ull << 30);
    return s;
}
#endif  // !G2M_CPU_ONLY

std::vector<uint8_t> WeightPack::read(const std::string& name) const {
    const auto& e = at(name);
    std::vector<uint8_t> out(e.bytes);
    read_into(name, out.data());
    return out;
}

void WeightPack::read_into(const std::string& name, void* dst) const {
    const auto& e = at(name);
    if (mtp_tp_moe_sliced_ && mtp_sliced_names_.count(name) != 0) {
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        const bool is_w13 = (rest == ".moe.w13.w" || rest == ".moe.w13.s");
        const auto& se0 = mtp_ep8_shards_[0].entries.at(name);
        const uint64_t elem_b = dtype_bytes(se0.dtype);
        const uint64_t src_rows = se0.shape[1];
        const uint64_t src_cols_elems = se0.shape[2];
        const uint64_t dst_rows = is_w13 ? src_rows : (src_rows / uint64_t(mtp_tp_moe_world_));
        const uint64_t dst_cols_raw_elems = is_w13 ? (src_cols_elems / uint64_t(mtp_tp_moe_world_)) : src_cols_elems;
        const uint64_t dst_cols_elems = (is_w13 && mtp_tp_moe_pad_w13_256_) ? align_up(dst_cols_raw_elems) : dst_cols_raw_elems;
        const uint64_t src_cols = src_cols_elems * elem_b;
        const uint64_t src_exp_bytes = src_rows * src_cols;
        const uint64_t dst_cols_raw = dst_cols_raw_elems * elem_b;
        const uint64_t dst_cols = dst_cols_elems * elem_b;
        const uint64_t dst_exp_bytes = dst_rows * dst_cols;
        const uint64_t row_off = is_w13 ? 0ull : (uint64_t(mtp_tp_moe_rank_) * dst_rows);
        const uint64_t col_off = is_w13 ? (uint64_t(mtp_tp_moe_rank_) * dst_cols_raw) : 0ull;
        std::vector<std::unique_ptr<RoMmap>> mmaps;
        mmaps.reserve(mtp_ep8_shards_.size());
        for (const auto& sm : mtp_ep8_shards_) mmaps.push_back(std::make_unique<RoMmap>(sm.path));
        const uint64_t piece = (mtp_ep_total_experts_ + kReaders - 1) / kReaders;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < kReaders && t * piece < mtp_ep_total_experts_; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min<uint64_t>(mtp_ep_total_experts_, a + piece);
                    for (uint64_t orig_e = a; orig_e < b; ++orig_e) {
                        const size_t sh = size_t(orig_e / mtp_ep_experts_per_shard_);
                        const uint64_t se = orig_e % mtp_ep_experts_per_shard_;
                        const auto& sm = mtp_ep8_shards_[sh];
                        const auto& se_ent = sm.entries.at(name);
                        const uint8_t* src_e = mmaps[sh]->ptr + sm.data_start + se_ent.file_offset_a + se * src_exp_bytes;
                        uint8_t* dst_e = static_cast<uint8_t*>(dst) + orig_e * dst_exp_bytes;
                        if (is_w13) {
                            const uint64_t pad_b = dst_cols - dst_cols_raw;
                            for (uint64_t r = 0; r < dst_rows; ++r) {
                                std::memcpy(dst_e + r * dst_cols, src_e + r * src_cols + col_off, dst_cols_raw);
                                if (pad_b > 0) std::memset(dst_e + r * dst_cols + dst_cols_raw, 0, pad_b);
                            }
                        } else {
                            std::memcpy(dst_e, src_e + row_off * src_cols, dst_exp_bytes);
                        }
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
        return;
    }
    const int tp_layer = tp_moe_sliced_ ? parse_layer_moe_idx(name) : -1;
    if (tp_layer >= 0 && !e.shape.empty() && e.shape[0] == ep_total_experts_) {
        const size_t dot = name.find('.');
        const std::string rest = (dot != std::string::npos) ? name.substr(dot) : std::string();
        const bool is_w13 = (rest == ".moe.w13.w" || rest == ".moe.w13.s");
        const auto& se0 = ep8_shards_[0].entries.at(name);
        const uint64_t src_rows = se0.shape[1];
        const uint64_t src_cols = se0.shape[2];
        const uint64_t src_exp_bytes = src_rows * src_cols;
        const uint64_t dst_rows = is_w13 ? src_rows : (src_rows / uint64_t(tp_moe_world_));
        const uint64_t dst_cols_raw = is_w13 ? (src_cols / uint64_t(tp_moe_world_)) : src_cols;
        const uint64_t dst_cols = (is_w13 && tp_moe_pad_w13_256_) ? align_up(dst_cols_raw) : dst_cols_raw;
        const uint64_t dst_exp_bytes = dst_rows * dst_cols;
        const uint64_t row_off = is_w13 ? 0ull : (uint64_t(tp_moe_rank_) * dst_rows);
        const uint64_t col_off = is_w13 ? (uint64_t(tp_moe_rank_) * dst_cols_raw) : 0ull;
        std::vector<std::unique_ptr<RoMmap>> mmaps;
        mmaps.reserve(ep8_shards_.size());
        for (const auto& sm : ep8_shards_) mmaps.push_back(std::make_unique<RoMmap>(sm.path));
        const uint64_t piece = (ep_total_experts_ + kReaders - 1) / kReaders;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < kReaders && t * piece < ep_total_experts_; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min<uint64_t>(ep_total_experts_, a + piece);
                    for (uint64_t orig_e = a; orig_e < b; ++orig_e) {
                        const size_t sh = size_t(orig_e / ep_experts_per_shard_);
                        const uint64_t se = orig_e % ep_experts_per_shard_;
                        const auto& sm = ep8_shards_[sh];
                        const auto& se_ent = sm.entries.at(name);
                        const uint8_t* src_e = mmaps[sh]->ptr + sm.data_start + se_ent.file_offset_a + se * src_exp_bytes;
                        uint8_t* dst_e = static_cast<uint8_t*>(dst) + orig_e * dst_exp_bytes;
                        if (is_w13) {
                            const uint64_t pad_b = dst_cols - dst_cols_raw;
                            for (uint64_t r = 0; r < dst_rows; ++r) {
                                std::memcpy(dst_e + r * dst_cols, src_e + r * src_cols + col_off, dst_cols_raw);
                                if (pad_b > 0) std::memset(dst_e + r * dst_cols + dst_cols_raw, 0, pad_b);
                            }
                        } else {
                            std::memcpy(dst_e, src_e + row_off * src_cols, dst_exp_bytes);
                        }
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
        return;
    }
    const int layer = ep4_permuted_ ? parse_layer_moe_idx(name) : -1;
    const uint64_t el = uint64_t(ep4_e_loc_);
    if (layer >= 0 && layer < int(ep4_perm_.size()) && !e.shape.empty() && e.shape[0] == el) {
        const uint64_t bytes_per_e = e.bytes / el;
        const auto& perm = ep4_perm_[size_t(layer)];
        std::vector<std::unique_ptr<Fd>> ep8_fds;
        ep8_fds.reserve(ep8_shards_.size());
        for (const auto& sm : ep8_shards_) ep8_fds.push_back(std::make_unique<Fd>(sm.path));
        const uint64_t piece = (el + kReaders - 1) / kReaders;
        std::vector<std::thread> readers;
        std::exception_ptr failure;
        std::mutex failure_lock;
        for (uint64_t t = 0; t < kReaders && t * piece < el; ++t) {
            readers.emplace_back([&, t] {
                try {
                    const uint64_t a = t * piece;
                    const uint64_t b = std::min<uint64_t>(el, a + piece);
                    for (uint64_t le = a; le < b; ++le) {
                        const int orig_e = perm[size_t(ep4_rank_ * ep4_e_loc_ + int(le))];
                        const int sh = orig_e / int(ep_experts_per_shard_);
                        const int se = orig_e % int(ep_experts_per_shard_);
                        const auto& sm = ep8_shards_[size_t(sh)];
                        const auto& se_ent = sm.entries.at(name);
                        const uint64_t off = sm.data_start + se_ent.file_offset_a + uint64_t(se) * bytes_per_e;
                        ep8_fds[size_t(sh)]->read_exact(static_cast<char*>(dst) + le * bytes_per_e, bytes_per_e, off);
                    }
                } catch (...) {
                    std::lock_guard lk(failure_lock);
                    failure = std::current_exception();
                }
            });
        }
        for (auto& th : readers) th.join();
        if (failure) std::rethrow_exception(failure);
        return;
    }
    if (tensor_slices_.count(name) != 0) {
        const auto& spec = tensor_slices_.at(name);
        const auto& orig_shape = orig_shapes_.at(name);
        const int rank_d = int(orig_shape.size());
        const int ax = (spec.axis < 0) ? (rank_d - 1) : spec.axis;
        uint64_t outer = 1;
        for (int d = 0; d < ax; ++d) outer *= orig_shape[size_t(d)];
        const uint64_t src_dim = orig_shape[size_t(ax)];
        const uint64_t dst_dim = e.shape[size_t(ax)];
        uint64_t inner = dtype_bytes(e.dtype);
        for (int d = ax + 1; d < rank_d; ++d) inner *= orig_shape[size_t(d)];
        const uint64_t src_row_b = src_dim * inner;
        const uint64_t dst_row_b = dst_dim * inner;
        const uint64_t copy_b = spec.count * inner;
        const uint64_t pad_b = dst_row_b - copy_b;
        const uint64_t off_b = spec.offset * inner;
        const uint64_t base_file = data_start_ + e.file_offset_a;
        RoMmap mm(path_);
        uint8_t* dst_p = static_cast<uint8_t*>(dst);
        const uint64_t nt = std::min<uint64_t>(kReaders, outer);
        const uint64_t piece = (outer + nt - 1) / nt;
        std::vector<std::thread> ths;
        for (uint64_t t = 0; t < nt && t * piece < outer; ++t) {
            ths.emplace_back([&, t] {
                const uint64_t a = t * piece;
                const uint64_t b = std::min(outer, a + piece);
                for (uint64_t r = a; r < b; ++r) {
                    const uint8_t* src_r = mm.ptr + base_file + r * src_row_b + off_b;
                    uint8_t* dst_r = dst_p + r * dst_row_b;
                    std::memcpy(dst_r, src_r, copy_b);
                    if (pad_b > 0) std::memset(dst_r + copy_b, 0, pad_b);
                }
            });
        }
        for (auto& th : ths) th.join();
        return;
    }
    Fd fa(path_);
    fa.read_parallel(dst, e.bytes_a, data_start_ + e.file_offset_a);
    if (merged_ && e.bytes_b > 0) {
        Fd fb(path_b_);
        fb.read_parallel(static_cast<char*>(dst) + e.bytes_a, e.bytes_b, data_start_b_ + e.file_offset_b);
    }
}

void WeightPack::read_raw_rows(const std::string& name, uint64_t row_start, uint64_t row_count, void* dst) const {
    const auto& e = at(name);
    if (merged_ || ep4_permuted_ || tp_moe_sliced_ || e.file_offset_b != 0 || e.bytes_b != 0)
        throw std::invalid_argument("g2w: read_raw_rows unsupported for merged/EP/TP-MoE pack: " + name);
    if (tensor_slices_.count(name) != 0)
        throw std::invalid_argument("g2w: read_raw_rows unsupported for non-row-sliced tensor: " + name);
    uint64_t base_off = e.file_offset_a;
    uint64_t total_rows = e.shape.empty() ? 0ull : e.shape[0];
    uint64_t row_bytes = (total_rows > 0) ? (e.bytes_a / total_rows) : 0ull;
    const auto it_orig = orig_row_meta_.find(name);
    if (it_orig != orig_row_meta_.end()) {
        base_off = it_orig->second.file_offset_a;
        total_rows = it_orig->second.total_rows;
        row_bytes = it_orig->second.row_bytes;
    } else if (total_rows == 0 || row_bytes * total_rows != e.bytes_a) {
        throw std::invalid_argument("g2w: uneven row bytes for read_raw_rows: " + name);
    }
    if (row_count == 0 || row_start + row_count > total_rows)
        throw std::invalid_argument("g2w: read_raw_rows out of bounds for " + name);
    Fd fa(path_);
    fa.read_parallel(dst, row_count * row_bytes, data_start_ + base_off + row_start * row_bytes);
}

void WeightPack::set_tensor_slice(const std::string& name, const TensorSliceSpec& spec) {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::invalid_argument("g2w: missing tensor for slice: " + name);
    WeightEntry& e = it->second;
    if (merged_ || e.file_offset_b != 0 || e.bytes_b != 0)
        throw std::invalid_argument("g2w: cannot slice merged tensor: " + name);
    if (tensor_slices_.count(name) != 0)
        throw std::invalid_argument("g2w: tensor already sliced: " + name);
    const int rank_d = int(e.shape.size());
    if (rank_d < 1)
        throw std::invalid_argument("g2w: tensor rank < 1 for slice: " + name);
    const int ax = (spec.axis < 0) ? (rank_d - 1) : spec.axis;
    if (ax < 0 || ax >= rank_d)
        throw std::invalid_argument("g2w: unsupported slice axis for " + name);
    if (spec.count == 0 || spec.offset + spec.count > e.shape[size_t(ax)])
        throw std::invalid_argument("g2w: slice out of bounds for " + name);
    const uint64_t pad_a = (spec.pad_align > 1) ? spec.pad_align : 1ull;
    const uint64_t dst_dim = ((spec.count + pad_a - 1ull) / pad_a) * pad_a;
    if (ax == 0 && dst_dim == spec.count) {
        // Fast contiguous axis-0 slice via direct file offset adjustment.
        set_tensor_row_slice(name, spec.offset, spec.count);
        return;
    }
    orig_shapes_[name] = e.shape;
    e.shape[size_t(ax)] = dst_dim;
    uint64_t elems = 1;
    for (auto d : e.shape) elems *= d;
    e.bytes = elems * dtype_bytes(e.dtype);
    e.bytes_a = e.bytes;
    TensorSliceSpec norm = spec;
    norm.axis = ax;
    norm.pad_align = pad_a;
    tensor_slices_[name] = norm;
}

void WeightPack::set_tensor_row_slice(const std::string& name, uint64_t row_start, uint64_t row_count) {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::invalid_argument("g2m: missing tensor for row slice: " + name);
    WeightEntry& e = it->second;
    if (e.file_offset_b != 0 || e.bytes_b != 0)
        throw std::invalid_argument("g2m: cannot row-slice merged tensor: " + name);
    if (e.shape.empty() || e.shape[0] == 0)
        throw std::invalid_argument("g2m: tensor rank < 1 for row slice: " + name);
    if (row_count == 0 || row_start + row_count > e.shape[0])
        throw std::invalid_argument("g2m: row slice out of bounds for " + name);
    const uint64_t row_bytes = e.bytes_a / e.shape[0];
    if (row_bytes * e.shape[0] != e.bytes_a)
        throw std::invalid_argument("g2m: uneven row bytes for " + name);
    orig_row_meta_.emplace(name, OrigRowMeta{e.file_offset_a, e.shape[0], row_bytes});
    e.file_offset_a += row_start * row_bytes;
    e.bytes_a = row_count * row_bytes;
    e.bytes = e.bytes_a;
    e.shape[0] = row_count;
}

}  // namespace g2m
