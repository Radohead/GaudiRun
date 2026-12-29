#include "g2m/shm_coord.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits>
#include <new>
#include <sched.h>
#include <signal.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace g2m {

static_assert(alignof(ShmBoard) <= 4096, "ShmBoard alignment must not exceed page size");
static_assert(std::is_trivially_destructible_v<ShmBoard>, "ShmBoard must be trivially destructible for mmap");
static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "ShmBoard requires lock-free std::atomic<uint32_t> across processes");

namespace {
constexpr uint32_t kShmMagic = 0x47324D31u;  // "G2M1"

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

std::string normalize_shm_name(const std::string& name) {
    if (!name.empty() && name[0] == '/') return name;
    return "/" + name;
}

bool parse_coord_trailing_pid(const char* name, size_t len, int32_t& out_pid) noexcept {
    out_pid = 0;
    if (!name || len == 0u) return false;
    size_t sep = len;
    for (size_t i = len; i > 0u; --i) {
        if (name[i - 1u] == '_') {
            sep = i - 1u;
            break;
        }
    }
    if (sep >= len || sep + 1u >= len) return false;
    uint64_t val = 0ull;
    for (size_t i = sep + 1u; i < len; ++i) {
        const char ch = name[i];
        if (ch < '0' || ch > '9') return false;
        val = val * 10ull + uint64_t(ch - '0');
        if (val > uint64_t(std::numeric_limits<int32_t>::max())) return false;
    }
    if (val <= 1ull) return false;
    out_pid = int32_t(val);
    return true;
}

bool is_coord_pid_provably_dead(int32_t pid) noexcept {
    if (pid <= 1 || pid == int32_t(::getpid())) return false;
    if (::kill(pid_t(pid), 0) == 0) return false;
    if (errno != ESRCH) return false;
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%d/stat", int(pid));
    struct stat st{};
    return ::stat(path, &st) != 0;
}

void epoch_barrier_wait(std::atomic<uint32_t>& arrived,
                        std::atomic<uint32_t>& epoch,
                        uint32_t cur_ep,
                        int group_size,
                        uint64_t timeout_ms,
                        ShmCoord& self,
                        const char* label) {
    const uint32_t prev = arrived.fetch_add(1, std::memory_order_acq_rel);
    if (prev + 1u == static_cast<uint32_t>(group_size)) {
        arrived.store(0, std::memory_order_relaxed);
        epoch.store(cur_ep + 1u, std::memory_order_release);
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    uint32_t spin = 0;
    while (epoch.load(std::memory_order_acquire) == cur_ep) {
        if (self.has_error()) {
            throw std::runtime_error(std::string("ShmCoord: peer rank signaled error during ") + label);
        }
        if ((++spin & 4095u) == 0u) {
            if (std::chrono::steady_clock::now() >= deadline) {
                self.signal_error();
                throw std::runtime_error(std::string("ShmCoord: ") + label + " timed out");
            }
            sched_yield();
        }
        cpu_pause();
    }
}
}  // namespace

ShmCoord::OrphanCleanupResult ShmCoord::cleanup_dead_shm_orphans(
    const std::string& prefix, const std::string& skip_shm_name) noexcept {
    OrphanCleanupResult res{};
    const uid_t my_uid = ::getuid();
    const std::string skip_norm = skip_shm_name.empty() ? std::string() : normalize_shm_name(skip_shm_name);

    auto matches_prefix = [&](const char* fn, size_t flen) noexcept -> bool {
        if (!prefix.empty()) {
            return flen > prefix.size() && std::strncmp(fn, prefix.c_str(), prefix.size()) == 0;
        }
        return (flen > 8u && std::strncmp(fn, "g2m_srv_", 8u) == 0) ||
               (flen > 11u && std::strncmp(fn, "g2m_m5_srv_", 11u) == 0);
    };

    DIR* dir = ::opendir("/dev/shm");
    if (!dir) return res;
    std::vector<std::string> candidates;
    while (struct dirent* ent = ::readdir(dir)) {
        const char* fn = ent->d_name;
        const size_t flen = std::strlen(fn);
        if (matches_prefix(fn, flen)) {
            candidates.emplace_back(fn, flen);
        }
    }
    ::closedir(dir);

    for (const auto& fn : candidates) {
        const std::string shm_nm = "/" + fn;
        if (!skip_norm.empty() && shm_nm == skip_norm) continue;
        int32_t pid = 0;
        if (!parse_coord_trailing_pid(fn.c_str(), fn.size(), pid)) continue;
        if (!is_coord_pid_provably_dead(pid)) continue;
        struct stat st{};
        if (::lstat(("/dev/shm/" + fn).c_str(), &st) != 0) continue;
        if (!S_ISREG(st.st_mode) || st.st_uid != my_uid) continue;
        if (::shm_unlink(shm_nm.c_str()) == 0) {
            ++res.unlinked_files;
            res.freed_bytes += (st.st_blocks > 0) ? (uint64_t(st.st_blocks) * 512ull) : 0ull;
            res.logical_bytes += (st.st_size > 0) ? uint64_t(st.st_size) : 0ull;
        }
    }

    if (res.unlinked_files > 0u) {
        std::fprintf(stderr,
                     "[ShmCoord] startup orphan sweep: unlinked %u dead-PID /dev/shm file(s), "
                     "freed %.2f MiB physical (%.2f MiB logical)\n",
                     res.unlinked_files,
                     double(res.freed_bytes) / (1024.0 * 1024.0),
                     double(res.logical_bytes) / (1024.0 * 1024.0));
    }
    return res;
}

ShmCoord::ShmCoord(const std::string& name, int world_size, bool owner)
    : name_(normalize_shm_name(name)), world_size_(world_size), owner_(owner) {
    if (world_size_ < 1 || world_size_ > kMaxRanks)
        throw std::invalid_argument("ShmCoord: world_size out of range 1..8");

    if (owner_) {
        (void)cleanup_dead_shm_orphans("", name_);
        shm_unlink(name_.c_str());
        fd_ = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd_ < 0)
            throw std::runtime_error("ShmCoord: shm_open(create " + name_ + ") failed: " + std::strerror(errno));
        if (ftruncate(fd_, sizeof(ShmBoard)) != 0) {
            close(fd_);
            shm_unlink(name_.c_str());
            throw std::runtime_error(std::string("ShmCoord: ftruncate failed: ") + std::strerror(errno));
        }
    } else {
        fd_ = shm_open(name_.c_str(), O_RDWR, 0600);
        if (fd_ < 0)
            throw std::runtime_error("ShmCoord: shm_open(attach " + name_ + ") failed: " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            const int err = errno;
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("ShmCoord: fstat(attach " + name_ + ") failed: " + std::strerror(err));
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) < sizeof(ShmBoard)) {
            const long long got = static_cast<long long>(st.st_size);
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("ShmCoord: attach SHM segment truncated (" + name_ +
                                     ", size=" + std::to_string(got) +
                                     " < required=" + std::to_string(sizeof(ShmBoard)) + ")");
        }
    }

    void* ptr = mmap(nullptr, sizeof(ShmBoard), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (ptr == MAP_FAILED) {
        const int err = errno;
        close(fd_);
        fd_ = -1;
        if (owner_) shm_unlink(name_.c_str());
        throw std::runtime_error(std::string("ShmCoord: mmap failed: ") + std::strerror(err));
    }
    if (owner_) {
        // Begin ShmBoard and std::atomic member lifetimes cleanly via placement-new (no memset over atomics).
        board_ = new (ptr) ShmBoard{};
        board_->magic = kShmMagic;
        board_->world_size = static_cast<uint32_t>(world_size_);
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        board_ = static_cast<ShmBoard*>(ptr);
        if (board_->magic != kShmMagic || int(board_->world_size) != world_size_) {
            munmap(board_, sizeof(ShmBoard));
            board_ = nullptr;
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("ShmCoord: SHM board header mismatch");
        }
    }
}

ShmCoord::~ShmCoord() {
    if (board_) munmap(board_, sizeof(ShmBoard));
    if (fd_ >= 0) close(fd_);
    if (owner_) shm_unlink(name_.c_str());
}

void ShmCoord::signal_error() noexcept {
    if (board_) board_->error_flag.store(1, std::memory_order_release);
}

bool ShmCoord::has_error() const noexcept {
    return board_ && board_->error_flag.load(std::memory_order_acquire) != 0;
}

void ShmCoord::barrier(uint64_t timeout_ms) {
    if (world_size_ <= 1) return;
    const uint32_t next_sense = local_sense_ ^ 1u;
    const uint32_t prev = board_->barrier_arrived.fetch_add(1, std::memory_order_acq_rel);
    if (prev + 1 == static_cast<uint32_t>(world_size_)) {
        board_->barrier_arrived.store(0, std::memory_order_relaxed);
        board_->barrier_sense.store(next_sense, std::memory_order_release);
    } else {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t spin = 0;
        while (board_->barrier_sense.load(std::memory_order_acquire) != next_sense) {
            if (has_error()) throw std::runtime_error("ShmCoord: peer rank signaled error during barrier");
            if ((++spin & 4095u) == 0u) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    signal_error();
                    throw std::runtime_error("ShmCoord: barrier timed out");
                }
                sched_yield();
            }
            cpu_pause();
        }
    }
    local_sense_ = next_sense;
}

void ShmCoord::broadcast_hccl_uid(int rank, OpaqueHcclUid& uid) {
    if (rank == 0) {
        std::memcpy(&board_->hccl_uid, &uid, sizeof(OpaqueHcclUid));
        board_->hccl_id_ready.store(1, std::memory_order_release);
    }
    barrier();
    if (rank != 0) {
        std::memcpy(&uid, &board_->hccl_uid, sizeof(OpaqueHcclUid));
    }
    barrier();
}

void ShmCoord::broadcast_hccl_uid_group(int group_id, int local_rank, OpaqueHcclUid& uid) {
    if (group_id < 0 || group_id >= kMaxRanks) {
        throw std::invalid_argument("ShmCoord::broadcast_hccl_uid_group: group_id out of range");
    }
    if (local_rank == 0) {
        std::memcpy(&board_->hccl_uids[group_id], &uid, sizeof(OpaqueHcclUid));
    }
    barrier();
    if (local_rank != 0) {
        std::memcpy(&uid, &board_->hccl_uids[group_id], sizeof(OpaqueHcclUid));
    }
    barrier();
}

void ShmCoord::oob_allgather(int rank, const void* send_buf, void* recv_buf, size_t bytes) {
    if (rank < 0 || rank >= world_size_) {
        throw std::invalid_argument("ShmCoord::oob_allgather: rank out of range");
    }
    if (bytes == 0) return;
    if (world_size_ <= 1) {
        if (send_buf != recv_buf && send_buf != nullptr && recv_buf != nullptr) {
            std::memcpy(recv_buf, send_buf, bytes);
        }
        return;
    }
    if (send_buf == nullptr || recv_buf == nullptr) {
        throw std::invalid_argument("ShmCoord::oob_allgather: null buffer");
    }
    constexpr size_t kSlotBytes = sizeof(board_->oob_slots[0]);
    static_assert(kSlotBytes == 1024, "oob_slots slot width must be 1024 bytes");
    const uint8_t* src = static_cast<const uint8_t*>(send_buf);
    uint8_t* dst = static_cast<uint8_t*>(recv_buf);
    for (size_t off = 0; off < bytes; off += kSlotBytes) {
        const size_t chunk = std::min(kSlotBytes, bytes - off);
        std::memcpy(board_->oob_slots[rank], src + off, chunk);
        barrier();
        for (int r = 0; r < world_size_; ++r) {
            std::memcpy(dst + size_t(r) * bytes + off, board_->oob_slots[r], chunk);
        }
        barrier();
    }
}

void ShmCoord::bcast_i32(int rank, int32_t* data, size_t count) {
    if (world_size_ <= 1 || count == 0u) return;
    if (rank < 0 || rank >= world_size_) {
        throw std::invalid_argument("ShmCoord::bcast_i32: rank out of range");
    }
    if (data == nullptr) {
        throw std::invalid_argument("ShmCoord::bcast_i32: null buffer");
    }
    if (count > 128u) {
        throw std::invalid_argument("ShmCoord::bcast_i32: count exceeds 128");
    }
    const uint32_t bank = local_sense_ & 1u;
    if (rank == 0) {
        std::memcpy(board_->bcast_i32_banks[bank], data, count * sizeof(int32_t));
    }
    barrier();
    if (rank != 0) {
        std::memcpy(data, board_->bcast_i32_banks[bank], count * sizeof(int32_t));
    }
}

void ShmCoord::barrier_group(int group_id, int group_size, uint64_t timeout_ms) {
    const int slot = resolve_subgroup_slot(group_id, group_size);
    if (group_size <= 1) return;
    SubgroupChannel& ch = board_->subgroups[slot];
    const uint32_t cur_ep = ch.barrier_epoch.load(std::memory_order_acquire);
    epoch_barrier_wait(ch.barrier_arrived, ch.barrier_epoch, cur_ep, group_size, timeout_ms, *this, "barrier_group");
}

void ShmCoord::oob_allgather_group(int group_id, int local_rank, int group_size,
                                   const void* send_buf, void* recv_buf, size_t bytes) {
    const int slot = resolve_subgroup_slot(group_id, group_size);
    if (local_rank < 0 || local_rank >= group_size) {
        throw std::invalid_argument("ShmCoord::oob_allgather_group: local_rank out of range");
    }
    if (bytes == 0) return;
    if (group_size <= 1) {
        if (send_buf != recv_buf && send_buf != nullptr && recv_buf != nullptr) {
            std::memcpy(recv_buf, send_buf, bytes);
        }
        return;
    }
    if (send_buf == nullptr || recv_buf == nullptr) {
        throw std::invalid_argument("ShmCoord::oob_allgather_group: null buffer");
    }
    SubgroupChannel& ch = board_->subgroups[slot];
    constexpr size_t kSlotBytes = sizeof(ch.oob_slots[0]);
    static_assert(kSlotBytes == 1024, "SubgroupChannel oob_slots slot width must be 1024 bytes");
    const uint8_t* src = static_cast<const uint8_t*>(send_buf);
    uint8_t* dst = static_cast<uint8_t*>(recv_buf);
    for (size_t off = 0; off < bytes; off += kSlotBytes) {
        const size_t chunk = std::min(kSlotBytes, bytes - off);
        std::memcpy(ch.oob_slots[local_rank], src + off, chunk);
        barrier_group(group_id, group_size);
        for (int r = 0; r < group_size; ++r) {
            std::memcpy(dst + size_t(r) * bytes + off, ch.oob_slots[r], chunk);
        }
        barrier_group(group_id, group_size);
    }
}

bool ShmCoord::all_ranks_and(int rank, bool local_val, uint64_t timeout_ms) {
    if (rank < 0 || rank >= world_size_) {
        throw std::invalid_argument("ShmCoord::all_ranks_and: rank out of range");
    }
    if (world_size_ <= 1) return local_val;
    const uint32_t cur_ep = board_->global_bool_epoch.load(std::memory_order_acquire);
    const uint32_t bank = cur_ep & 1u;
    board_->global_bool_votes[bank][rank] = local_val ? 1u : 0u;
    epoch_barrier_wait(board_->global_bool_arrived, board_->global_bool_epoch, cur_ep, world_size_, timeout_ms, *this,
                       "all_ranks_and");
    bool all_true = true;
    for (int r = 0; r < world_size_; ++r) {
        if (board_->global_bool_votes[bank][r] == 0u) {
            all_true = false;
        }
    }
    return all_true;
}

bool ShmCoord::all_ranks_and_group(int group_id, int local_rank, int group_size, bool local_val, uint64_t timeout_ms) {
    const int slot = resolve_subgroup_slot(group_id, group_size);
    if (local_rank < 0 || local_rank >= group_size) {
        throw std::invalid_argument("ShmCoord::all_ranks_and_group: local_rank out of range");
    }
    if (group_size <= 1) return local_val;
    SubgroupChannel& ch = board_->subgroups[slot];
    const uint32_t cur_ep = ch.barrier_epoch.load(std::memory_order_acquire);
    const uint32_t bank = cur_ep & 1u;
    ch.bool_votes[bank][local_rank] = local_val ? 1u : 0u;
    epoch_barrier_wait(ch.barrier_arrived, ch.barrier_epoch, cur_ep, group_size, timeout_ms, *this,
                       "all_ranks_and_group");
    bool all_true = true;
    for (int r = 0; r < group_size; ++r) {
        if (ch.bool_votes[bank][r] == 0u) {
            all_true = false;
        }
    }
    return all_true;
}

int run_multi_rank(const std::vector<int>& modules,
                   const std::string& shm_name,
                   const std::function<int(int rank, int world_size, int module_id, const std::string& shm_name)>& worker_fn) {
    const int world_size = static_cast<int>(modules.size());
    if (world_size < 1 || world_size > kMaxRanks)
        throw std::invalid_argument("run_multi_rank: world_size must be 1..8");

    // Create SHM board in parent before forking so children inherit a ready SHM object.
    ShmCoord parent_coord(shm_name, world_size, /*owner=*/true);

    if (world_size == 1) {
        return worker_fn(0, 1, modules[0], shm_name);
    }

    std::fflush(stdout);
    std::fflush(stderr);
    std::vector<pid_t> pids(world_size, -1);
    for (int r = 0; r < world_size; ++r) {
        const pid_t pid = fork();
        if (pid < 0) {
            parent_coord.signal_error();
            for (int k = 0; k < r; ++k)
                if (pids[k] > 0) waitpid(pids[k], nullptr, 0);
            throw std::runtime_error(std::string("run_multi_rank: fork failed: ") + std::strerror(errno));
        }
        if (pid == 0) {
            // P2-A: Pin each rank to a module-disjoint CPU slice taken from the CPUs this process is
            // ACTUALLY allowed to run on (respects cgroup cpusets / numactl --physcpubind masks), so
            // two 4-card groups (0..3 on NUMA0, 4..7 on NUMA1) never contend on the same host cores.
            cpu_set_t inherited;
            CPU_ZERO(&inherited);
            if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0) {
                std::fprintf(stderr, "[shm_coord] rank %d mod %d sched_getaffinity failed: %s (keeping inherited mask)\n",
                             r, modules[r], std::strerror(errno));
                std::fflush(stderr);
            } else {
                std::vector<int> avail;
                avail.reserve(size_t(CPU_SETSIZE));
                for (int c = 0; c < CPU_SETSIZE; ++c) {
                    if (CPU_ISSET(c, &inherited)) avail.push_back(c);
                }
                if (avail.size() >= size_t(world_size)) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (avail.size() >= 64u && modules[r] >= 0) {
                        // Full/unrestricted host: keep 8 modules disjoint (m0..m3 vs m4..m7).
                        const size_t per_mod = avail.size() / 8u;
                        const size_t start = size_t(modules[r] % 8) * per_mod;
                        const size_t count = std::min<size_t>(per_mod, 8u);
                        for (size_t i = 0; i < count && start + i < avail.size(); ++i)
                            CPU_SET(avail[start + i], &set);
                    } else if (avail.size() >= 16u && world_size <= 4 && modules[r] >= 0) {
                        // Restricted 4-card mask (e.g. numactl --physcpubind=0-31, avail.size() == 32):
                        // partition by modules[r] % 4 so both TP4 (m0..m3) and DP2xTP2 (m0,m1 + m2,m3) get 4 disjoint slices.
                        const size_t per_mod = avail.size() / 4u;
                        const size_t start = size_t(modules[r] % 4) * per_mod;
                        const size_t count = std::min<size_t>(per_mod, 8u);
                        for (size_t i = 0; i < count && start + i < avail.size(); ++i)
                            CPU_SET(avail[start + i], &set);
                    } else {
                        const size_t per_rank = avail.size() / size_t(world_size);
                        const size_t start = size_t(r) * per_rank;
                        const size_t count = std::min<size_t>(per_rank, 8u);
                        for (size_t i = 0; i < count && start + i < avail.size(); ++i)
                            CPU_SET(avail[start + i], &set);
                    }
                    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
                        std::fprintf(stderr, "[shm_coord] rank %d mod %d sched_setaffinity failed: %s\n",
                                     r, modules[r], std::strerror(errno));
                        std::fflush(stderr);
                    }
                }
            }
            int rc = 1;
            try {
                rc = worker_fn(r, world_size, modules[r], shm_name);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[rank %d mod %d] FATAL: %s\n", r, modules[r], e.what());
                std::fflush(stderr);
                try {
                    ShmCoord err_coord(shm_name, world_size, false);
                    err_coord.signal_error();
                } catch (...) {}
                rc = 2;
            }
            _exit(rc);
        }
        pids[r] = pid;
    }

    int failed = 0;
    for (int r = 0; r < world_size; ++r) {
        int status = 0;
        if (waitpid(pids[r], &status, 0) < 0) {
            ++failed;
            continue;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "[parent] rank %d (mod %d, pid %d) failed: exit=%d sig=%d\n",
                         r, modules[r], int(pids[r]),
                         WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                         WIFSIGNALED(status) ? WTERMSIG(status) : 0);
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}

}  // namespace g2m
