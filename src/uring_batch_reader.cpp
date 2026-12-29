// Layer 2 model-agnostic zero-dependency Linux io_uring batch reader with O_DIRECT bounce pool.
#include "g2m/uring_batch_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define URING_BATCH_READER_HAS_IO_URING 1
#endif
#endif

namespace g2m {
namespace {

inline uint64_t align_down_u64(uint64_t x, uint64_t a) noexcept {
    return x & ~(a - 1ull);
}

inline uint64_t align_up_u64(uint64_t x, uint64_t a) noexcept {
    return (x + a - 1ull) & ~(a - 1ull);
}

void* alloc_aligned_4k(size_t bytes) {
    void* p = nullptr;
    if (::posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    std::memset(p, 0, bytes);
    return p;
}

ssize_t pread_exact_loop(int fd, void* dst, size_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return ssize_t(got);
        got += size_t(r);
    }
    return ssize_t(got);
}

#if defined(URING_BATCH_READER_HAS_IO_URING)
static_assert(std::atomic_ref<uint32_t>::is_always_lock_free,
              "io_uring shared ring indices require lock-free std::atomic_ref<uint32_t>");
static_assert(std::atomic_ref<uint32_t>::required_alignment <= alignof(uint32_t),
              "io_uring shared ring indices must satisfy std::atomic_ref alignment");

struct RawRing {
    int ring_fd = -1;
    void* sq_ptr = nullptr;
    size_t sq_map_len = 0;
    void* cq_ptr = nullptr;
    size_t cq_map_len = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_map_len = 0;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    uint32_t q_entries = 0;
    uint8_t* bounce = nullptr;
    uint32_t slot_bytes = 16384;
    bool has_fixed_buf = false;
    bool has_fixed_files = false;
    std::vector<int> reg_fds;

    ~RawRing() { close(); }

    bool init(uint32_t entries, uint32_t bounce_slot_bytes, int* err_out = nullptr) {
        close();
        io_uring_params p{};
        ring_fd = int(::syscall(__NR_io_uring_setup, entries, &p));
        if (ring_fd < 0) {
            if (err_out) *err_out = errno;
            return false;
        }
        q_entries = p.sq_entries;
        slot_bytes = bounce_slot_bytes;
        sq_map_len = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_len = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_map_len > sq_map_len) sq_map_len = cq_map_len;
            cq_map_len = sq_map_len;
        }
        sq_ptr = ::mmap(nullptr, sq_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            if (err_out) *err_out = errno;
            sq_ptr = nullptr;
            close();
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                if (err_out) *err_out = errno;
                cq_ptr = nullptr;
                close();
                return false;
            }
        }
        sqes_map_len = p.sq_entries * sizeof(io_uring_sqe);
        void* sp = ::mmap(nullptr, sqes_map_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd, IORING_OFF_SQES);
        if (sp == MAP_FAILED) {
            if (err_out) *err_out = errno;
            close();
            return false;
        }
        sqes = static_cast<io_uring_sqe*>(sp);
        bounce = static_cast<uint8_t*>(alloc_aligned_4k(size_t(q_entries) * slot_bytes));
        if (!bounce) {
            if (err_out) *err_out = ENOMEM;
            close();
            return false;
        }
        struct iovec iov{};
        iov.iov_base = bounce;
        iov.iov_len = size_t(q_entries) * size_t(slot_bytes);
        const long reg_rc = ::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1);
        has_fixed_buf = (reg_rc == 0);
        auto* sqb = static_cast<uint8_t*>(sq_ptr);
        auto* cqb = static_cast<uint8_t*>(cq_ptr);
        sq_tail = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes = reinterpret_cast<io_uring_cqe*>(cqb + p.cq_off.cqes);
        return true;
    }

    void register_files(const int* fds, size_t n) {
        if (ring_fd < 0) return;
        if (has_fixed_files) {
            (void)::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
            has_fixed_files = false;
            reg_fds.clear();
        }
        std::vector<int> uniq;
        uniq.reserve(std::min<size_t>(n, 8));
        for (size_t i = 0; i < n && uniq.size() < 8; ++i) {
            const int fd = fds[i];
            if (fd < 0) continue;
            if (std::find(uniq.begin(), uniq.end(), fd) == uniq.end()) {
                uniq.push_back(fd);
            }
        }
        if (uniq.empty()) return;
        const long rc = ::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_FILES,
                                  uniq.data(), unsigned(uniq.size()));
        if (rc == 0) {
            has_fixed_files = true;
            reg_fds = std::move(uniq);
        }
    }

    int fixed_fd_index(int fd) const noexcept {
        for (size_t i = 0; i < reg_fds.size(); ++i) {
            if (reg_fds[i] == fd) return int(i);
        }
        return -1;
    }

    void close() {
        if (ring_fd >= 0) {
            if (has_fixed_files) {
                (void)::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
                has_fixed_files = false;
                reg_fds.clear();
            }
            if (has_fixed_buf) {
                (void)::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
                has_fixed_buf = false;
            }
        }
        if (bounce) { std::free(bounce); bounce = nullptr; }
        if (sqes) { ::munmap(sqes, sqes_map_len); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_map_len);
        if (sq_ptr) ::munmap(sq_ptr, sq_map_len);
        sq_ptr = nullptr;
        cq_ptr = nullptr;
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }

    void push_read(uint64_t user_data, int fd, void* buf, uint32_t len, uint64_t off,
                   bool use_bounce, bool& out_fixed_buf, bool& out_fixed_file) {
        std::atomic_ref<uint32_t> sq_tail_ref(*sq_tail);
        const uint32_t tail = sq_tail_ref.load(std::memory_order_relaxed);
        const uint32_t idx = tail & *sq_mask;
        auto& sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        if (use_bounce && has_fixed_buf) {
            sqe.opcode = IORING_OP_READ_FIXED;
            sqe.buf_index = 0;
            out_fixed_buf = true;
        } else {
            sqe.opcode = IORING_OP_READ;
            out_fixed_buf = false;
        }
        const int fidx = has_fixed_files ? fixed_fd_index(fd) : -1;
        if (fidx >= 0) {
            sqe.fd = fidx;
            sqe.flags |= IOSQE_FIXED_FILE;
            out_fixed_file = true;
        } else {
            sqe.fd = fd;
            out_fixed_file = false;
        }
        sqe.off = off;
        sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(buf));
        sqe.len = len;
        sqe.user_data = user_data;
        sq_array[idx] = idx;
        sq_tail_ref.store(tail + 1u, std::memory_order_release);
    }

    int enter(uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
        while (true) {
            const long r = ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0);
            if (r < 0 && errno == EINTR) continue;
            return int(r);
        }
    }

    bool pop_cqe(io_uring_cqe& out) {
        std::atomic_ref<uint32_t> cq_head_ref(*cq_head);
        std::atomic_ref<uint32_t> cq_tail_ref(*cq_tail);
        const uint32_t head = cq_head_ref.load(std::memory_order_relaxed);
        const uint32_t tail = cq_tail_ref.load(std::memory_order_acquire);
        if (head == tail) return false;
        out = cqes[head & *cq_mask];
        cq_head_ref.store(head + 1u, std::memory_order_release);
        return true;
    }
};
#endif

}  // namespace

const char* batch_io_engine_name(BatchIoEngine e) noexcept {
    switch (e) {
        case BatchIoEngine::kAuto: return "auto";
        case BatchIoEngine::kUring: return "uring";
        case BatchIoEngine::kPread: return "pread";
    }
    return "unknown";
}

bool parse_batch_io_engine(const std::string& s, BatchIoEngine& out) noexcept {
    if (s == "auto") { out = BatchIoEngine::kAuto; return true; }
    if (s == "uring" || s == "io_uring") { out = BatchIoEngine::kUring; return true; }
    if (s == "pread") { out = BatchIoEngine::kPread; return true; }
    return false;
}

bool parse_direct_io_mode(const std::string& s, DirectIoMode& out) noexcept {
    if (s == "auto") { out = DirectIoMode::kAuto; return true; }
    if (s == "on" || s == "1" || s == "true") { out = DirectIoMode::kOn; return true; }
    if (s == "off" || s == "0" || s == "false") { out = DirectIoMode::kOff; return true; }
    return false;
}

struct UringBatchReader::WorkerPool {
    int n_workers = 4;
    uint32_t qd = 64;
    uint32_t default_align = 512;
    bool use_uring = false;

    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> fallback_preads{0};
    std::atomic<uint64_t> coalesced_reqs{0};
    std::atomic<uint64_t> fixed_buf_reads{0};
    std::atomic<uint64_t> fixed_file_reads{0};

    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int pending = 0;

    BatchReadReq* cur_reqs = nullptr;
    const uint32_t* cur_order = nullptr;
    size_t cur_n = 0;
    bool cur_direct = false;

    std::vector<std::thread> workers;
#if defined(URING_BATCH_READER_HAS_IO_URING)
    std::vector<RawRing> rings;
#endif

    size_t exec_pread_slice(BatchReadReq* reqs, const uint32_t* order, size_t b, size_t e, bool use_direct) {
        size_t fails = 0;
        uint64_t ok_bytes = 0;
        uint64_t ok_reads = 0;
        size_t scratch_cap = 8192;
        uint8_t* scratch = use_direct ? static_cast<uint8_t*>(alloc_aligned_4k(scratch_cap)) : nullptr;
        for (size_t k = b; k < e; ++k) {
            BatchReadReq& r = reqs[order ? order[k] : k];
            if (r.len == 0) { r.ok = true; continue; }
            if (!use_direct) {
                const ssize_t got = pread_exact_loop(r.fd, r.dst, r.len, r.file_offset);
                if (got == ssize_t(r.len)) {
                    r.ok = true;
                    ++ok_reads;
                    ok_bytes += r.len;
                } else {
                    r.ok = false;
                    ++fails;
                }
            } else {
                const uint32_t a = r.align ? r.align : default_align;
                const uint64_t off_a = align_down_u64(r.file_offset, a);
                const uint64_t pref = r.file_offset - off_a;
                const uint64_t len_a = align_up_u64(pref + r.len, a);
                if (len_a > scratch_cap) {
                    std::free(scratch);
                    scratch = nullptr;
                    scratch_cap = 0;
                    const size_t new_cap = size_t(align_up_u64(len_a, 4096));
                    scratch = static_cast<uint8_t*>(alloc_aligned_4k(new_cap));
                    if (!scratch) {
                        r.ok = false;
                        ++fails;
                        continue;
                    }
                    scratch_cap = new_cap;
                }
                const ssize_t got = pread_exact_loop(r.fd, scratch, size_t(len_a), off_a);
                if (got >= ssize_t(pref + r.len)) {
                    std::memcpy(r.dst, scratch + pref, r.len);
                    r.ok = true;
                    ++ok_reads;
                    ok_bytes += r.len;
                } else {
                    r.ok = false;
                    ++fails;
                }
            }
        }
        if (scratch) std::free(scratch);
        reads.fetch_add(ok_reads, std::memory_order_relaxed);
        bytes.fetch_add(ok_bytes, std::memory_order_relaxed);
        if (fails) errors.fetch_add(fails, std::memory_order_relaxed);
        return fails;
    }

#if defined(URING_BATCH_READER_HAS_IO_URING)
    size_t exec_uring_slice(RawRing& ring, BatchReadReq* reqs, const uint32_t* order, size_t b, size_t e,
                            bool use_direct) {
        const size_t n = e - b;
        if (n == 0) return 0;
        if (ring.ring_fd < 0) {
            return exec_pread_slice(reqs, order, b, e, use_direct);
        }
        const uint32_t q = ring.q_entries;
        struct Inflight {
            uint32_t start_k;
            uint32_t count;
            uint64_t off_a;
            uint32_t len_a;
            bool used_bounce;
        };
        std::vector<Inflight> meta(q);
        std::vector<uint32_t> free_slots(q);
        std::iota(free_slots.begin(), free_slots.end(), 0u);

        size_t issued = 0, done = 0, fails = 0, fb_preads = 0;
        uint64_t ok_reads = 0, ok_bytes = 0, coal_l = 0, fbuf_l = 0, ffile_l = 0;
        uint32_t submitted_in_flight = 0;

        auto reap_cqe = [&](const io_uring_cqe& cqe) {
            const uint32_t s = uint32_t(cqe.user_data);
            if (s >= q) return;
            const Inflight inf = meta[s];
            for (uint32_t m = 0; m < inf.count; ++m) {
                const uint32_t ri = order ? order[inf.start_k + m] : (inf.start_k + m);
                BatchReadReq& r = reqs[ri];
                const uint64_t sub_off = r.file_offset - inf.off_a;
                if (cqe.res >= int32_t(sub_off + r.len)) {
                    if (inf.used_bounce) {
                        std::memcpy(r.dst, ring.bounce + size_t(s) * ring.slot_bytes + sub_off, r.len);
                    }
                    r.ok = true;
                    ++ok_reads;
                    ok_bytes += r.len;
                } else if (cqe.res == -EAGAIN || cqe.res == -EINTR || cqe.res > 0) {
                    // Retry short read / EAGAIN via exact pread so EOF tails & partial reads are never corrupt!
                    ++fb_preads;
                    const size_t one_fail = exec_pread_slice(reqs, &ri, 0, 1, inf.used_bounce);
                    fails += one_fail;
                } else {
                    r.ok = false;
                    ++fails;
                }
            }
            free_slots.push_back(s);
            done += inf.count;
            if (submitted_in_flight > 0) --submitted_in_flight;
        };

        while (done < n) {
            uint32_t to_submit = 0;
            while (issued < n && !free_slots.empty()) {
                const uint32_t start_k = uint32_t(b + issued);
                const uint32_t ri0 = order ? order[start_k] : start_k;
                BatchReadReq& r0 = reqs[ri0];
                ++issued;
                if (r0.len == 0) {
                    r0.ok = true;
                    ++done;
                    continue;
                }
                const uint32_t a0 = use_direct ? (r0.align ? r0.align : default_align) : 1u;
                const uint64_t off_a = use_direct ? align_down_u64(r0.file_offset, a0) : r0.file_offset;
                uint64_t end_a = use_direct ? align_up_u64(r0.file_offset + uint64_t(r0.len), a0)
                                            : (r0.file_offset + uint64_t(r0.len));

                if (use_direct && (end_a - off_a) > ring.slot_bytes) {
                    // Rare oversized read: synchronous aligned pread fallback.
                    ++fb_preads;
                    const size_t one_fail = exec_pread_slice(reqs, &ri0, 0, 1, true);
                    fails += one_fail;
                    ++done;
                    continue;
                }

                // Coalesce consecutive sorted O_DIRECT reads within the same sector or <=512B gap (cap slot_bytes=16KiB).
                uint32_t cnt = 1u;
                if (use_direct && order != nullptr) {
                    while (issued < n) {
                        const uint32_t ri = order[b + issued];
                        const BatchReadReq& r = reqs[ri];
                        if (r.len == 0 || r.fd != r0.fd) break;
                        const uint32_t ra = r.align ? r.align : default_align;
                        const uint64_t r_off_a = align_down_u64(r.file_offset, ra);
                        const uint64_t r_end_a = align_up_u64(r.file_offset + uint64_t(r.len), ra);
                        if (r_off_a < off_a || r_off_a > end_a + 512ull) break;
                        const uint64_t merged_end = std::max(end_a, r_end_a);
                        if (merged_end - off_a > ring.slot_bytes) break;
                        end_a = merged_end;
                        ++issued;
                        ++cnt;
                    }
                }
                const uint32_t len_a = uint32_t(end_a - off_a);
                const uint32_t s = free_slots.back();
                free_slots.pop_back();
                meta[s] = Inflight{start_k, cnt, off_a, len_a, use_direct};
                void* buf = use_direct ? static_cast<void*>(ring.bounce + size_t(s) * ring.slot_bytes)
                                       : static_cast<void*>(r0.dst);
                bool used_fbuf = false, used_ffile = false;
                ring.push_read(s, r0.fd, buf, len_a, off_a, use_direct, used_fbuf, used_ffile);
                if (cnt > 1u) coal_l += uint64_t(cnt - 1u);
                if (used_fbuf) ++fbuf_l;
                if (used_ffile) ++ffile_l;
                ++to_submit;
            }
            if (to_submit == 0 && free_slots.size() == q) break;
            const uint32_t in_flight = q - uint32_t(free_slots.size());
            const size_t remaining = n - done;
            uint32_t min_comp = 1u;
            if (in_flight >= 8u && remaining >= 8u) {
                min_comp = std::min<uint32_t>(16u, std::max<uint32_t>(1u, in_flight / 4u));
            }
            min_comp = std::min<uint32_t>(min_comp, in_flight);
            const int submitted_rc = ring.enter(to_submit, min_comp, IORING_ENTER_GETEVENTS);
            if (submitted_rc < 0) {
                // Drain any already-submitted CQEs cleanly before tearing down the errored ring,
                // so no stale CQEs or in-flight kernel DMA can corrupt fallback preads or future calls.
                io_uring_cqe cqe{};
                while (ring.pop_cqe(cqe)) reap_cqe(cqe);
                while (submitted_in_flight > 0) {
                    if (ring.enter(0, 1, IORING_ENTER_GETEVENTS) < 0) break;
                    bool got_any = false;
                    while (ring.pop_cqe(cqe)) {
                        reap_cqe(cqe);
                        got_any = true;
                    }
                    if (!got_any) break;
                }
                ring.close();
                break;
            }
            submitted_in_flight += uint32_t(submitted_rc);
            io_uring_cqe cqe{};
            while (ring.pop_cqe(cqe)) {
                reap_cqe(cqe);
            }
        }
        // Fallback safety for any untouched entries if ring.enter failed early.
        if (done < n) {
            for (size_t k = b; k < e; ++k) {
                const uint32_t ri = order ? order[k] : uint32_t(k);
                if (!reqs[ri].ok && reqs[ri].len > 0) {
                    ++fb_preads;
                    fails += exec_pread_slice(reqs, &ri, 0, 1, use_direct);
                }
            }
        }
        reads.fetch_add(ok_reads, std::memory_order_relaxed);
        bytes.fetch_add(ok_bytes, std::memory_order_relaxed);
        if (fails) errors.fetch_add(fails, std::memory_order_relaxed);
        if (fb_preads) fallback_preads.fetch_add(fb_preads, std::memory_order_relaxed);
        if (coal_l) coalesced_reqs.fetch_add(coal_l, std::memory_order_relaxed);
        if (fbuf_l) fixed_buf_reads.fetch_add(fbuf_l, std::memory_order_relaxed);
        if (ffile_l) fixed_file_reads.fetch_add(ffile_l, std::memory_order_relaxed);
        return fails;
    }
#endif
};

UringBatchReader::~UringBatchReader() noexcept { shutdown(); }

int UringBatchReader::open_read_fd(const std::string& path, DirectIoMode mode, bool prefer_direct_auto,
                                   uint32_t& out_align, bool& out_direct, std::string* note_out) {
    out_align = 1;
    out_direct = false;
    const bool try_direct = (mode == DirectIoMode::kOn) || (mode == DirectIoMode::kAuto && prefer_direct_auto);
    if (try_direct) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            uint32_t ss = 0;
#if defined(__linux__) && defined(BLKSSZGET)
            int probed = 0;
            if (::ioctl(fd, BLKSSZGET, &probed) == 0 && probed >= 512 && (probed & (probed - 1)) == 0) {
                ss = uint32_t(probed);
            }
#endif
            // Regular files on ext4/xfs return ENOTTY for BLKSSZGET; probe 512 B first to avoid ~5.6x O_DIRECT amp.
            void* pbuf = alloc_aligned_4k(4096u);
            struct stat st{};
            bool ok = false;
            if (::fstat(fd, &st) == 0) {
                if (ss != 0) {
                    if (st.st_size < off_t(ss)) {
                        ok = true;
                    } else if (::pread(fd, pbuf, ss, 0) == ssize_t(ss)) {
                        ok = true;
                    } else if (ss != 4096u && st.st_size >= 4096 && ::pread(fd, pbuf, 4096u, 0) == 4096) {
                        ss = 4096u;
                        ok = true;
                    }
                } else {
                    if (st.st_size >= 512 && ::pread(fd, pbuf, 512u, 0) == 512) {
                        ss = 512u;
                        ok = true;
                    } else if (st.st_size >= 4096 && ::pread(fd, pbuf, 4096u, 0) == 4096) {
                        ss = 4096u;
                        ok = true;
                    } else if (st.st_size < 512) {
                        ss = 512u;
                        ok = true;
                    }
                }
            }
            std::free(pbuf);
            if (ok) {
                out_align = ss;
                out_direct = true;
                return fd;
            }
            ::close(fd);
            if (note_out) *note_out = "O_DIRECT probe failed on " + path + "; falling back to buffered IO";
        } else if (note_out) {
            *note_out = "open(O_DIRECT) failed on " + path + " (" + std::strerror(errno) + "); falling back to buffered IO";
        }
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    out_align = 1;
    out_direct = false;
    return fd;
}

void UringBatchReader::init(BatchIoEngine engine, uint32_t qd_per_worker, int num_workers,
                            uint32_t default_align) {
    shutdown();
    qd_ = std::clamp<uint32_t>(qd_per_worker, 1u, 256u);
    num_workers_ = std::clamp(num_workers, 1, 16);
    default_align_ = (default_align >= 512u && (default_align & (default_align - 1u)) == 0) ? default_align : 4096u;

    auto new_pool = std::make_unique<WorkerPool>();
    new_pool->n_workers = num_workers_;
    new_pool->qd = qd_;
    new_pool->default_align = default_align_;

#if defined(URING_BATCH_READER_HAS_IO_URING)
    if (engine == BatchIoEngine::kAuto || engine == BatchIoEngine::kUring) {
        new_pool->rings.resize(size_t(num_workers_));
        bool all_ok = true;
        int last_err = 0;
        for (int i = 0; i < num_workers_; ++i) {
            if (!new_pool->rings[size_t(i)].init(qd_, 16384u, &last_err)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            new_pool->use_uring = true;
            active_engine_ = BatchIoEngine::kUring;
        } else {
            new_pool->rings.clear();
            new_pool->use_uring = false;
            active_engine_ = BatchIoEngine::kPread;
            std::fprintf(stderr, "[uring_batch_reader] io_uring unavailable (%s); falling back to pread\n",
                         std::strerror(last_err));
        }
    } else {
        new_pool->use_uring = false;
        active_engine_ = BatchIoEngine::kPread;
    }
#else
    (void)engine;
    new_pool->use_uring = false;
    active_engine_ = BatchIoEngine::kPread;
#endif

    pool_ = new_pool.release();

    // Spawn persistent worker threads (worker 0 runs on caller thread during read_batch!).
    if (num_workers_ > 1) {
        try {
            pool_->workers.reserve(size_t(num_workers_ - 1));
            for (int w = 1; w < num_workers_; ++w) {
                pool_->workers.emplace_back([this, w]() {
                    uint64_t seen = 0;
                    while (true) {
                        BatchReadReq* reqs = nullptr;
                        const uint32_t* ord = nullptr;
                        size_t n = 0;
                        bool direct = false;
                        {
                            std::unique_lock<std::mutex> lk(pool_->mu);
                            pool_->cv_start.wait(lk, [&]() { return pool_->stop || pool_->gen != seen; });
                            if (pool_->stop) return;
                            seen = pool_->gen;
                            reqs = pool_->cur_reqs;
                            ord = pool_->cur_order;
                            n = pool_->cur_n;
                            direct = pool_->cur_direct;
                        }
                        const size_t b = (n * size_t(w)) / size_t(pool_->n_workers);
                        const size_t e = (n * size_t(w + 1)) / size_t(pool_->n_workers);
                        if (b < e) {
#if defined(URING_BATCH_READER_HAS_IO_URING)
                            if (pool_->use_uring) {
                                (void)pool_->exec_uring_slice(pool_->rings[size_t(w)], reqs, ord, b, e, direct);
                            } else {
                                (void)pool_->exec_pread_slice(reqs, ord, b, e, direct);
                            }
#else
                            (void)pool_->exec_pread_slice(reqs, ord, b, e, direct);
#endif
                        }
                        {
                            std::lock_guard<std::mutex> lk(pool_->mu);
                            if (--pool_->pending == 0) pool_->cv_done.notify_one();
                        }
                    }
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
}

void UringBatchReader::shutdown() noexcept {
    if (!pool_) return;
    {
        std::lock_guard<std::mutex> lk(pool_->mu);
        pool_->stop = true;
    }
    pool_->cv_start.notify_all();
    for (auto& t : pool_->workers) {
        if (t.joinable()) t.join();
    }
    delete pool_;
    pool_ = nullptr;
    active_engine_ = BatchIoEngine::kPread;
}

size_t UringBatchReader::read_batch(BatchReadReq* reqs, size_t n, bool use_direct) {
    if (!pool_ || n == 0) return 0;
    for (size_t i = 0; i < n; ++i) reqs[i].ok = false;

    std::lock_guard<std::mutex> call_lk(pool_->call_mu);

    // Small batch fast path: 1 ring roundtrip on caller thread (zero thread wakeup overhead!).
    if (n <= qd_ || pool_->workers.empty()) {
#if defined(URING_BATCH_READER_HAS_IO_URING)
        if (pool_->use_uring) {
            return pool_->exec_uring_slice(pool_->rings[0], reqs, nullptr, 0, n, use_direct);
        }
#endif
        return pool_->exec_pread_slice(reqs, nullptr, 0, n, use_direct);
    }

    // Large batch: sort indices by file_offset for NVMe locality & fan out across worker pool.
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (reqs[a].fd != reqs[b].fd) return reqs[a].fd < reqs[b].fd;
        return reqs[a].file_offset < reqs[b].file_offset;
    });

    {
        std::lock_guard<std::mutex> lk(pool_->mu);
        pool_->cur_reqs = reqs;
        pool_->cur_order = order.data();
        pool_->cur_n = n;
        pool_->cur_direct = use_direct;
        pool_->pending = int(pool_->workers.size());
        ++pool_->gen;
    }
    pool_->cv_start.notify_all();

    const size_t e0 = n / size_t(pool_->n_workers);
    if (e0 > 0) {
#if defined(URING_BATCH_READER_HAS_IO_URING)
        if (pool_->use_uring) {
            (void)pool_->exec_uring_slice(pool_->rings[0], reqs, order.data(), 0, e0, use_direct);
        } else {
            (void)pool_->exec_pread_slice(reqs, order.data(), 0, e0, use_direct);
        }
#else
        (void)pool_->exec_pread_slice(reqs, order.data(), 0, e0, use_direct);
#endif
    }
    {
        std::unique_lock<std::mutex> lk(pool_->mu);
        pool_->cv_done.wait(lk, [&]() { return pool_->pending == 0; });
    }
    size_t fails = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!reqs[i].ok) ++fails;
    }
    return fails;
}

void UringBatchReader::register_files(const int* fds, size_t n) {
    if (!pool_ || !fds || n == 0) return;
    std::lock_guard<std::mutex> call_lk(pool_->call_mu);
#if defined(URING_BATCH_READER_HAS_IO_URING)
    if (pool_->use_uring) {
        for (auto& r : pool_->rings) r.register_files(fds, n);
    }
#endif
}

bool UringBatchReader::using_fixed_buffers() const noexcept {
#if defined(URING_BATCH_READER_HAS_IO_URING)
    if (pool_ && pool_->use_uring && !pool_->rings.empty()) {
        return pool_->rings[0].has_fixed_buf;
    }
#endif
    return false;
}

bool UringBatchReader::using_fixed_files() const noexcept {
#if defined(URING_BATCH_READER_HAS_IO_URING)
    if (pool_ && pool_->use_uring && !pool_->rings.empty()) {
        return pool_->rings[0].has_fixed_files;
    }
#endif
    return false;
}

BatchIoStats UringBatchReader::stats() const noexcept {
    BatchIoStats st{};
    if (!pool_) return st;
    st.reads = pool_->reads.load(std::memory_order_relaxed);
    st.bytes = pool_->bytes.load(std::memory_order_relaxed);
    st.errors = pool_->errors.load(std::memory_order_relaxed);
    st.fallback_preads = pool_->fallback_preads.load(std::memory_order_relaxed);
    st.coalesced_reqs = pool_->coalesced_reqs.load(std::memory_order_relaxed);
    st.fixed_buf_reads = pool_->fixed_buf_reads.load(std::memory_order_relaxed);
    st.fixed_file_reads = pool_->fixed_file_reads.load(std::memory_order_relaxed);
    return st;
}

}  // namespace g2m
