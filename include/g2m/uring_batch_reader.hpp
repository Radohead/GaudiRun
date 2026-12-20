// Layer 2 model-agnostic zero-dependency Linux io_uring batch reader with O_DIRECT bounce pool
// and automatic graceful fallback to pread() when io_uring or O_DIRECT is unavailable.
// ZERO liburing dependency, ZERO model-specific symbols, ZERO MADV_HUGEPAGE, ZERO env vars.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace g2m {

enum class BatchIoEngine : uint8_t {
    kAuto = 0,
    kUring = 1,
    kPread = 2,
};

enum class DirectIoMode : uint8_t {
    kAuto = 0,
    kOn = 1,
    kOff = 2,
};

const char* batch_io_engine_name(BatchIoEngine e) noexcept;
bool parse_batch_io_engine(const std::string& s, BatchIoEngine& out) noexcept;
bool parse_direct_io_mode(const std::string& s, DirectIoMode& out) noexcept;

struct BatchReadReq {
    int fd = -1;
    uint64_t file_offset = 0;
    uint32_t len = 0;
    uint8_t* dst = nullptr;
    uint32_t align = 0;  // 0 = use reader default alignment (512 or 4096 when O_DIRECT, 1 when buffered)
    bool ok = false;
};

struct BatchIoStats {
    uint64_t reads = 0;
    uint64_t bytes = 0;
    uint64_t errors = 0;
    uint64_t fallback_preads = 0;
    uint64_t coalesced_reqs = 0;
    uint64_t fixed_buf_reads = 0;
    uint64_t fixed_file_reads = 0;
};

class UringBatchReader {
   public:
    UringBatchReader() = default;
    ~UringBatchReader() noexcept;
    UringBatchReader(const UringBatchReader&) = delete;
    UringBatchReader& operator=(const UringBatchReader&) = delete;

    // Initializes persistent IO workers (for large batches) and probes io_uring availability.
    // `qd_per_worker` is clamped to [1, 256].
    void init(BatchIoEngine engine, uint32_t qd_per_worker = 64, int num_workers = 4,
              uint32_t default_align = 512);
    void shutdown() noexcept;

    // Probes and returns the best read-only fd alignment for `path` (opens O_RDONLY | O_DIRECT if allowed).
    // Sets `out_direct` to true iff O_DIRECT succeeded and passed a 1-block probe read.
    // On tmpfs / unsupported FS (EINVAL), automatically falls back to buffered O_RDONLY.
    static int open_read_fd(const std::string& path, DirectIoMode mode, bool prefer_direct_auto,
                            uint32_t& out_align, bool& out_direct, std::string* note_out = nullptr);

    // Executes `n` independent reads concurrently.
    // - Small batches (n <= qd): caller thread submits & reaps in 1 io_uring roundtrip (ultra-low latency).
    // - Large batches (n > qd): sorts indices by file_offset and fans out across worker pool.
    // Returns number of failed reads (0 = all succeeded).
    size_t read_batch(BatchReadReq* reqs, size_t n, bool use_direct);

    bool using_uring() const noexcept { return active_engine_ == BatchIoEngine::kUring; }
    void register_files(const int* fds, size_t n);
    bool using_fixed_buffers() const noexcept;
    bool using_fixed_files() const noexcept;
    BatchIoEngine active_engine() const noexcept { return active_engine_; }
    uint32_t qd_per_worker() const noexcept { return qd_; }
    BatchIoStats stats() const noexcept;

   private:
    struct WorkerPool;

    BatchIoEngine active_engine_ = BatchIoEngine::kPread;
    uint32_t qd_ = 64;
    uint32_t default_align_ = 512;
    int num_workers_ = 4;
    WorkerPool* pool_ = nullptr;
};

}  // namespace g2m
