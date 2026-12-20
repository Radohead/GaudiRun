// L0 CPU unit tests for Layer 2 UringBatchReader (buffered, O_DIRECT, 4K-crossing, EOF tail, tmpfs fallback).
#include "g2m/uring_batch_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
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

std::vector<uint8_t> create_pattern_file(const std::string& path, size_t size) {
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        data[i] = uint8_t((i * 131u + (i >> 8) * 17u + 0x5au) & 0xffu);
    }
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    CHECK(fd >= 0);
    size_t off = 0;
    while (off < size) {
        const ssize_t w = ::write(fd, data.data() + off, size - off);
        CHECK(w > 0);
        off += size_t(w);
    }
    ::close(fd);
    return data;
}

void verify_engine_on_file(const std::string& path, const std::vector<uint8_t>& ref,
                           g2m::BatchIoEngine eng, g2m::DirectIoMode dmode, const char* label) {
    uint32_t align = 1;
    bool direct = false;
    std::string note;
    const int fd = g2m::UringBatchReader::open_read_fd(path, dmode, dmode == g2m::DirectIoMode::kAuto,
                                                       align, direct, &note);
    CHECK(fd >= 0);

    g2m::UringBatchReader reader;
    reader.init(eng, 32, 4, align > 1 ? align : 512);
    reader.register_files(&fd, 1);

    // 1. Small batch including offset 0, unaligned offsets, 4K-crossing 264B rows, and exact EOF tail!
    const size_t fsz = ref.size();
    std::vector<std::pair<uint64_t, uint32_t>> cases = {
        {0, 264},
        {264, 264},
        {4096 - 100, 264},     // crosses 4K boundary!
        {4096 * 3 - 8, 264},   // crosses 4K boundary near end of scale!
        {fsz - 264, 264},      // exact EOF tail!
        {fsz - 13, 13},        // tiny unaligned EOF tail!
    };
    std::vector<std::vector<uint8_t>> outs(cases.size());
    std::vector<g2m::BatchReadReq> reqs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        outs[i].assign(cases[i].second, 0xee);
        reqs[i] = g2m::BatchReadReq{fd, cases[i].first, cases[i].second, outs[i].data(), align, false};
    }
    const size_t fails1 = reader.read_batch(reqs.data(), reqs.size(), direct);
    CHECK(fails1 == 0);
    for (size_t i = 0; i < cases.size(); ++i) {
        CHECK(reqs[i].ok);
        CHECK(std::memcmp(outs[i].data(), ref.data() + cases[i].first, cases[i].second) == 0);
    }

    // 2. Large multi-thousand batch (hits worker pool + offset sort!)
    constexpr size_t kLarge = 2048;
    std::vector<uint8_t> big_out(kLarge * 264, 0xdd);
    std::vector<g2m::BatchReadReq> big_reqs(kLarge);
    const size_t max_off = fsz - 264;
    for (size_t i = 0; i < kLarge; ++i) {
        const uint64_t off = splitmix64(0x7777ull + i) % (max_off + 1);
        big_reqs[i] = g2m::BatchReadReq{fd, off, 264, big_out.data() + i * 264, align, false};
    }
    const size_t fails2 = reader.read_batch(big_reqs.data(), kLarge, direct);
    CHECK(fails2 == 0);
    for (size_t i = 0; i < kLarge; ++i) {
        CHECK(big_reqs[i].ok);
        CHECK(std::memcmp(big_out.data() + i * 264, ref.data() + big_reqs[i].file_offset, 264) == 0);
    }

    const auto st = reader.stats();
    std::printf("[PASS] %-30s engine=%-5s direct=%d align=%4u fbuf=%d ffile=%d coal=%llu reads=%llu errors=%llu note=%s\n",
                label, g2m::batch_io_engine_name(reader.active_engine()), int(direct), align,
                int(reader.using_fixed_buffers()), int(reader.using_fixed_files()),
                static_cast<unsigned long long>(st.coalesced_reqs),
                static_cast<unsigned long long>(st.reads), static_cast<unsigned long long>(st.errors),
                note.empty() ? "-" : note.c_str());
    ::close(fd);
}

void test_coalescing_same_sector_and_adjacent() {
    const std::string p = "/tmp/g2m_test_uring_coal_" + std::to_string(::getpid()) + ".bin";
    const size_t kSize = (1u << 20) + 123;
    const auto ref = create_pattern_file(p, kSize);
    uint32_t align = 1;
    bool direct = false;
    const int fd = g2m::UringBatchReader::open_read_fd(p, g2m::DirectIoMode::kOn, true, align, direct);
    CHECK(fd >= 0);
    g2m::UringBatchReader reader;
    reader.init(g2m::BatchIoEngine::kUring, 32, 4, align > 1 ? align : 512);
    reader.register_files(&fd, 1);

    constexpr size_t kCount = 256;
    std::vector<uint8_t> out(kCount * 264, 0xaa);
    std::vector<g2m::BatchReadReq> reqs(kCount);
    // Deliberately reverse-order contiguous 264B rows (+ EOF tail) to verify sort + coalescing!
    for (size_t i = 0; i < kCount; ++i) {
        const size_t idx = kCount - 1 - i;
        const uint64_t off = (i == 0) ? (kSize - 264) : (uint64_t(idx) * 264ull);
        reqs[i] = g2m::BatchReadReq{fd, off, 264, out.data() + i * 264, align, false};
    }
    const size_t fails = reader.read_batch(reqs.data(), kCount, direct);
    CHECK(fails == 0);
    for (size_t i = 0; i < kCount; ++i) {
        CHECK(reqs[i].ok);
        CHECK(std::memcmp(out.data() + i * 264, ref.data() + reqs[i].file_offset, 264) == 0);
    }
    const auto st = reader.stats();
    std::printf("[PASS] test_coalescing_same_sector  direct=%d align=%u fbuf=%d ffile=%d coal=%llu fbuf_reads=%llu ffile_reads=%llu errors=%llu\n",
                int(direct), align, int(reader.using_fixed_buffers()), int(reader.using_fixed_files()),
                static_cast<unsigned long long>(st.coalesced_reqs),
                static_cast<unsigned long long>(st.fixed_buf_reads),
                static_cast<unsigned long long>(st.fixed_file_reads),
                static_cast<unsigned long long>(st.errors));
    if (direct) CHECK(st.coalesced_reqs > 100);
    CHECK(st.errors == 0);
    ::close(fd);
    ::unlink(p.c_str());
}

}  // namespace

int main() {
    // Test on /tmp (ext4/overlay or tmpfs) and explicitly verify /dev/shm (tmpfs) fallback!
    const std::string p_tmp = "/tmp/g2m_test_uring_" + std::to_string(::getpid()) + ".bin";
    const size_t kTestSize = (2u << 20) + 123;  // intentionally unaligned EOF!
    const auto ref = create_pattern_file(p_tmp, kTestSize);

    verify_engine_on_file(p_tmp, ref, g2m::BatchIoEngine::kUring, g2m::DirectIoMode::kOff, "tmp_uring_buf");
    verify_engine_on_file(p_tmp, ref, g2m::BatchIoEngine::kUring, g2m::DirectIoMode::kAuto, "tmp_uring_direct_auto");
    verify_engine_on_file(p_tmp, ref, g2m::BatchIoEngine::kPread, g2m::DirectIoMode::kOff, "tmp_pread_buf");
    verify_engine_on_file(p_tmp, ref, g2m::BatchIoEngine::kPread, g2m::DirectIoMode::kAuto, "tmp_pread_direct_auto");
    ::unlink(p_tmp.c_str());

    // tmpfs fallback test on /dev/shm
    const std::string p_shm = "/dev/shm/g2m_test_uring_" + std::to_string(::getpid()) + ".bin";
    const auto ref_shm = create_pattern_file(p_shm, (1u << 20) + 77);
    verify_engine_on_file(p_shm, ref_shm, g2m::BatchIoEngine::kUring, g2m::DirectIoMode::kAuto, "shm_tmpfs_fallback");
    ::unlink(p_shm.c_str());

    test_coalescing_same_sector_and_adjacent();

    std::printf("[ALL PASS] test_uring_batch_reader\n");
    return 0;
}
