#include "g2m/prefix_radix_cache.hpp"
#include "g2m/unified_prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_set>

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace g2m {

namespace {

inline uint64_t align4k(uint64_t v) noexcept {
    return (v + 4095ull) & ~4095ull;
}

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

constexpr uint64_t kBlockFileMagic = 0x47324D5046584231ull;  // "G2MPFXB1"
constexpr uint64_t kCkptFileMagic  = 0x47324D5046584331ull;  // "G2MPFXC1"
constexpr uint32_t kDiskFormatVersion = 2u;
constexpr uint32_t kBlockFlagHasVl  = 1u;
constexpr uint32_t kCkptFlagFull40L = 1u;
constexpr uint32_t kCkptFlagHasVl   = 2u;

struct BlockFileHeader {
    uint64_t magic = kBlockFileMagic;
    uint32_t version = kDiskFormatVersion;
    uint32_t header_crc32 = 0;         // IEEE 802.3 CRC32 over header with header_crc32=0
    uint64_t layout_hash = 0;
    uint64_t model_fp_h1 = 0;
    uint64_t model_fp_h2 = 0;
    uint64_t key_h1 = 0;
    uint64_t key_h2 = 0;
    uint64_t mm_salt_h1 = 0;
    uint64_t mm_salt_h2 = 0;
    uint64_t payload_bytes = 0;
    uint64_t payload_checksum = 0;     // 64-bit checksum64 of raw V41-FP4 payload
    uint32_t payload_crc32 = 0;        // IEEE 802.3 CRC32 of raw V41-FP4 payload
    uint32_t flags = 0;                // bit 0 = has_vl_salt
};
static_assert(sizeof(BlockFileHeader) == 96, "BlockFileHeader v2 must be 96 bytes");

struct CkptFileHeader {
    uint64_t magic = kCkptFileMagic;
    uint32_t version = kDiskFormatVersion;
    uint32_t header_crc32 = 0;         // IEEE 802.3 CRC32 over header with header_crc32=0
    uint32_t flags = 0;                // bit 0 = full_40l, bit 1 = has_vl_salts
    uint32_t num_blocks = 0;
    uint64_t layout_hash = 0;
    uint64_t model_fp_h1 = 0;
    uint64_t model_fp_h2 = 0;
    uint64_t anchor_h1 = 0;
    uint64_t anchor_h2 = 0;
    uint64_t full_h1 = 0;
    uint64_t full_h2 = 0;
    uint64_t tail_mm_salt_h1 = 0;
    uint64_t tail_mm_salt_h2 = 0;
    int32_t prefix_len = 0;
    int32_t replay_min_pos = 0;
    uint64_t payload_bytes = 0;
    uint64_t meta_checksum = 0;        // checksum64 of tokens + block_keys + [block_mm_salts]
    uint64_t payload_checksum = 0;     // checksum64 of checkpoint payload
    uint32_t meta_crc32 = 0;           // CRC32 of mid metadata
    uint32_t payload_crc32 = 0;        // CRC32 of checkpoint payload
};
static_assert(sizeof(CkptFileHeader) == 136, "CkptFileHeader v2 must be 136 bytes");

template <typename Hdr>
uint32_t compute_header_crc32(Hdr h) noexcept {
    h.header_crc32 = 0u;
    return PrefixHash128::crc32(&h, sizeof(Hdr));
}

void fsync_dir_best_effort(const std::string& dir_path) noexcept {
    const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

struct Hash128Key {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    bool operator==(const Hash128Key& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
};

struct Hash128KeyHasher {
    size_t operator()(const Hash128Key& k) const noexcept {
        return size_t(mix64(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull)));
    }
};

bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        const ssize_t w = ::write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += size_t(w);
    }
    return true;
}

bool read_all_fd(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        const ssize_t r = ::read(fd, p + off, len - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        off += size_t(r);
    }
    return true;
}

}  // namespace

// ============================================================================
// PrefixHash128
// ============================================================================

PrefixHash128 PrefixHash128::advance(PrefixHash128 prev, const int32_t* toks, int n) noexcept {
    uint64_t a = prev.h1;
    uint64_t b = prev.h2;
    for (int i = 0; i < n; ++i) {
        const uint64_t x = uint64_t(uint32_t(toks[i])) + 0x9e3779b97f4a7c15ull;
        a = (a ^ x) * 0xbf58476d1ce4e5b9ull;
        a ^= (a >> 30);
        b = (b + (x ^ (b >> 27))) * 0x94d049bb133111ebull;
        b ^= (b >> 31);
    }
    return {a, b};
}

PrefixHash128 PrefixHash128::compute_range_mm_salt(int range_start, int n,
                                                   const std::vector<VlPrefixSpan>* vl_spans) noexcept {
    if (!vl_spans || vl_spans->empty() || n <= 0) return {0ull, 0ull};
    const int range_end = range_start + n;
    // Collect overlapping spans sorted by start_pos so caller ordering never causes false misses.
    struct Ov {
        int32_t lo;
        int32_t hi;
        const VlPrefixSpan* sp;
    };
    Ov stack_ov[16];
    std::vector<Ov> heap_ov;
    size_t count = 0;
    for (const VlPrefixSpan& sp : *vl_spans) {
        if (sp.n_tokens <= 0) continue;
        const int32_t lo = std::max<int32_t>(range_start, sp.start_pos);
        const int32_t hi = std::min<int32_t>(range_end, sp.start_pos + sp.n_tokens);
        if (lo >= hi) continue;
        if (count < 16) {
            stack_ov[count++] = {lo, hi, &sp};
        } else {
            if (heap_ov.empty()) heap_ov.assign(stack_ov, stack_ov + 16);
            heap_ov.push_back({lo, hi, &sp});
            ++count;
        }
    }
    if (count == 0) return {0ull, 0ull};
    Ov* arr = heap_ov.empty() ? stack_ov : heap_ov.data();
    if (count > 1) {
        std::sort(arr, arr + count, [](const Ov& x, const Ov& y) {
            if (x.lo != y.lo) return x.lo < y.lo;
            return x.hi < y.hi;
        });
    }
    uint64_t a = 0x564c4d4d53414c54ull;  // "VLMMSALT"
    uint64_t b = 0xd1b54a32d192ed03ull ^ uint64_t(count);
    auto mix = [&](uint64_t v) noexcept {
        const uint64_t x = v + 0x9e3779b97f4a7c15ull;
        a = (a ^ x) * 0xbf58476d1ce4e5b9ull;
        a ^= (a >> 30);
        b = (b + (x ^ (b >> 27))) * 0x94d049bb133111ebull;
        b ^= (b >> 31);
    };
    for (size_t i = 0; i < count; ++i) {
        const VlPrefixSpan& sp = *arr[i].sp;
        const uint64_t rel_in_rng = uint64_t(uint32_t(arr[i].lo - range_start));
        const uint64_t rel_in_img = uint64_t(uint32_t(arr[i].lo - sp.start_pos));
        const uint64_t ov_len     = uint64_t(uint32_t(arr[i].hi - arr[i].lo));
        const uint64_t tot_len    = uint64_t(uint32_t(sp.n_tokens));
        mix((rel_in_rng << 32) | rel_in_img);
        mix((ov_len << 32) | tot_len);
        for (int w = 0; w < 4; ++w) {
            uint64_t word = 0;
            std::memcpy(&word, sp.sha256.data() + size_t(w) * 8u, 8u);
            mix(word);
        }
    }
    if (a == 0ull && b == 0ull) a = 1ull;  // non-zero guarantees distinction from pure-text {0,0}
    return {a, b};
}

PrefixHash128 PrefixHash128::advance_with_salt(PrefixHash128 prev, const int32_t* toks, int n,
                                               PrefixHash128 mm_salt) noexcept {
    PrefixHash128 h = advance(prev, toks, n);
    if (mm_salt.h1 == 0ull && mm_salt.h2 == 0ull) return h;
    uint64_t a = h.h1;
    uint64_t b = h.h2;
    auto mix = [&](uint64_t v) noexcept {
        const uint64_t x = v + 0x9e3779b97f4a7c15ull;
        a = (a ^ x) * 0xbf58476d1ce4e5b9ull;
        a ^= (a >> 30);
        b = (b + (x ^ (b >> 27))) * 0x94d049bb133111ebull;
        b ^= (b >> 31);
    };
    mix(0x564c424c4b53414cull);  // "VLBLKSAL"
    mix(mm_salt.h1);
    mix(mm_salt.h2);
    return {a, b};
}

PrefixHash128 PrefixHash128::advance_range(PrefixHash128 prev, const int32_t* toks, int range_start, int n,
                                           const std::vector<VlPrefixSpan>* vl_spans) noexcept {
    if (!vl_spans || vl_spans->empty()) return advance(prev, toks, n);
    const PrefixHash128 salt = compute_range_mm_salt(range_start, n, vl_spans);
    return advance_with_salt(prev, toks, n, salt);
}

uint32_t PrefixHash128::crc32(const void* data, size_t bytes) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < bytes; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

uint64_t PrefixHash128::checksum64(const void* data, size_t bytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    constexpr uint64_t kP1 = 0x9e3779b185ebca87ull;
    constexpr uint64_t kP2 = 0xc2b2ae3d27d4eb4full;
    constexpr uint64_t kP3 = 0x165667b19e3779f9ull;
    constexpr uint64_t kP4 = 0x85ebca77c2b2ae63ull;
    uint64_t h0 = 0xcbf29ce484222325ull ^ uint64_t(bytes);
    uint64_t h1 = h0 ^ kP1;
    uint64_t h2 = h0 ^ kP2;
    uint64_t h3 = h0 ^ kP3;
    auto rotl64 = [](uint64_t x, int r) noexcept -> uint64_t {
        return (x << r) | (x >> (64 - r));
    };
    size_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, p + i, 8);
        std::memcpy(&v1, p + i + 8, 8);
        std::memcpy(&v2, p + i + 16, 8);
        std::memcpy(&v3, p + i + 24, 8);
        h0 = rotl64(h0 ^ (v0 * kP2), 31) * kP1;
        h1 = rotl64(h1 ^ (v1 * kP3), 31) * kP2;
        h2 = rotl64(h2 ^ (v2 * kP4), 31) * kP3;
        h3 = rotl64(h3 ^ (v3 * kP1), 31) * kP4;
    }
    uint64_t h = mix64(h0) ^ rotl64(mix64(h1), 17) ^ rotl64(mix64(h2), 33) ^ rotl64(mix64(h3), 49);
    for (; i + 8 <= bytes; i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        h = rotl64(h ^ (v * kP2), 27) * kP1 + kP4;
    }
    if (i < bytes) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, bytes - i);
        h = rotl64(h ^ (tail * kP3), 23) * kP2 + kP1;
    }
    return mix64(h ^ uint64_t(bytes));
}

std::string PrefixHash128::hex() const {
    char buf[34];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

void PrefixHash128::to_be16(uint8_t out[16]) const noexcept {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<uint8_t>((h1 >> (56 - i * 8)) & 0xFFu);
        out[8 + i] = static_cast<uint8_t>((h2 >> (56 - i * 8)) & 0xFFu);
    }
}

std::string PrefixHash128::hex32() const {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

namespace {

constexpr uint32_t kRadixSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t radix_rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint64_t radix_load_be64(const uint8_t* p) noexcept {
    return (uint64_t(p[0]) << 56) | (uint64_t(p[1]) << 48) |
           (uint64_t(p[2]) << 40) | (uint64_t(p[3]) << 32) |
           (uint64_t(p[4]) << 24) | (uint64_t(p[5]) << 16) |
           (uint64_t(p[6]) << 8) | uint64_t(p[7]);
}

void radix_sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) |
               uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = radix_rotr32(w[i - 15], 7) ^ radix_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = radix_rotr32(w[i - 2], 17) ^ radix_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = radix_rotr32(e, 6) ^ radix_rotr32(e, 11) ^ radix_rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kRadixSha256K[i] + w[i];
        const uint32_t S0 = radix_rotr32(a, 2) ^ radix_rotr32(a, 13) ^ radix_rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

inline size_t next_pow2_clamped_radix(size_t v, size_t lo, size_t hi) noexcept {
    size_t p = lo;
    while (p < v && p < hi) {
        if (p > (hi >> 1)) return hi;
        p <<= 1;
    }
    return std::clamp(p, lo, hi);
}

}  // namespace

void radix_sha256(const void* data, size_t len, uint8_t out[32]) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64u <= len) {
        radix_sha256_transform(state, p + off);
        off += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0u && p != nullptr) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem < 56u) ? 1u : 2u;
    const uint64_t bit_len = uint64_t(len) * 8ull;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + size_t(i)] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    radix_sha256_transform(state, tail);
    if (pad_blocks == 2u) radix_sha256_transform(state, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
}

std::string encode_base64_standard(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    if (len == 0u) return out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i + 3u <= len) {
        const uint32_t v = (uint32_t(data[i]) << 16) |
                           (uint32_t(data[i + 1u]) << 8) |
                           uint32_t(data[i + 2u]);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6) & 0x3Fu]);
        out.push_back(kTbl[v & 0x3Fu]);
        i += 3u;
    }
    const size_t rem = len - i;
    if (rem == 1u) {
        const uint32_t v = uint32_t(data[i]) << 16;
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1u]) << 8);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

bool decode_base64_standard(std::string_view input, std::vector<uint8_t>& out) {
    constexpr size_t kMaxB64Len = 2u * 1024u * 1024u;
    out.clear();
    if (input.size() > kMaxB64Len) return false;
    std::vector<uint8_t> cleaned;
    cleaned.reserve(input.size());
    for (char ch : input) {
        const unsigned char b = static_cast<unsigned char>(ch);
        if (b == ' ' || b == '\t' || b == '\r' || b == '\n') continue;
        cleaned.push_back(b);
    }
    if ((cleaned.size() % 4u) != 0u) return false;
    auto val = [](uint8_t b) noexcept -> int {
        if (b >= 'A' && b <= 'Z') return int(b - 'A');
        if (b >= 'a' && b <= 'z') return int(b - 'a' + 26);
        if (b >= '0' && b <= '9') return int(b - '0' + 52);
        if (b == '+') return 62;
        if (b == '/') return 63;
        return -1;
    };
    out.reserve((cleaned.size() / 4u) * 3u);
    for (size_t i = 0; i < cleaned.size(); i += 4u) {
        const int a = val(cleaned[i]);
        const int b = val(cleaned[i + 1u]);
        if (a < 0 || b < 0) return false;
        out.push_back(static_cast<uint8_t>((a << 2) | (b >> 4)));
        if (cleaned[i + 2u] != '=') {
            const int c = val(cleaned[i + 2u]);
            if (c < 0) return false;
            out.push_back(static_cast<uint8_t>(((b & 0x0F) << 4) | (c >> 2)));
            if (cleaned[i + 3u] != '=') {
                const int d = val(cleaned[i + 3u]);
                if (d < 0) return false;
                out.push_back(static_cast<uint8_t>(((c & 0x03) << 6) | d));
            }
        } else if (cleaned[i + 3u] != '=') {
            return false;
        }
    }
    return true;
}

bool sanitize_radix_tenant_namespace(std::string_view raw, std::string& out) {
    out.clear();
    if (raw.empty() || raw.size() > 128u) return false;
    out.reserve(raw.size());
    for (char ch : raw) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool ok = (c >= 'A' && c <= 'Z') ||
                        (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == ':' || c == '-';
        if (!ok) {
            out.clear();
            return false;
        }
        out.push_back(ch);
    }
    return !out.empty();
}

namespace {

PrefixHash128 apply_radix_tenant_domain_tagged(PrefixHash128 key,
                                               std::string_view sanitized_tenant,
                                               const char* tag,
                                               size_t tag_len) noexcept {
    if (sanitized_tenant.empty()) return key;
    const size_t cap = tag_len + 1u + 128u + 1u + 16u;
    uint8_t buf[cap];
    const size_t tlen = std::min<size_t>(sanitized_tenant.size(), 128u);
    size_t pos = 0u;
    std::memcpy(buf + pos, tag, tag_len);
    pos += tag_len;
    buf[pos++] = 0u;
    std::memcpy(buf + pos, sanitized_tenant.data(), tlen);
    pos += tlen;
    buf[pos++] = 0u;
    key.to_be16(buf + pos);
    pos += 16u;
    uint8_t digest[32]{};
    radix_sha256(buf, pos, digest);
    return {radix_load_be64(digest), radix_load_be64(digest + 8)};
}

}  // namespace

PrefixHash128 apply_radix_tenant_domain(PrefixHash128 key, std::string_view sanitized_tenant) noexcept {
    static constexpr char kTag[] = "g2m_radix_tenant_v1";
    return apply_radix_tenant_domain_tagged(key, sanitized_tenant, kTag, sizeof(kTag) - 1u);
}

PrefixHash128 apply_radix_tenant_domain_v2(PrefixHash128 key, std::string_view sanitized_tenant) noexcept {
    static constexpr char kTag[] = "g2m_radix_tenant_v2";
    return apply_radix_tenant_domain_tagged(key, sanitized_tenant, kTag, sizeof(kTag) - 1u);
}

bool etag_matches_if_none_match(std::string_view if_none_match, uint64_t epoch) noexcept {
    if (if_none_match.empty()) return false;
    char quoted[32];
    const int n = std::snprintf(quoted, sizeof(quoted), "\"%llu\"", static_cast<unsigned long long>(epoch));
    if (n <= 0 || size_t(n) >= sizeof(quoted)) return false;
    const std::string_view target(quoted, size_t(n));
    size_t pos = 0;
    while (pos < if_none_match.size()) {
        while (pos < if_none_match.size() &&
               (if_none_match[pos] == ' ' || if_none_match[pos] == '\t' || if_none_match[pos] == ',')) {
            ++pos;
        }
        if (pos >= if_none_match.size()) break;
        const size_t end = if_none_match.find(',', pos);
        const size_t seg_end = (end == std::string_view::npos) ? if_none_match.size() : end;
        std::string_view tok = if_none_match.substr(pos, seg_end - pos);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok == "*") return true;
        if (tok.size() >= 2u && tok[0] == 'W' && tok[1] == '/') tok.remove_prefix(2u);
        if (tok == target) return true;
        if (end == std::string_view::npos) break;
        pos = end + 1u;
    }
    return false;
}

bool RadixBloomFilter::init(RadixBloomFilter& out, size_t num_bits, uint32_t num_hashes) {
    if (num_bits == 0u || num_bits > kRadixBloomMaxBits || num_hashes == 0u || num_hashes > kRadixBloomMaxHashes) {
        return false;
    }
    out.num_bits = num_bits;
    out.num_hashes = num_hashes;
    out.bits.assign((num_bits + 7u) / 8u, 0u);
    return true;
}

bool RadixBloomFilter::from_bytes(RadixBloomFilter& out, std::vector<uint8_t> bits, size_t num_bits, uint32_t num_hashes) {
    if (num_bits == 0u || num_bits > kRadixBloomMaxBits || num_hashes == 0u || num_hashes > kRadixBloomMaxHashes) {
        return false;
    }
    if (bits.size() > (kRadixBloomMaxBits / 8u) || bits.size() * 8u < num_bits) return false;
    out.bits = std::move(bits);
    out.num_bits = num_bits;
    out.num_hashes = num_hashes;
    return true;
}

void RadixBloomFilter::hash_pair(PrefixHash128 key, uint64_t& h1, uint64_t& h2) noexcept {
    uint8_t kbe[16]{};
    key.to_be16(kbe);
    uint8_t digest[32]{};
    radix_sha256(kbe, sizeof(kbe), digest);
    h1 = radix_load_be64(digest);
    h2 = radix_load_be64(digest + 8) | 1ull;
}

void RadixBloomFilter::insert(PrefixHash128 key) noexcept {
    if (num_bits == 0u || bits.empty()) return;
    uint64_t h1 = 0, h2 = 0;
    hash_pair(key, h1, h2);
    const uint64_t m = uint64_t(num_bits);
    for (uint64_t i = 0; i < uint64_t(num_hashes); ++i) {
        const size_t bit = size_t((h1 + i * h2) % m);
        bits[bit / 8u] |= static_cast<uint8_t>(1u << (bit % 8u));
    }
}

bool RadixBloomFilter::contains(PrefixHash128 key) const noexcept {
    if (num_bits == 0u || bits.empty()) return false;
    uint64_t h1 = 0, h2 = 0;
    hash_pair(key, h1, h2);
    const uint64_t m = uint64_t(num_bits);
    for (uint64_t i = 0; i < uint64_t(num_hashes); ++i) {
        const size_t bit = size_t((h1 + i * h2) % m);
        if ((bits[bit / 8u] & static_cast<uint8_t>(1u << (bit % 8u))) == 0u) return false;
    }
    return true;
}

std::string RadixBloomFilter::bits_base64() const {
    return encode_base64_standard(bits.data(), bits.size());
}

// ============================================================================
// PrefixKvLayout
// ============================================================================

PrefixKvLayout PrefixKvLayout::make(bool compact_cmp, bool compact_idx, bool compact_win,
                                    bool prefix_compact_swa, bool host_offload) {
    PrefixKvLayout l;
    l.compact_cmp = compact_cmp;
    l.compact_idx = compact_idx;
    l.compact_win = compact_win;
    l.prefix_compact_swa = prefix_compact_swa;
    l.host_offload = host_offload;

    l.cmp_row_bytes = compact_cmp ? 256ull : uint64_t(kHeadDim) * 2ull;
    l.cmp_sc_row_bytes = compact_cmp ? 32ull : 0ull;
    l.idx_row_bytes = compact_idx ? 64ull : uint64_t(kIdxDim) * 2ull;
    l.idx_sc_row_bytes = compact_idx ? 4ull : 0ull;
    l.win_row_bytes = compact_win ? 512ull : uint64_t(kHeadDim) * 2ull;
    l.win_sc_row_bytes = compact_win ? 16ull : 0ull;
    l.mtp_win_slot_bytes = uint64_t(kWinCap) * kHeadDim * 2ull;
    l.comp_state_bytes = 3ull * 2ull * 2ull * kHeadDim * 4ull;  // 24,576 B

    l.block_bytes = l.global_slice(kBlockTokens).total_bytes;
    // Upper bound checkpoint size: full_40l + max unaligned even tail (kBlockTokens - 2 = 254 tokens)
    l.max_ckpt_bytes = l.ckpt_bytes(kBlockTokens + (kBlockTokens - 2), /*full_40l=*/true);

    // Layout hash intentionally excludes host_offload because the serialized KV format is identical!
    uint64_t h = 0x5046584C41593031ull;
    h = mix64(h ^ uint64_t(kBlockTokens));
    h = mix64(h ^ (uint64_t(kSwaActRows) << 8));
    h = mix64(h ^ (uint64_t(compact_cmp ? 1 : 0) | (uint64_t(compact_idx ? 2 : 0)) |
                   (uint64_t(compact_win ? 4 : 0)) | (uint64_t(prefix_compact_swa ? 8 : 0))));
    h = mix64(h ^ l.block_bytes);
    l.layout_hash = h;
    return l;
}

PrefixKvLayout::GlobalSliceLayout PrefixKvLayout::global_slice(int n_tokens) const {
    GlobalSliceLayout g{};
    if (n_tokens <= 0) return g;
    uint64_t off = 0;
    for (int s = 0; s < 4; ++s) {
        const int ratio = (s < 3) ? 2 : 1;
        const uint64_t rows = uint64_t((n_tokens + ratio - 1) / ratio);
        g.cmp_off[s] = off;
        g.cmp_bytes[s] = rows * cmp_row_bytes;
        off += g.cmp_bytes[s];

        g.cmp_sc_off[s] = off;
        g.cmp_sc_bytes[s] = compact_cmp ? (rows * cmp_sc_row_bytes) : 0ull;
        off += g.cmp_sc_bytes[s];

        g.idx_off[s] = off;
        g.idx_bytes[s] = rows * idx_row_bytes;
        off += g.idx_bytes[s];

        g.idx_sc_off[s] = off;
        g.idx_sc_bytes[s] = compact_idx ? (rows * idx_sc_row_bytes) : 0ull;
        off += g.idx_sc_bytes[s];
    }
    g.total_bytes = off;
    return g;
}

uint64_t PrefixKvLayout::win_bytes(int prefix_len, bool full_40l) const {
    const int n_layers = full_40l ? kNumLayers : kNumEncLayers;
    if (prefix_compact_swa) {
        const int n_act = std::min(kSwaActRows, std::max(0, prefix_len));
        return uint64_t(n_layers) * uint64_t(n_act) * uint64_t(compact_kv::kSwaRowBytes);
    }
    const uint64_t per_layer = uint64_t(kWinCap) * (win_row_bytes + (compact_win ? win_sc_row_bytes : 0ull));
    return uint64_t(n_layers) * per_layer;
}

uint64_t PrefixKvLayout::mtp_bytes(bool full_40l) const {
    return full_40l ? (uint64_t(kNumMtpLayers) * mtp_win_slot_bytes) : 0ull;
}

uint64_t PrefixKvLayout::ckpt_bytes(int prefix_len, bool full_40l) const {
    const int tail_tokens = prefix_len % kBlockTokens;
    return win_bytes(prefix_len, full_40l) +
           mtp_bytes(full_40l) +
           comp_state_bytes +
           global_slice(tail_tokens).total_bytes;
}

// ============================================================================
// Linux /proc/<pid>/stat Liveness + Start-Time Helpers (Topic 5A Peer Leases)
// ============================================================================

uint64_t peer_monotonic_ns() noexcept {
    using namespace std::chrono;
    return uint64_t(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

namespace {

bool parse_proc_stat(int32_t pid, char& out_state, uint64_t& out_start_time) noexcept {
    out_state = '\0';
    out_start_time = 0;
    if (pid <= 0) return false;
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%d/stat", int(pid));
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    char buf[1024];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    // Field 2 is (comm) which may contain spaces or ')'; locate the LAST ')'.
    const char* rp = std::strrchr(buf, ')');
    if (!rp || rp[1] != ' ' || rp[2] == '\0') return false;
    out_state = rp[2];
    const char* p = rp + 2;
    // Field 3 is `state`; field 22 is `starttime` -> advance 19 whitespace-delimited fields.
    for (int f = 3; f < 22; ++f) {
        while (*p && *p != ' ') ++p;
        while (*p == ' ') ++p;
        if (!*p) return false;
    }
    char* end = nullptr;
    const unsigned long long st = std::strtoull(p, &end, 10);
    if (end == p) return false;
    out_start_time = uint64_t(st);
    return true;
}

inline uint32_t align4_u32(uint32_t x) noexcept { return (x + 3u) & ~3u; }

bool parse_trailing_pid_token(const char* name, size_t len, int32_t& out_pid) noexcept {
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

bool is_pid_provably_dead_for_shm(int32_t pid, uint64_t expected_start_time) noexcept {
    if (pid <= 1 || pid == int32_t(::getpid())) return false;
    if (expected_start_time != 0ull) {
        return !is_pid_alive_with_start_time(pid, expected_start_time);
    }
    if (::kill(pid_t(pid), 0) == 0) return false;
    if (errno != ESRCH) return false;
    return !is_pid_alive_with_start_time(pid, 0ull);
}

std::string normalize_shm_lead_slash(const std::string& nm) {
    if (nm.empty()) return nm;
    if (nm[0] == '/') return nm;
    return "/" + nm;
}

}  // namespace

uint64_t read_proc_start_time(int32_t pid) noexcept {
    char state = '\0';
    uint64_t st = 0;
    if (!parse_proc_stat(pid, state, st)) return 0;
    return st;
}

bool is_pid_alive_with_start_time(int32_t pid, uint64_t expected_start_time) noexcept {
    char state = '\0';
    uint64_t cur_st = 0;
    if (!parse_proc_stat(pid, state, cur_st)) return false;
    if (state == 'Z' || state == 'X' || state == 'x') return false;  // dead / zombie (even before waitpid)
    if (expected_start_time != 0 && cur_st != expected_start_time) return false;
    return true;
}

// ============================================================================
// Pure-Function PrefixShmPool Budget & Slot Planning Control Law (SSOT)
// ============================================================================

namespace {

inline bool align4k_checked(uint64_t v, uint64_t& out) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (v > kMax - 4095ull) return false;
    out = (v + 4095ull) & ~4095ull;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a > kMax - b) return false;
    out = a + b;
    return true;
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a != 0ull && b > kMax / a) return false;
    out = a * b;
    return true;
}

bool compute_prefix_shm_layout(uint32_t nb, uint32_t nc, bool shm_share,
                               uint64_t block_stride, uint64_t ckpt_stride,
                               PrefixShmPlanResult& out) noexcept {
    constexpr uint64_t kMaxOffT = uint64_t(std::numeric_limits<int64_t>::max());
    uint64_t blk_data_bytes = 0ull;
    uint64_t ckpt_data_bytes = 0ull;
    if (!mul_u64_checked(uint64_t(nb), block_stride, blk_data_bytes)) return false;
    if (!mul_u64_checked(uint64_t(nc), ckpt_stride, ckpt_data_bytes)) return false;

    uint64_t bm_off = 0ull;
    uint64_t cm_off = 0ull;
    uint64_t bd_off = 0ull;
    uint64_t cd_off = 0ull;
    uint64_t tot = 0ull;
    if (shm_share) {
        uint64_t bm_bytes = 0ull;
        uint64_t cm_bytes = 0ull;
        uint64_t bm_end = 0ull;
        uint64_t cm_end = 0ull;
        if (!mul_u64_checked(uint64_t(nb), sizeof(PeerBlockMeta), bm_bytes)) return false;
        if (!mul_u64_checked(uint64_t(nc), sizeof(PeerCkptMeta), cm_bytes)) return false;
        bm_off = 4096ull;
        if (!add_u64_checked(bm_off, bm_bytes, bm_end) || !align4k_checked(bm_end, cm_off)) return false;
        if (!add_u64_checked(cm_off, cm_bytes, cm_end) || !align4k_checked(cm_end, bd_off)) return false;
        if (!add_u64_checked(bd_off, blk_data_bytes, cd_off)) return false;
        if (!add_u64_checked(cd_off, ckpt_data_bytes, tot)) return false;
    } else {
        cd_off = blk_data_bytes;
        if (!add_u64_checked(cd_off, ckpt_data_bytes, tot)) return false;
    }
    if (tot > kMaxOffT) return false;

    out.max_blocks = nb;
    out.max_ckpts = nc;
    out.block_meta_off = bm_off;
    out.ckpt_meta_off = cm_off;
    out.block_data_off = bd_off;
    out.ckpt_data_off = cd_off;
    out.total_bytes = tot;
    return true;
}

}  // namespace

PrefixShmPlanResult plan_prefix_shm_counts(const PrefixShmPlanInput& in) noexcept {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    PrefixShmPlanResult res{};
    const bool has_safe_cap = in.shm_share && (in.shm_avail_bytes > 0ull);
    const uint64_t safe_cap = has_safe_cap ? (in.shm_avail_bytes / 3ull) : kMaxU64;
    res.safe_cap_bytes = safe_cap;

    if (in.requested_budget_bytes == 0ull || in.block_bytes == 0ull) return res;

    const uint64_t peer_slots_tail = uint64_t(kPrefixPeerMaxBlockSlots) * sizeof(uint32_t);
    uint64_t ckpt_raw = 0ull;
    if (!add_u64_checked(in.max_ckpt_payload_bytes, peer_slots_tail, ckpt_raw)) return res;
    if (!align4k_checked(in.block_bytes, res.block_stride)) return res;
    if (!align4k_checked(ckpt_raw, res.ckpt_stride)) return res;

    const uint64_t eff_cap = std::min<uint64_t>(in.requested_budget_bytes, safe_cap);

    // Minimum viable budget: must fit both raw 1-block + 1-ckpt payload lower bound AND the aligned 1+1 pool layout.
    uint64_t min_payload_bytes = 0ull;
    if (!add_u64_checked(in.block_bytes, in.max_ckpt_payload_bytes, min_payload_bytes)) return res;
    if (eff_cap < min_payload_bytes) return res;

    PrefixShmPlanResult min_layout{};
    if (!compute_prefix_shm_layout(1u, 1u, in.shm_share, res.block_stride, res.ckpt_stride, min_layout)) {
        return res;
    }
    if (min_layout.total_bytes > eff_cap) return res;

    // 1) Checkpoint slot count: bounded proportional budget share (1/12 = 8.33% in true ckpt_stride units)
    //    with a small-pool multi-checkpoint working floor (<= 8 slots) and a double-buffering floor (nc >= 2
    //    whenever eff_cap >= 3 * ckpt_stride) so a single active Peer-RO read lease or in-flight async snapshot
    //    never livelocks eviction/save progress.
    const uint64_t nc_prop = (eff_cap / kPrefixShmCkptBudgetDivisor) / res.ckpt_stride;
    const uint64_t small_div = in.shm_share ? kPrefixShmSmallCkptShmDivisor : kPrefixShmSmallCkptLocalDivisor;
    const uint64_t nc_small = std::min<uint64_t>(
        uint64_t(kPrefixShmSmallCkptFloorCap), (eff_cap / small_div) / res.ckpt_stride);
    const uint64_t nc_dbl = (eff_cap / res.ckpt_stride >= kPrefixShmDoubleBufMinStrides) ? 2ull : 1ull;
    uint64_t nc_cand = std::max<uint64_t>(nc_dbl, std::max<uint64_t>(nc_prop, nc_small));
    nc_cand = std::min<uint64_t>(nc_cand, uint64_t(kPrefixShmMaxCkptsCap));

    // Never allow checkpoint slots to starve the mandatory 1 block slot inside eff_cap.
    uint64_t fixed_one_blk = res.block_stride;
    if (in.shm_share) {
        uint64_t hdr_plus_bm = 0ull;
        if (!add_u64_checked(4096ull + align4k(sizeof(PeerBlockMeta)), res.block_stride, hdr_plus_bm)) {
            return res;
        }
        fixed_one_blk = hdr_plus_bm;
    }
    uint64_t per_ckpt_tot = res.ckpt_stride;
    if (in.shm_share && !add_u64_checked(res.ckpt_stride, sizeof(PeerCkptMeta), per_ckpt_tot)) {
        return res;
    }
    const uint64_t max_nc_fit = (eff_cap > fixed_one_blk)
        ? std::max<uint64_t>(1ull, (eff_cap - fixed_one_blk) / std::max<uint64_t>(1ull, per_ckpt_tot))
        : 1ull;
    uint32_t nc = uint32_t(std::min<uint64_t>(nc_cand, max_nc_fit));
    PrefixShmPlanResult tmp{};
    while (nc > 1u &&
           (!compute_prefix_shm_layout(1u, nc, in.shm_share, res.block_stride, res.ckpt_stride, tmp) ||
            tmp.total_bytes > eff_cap)) {
        --nc;
    }

    // 2) Block slot count: fill the remaining budget strictly inside eff_cap (exact to 1 block).
    uint64_t ckpt_data_b = 0ull;
    (void)mul_u64_checked(uint64_t(nc), res.ckpt_stride, ckpt_data_b);
    uint64_t fixed_meta_b = 0ull;
    if (in.shm_share) {
        uint64_t cm_aligned = 0ull;
        (void)align4k_checked(uint64_t(nc) * sizeof(PeerCkptMeta), cm_aligned);
        fixed_meta_b = 4096ull + cm_aligned;
    }
    uint64_t reserved_b = 0ull;
    (void)add_u64_checked(ckpt_data_b, fixed_meta_b, reserved_b);
    uint64_t per_blk_tot = res.block_stride;
    if (in.shm_share && !add_u64_checked(res.block_stride, sizeof(PeerBlockMeta), per_blk_tot)) {
        return res;
    }
    const uint64_t rem_for_blks = (eff_cap > reserved_b) ? (eff_cap - reserved_b) : 0ull;
    uint32_t nb = uint32_t(std::clamp<uint64_t>(
        rem_for_blks / std::max<uint64_t>(1ull, per_blk_tot),
        1ull, uint64_t(kPrefixShmMaxBlocksCap)));
    while (nb > 1u &&
           (!compute_prefix_shm_layout(nb, nc, in.shm_share, res.block_stride, res.ckpt_stride, tmp) ||
            tmp.total_bytes > eff_cap)) {
        --nb;
    }
    while (nb < kPrefixShmMaxBlocksCap &&
           compute_prefix_shm_layout(nb + 1u, nc, in.shm_share, res.block_stride, res.ckpt_stride, tmp) &&
           tmp.total_bytes <= eff_cap) {
        ++nb;
    }

    // 3) Tiny-pool single-prefix usability floor (only when nb < 64 and strictly within safe_cap):
    //    Both local heap vectors and sparse /dev/shm pools back slots lazily while PrefixRadixDir enforces
    //    live_block_bytes + live_ckpt_bytes <= effective_budget_bytes; on tiny ~12..20 MiB pools where
    //    double-buffering (nc=2) reduces nb below 64 (16K prefix), allow up to min(nb_single_pfx, 64)
    //    as long as total_bytes stays <= safe_cap (never weakening tight /dev/shm SIGBUS protection).
    if (nb < kPrefixShmMinSinglePrefixBlocks && eff_cap > res.ckpt_stride) {
        const uint64_t single_pfx_avail = eff_cap - res.ckpt_stride;
        const uint64_t nb_single_pfx = single_pfx_avail / std::max<uint64_t>(1ull, per_blk_tot);
        const uint32_t floor_nb = uint32_t(std::min<uint64_t>(
            nb_single_pfx, uint64_t(kPrefixShmMinSinglePrefixBlocks)));
        if (floor_nb > nb &&
            compute_prefix_shm_layout(floor_nb, nc, in.shm_share, res.block_stride, res.ckpt_stride, tmp) &&
            (!has_safe_cap || tmp.total_bytes <= safe_cap)) {
            nb = floor_nb;
        }
    }

    if (!compute_prefix_shm_layout(nb, nc, in.shm_share, res.block_stride, res.ckpt_stride, res)) {
        PrefixShmPlanResult fail{};
        fail.safe_cap_bytes = safe_cap;
        return fail;
    }
    if (has_safe_cap && res.total_bytes > safe_cap) {
        PrefixShmPlanResult fail{};
        fail.safe_cap_bytes = safe_cap;
        return fail;
    }

    // 4) Truthful effective_budget_bytes:
    //    - When /dev/shm safe_cap shrinks the request, clamp to min(eff_cap, slot_cap_b) <= safe_cap.
    //    - Otherwise preserve requested_budget_bytes (up to the hard ABI payload ceiling) so ample-shm
    //      servers do not emit spurious auto-cap warnings due to 0.7% 4K alignment padding.
    uint64_t slot_cap_b = kMaxU64;
    {
        uint64_t blk_pay = 0ull, ckpt_pay = 0ull, sum_pay = 0ull;
        if (mul_u64_checked(uint64_t(nb), in.block_bytes, blk_pay) &&
            mul_u64_checked(uint64_t(nc), in.max_ckpt_payload_bytes, ckpt_pay) &&
            add_u64_checked(blk_pay, ckpt_pay, sum_pay)) {
            slot_cap_b = sum_pay;
        }
    }
    uint64_t max_abi_payload = kMaxU64;
    {
        uint64_t max_blk_pay = 0ull, max_ckpt_pay = 0ull, sum_pay = 0ull;
        if (mul_u64_checked(uint64_t(kPrefixShmMaxBlocksCap), in.block_bytes, max_blk_pay) &&
            mul_u64_checked(uint64_t(kPrefixShmMaxCkptsCap), in.max_ckpt_payload_bytes, max_ckpt_pay) &&
            add_u64_checked(max_blk_pay, max_ckpt_pay, sum_pay)) {
            max_abi_payload = sum_pay;
        }
    }
    const bool safe_cap_binding = has_safe_cap && (safe_cap < in.requested_budget_bytes);
    res.effective_budget_bytes = safe_cap_binding
        ? std::min<uint64_t>(eff_cap, slot_cap_b)
        : std::min<uint64_t>(eff_cap, max_abi_payload);
    res.viable = (res.max_blocks > 0u && res.max_ckpts > 0u && res.effective_budget_bytes > 0ull);
    return res;
}

// ============================================================================
// PrefixShmPool
// ============================================================================

PrefixShmPool::PrefixShmPool() = default;

PrefixShmPool::~PrefixShmPool() {
    detach();
}

uint64_t PrefixShmPool::query_shm_avail_bytes() {
    struct statvfs sv{};
    if (::statvfs("/dev/shm", &sv) != 0) return 0ull;
    return uint64_t(sv.f_bavail) * uint64_t(sv.f_frsize);
}

PrefixShmPool::Config PrefixShmPool::plan_pool(const PrefixKvLayout& layout,
                                               uint64_t requested_budget_bytes,
                                               bool shm_share,
                                               const std::string& shm_name,
                                               uint64_t& effective_budget_bytes,
                                               uint64_t shm_avail_override) {
    Config cfg{};
    cfg.shm_name = shm_name;
    cfg.shm_share = shm_share;
    cfg.layout_hash = layout.layout_hash;
    cfg.block_bytes = layout.block_bytes;
    cfg.max_ckpt_payload_bytes = layout.max_ckpt_bytes;
    effective_budget_bytes = 0ull;
    if (requested_budget_bytes == 0ull) return cfg;

    const uint64_t shm_avail = shm_share
        ? ((shm_avail_override > 0ull) ? shm_avail_override : query_shm_avail_bytes())
        : 0ull;
    const PrefixShmPlanInput in{
        layout.block_bytes,
        layout.max_ckpt_bytes,
        requested_budget_bytes,
        shm_share,
        shm_avail,
    };
    const PrefixShmPlanResult plan = plan_prefix_shm_counts(in);
    if (!plan.viable) return cfg;

    cfg.block_stride = plan.block_stride;
    cfg.ckpt_stride = plan.ckpt_stride;
    cfg.max_blocks = plan.max_blocks;
    cfg.max_ckpts = plan.max_ckpts;
    cfg.block_meta_off = plan.block_meta_off;
    cfg.ckpt_meta_off = plan.ckpt_meta_off;
    cfg.block_data_off = plan.block_data_off;
    cfg.ckpt_data_off = plan.ckpt_data_off;
    cfg.total_bytes = plan.total_bytes;
    effective_budget_bytes = plan.effective_budget_bytes;
    return cfg;
}

PrefixShmPool::ShmOrphanCleanupResult PrefixShmPool::cleanup_dead_shm_orphans(
    const std::string& prefix, const std::string& skip_shm_name) noexcept {
    ShmOrphanCleanupResult res{};
    if (prefix.empty()) return res;

    const uid_t my_uid = ::getuid();
    const int32_t my_pid = int32_t(::getpid());
    const std::string skip_norm = normalize_shm_lead_slash(skip_shm_name);
    const std::string skip_lease = skip_norm.empty() ? std::string() : lease_shm_name(skip_norm);

    std::vector<std::string> base_names;
    std::vector<std::string> lease_names;
    DIR* dir = ::opendir("/dev/shm");
    if (!dir) return res;
    while (struct dirent* ent = ::readdir(dir)) {
        const char* fn = ent->d_name;
        const size_t flen = std::strlen(fn);
        if (flen <= prefix.size() || std::strncmp(fn, prefix.c_str(), prefix.size()) != 0) continue;
        if (flen >= 6u && std::strcmp(fn + flen - 6u, "_lease") == 0) {
            lease_names.emplace_back(fn, flen);
        } else {
            base_names.emplace_back(fn, flen);
        }
    }
    ::closedir(dir);

    auto try_unlink_regular = [&](const std::string& fn, const struct stat& st) noexcept {
        const std::string shm_nm = "/" + fn;
        if (::shm_unlink(shm_nm.c_str()) == 0) {
            ++res.unlinked_files;
            res.freed_bytes += (st.st_blocks > 0) ? (uint64_t(st.st_blocks) * 512ull) : 0ull;
            res.logical_bytes += (st.st_size > 0) ? uint64_t(st.st_size) : 0ull;
        }
    };

    // Phase 1: sweep base segments; whenever a dead-owner base segment is unlinked, also unlink its _lease companion.
    for (const auto& fn : base_names) {
        const std::string shm_nm = "/" + fn;
        if (!skip_norm.empty() && shm_nm == skip_norm) continue;
        const std::string full_path = "/dev/shm/" + fn;
        struct stat st{};
        if (::lstat(full_path.c_str(), &st) != 0) continue;
        if (!S_ISREG(st.st_mode) || st.st_uid != my_uid) continue;

        int32_t fn_pid = 0;
        const bool has_fn_pid = parse_trailing_pid_token(fn.c_str(), fn.size(), fn_pid);
        if (has_fn_pid && fn_pid == my_pid) continue;

        bool has_valid_hdr = false;
        int32_t hdr_pid = 0;
        uint32_t hdr_uid = 0;
        uint64_t hdr_start = 0;
        if (st.st_size >= off_t(sizeof(PrefixPeerHeader))) {
            const int fd = ::open(full_path.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd >= 0) {
                struct stat fst{};
                PrefixPeerHeader hdr{};
                if (::fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) && fst.st_uid == my_uid &&
                    ::pread(fd, &hdr, sizeof(hdr), 0) == ssize_t(sizeof(hdr)) &&
                    hdr.magic == kPrefixPeerShmMagic && hdr.version == kPrefixPeerShmVersion &&
                    hdr.owner_pid > 0) {
                    has_valid_hdr = true;
                    hdr_pid = hdr.owner_pid;
                    hdr_uid = hdr.owner_uid;
                    hdr_start = hdr.owner_start_time;
                }
                ::close(fd);
            }
        }

        bool dead_owner = false;
        if (has_valid_hdr) {
            if (hdr_uid == uint32_t(my_uid) && is_pid_provably_dead_for_shm(hdr_pid, hdr_start)) {
                // If filename also carries parent PID, require it to be dead too so we never race a live parent.
                dead_owner = !has_fn_pid || is_pid_provably_dead_for_shm(fn_pid, 0ull);
            }
        } else if (has_fn_pid) {
            dead_owner = is_pid_provably_dead_for_shm(fn_pid, 0ull);
        }
        if (!dead_owner) continue;

        try_unlink_regular(fn, st);
        const std::string lfn = fn + "_lease";
        const std::string lnm = "/" + lfn;
        if (skip_lease.empty() || lnm != skip_lease) {
            struct stat lst{};
            if (::lstat(("/dev/shm/" + lfn).c_str(), &lst) == 0 && S_ISREG(lst.st_mode) && lst.st_uid == my_uid) {
                try_unlink_regular(lfn, lst);
            }
        }
    }

    // Phase 2: sweep dangling *_lease files whose base segment no longer exists and whose trailing PID is dead.
    for (const auto& lfn : lease_names) {
        const std::string lnm = "/" + lfn;
        if (!skip_lease.empty() && lnm == skip_lease) continue;
        if (lfn.size() <= 6u) continue;
        const std::string bfn = lfn.substr(0, lfn.size() - 6u);
        struct stat bst{};
        if (::lstat(("/dev/shm/" + bfn).c_str(), &bst) == 0 || errno != ENOENT) continue;
        struct stat lst{};
        if (::lstat(("/dev/shm/" + lfn).c_str(), &lst) != 0) continue;
        if (!S_ISREG(lst.st_mode) || lst.st_uid != my_uid) continue;
        int32_t fn_pid = 0;
        if (!parse_trailing_pid_token(bfn.c_str(), bfn.size(), fn_pid)) continue;
        if (!is_pid_provably_dead_for_shm(fn_pid, 0ull)) continue;
        try_unlink_regular(lfn, lst);
    }

    if (res.unlinked_files > 0u) {
        std::fprintf(stderr,
                     "[PrefixShmPool] startup orphan sweep: unlinked %u dead-PID /dev/shm file(s), "
                     "freed %.2f MiB physical (%.2f MiB logical)\n",
                     res.unlinked_files,
                     double(res.freed_bytes) / (1024.0 * 1024.0),
                     double(res.logical_bytes) / (1024.0 * 1024.0));
    }
    return res;
}

void PrefixShmPool::create_owner(const Config& cfg) {
    detach();
    cfg_ = cfg;
    owner_ = true;
    if (cfg_.max_blocks == 0 || cfg_.max_ckpts == 0) return;

    block_data_off_ = cfg_.block_data_off;
    ckpt_data_off_ = cfg_.ckpt_data_off;
    if (!cfg_.shm_share) {
        if (cfg_.map_host_pcie) {
            devva_pool_ = std::make_unique<PrefixDevVaSlabPool>();
            PrefixDevVaSlabPool::Config sc;
            sc.block_bytes = cfg_.block_stride;
            sc.ram_budget_bytes = uint64_t(cfg_.max_blocks) * cfg_.block_stride;
            sc.max_slots_per_slab = 32u;
            sc.map_host_pcie = cfg_.map_host_pcie;
            sc.unmap_host_pcie = cfg_.unmap_host_pcie;
            devva_pool_->init(sc);
            local_block_ptrs_.assign(cfg_.max_blocks, nullptr);
            local_block_dev_vas_.assign(cfg_.max_blocks, 0ull);
            local_block_slab_idx_.assign(cfg_.max_blocks, 0u);
            local_block_slot_idx_.assign(cfg_.max_blocks, 0u);
        } else {
            local_blocks_.resize(cfg_.max_blocks);
        }
        local_ckpts_.resize(cfg_.max_ckpts);
        active_ = true;
        return;
    }

    static_assert(alignof(PrefixPeerHeader) <= 4096, "PrefixPeerHeader alignment must not exceed page size");
    static_assert(std::is_trivially_destructible_v<PrefixPeerHeader>,
                  "PrefixPeerHeader must be trivially destructible for mmap");
    static_assert(alignof(PeerLeaseSlot) <= 4096, "PeerLeaseSlot alignment must not exceed page size");
    static_assert(std::is_trivially_destructible_v<PeerLeaseSlot>,
                  "PeerLeaseSlot must be trivially destructible for mmap");
    static_assert(std::is_trivially_destructible_v<PeerBlockMeta> &&
                  std::is_trivially_destructible_v<PeerCkptMeta>,
                  "Peer meta descriptors must be trivially destructible for mmap");

    (void)cleanup_dead_shm_orphans("g2m_pfx_", cfg_.shm_name);
    ::shm_unlink(cfg_.shm_name.c_str());
    const std::string lname = lease_shm_name(cfg_.shm_name);

    struct OwnerShmRollback {
        PrefixShmPool* self;
        const std::string* lease_name;
        bool armed = true;
        bool created_main = false;
        bool created_lease = false;
        ~OwnerShmRollback() noexcept {
            if (!armed) return;
            if (self->lease_base_) {
                ::munmap(self->lease_base_, 4096);
                self->lease_base_ = nullptr;
            }
            if (self->lease_fd_ >= 0) {
                ::close(self->lease_fd_);
                self->lease_fd_ = -1;
            }
            if (created_lease) {
                ::shm_unlink(lease_name->c_str());
            }
            if (self->base_) {
                ::munmap(self->base_, size_t(self->cfg_.total_bytes));
                self->base_ = nullptr;
            }
            if (self->fd_ >= 0) {
                ::close(self->fd_);
                self->fd_ = -1;
            }
            if (created_main) {
                (void)cleanup_dead_shm_orphans("g2m_pfx_", self->cfg_.shm_name);
                ::shm_unlink(self->cfg_.shm_name.c_str());
            }
            self->block_backed_.clear();
            self->ckpt_backed_bytes_.clear();
        }
    } rollback{this, &lname, true, false, false};

    fd_ = ::shm_open(cfg_.shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd_ < 0) {
        throw std::runtime_error("PrefixShmPool: shm_open(" + cfg_.shm_name + ") failed: " + std::strerror(errno));
    }
    rollback.created_main = true;
    if (::ftruncate(fd_, off_t(cfg_.total_bytes)) != 0) {
        const int err = errno;
        throw std::runtime_error("PrefixShmPool: ftruncate(" + std::to_string(cfg_.total_bytes) +
                                 ") failed: " + std::strerror(err));
    }
    {
        // Only pre-back the compact metadata header + directory tables (~few MiB) at startup.
        // Keeping block/checkpoint data regions sparse until per-slot allocation avoids exhausting
        // local NUMA hugepages on startup while ensure_*_backed() guarantees SIGBUS-free ENOSPC handling.
        const uint64_t meta_bytes = std::min<uint64_t>(cfg_.block_data_off, cfg_.total_bytes);
        int fa_rc = 0;
        if (meta_bytes > 0) {
            do {
                fa_rc = ::posix_fallocate(fd_, 0, off_t(meta_bytes));
            } while (fa_rc == EINTR);
        }
        if (fa_rc != 0 && fa_rc != EOPNOTSUPP) {
            throw std::runtime_error("PrefixShmPool: posix_fallocate(meta=" + std::to_string(meta_bytes) +
                                     ") failed (no SIGBUS overcommit): " + std::strerror(fa_rc));
        }
    }
    block_backed_.assign(cfg_.max_blocks, 0u);
    ckpt_backed_bytes_.assign(cfg_.max_ckpts, 0ull);
    void* p = ::mmap(nullptr, size_t(cfg_.total_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        const int err = errno;
        throw std::runtime_error(std::string("PrefixShmPool: mmap failed: ") + std::strerror(err));
    }
    base_ = static_cast<uint8_t*>(p);

    // Create separate 4 KiB peer lease table (/dev/shm/<name>_lease) so peers map main data+dir strictly PROT_READ!
    ::shm_unlink(lname.c_str());
    lease_fd_ = ::shm_open(lname.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (lease_fd_ >= 0) {
        rollback.created_lease = true;
        int lfa = 0;
        do {
            lfa = ::posix_fallocate(lease_fd_, 0, 4096);
        } while (lfa == EINTR);
        if (::ftruncate(lease_fd_, 4096) == 0 && (lfa == 0 || lfa == EOPNOTSUPP)) {
            void* lp = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, lease_fd_, 0);
            if (lp != MAP_FAILED) {
                auto* slots = static_cast<PeerLeaseSlot*>(lp);
                for (uint32_t i = 0; i < kPrefixPeerMaxLeases; ++i) {
                    new (slots + i) PeerLeaseSlot{};
                }
                lease_base_ = slots;
            } else {
                const int err = errno;
                std::fprintf(stderr, "[PrefixShmPool] WARNING: lease mmap(%s) failed: %s\n",
                             lname.c_str(), std::strerror(err));
                ::close(lease_fd_);
                lease_fd_ = -1;
                ::shm_unlink(lname.c_str());
                rollback.created_lease = false;
            }
        } else {
            std::fprintf(stderr, "[PrefixShmPool] WARNING: lease backing(%s) failed (fallocate=%d, errno=%d)\n",
                         lname.c_str(), lfa, errno);
            ::close(lease_fd_);
            lease_fd_ = -1;
            ::shm_unlink(lname.c_str());
            rollback.created_lease = false;
        }
    } else {
        std::fprintf(stderr, "[PrefixShmPool] WARNING: lease shm_open(%s) failed: %s\n",
                     lname.c_str(), std::strerror(errno));
    }

    // Begin PrefixPeerHeader and metadata descriptor lifetimes via placement-new (no raw writes over atomics).
    if (cfg_.block_meta_off >= sizeof(PrefixPeerHeader)) {
        if (cfg_.block_meta_off != 0 &&
            cfg_.block_meta_off <= cfg_.total_bytes &&
            cfg_.max_blocks <= (cfg_.total_bytes - cfg_.block_meta_off) / sizeof(PeerBlockMeta)) {
            auto* bmetas = reinterpret_cast<PeerBlockMeta*>(base_ + cfg_.block_meta_off);
            for (uint32_t i = 0; i < cfg_.max_blocks; ++i) {
                new (bmetas + i) PeerBlockMeta{};
            }
        }
        if (cfg_.ckpt_meta_off != 0 &&
            cfg_.ckpt_meta_off <= cfg_.total_bytes &&
            cfg_.max_ckpts <= (cfg_.total_bytes - cfg_.ckpt_meta_off) / sizeof(PeerCkptMeta)) {
            auto* cmetas = reinterpret_cast<PeerCkptMeta*>(base_ + cfg_.ckpt_meta_off);
            for (uint32_t i = 0; i < cfg_.max_ckpts; ++i) {
                new (cmetas + i) PeerCkptMeta{};
            }
        }
        auto* hdr = new (base_) PrefixPeerHeader{};
        hdr->magic = kPrefixPeerShmMagic;
        hdr->version = kPrefixPeerShmVersion;
        hdr->owner_pid = int32_t(::getpid());
        hdr->owner_uid = uint32_t(::getuid());
        hdr->flags = 0;
        hdr->owner_start_time = read_proc_start_time(hdr->owner_pid);
        hdr->layout_hash = cfg_.layout_hash;
        hdr->block_bytes = cfg_.block_bytes;
        hdr->max_ckpt_payload_bytes = cfg_.max_ckpt_payload_bytes;
        hdr->block_stride = cfg_.block_stride;
        hdr->ckpt_stride = cfg_.ckpt_stride;
        hdr->max_blocks = cfg_.max_blocks;
        hdr->max_ckpts = cfg_.max_ckpts;
        hdr->block_meta_off = cfg_.block_meta_off;
        hdr->ckpt_meta_off = cfg_.ckpt_meta_off;
        hdr->block_data_off = cfg_.block_data_off;
        hdr->ckpt_data_off = cfg_.ckpt_data_off;
        hdr->total_bytes = cfg_.total_bytes;
        hdr->dir_epoch.store(1ull, std::memory_order_relaxed);
        hdr->ready.store(1u, std::memory_order_release);
    }
    rollback.armed = false;
    active_ = true;
}

void PrefixShmPool::attach_worker(const Config& cfg) {
    detach();
    cfg_ = cfg;
    owner_ = false;
    if (cfg_.max_blocks == 0 || cfg_.max_ckpts == 0) return;

    block_data_off_ = cfg_.block_data_off;
    ckpt_data_off_ = cfg_.ckpt_data_off;
    if (!cfg_.shm_share) {
        if (cfg_.map_host_pcie) {
            devva_pool_ = std::make_unique<PrefixDevVaSlabPool>();
            PrefixDevVaSlabPool::Config sc;
            sc.block_bytes = cfg_.block_stride;
            sc.ram_budget_bytes = uint64_t(cfg_.max_blocks) * cfg_.block_stride;
            sc.max_slots_per_slab = 32u;
            sc.map_host_pcie = cfg_.map_host_pcie;
            sc.unmap_host_pcie = cfg_.unmap_host_pcie;
            devva_pool_->init(sc);
            local_block_ptrs_.assign(cfg_.max_blocks, nullptr);
            local_block_dev_vas_.assign(cfg_.max_blocks, 0ull);
            local_block_slab_idx_.assign(cfg_.max_blocks, 0u);
            local_block_slot_idx_.assign(cfg_.max_blocks, 0u);
        } else {
            local_blocks_.resize(cfg_.max_blocks);
        }
        local_ckpts_.resize(cfg_.max_ckpts);
        active_ = true;
        return;
    }

    fd_ = ::shm_open(cfg_.shm_name.c_str(), O_RDWR, 0600);
    if (fd_ < 0) {
        throw std::runtime_error("PrefixShmPool: worker shm_open(" + cfg_.shm_name + ") failed: " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        const int err = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("PrefixShmPool: worker fstat(" + cfg_.shm_name + ") failed: " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) < cfg_.total_bytes) {
        const long long got = static_cast<long long>(st.st_size);
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("PrefixShmPool: worker shm truncated (" + cfg_.shm_name +
                                 ", size=" + std::to_string(got) +
                                 " < required=" + std::to_string(cfg_.total_bytes) + ")");
    }
    void* p = ::mmap(nullptr, size_t(cfg_.total_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        const int err = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error(std::string("PrefixShmPool: worker mmap failed: ") + std::strerror(err));
    }
    base_ = static_cast<uint8_t*>(p);
    active_ = true;
}

void PrefixShmPool::detach() {
    if (owner_ && base_ && cfg_.shm_share && cfg_.block_meta_off >= sizeof(PrefixPeerHeader)) {
        auto* hdr = reinterpret_cast<PrefixPeerHeader*>(base_);
        hdr->ready.store(0u, std::memory_order_release);
    }
    if (lease_base_) {
        ::munmap(lease_base_, 4096);
        lease_base_ = nullptr;
    }
    if (lease_fd_ >= 0) {
        ::close(lease_fd_);
        lease_fd_ = -1;
    }
    if (base_) {
        ::munmap(base_, size_t(cfg_.total_bytes));
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (owner_ && cfg_.shm_share && !cfg_.shm_name.empty()) {
        (void)cleanup_dead_shm_orphans("g2m_pfx_", cfg_.shm_name);
    ::shm_unlink(cfg_.shm_name.c_str());
        ::shm_unlink(lease_shm_name(cfg_.shm_name).c_str());
    }
    block_backed_.clear();
    ckpt_backed_bytes_.clear();
    local_blocks_.clear();
    local_ckpts_.clear();
    devva_pool_.reset();
    local_block_ptrs_.clear();
    local_block_dev_vas_.clear();
    local_block_slab_idx_.clear();
    local_block_slot_idx_.clear();
    block_data_off_ = 0;
    ckpt_data_off_ = 0;
    active_ = false;
    owner_ = false;
}

PrefixPeerHeader* PrefixShmPool::peer_header() noexcept {
    if (!active_ || !cfg_.shm_share || !base_ || cfg_.block_meta_off < sizeof(PrefixPeerHeader)) return nullptr;
    return reinterpret_cast<PrefixPeerHeader*>(base_);
}

const PrefixPeerHeader* PrefixShmPool::peer_header() const noexcept {
    if (!active_ || !cfg_.shm_share || !base_ || cfg_.block_meta_off < sizeof(PrefixPeerHeader)) return nullptr;
    return reinterpret_cast<const PrefixPeerHeader*>(base_);
}

PeerBlockMeta* PrefixShmPool::block_meta_ptr(uint32_t slot) noexcept {
    if (!active_ || !cfg_.shm_share || !base_ || cfg_.block_meta_off == 0 || slot >= cfg_.max_blocks) return nullptr;
    return reinterpret_cast<PeerBlockMeta*>(base_ + cfg_.block_meta_off) + slot;
}

PeerCkptMeta* PrefixShmPool::ckpt_meta_ptr(uint32_t slot) noexcept {
    if (!active_ || !cfg_.shm_share || !base_ || cfg_.ckpt_meta_off == 0 || slot >= cfg_.max_ckpts) return nullptr;
    return reinterpret_cast<PeerCkptMeta*>(base_ + cfg_.ckpt_meta_off) + slot;
}

bool PrefixShmPool::ensure_block_backed(uint32_t slot) noexcept {
    if (!active_ || slot >= cfg_.max_blocks) return false;
    if (!cfg_.shm_share) return true;
    if (slot < block_backed_.size() && block_backed_[slot] != 0u) return true;
    if (fd_ < 0) return false;
    const off_t off = off_t(block_data_off_ + uint64_t(slot) * cfg_.block_stride);
    int rc = 0;
    do {
        rc = ::posix_fallocate(fd_, off, off_t(cfg_.block_stride));
    } while (rc == EINTR);
    if (rc != 0 && rc != EOPNOTSUPP) return false;
    if (slot < block_backed_.size()) block_backed_[slot] = 1u;
    return true;
}

bool PrefixShmPool::ensure_ckpt_backed(uint32_t slot, uint64_t need_bytes) noexcept {
    if (!active_ || slot >= cfg_.max_ckpts) return false;
    if (!cfg_.shm_share) return true;
    if (fd_ < 0) return false;
    uint64_t target = (need_bytes == 0ull || need_bytes >= cfg_.ckpt_stride)
                          ? cfg_.ckpt_stride
                          : align4k(need_bytes);
    if (target > cfg_.ckpt_stride) target = cfg_.ckpt_stride;
    const uint64_t already = (slot < ckpt_backed_bytes_.size()) ? ckpt_backed_bytes_[slot] : 0ull;
    if (already >= target) return true;
    const off_t off = off_t(ckpt_data_off_ + uint64_t(slot) * cfg_.ckpt_stride + already);
    const off_t len = off_t(target - already);
    int rc = 0;
    do {
        rc = ::posix_fallocate(fd_, off, len);
    } while (rc == EINTR);
    if (rc != 0 && rc != EOPNOTSUPP) return false;
    if (slot < ckpt_backed_bytes_.size()) ckpt_backed_bytes_[slot] = target;
    return true;
}

uint64_t PrefixShmPool::ckpt_backed_bytes(uint32_t slot) const noexcept {
    if (slot >= ckpt_backed_bytes_.size()) return 0ull;
    return ckpt_backed_bytes_[slot];
}

uint64_t PrefixShmPool::total_ckpt_backed_bytes() const noexcept {
    uint64_t sum = 0ull;
    for (uint64_t b : ckpt_backed_bytes_) sum += b;
    return sum;
}

uint8_t* PrefixShmPool::block_ptr(uint32_t slot) {
    if (!active_ || slot >= cfg_.max_blocks) {
        throw std::out_of_range("PrefixShmPool::block_ptr slot out of range");
    }
    if (cfg_.shm_share) {
        if (owner_ && !ensure_block_backed(slot)) {
            throw std::runtime_error("PrefixShmPool: /dev/shm ENOSPC backing block slot " + std::to_string(slot));
        }
        return base_ + block_data_off_ + uint64_t(slot) * cfg_.block_stride;
    }
    if (devva_pool_) {
        if (!local_block_ptrs_[slot]) {
            const PrefixDevVaSlot s = devva_pool_->acquire_slot();
            local_block_ptrs_[slot] = s.host_ptr;
            local_block_dev_vas_[slot] = s.dev_va;
            local_block_slab_idx_[slot] = s.slab_idx;
            local_block_slot_idx_[slot] = s.slot_idx;
        }
        return local_block_ptrs_[slot];
    }
    auto& buf = local_blocks_[slot];
    if (buf.size() < cfg_.block_stride) buf.resize(size_t(cfg_.block_stride));
    return buf.data();
}

const uint8_t* PrefixShmPool::block_ptr_const(uint32_t slot) const {
    if (!active_ || slot >= cfg_.max_blocks) {
        throw std::out_of_range("PrefixShmPool::block_ptr_const slot out of range");
    }
    if (cfg_.shm_share) {
        return base_ + block_data_off_ + uint64_t(slot) * cfg_.block_stride;
    }
    if (devva_pool_) {
        if (!local_block_ptrs_[slot]) {
            throw std::runtime_error("PrefixShmPool: unallocated local devva block slot");
        }
        return local_block_ptrs_[slot];
    }
    const auto& buf = local_blocks_[slot];
    if (buf.empty()) throw std::runtime_error("PrefixShmPool: unallocated local block slot");
    return buf.data();
}

uint64_t PrefixShmPool::block_dev_va(uint32_t slot) const noexcept {
    // Strictly never expose/pin DevVA for sparse /dev/shm mappings.
    if (!active_ || cfg_.shm_share || !devva_pool_ || slot >= local_block_dev_vas_.size()) return 0ull;
    return local_block_dev_vas_[slot];
}

uint8_t* PrefixShmPool::ckpt_ptr(uint32_t slot) {
    if (!active_ || slot >= cfg_.max_ckpts) {
        throw std::out_of_range("PrefixShmPool::ckpt_ptr slot out of range");
    }
    if (cfg_.shm_share) {
        if (owner_ && (slot >= ckpt_backed_bytes_.size() || ckpt_backed_bytes_[slot] == 0ull)) {
            if (!ensure_ckpt_backed(slot, 0ull)) {
                throw std::runtime_error("PrefixShmPool: /dev/shm ENOSPC backing ckpt slot " + std::to_string(slot));
            }
        }
        return base_ + ckpt_data_off_ + uint64_t(slot) * cfg_.ckpt_stride;
    }
    auto& buf = local_ckpts_[slot];
    if (buf.size() < cfg_.ckpt_stride) buf.resize(size_t(cfg_.ckpt_stride));
    return buf.data();
}

const uint8_t* PrefixShmPool::ckpt_ptr_const(uint32_t slot) const {
    if (!active_ || slot >= cfg_.max_ckpts) {
        throw std::out_of_range("PrefixShmPool::ckpt_ptr_const slot out of range");
    }
    if (cfg_.shm_share) {
        return base_ + ckpt_data_off_ + uint64_t(slot) * cfg_.ckpt_stride;
    }
    const auto& buf = local_ckpts_[slot];
    if (buf.empty()) throw std::runtime_error("PrefixShmPool: unallocated local ckpt slot");
    return buf.data();
}

void PrefixShmPool::publish_block_meta(uint32_t slot, PrefixHash128 key, uint32_t depth_blocks, uint64_t block_bytes) {
    if (!owner_ || !cfg_.shm_share) return;
    const uint64_t csum = PrefixHash128::checksum64(block_ptr_const(slot), size_t(block_bytes));
    publish_block_meta_with_checksum(slot, key, depth_blocks, csum);
}

void PrefixShmPool::publish_block_meta_with_checksum(uint32_t slot, PrefixHash128 key, uint32_t depth_blocks,
                                                     uint64_t payload_checksum) {
    if (!owner_ || !cfg_.shm_share) return;
    PeerBlockMeta* m = block_meta_ptr(slot);
    PrefixPeerHeader* hdr = peer_header();
    if (!m || !hdr) return;
    const uint64_t cur = m->gen.load(std::memory_order_relaxed);
    const uint64_t odd = (cur & 1ull) ? cur : (cur + 1ull);
    m->gen.store(odd, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    m->key_h1 = key.h1;
    m->key_h2 = key.h2;
    m->depth_blocks = depth_blocks;
    m->payload_checksum = payload_checksum;
    m->gen.store(odd + 1ull, std::memory_order_release);
    hdr->dir_epoch.fetch_add(1ull, std::memory_order_release);
}

void PrefixShmPool::invalidate_block_meta(uint32_t slot) {
    if (!owner_ || !cfg_.shm_share) return;
    PeerBlockMeta* m = block_meta_ptr(slot);
    PrefixPeerHeader* hdr = peer_header();
    if (!m || !hdr) return;
    const uint64_t cur = m->gen.load(std::memory_order_relaxed);
    if (cur >= 2ull && (cur & 1ull) == 0ull) {
        m->gen.store(cur + 1ull, std::memory_order_seq_cst);
        hdr->dir_epoch.fetch_add(1ull, std::memory_order_release);
    }
}

uint64_t PrefixShmPool::prepare_ckpt_peer_payload_checksum(uint32_t slot, uint32_t ckpt_bytes,
                                                           const std::vector<int32_t>& block_slots) {
    if (!owner_ || !cfg_.shm_share || slot >= cfg_.max_ckpts) return 0ull;
    if (block_slots.size() > kPrefixPeerMaxBlockSlots) return 0ull;
    const uint32_t bs_off = align4_u32(ckpt_bytes);
    const uint64_t need_end = uint64_t(bs_off) + uint64_t(block_slots.size()) * sizeof(uint32_t);
    if (need_end > cfg_.ckpt_stride) return 0ull;
    if (!ensure_ckpt_backed(slot, need_end)) return 0ull;
    uint8_t* dst = ckpt_ptr(slot);
    if (bs_off > ckpt_bytes) std::memset(dst + ckpt_bytes, 0, bs_off - ckpt_bytes);
    uint32_t* bs_dst = reinterpret_cast<uint32_t*>(dst + bs_off);
    for (size_t i = 0; i < block_slots.size(); ++i) {
        bs_dst[i] = uint32_t(block_slots[i]);
    }
    return PrefixHash128::checksum64(dst, size_t(need_end));
}

void PrefixShmPool::publish_ckpt_meta(uint32_t slot, PrefixHash128 full_key, PrefixHash128 anchor_key,
                                      int32_t prefix_len, int32_t replay_min_pos, bool full_40l,
                                      uint32_t ckpt_bytes, const std::vector<int32_t>& block_slots) {
    if (!owner_ || !cfg_.shm_share) return;
    PeerCkptMeta* m = ckpt_meta_ptr(slot);
    PrefixPeerHeader* hdr = peer_header();
    if (!m || !hdr) return;
    if (block_slots.size() > kPrefixPeerMaxBlockSlots) return;
    const uint32_t bs_off = align4_u32(ckpt_bytes);
    const uint64_t need_end = uint64_t(bs_off) + uint64_t(block_slots.size()) * sizeof(uint32_t);
    if (need_end > cfg_.ckpt_stride) return;
    if (!ensure_ckpt_backed(slot, need_end)) return;

    const uint64_t cur = m->gen.load(std::memory_order_relaxed);
    const uint64_t odd = (cur & 1ull) ? cur : (cur + 1ull);
    m->gen.store(odd, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    uint8_t* dst = ckpt_ptr(slot);
    if (bs_off > ckpt_bytes) std::memset(dst + ckpt_bytes, 0, bs_off - ckpt_bytes);
    uint32_t* bs_dst = reinterpret_cast<uint32_t*>(dst + bs_off);
    for (size_t i = 0; i < block_slots.size(); ++i) {
        bs_dst[i] = uint32_t(block_slots[i]);
    }
    m->full_h1 = full_key.h1;
    m->full_h2 = full_key.h2;
    m->anchor_h1 = anchor_key.h1;
    m->anchor_h2 = anchor_key.h2;
    m->prefix_len = prefix_len;
    m->replay_min_pos = replay_min_pos;
    m->num_blocks = uint32_t(block_slots.size());
    m->ckpt_bytes = ckpt_bytes;
    m->flags = full_40l ? 1u : 0u;
    m->payload_checksum = PrefixHash128::checksum64(dst, size_t(need_end));
    m->gen.store(odd + 1ull, std::memory_order_release);
    hdr->dir_epoch.fetch_add(1ull, std::memory_order_release);
}

void PrefixShmPool::publish_ckpt_meta_with_checksum(uint32_t slot, PrefixHash128 full_key, PrefixHash128 anchor_key,
                                                    int32_t prefix_len, int32_t replay_min_pos, bool full_40l,
                                                    uint32_t ckpt_bytes, uint32_t num_blocks,
                                                    uint64_t payload_checksum) {
    if (!owner_ || !cfg_.shm_share) return;
    PeerCkptMeta* m = ckpt_meta_ptr(slot);
    PrefixPeerHeader* hdr = peer_header();
    if (!m || !hdr) return;
    if (num_blocks > kPrefixPeerMaxBlockSlots) return;
    const uint32_t bs_off = align4_u32(ckpt_bytes);
    const uint64_t need_end = uint64_t(bs_off) + uint64_t(num_blocks) * sizeof(uint32_t);
    if (need_end > cfg_.ckpt_stride) return;

    const uint64_t cur = m->gen.load(std::memory_order_relaxed);
    const uint64_t odd = (cur & 1ull) ? cur : (cur + 1ull);
    m->gen.store(odd, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    m->full_h1 = full_key.h1;
    m->full_h2 = full_key.h2;
    m->anchor_h1 = anchor_key.h1;
    m->anchor_h2 = anchor_key.h2;
    m->prefix_len = prefix_len;
    m->replay_min_pos = replay_min_pos;
    m->num_blocks = num_blocks;
    m->ckpt_bytes = ckpt_bytes;
    m->flags = full_40l ? 1u : 0u;
    m->payload_checksum = payload_checksum;
    m->gen.store(odd + 1ull, std::memory_order_release);
    hdr->dir_epoch.fetch_add(1ull, std::memory_order_release);
}

void PrefixShmPool::invalidate_ckpt_meta(uint32_t slot) {
    if (!owner_ || !cfg_.shm_share) return;
    PeerCkptMeta* m = ckpt_meta_ptr(slot);
    PrefixPeerHeader* hdr = peer_header();
    if (!m || !hdr) return;
    const uint64_t cur = m->gen.load(std::memory_order_relaxed);
    if (cur >= 2ull && (cur & 1ull) == 0ull) {
        m->gen.store(cur + 1ull, std::memory_order_seq_cst);
        hdr->dir_epoch.fetch_add(1ull, std::memory_order_release);
    }
}

uint32_t PrefixShmPool::reclaim_dead_peer_leases(uint64_t max_lease_age_ns) {
    if (!owner_ || !lease_base_) return 0u;
    const uint64_t t0 = peer_monotonic_ns();
    uint32_t reclaimed = 0u;
    for (uint32_t i = 0; i < kPrefixPeerMaxLeases; ++i) {
        auto& sl = lease_base_[i];
        uint64_t st_val = sl.state.load(std::memory_order_seq_cst);
        if (st_val == 0ull) continue;
        const uint32_t mode = peer_lease_state_mode(st_val);
        const int32_t st_pid = peer_lease_state_pid(st_val);
        if (mode == 2u) {
            // In-flight peer acquisition: pid is atomically encoded in st_val[63:32].
            // NEVER clobber a live peer's in-flight acquire; only CAS-reclaim if the acquiring peer died!
            if (st_pid > 0 && is_pid_alive_with_start_time(st_pid, 0)) continue;
            if (st_pid == 0) continue;  // raw untagged init sentinel without pid: do not blindly clobber
            if (sl.state.compare_exchange_strong(st_val, 0ull, std::memory_order_acq_rel)) {
                ++reclaimed;
                ++dead_leases_reclaimed_;
            }
            continue;
        }
        if (mode != 1u) {
            if (sl.state.compare_exchange_strong(st_val, 0ull, std::memory_order_acq_rel)) {
                ++reclaimed;
                ++dead_leases_reclaimed_;
            }
            continue;
        }
        const int32_t pid = sl.peer_pid.load(std::memory_order_acquire);
        const uint64_t st = sl.peer_start_time.load(std::memory_order_acquire);
        const uint64_t acq = sl.acquire_ns.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sl.state.load(std::memory_order_relaxed) != st_val) continue;  // concurrently released/recycled
        const bool pid_match = (st_pid == 0) || (pid == st_pid);
        const bool age_expired = (max_lease_age_ns > 0 && t0 >= acq && (t0 - acq) > max_lease_age_ns);
        const bool alive = pid_match && !age_expired && is_pid_alive_with_start_time(pid, st);
        if (!alive) {
            // Strict CAS against exact tagged `st_val`: never wipes a different peer's recycled lease!
            if (sl.state.compare_exchange_strong(st_val, 0ull, std::memory_order_acq_rel)) {
                ++reclaimed;
                ++dead_leases_reclaimed_;
            }
        }
    }
    if (reclaimed > 0u) {
        last_reclaim_us_ = double(peer_monotonic_ns() - t0) * 1e-3;
    }
    return reclaimed;
}

bool PrefixShmPool::is_ckpt_peer_leased(int32_t ckpt_slot, uint64_t max_lease_age_ns) {
    if (!owner_ || !lease_base_ || ckpt_slot < 0) return false;
    const uint64_t now = peer_monotonic_ns();
    for (uint32_t i = 0; i < kPrefixPeerMaxLeases; ++i) {
        auto& sl = lease_base_[i];
        uint64_t st_val = sl.state.load(std::memory_order_seq_cst);
        if (st_val == 0ull) continue;
        uint32_t mode = peer_lease_state_mode(st_val);
        if (mode == 2u) {
            // Spin briefly (<=50 yields) for an in-flight live acquire to publish ckpt_slot & mode==1.
            for (int spin = 0; spin < 50 && mode == 2u; ++spin) {
                std::this_thread::yield();
                st_val = sl.state.load(std::memory_order_seq_cst);
                if (st_val == 0ull) break;
                mode = peer_lease_state_mode(st_val);
            }
            if (st_val == 0ull) continue;
            if (mode == 2u) {
                const int32_t st_pid = peer_lease_state_pid(st_val);
                if (st_pid <= 0 || is_pid_alive_with_start_time(st_pid, 0)) {
                    return true;  // conservative: live peer still completing acquire
                }
                const uint64_t tr0 = peer_monotonic_ns();
                if (sl.state.compare_exchange_strong(st_val, 0ull, std::memory_order_acq_rel)) {
                    ++dead_leases_reclaimed_;
                    last_reclaim_us_ = double(peer_monotonic_ns() - tr0) * 1e-3;
                }
                continue;
            }
        }
        if (mode != 1u) continue;
        const int32_t cslot = sl.ckpt_slot.load(std::memory_order_acquire);
        const int32_t pid = sl.peer_pid.load(std::memory_order_acquire);
        const uint64_t st = sl.peer_start_time.load(std::memory_order_acquire);
        const uint64_t acq = sl.acquire_ns.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sl.state.load(std::memory_order_relaxed) != st_val) continue;
        if (cslot != ckpt_slot) continue;
        const int32_t st_pid = peer_lease_state_pid(st_val);
        const bool pid_match = (st_pid == 0) || (pid == st_pid);
        const bool age_expired = (max_lease_age_ns > 0 && now >= acq && (now - acq) > max_lease_age_ns);
        if (pid_match && !age_expired && is_pid_alive_with_start_time(pid, st)) {
            return true;
        }
        // Dead or expired peer lease: CAS-reclaim immediately (<= 0.1 ms << 10 ms!) so FALLOC_FL_PUNCH_HOLE never blocks.
        const uint64_t tr0 = peer_monotonic_ns();
        if (sl.state.compare_exchange_strong(st_val, 0ull, std::memory_order_acq_rel)) {
            ++dead_leases_reclaimed_;
            last_reclaim_us_ = double(peer_monotonic_ns() - tr0) * 1e-3;
        }
    }
    return false;
}

void PrefixShmPool::release_block_slot(uint32_t slot) {
    if (!active_ || slot >= cfg_.max_blocks) return;
    invalidate_block_meta(slot);
    if (cfg_.shm_share) {
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
        if (fd_ >= 0) {
            const off_t off = off_t(block_data_off_ + uint64_t(slot) * cfg_.block_stride);
            (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off, off_t(cfg_.block_stride));
        }
#endif
        if (slot < block_backed_.size()) block_backed_[slot] = 0u;
    } else if (devva_pool_) {
        if (slot < local_block_ptrs_.size() && local_block_ptrs_[slot]) {
            devva_pool_->release_slot(PrefixDevVaSlot{
                local_block_ptrs_[slot],
                local_block_dev_vas_[slot],
                local_block_slab_idx_[slot],
                local_block_slot_idx_[slot],
            });
            local_block_ptrs_[slot] = nullptr;
            local_block_dev_vas_[slot] = 0ull;
            local_block_slab_idx_[slot] = 0u;
            local_block_slot_idx_[slot] = 0u;
        }
    } else {
        std::vector<uint8_t>().swap(local_blocks_[slot]);
    }
}

void PrefixShmPool::release_ckpt_slot(uint32_t slot) {
    if (!active_ || slot >= cfg_.max_ckpts) return;
    invalidate_ckpt_meta(slot);
    if (cfg_.shm_share) {
#if defined(__linux__) && defined(FALLOC_FL_PUNCH_HOLE) && defined(FALLOC_FL_KEEP_SIZE)
        if (fd_ >= 0) {
            const off_t off = off_t(ckpt_data_off_ + uint64_t(slot) * cfg_.ckpt_stride);
            (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off, off_t(cfg_.ckpt_stride));
        }
#endif
        if (slot < ckpt_backed_bytes_.size()) ckpt_backed_bytes_[slot] = 0ull;
    } else {
        std::vector<uint8_t>().swap(local_ckpts_[slot]);
    }
}

// ============================================================================
// PrefixPeerManager (Topic 5A Cross-Instance Peer-RO Reader)
// ============================================================================

void PrefixPeerManager::PeerMount::close_all() noexcept {
    if (lease_base) {
        ::munmap(lease_base, 4096);
        lease_base = nullptr;
    }
    if (lease_fd >= 0) {
        ::close(lease_fd);
        lease_fd = -1;
    }
    if (ro_base) {
        ::munmap(ro_base, size_t(total_bytes));
        ro_base = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    ckpt_by_h1.clear();
}

PrefixPeerManager::~PrefixPeerManager() {
    shutdown();
}

void PrefixPeerManager::init(const PrefixKvLayout& layout, std::string own_shm_name,
                             std::vector<std::string> explicit_peers, bool auto_discover) {
    shutdown();
    layout_ = layout;
    own_shm_name_ = std::move(own_shm_name);
    explicit_peers_ = std::move(explicit_peers);
    auto_discover_ = auto_discover;
    initialized_ = true;
    refresh_peers(/*force=*/true);
}

void PrefixPeerManager::shutdown() {
    for (auto& pm : peers_) {
        if (pm) pm->close_all();
    }
    peers_.clear();
    stats_.peers_mounted = 0;
    initialized_ = false;
}

bool PrefixPeerManager::try_mount_peer(const std::string& raw_name) {
    if (raw_name.empty()) return false;
    std::string name = raw_name;
    if (name[0] != '/') name = "/" + name;
    if (name == own_shm_name_) return false;
    if (name.size() >= 6 && name.compare(name.size() - 6, 6, "_lease") == 0) return false;
    for (const auto& ex : peers_) {
        if (ex && ex->shm_name == name) return true;
    }

    const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < off_t(sizeof(PrefixPeerHeader)) ||
        st.st_uid != ::getuid()) {
        ::close(fd);
        return false;
    }
    // Map header page PROT_READ first to validate ABI & total_bytes before full PROT_READ map.
    void* hp = ::mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);
    if (hp == MAP_FAILED) {
        ::close(fd);
        return false;
    }
    const auto* h = reinterpret_cast<const PrefixPeerHeader*>(hp);
    const uint32_t ready_v = h->ready.load(std::memory_order_acquire);
    const uint64_t h_magic = h->magic;
    const uint32_t h_version = h->version;
    const uint64_t h_layout_hash = h->layout_hash;
    const uint64_t h_block_bytes = h->block_bytes;
    const uint64_t h_block_stride = h->block_stride;
    const uint64_t h_ckpt_stride = h->ckpt_stride;
    const uint32_t h_max_blocks = h->max_blocks;
    const uint32_t h_max_ckpts = h->max_ckpts;
    const uint64_t h_block_meta_off = h->block_meta_off;
    const uint64_t h_ckpt_meta_off = h->ckpt_meta_off;
    const uint64_t h_block_data_off = h->block_data_off;
    const uint64_t h_ckpt_data_off = h->ckpt_data_off;
    const int32_t h_owner_pid = h->owner_pid;
    const uint64_t h_owner_start = h->owner_start_time;
    const uint64_t h_total_bytes = h->total_bytes;
    ::munmap(hp, 4096);

    auto range_in_bounds = [](uint64_t off, uint64_t count, uint64_t stride, uint64_t total) noexcept -> bool {
        if (off > total) return false;
        if (count == 0 || stride == 0) return false;
        if (count > (total - off) / stride) return false;
        return true;
    };
    const bool layout_bounds_ok =
        (h_max_blocks > 0u && h_max_blocks <= 524288u) &&
        (h_max_ckpts > 0u && h_max_ckpts <= 8192u) &&
        (h_block_stride >= layout_.block_bytes) &&
        (h_ckpt_stride >= layout_.max_ckpt_bytes) &&
        (h_block_meta_off >= sizeof(PrefixPeerHeader) && (h_block_meta_off & 63ull) == 0ull) &&
        (h_ckpt_meta_off >= sizeof(PrefixPeerHeader) && (h_ckpt_meta_off & 63ull) == 0ull) &&
        range_in_bounds(h_block_meta_off, h_max_blocks, sizeof(PeerBlockMeta), h_total_bytes) &&
        range_in_bounds(h_ckpt_meta_off, h_max_ckpts, sizeof(PeerCkptMeta), h_total_bytes) &&
        range_in_bounds(h_block_data_off, h_max_blocks, h_block_stride, h_total_bytes) &&
        range_in_bounds(h_ckpt_data_off, h_max_ckpts, h_ckpt_stride, h_total_bytes);

    const bool same_pid_reject = auto_discover_ && (h_owner_pid == int32_t(::getpid()));
    if (h_magic != kPrefixPeerShmMagic || h_version != kPrefixPeerShmVersion ||
        ready_v != 1u || h_layout_hash != layout_.layout_hash ||
        h_block_bytes != layout_.block_bytes ||
        h_owner_pid <= 0 || same_pid_reject ||
        h_total_bytes == 0 || uint64_t(st.st_size) < h_total_bytes ||
        !layout_bounds_ok ||
        !is_pid_alive_with_start_time(h_owner_pid, h_owner_start)) {
        ::close(fd);
        return false;
    }

    // Strict PROT_READ mapping of peer's entire data + metadata pool (kernel MMU fault isolation!).
    void* rp = ::mmap(nullptr, size_t(h_total_bytes), PROT_READ, MAP_SHARED, fd, 0);
    if (rp == MAP_FAILED) {
        ::close(fd);
        return false;
    }

    auto pm = std::make_unique<PeerMount>();
    pm->shm_name = name;
    pm->fd = fd;
    pm->ro_base = static_cast<uint8_t*>(rp);
    pm->total_bytes = h_total_bytes;
    pm->block_stride = h_block_stride;
    pm->ckpt_stride = h_ckpt_stride;
    pm->max_blocks = h_max_blocks;
    pm->max_ckpts = h_max_ckpts;
    pm->block_meta_off = h_block_meta_off;
    pm->ckpt_meta_off = h_ckpt_meta_off;
    pm->block_data_off = h_block_data_off;
    pm->ckpt_data_off = h_ckpt_data_off;
    pm->owner_pid = h_owner_pid;
    pm->owner_start_time = h_owner_start;

    // Open peer's separate 4 KiB lease table RW so we can post short-lived read leases.
    const std::string lname = PrefixShmPool::lease_shm_name(name);
    const int lfd = ::shm_open(lname.c_str(), O_RDWR, 0);
    if (lfd >= 0) {
        struct stat lst{};
        if (::fstat(lfd, &lst) == 0 && lst.st_size >= 4096 && lst.st_uid == ::getuid()) {
            void* lp = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, lfd, 0);
            if (lp != MAP_FAILED) {
                pm->lease_fd = lfd;
                pm->lease_base = static_cast<PeerLeaseSlot*>(lp);
            } else {
                ::close(lfd);
            }
        } else {
            ::close(lfd);
        }
    }

    rebuild_peer_index(*pm);
    peers_.push_back(std::move(pm));
    stats_.peers_mounted = peers_.size();
    return true;
}

void PrefixPeerManager::rebuild_peer_index(PeerMount& pm) {
    const PrefixPeerHeader* hdr = pm.hdr();
    const uint64_t ep = hdr->dir_epoch.load(std::memory_order_acquire);
    if (ep == pm.cached_dir_epoch) return;
    pm.ckpt_by_h1.clear();
    const uint32_t mc = pm.max_ckpts;
    for (uint32_t s = 0; s < mc; ++s) {
        const PeerCkptMeta* cm = pm.ckpt_meta(s);
        const uint64_t g1 = cm->gen.load(std::memory_order_acquire);
        if (g1 < 2ull || (g1 & 1ull) != 0ull) continue;
        PeerMount::CachedCkpt cc{};
        cc.slot = int32_t(s);
        cc.gen = g1;
        cc.full_key = {cm->full_h1, cm->full_h2};
        cc.anchor_key = {cm->anchor_h1, cm->anchor_h2};
        cc.prefix_len = cm->prefix_len;
        cc.replay_min_pos = cm->replay_min_pos;
        cc.num_blocks = cm->num_blocks;
        cc.ckpt_bytes = cm->ckpt_bytes;
        cc.full_40l = (cm->flags & 1u) != 0u;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t g2 = cm->gen.load(std::memory_order_relaxed);
        if (g1 != g2 || cc.prefix_len < PrefixKvLayout::kBlockTokens || cc.num_blocks == 0) continue;
        pm.ckpt_by_h1[cc.anchor_key.h1].push_back(cc);
    }
    pm.cached_dir_epoch = ep;
}

void PrefixPeerManager::refresh_peers(bool force) {
    if (!initialized_) return;
    const uint64_t now = peer_monotonic_ns();
    if (!force && (now - last_refresh_ns_) < 250000000ull) return;  // rate-limit to 4 Hz
    last_refresh_ns_ = now;

    // 1. Prune dead or unready peers first
    for (auto it = peers_.begin(); it != peers_.end(); ) {
        auto& pm = *it;
        const bool alive = pm && pm->ro_base &&
                           pm->hdr()->ready.load(std::memory_order_acquire) == 1u &&
                           is_pid_alive_with_start_time(pm->owner_pid, pm->owner_start_time);
        if (!alive) {
            if (pm) pm->close_all();
            it = peers_.erase(it);
        } else {
            ++it;
        }
    }

    // 2. Mount explicit peer names (--prefix-peer-shm)
    for (const auto& nm : explicit_peers_) {
        (void)try_mount_peer(nm);
    }

    // 3. Auto-discover same-UID /dev/shm/g2m_pfx_* pools
    if (auto_discover_) {
        DIR* dir = ::opendir("/dev/shm");
        if (dir) {
            while (struct dirent* ent = ::readdir(dir)) {
                const char* fn = ent->d_name;
                if (std::strncmp(fn, "g2m_pfx_", 8) != 0) continue;
                const size_t flen = std::strlen(fn);
                if (flen >= 6 && std::strcmp(fn + flen - 6, "_lease") == 0) continue;
                (void)try_mount_peer(std::string("/") + fn);
            }
            ::closedir(dir);
        }
    }
    stats_.peers_mounted = peers_.size();
}

int PrefixPeerManager::acquire_peer_lease_raw(size_t peer_index, int32_t ckpt_slot, uint64_t ckpt_gen,
                                              int32_t pid_override, uint64_t start_time_override,
                                              uint64_t* out_state_token) {
    if (out_state_token) *out_state_token = 0ull;
    if (peer_index >= peers_.size() || !peers_[peer_index] || !peers_[peer_index]->lease_base) return -1;
    auto& pm = *peers_[peer_index];
    PeerLeaseSlot* tbl = pm.lease_base;
    const int32_t pid = (pid_override > 0) ? pid_override : int32_t(::getpid());
    const uint64_t st = (start_time_override != 0) ? start_time_override : read_proc_start_time(pid);
    const uint64_t now = peer_monotonic_ns();
    static std::atomic<uint32_t> s_lease_seq{1u};
    uint32_t seq = s_lease_seq.fetch_add(1u, std::memory_order_relaxed) & 0x3fffffffu;
    if (seq == 0u) seq = 1u;
    const uint64_t init_state = make_peer_lease_state(pid, seq, 2u);
    const uint64_t active_state = make_peer_lease_state(pid, seq, 1u);
    for (uint32_t i = 0; i < kPrefixPeerMaxLeases; ++i) {
        uint64_t expected = 0ull;
        if (tbl[i].state.compare_exchange_strong(expected, init_state, std::memory_order_acq_rel)) {
            tbl[i].peer_pid.store(pid, std::memory_order_relaxed);
            tbl[i].peer_start_time.store(st, std::memory_order_relaxed);
            tbl[i].ckpt_slot.store(ckpt_slot, std::memory_order_relaxed);
            tbl[i].ckpt_gen.store(ckpt_gen, std::memory_order_relaxed);
            tbl[i].acquire_ns.store(now, std::memory_order_relaxed);
            uint64_t cur_init = init_state;
            if (!tbl[i].state.compare_exchange_strong(cur_init, active_state, std::memory_order_seq_cst)) {
                return -1;
            }
            pm.owned_lease_tokens[i].store(active_state, std::memory_order_relaxed);
            if (out_state_token) *out_state_token = active_state;
            ++stats_.peer_leases_acquired;
            return int(i);
        }
    }
    return -1;
}

void PrefixPeerManager::release_peer_lease_raw(size_t peer_index, int lease_idx, uint64_t expected_state_token) {
    if (peer_index >= peers_.size() || !peers_[peer_index] || !peers_[peer_index]->lease_base) return;
    if (lease_idx < 0 || uint32_t(lease_idx) >= kPrefixPeerMaxLeases) return;
    auto& pm = *peers_[peer_index];
    auto& sl = pm.lease_base[size_t(lease_idx)];
    uint64_t tok = expected_state_token;
    if (tok == 0ull) {
        tok = pm.owned_lease_tokens[size_t(lease_idx)].exchange(0ull, std::memory_order_relaxed);
    } else {
        uint64_t exp_owned = tok;
        (void)pm.owned_lease_tokens[size_t(lease_idx)].compare_exchange_strong(
            exp_owned, 0ull, std::memory_order_relaxed);
    }
    if (tok == 0ull) return;
    // Strict CAS release: if owner already reclaimed & another peer reused this slot, NEVER touch their lease!
    (void)sl.state.compare_exchange_strong(tok, 0ull, std::memory_order_acq_rel);
}

PrefixPeerManager::PeerHit PrefixPeerManager::find_best(const std::vector<int32_t>& prompt, int replay_tail,
                                                        const std::vector<VlPrefixSpan>* vl_spans) {
    PeerHit best{};
    if (!initialized_) return best;
    refresh_peers(/*force=*/peers_.empty());
    if (peers_.empty()) return best;
    const int total = int(prompt.size());
    if (total <= PrefixKvLayout::kBlockTokens) return best;
    const int min_21l_suffix = (replay_tail > 0) ? replay_tail : 128;
    const int max_blocks = (total - 1) / PrefixKvLayout::kBlockTokens;

    for (size_t pi = 0; pi < peers_.size(); ++pi) {
        auto& pm = *peers_[pi];
        if (!pm.ro_base || pm.hdr()->ready.load(std::memory_order_acquire) != 1u) continue;
        rebuild_peer_index(pm);
        if (pm.ckpt_by_h1.empty()) continue;

        PrefixHash128 kh = PrefixHash128::seed();
        for (int b = 0; b < max_blocks; ++b) {
            const int blk_start = b * PrefixKvLayout::kBlockTokens;
            kh = PrefixHash128::advance_range(kh, prompt.data() + size_t(blk_start), blk_start,
                                              PrefixKvLayout::kBlockTokens, vl_spans);
            auto it = pm.ckpt_by_h1.find(kh.h1);
            if (it == pm.ckpt_by_h1.end()) continue;
            const int base_len = (b + 1) * PrefixKvLayout::kBlockTokens;
            for (const auto& cc : it->second) {
                if (cc.anchor_key != kh || int(cc.num_blocks) != b + 1) continue;
                if (cc.prefix_len >= total) continue;
                if (!cc.full_40l && (total - cc.prefix_len) < min_21l_suffix) continue;
                const int tail_len = cc.prefix_len - base_len;
                if (tail_len < 0 || tail_len >= PrefixKvLayout::kBlockTokens) continue;
                const PrefixHash128 full_kh =
                    (tail_len > 0) ? PrefixHash128::advance_range(kh, prompt.data() + base_len, base_len, tail_len, vl_spans)
                                   : kh;
                if (full_kh != cc.full_key) continue;
                if (!best.found || cc.prefix_len > best.prefix_len ||
                    (cc.prefix_len == best.prefix_len && cc.full_40l && !best.full_40l)) {
                    best.found = true;
                    best.peer_index = pi;
                    best.peer_shm_name = pm.shm_name;
                    best.ckpt_slot = cc.slot;
                    best.ckpt_gen = cc.gen;
                    best.prefix_len = cc.prefix_len;
                    best.replay_min_pos = cc.replay_min_pos;
                    best.full_40l = cc.full_40l;
                    best.num_blocks = cc.num_blocks;
                    best.ckpt_bytes = cc.ckpt_bytes;
                    best.full_key = cc.full_key;
                    best.anchor_key = cc.anchor_key;
                }
            }
        }
    }
    if (!best.found) ++stats_.peer_misses;
    return best;
}

bool PrefixPeerManager::import_hit_into_local(const PeerHit& hit, const std::vector<int32_t>& prompt,
                                              PrefixRadixDir& local_dir, PrefixShmPool& local_pool,
                                              std::vector<std::pair<bool, int32_t>>* out_evicted,
                                              const std::vector<VlPrefixSpan>* vl_spans) {
    if (!hit.found || hit.peer_index >= peers_.size() || !peers_[hit.peer_index]) return false;
    auto& pm = *peers_[hit.peer_index];
    if (!pm.ro_base || pm.hdr()->ready.load(std::memory_order_acquire) != 1u) return false;
    if (hit.ckpt_slot < 0 || uint32_t(hit.ckpt_slot) >= pm.max_ckpts) return false;
    if (int(prompt.size()) <= hit.prefix_len) return false;

    const uint64_t t0 = peer_monotonic_ns();
    const PeerCkptMeta* cm = pm.ckpt_meta(uint32_t(hit.ckpt_slot));

    // 1. Acquire short-lived peer read lease & re-verify ckpt gen unchanged (seq_cst Dekker + seqlock barrier!).
    uint64_t lease_token = 0ull;
    const int lease_idx = acquire_peer_lease_raw(hit.peer_index, hit.ckpt_slot, hit.ckpt_gen, 0, 0, &lease_token);
    struct LeaseGuard {
        PrefixPeerManager* mgr;
        size_t pi;
        int li;
        uint64_t tok;
        ~LeaseGuard() { if (li >= 0) mgr->release_peer_lease_raw(pi, li, tok); }
    } lease_guard{this, hit.peer_index, lease_idx, lease_token};

    const uint64_t g1 = cm->gen.load(std::memory_order_seq_cst);
    if (g1 != hit.ckpt_gen || g1 < 2ull || (g1 & 1ull) != 0ull) {
        ++stats_.peer_gen_conflicts;
        pm.cached_dir_epoch = 0;
        return false;
    }

    const uint32_t n_blocks = cm->num_blocks;
    const uint32_t ckpt_bytes = cm->ckpt_bytes;
    const uint64_t expect_ckpt_b = layout_.ckpt_bytes(hit.prefix_len, hit.full_40l);
    const uint32_t bs_off = align4_u32(ckpt_bytes);
    const uint64_t total_ckpt_blob = uint64_t(bs_off) + uint64_t(n_blocks) * sizeof(uint32_t);
    if (n_blocks != hit.num_blocks || ckpt_bytes != uint32_t(expect_ckpt_b) ||
        n_blocks > kPrefixPeerMaxBlockSlots || total_ckpt_blob > pm.ckpt_stride) {
        ++stats_.peer_checksum_rejects;
        return false;
    }

    // 2. Copy ckpt payload + block_slots from PROT_READ peer shm and verify checksum64 + seqlock gen!
    const uint8_t* peer_ckpt_src = pm.ckpt_data(uint32_t(hit.ckpt_slot));
    std::vector<uint8_t> ckpt_tmp(static_cast<size_t>(total_ckpt_blob));
    std::memcpy(ckpt_tmp.data(), peer_ckpt_src, size_t(total_ckpt_blob));
    const uint64_t expected_ckpt_csum = cm->payload_checksum;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (cm->gen.load(std::memory_order_relaxed) != g1) {
        ++stats_.peer_gen_conflicts;
        pm.cached_dir_epoch = 0;
        return false;
    }
    if (PrefixHash128::checksum64(ckpt_tmp.data(), ckpt_tmp.size()) != expected_ckpt_csum) {
        ++stats_.peer_checksum_rejects;
        return false;
    }
    std::vector<uint32_t> peer_bslots(n_blocks);
    std::memcpy(peer_bslots.data(), ckpt_tmp.data() + bs_off, size_t(n_blocks) * sizeof(uint32_t));
    for (uint32_t bs : peer_bslots) {
        if (bs >= pm.max_blocks) {
            ++stats_.peer_checksum_rejects;
            return false;
        }
    }

    // 3. Allocate local slots in peer's own PrefixRadixDir (reusing any already-local prefix blocks!).
    auto plan = local_dir.prepare_save(prompt.data(), hit.prefix_len, hit.replay_min_pos, hit.full_40l, vl_spans);
    if (out_evicted) {
        for (const auto& ev : plan.evicted_slots) out_evicted->emplace_back(ev.is_ckpt, ev.slot);
    }
    if (!plan.should_save) {
        // Distinguish "already resident locally" from "local pool OOM / all slots leased"!
        if (local_dir.has_resident_ckpt(prompt.data(), hit.prefix_len, hit.full_40l, vl_spans)) {
            ++stats_.peer_hits;
            return true;
        }
        return false;
    }

    // 4. Copy ONLY missing blocks [first_new_block .. n_blocks) directly from PROT_READ peer shm -> local pool,
    //    verifying seqlock gen + PrefixHash128 + checksum64 on EVERY SINGLE BLOCK (parallel across cores on shm)!
    uint64_t bytes_copied = ckpt_bytes;
    auto copy_range = [&](int k_begin, int k_end, std::atomic<int>& fail_code) {
        // fail_code: 0 = ok, 1 = gen_conflict, 2 = checksum_reject
        for (int k = k_begin; k < k_end; ++k) {
            if (fail_code.load(std::memory_order_relaxed) != 0) return;
            const int b = plan.first_new_block + k;
            const uint32_t pbs = peer_bslots[size_t(b)];
            const PeerBlockMeta* bm = pm.blk_meta(pbs);
            const uint64_t bg1 = bm->gen.load(std::memory_order_acquire);
            if (bg1 < 2ull || (bg1 & 1ull) != 0ull) {
                int exp = 0;
                fail_code.compare_exchange_strong(exp, 1, std::memory_order_relaxed);
                return;
            }
            const PrefixHash128 bkey = plan.new_block_keys[size_t(k)];
            const uint64_t bm_h1 = bm->key_h1;
            const uint64_t bm_h2 = bm->key_h2;
            const uint64_t bm_csum = bm->payload_checksum;
            if (bm_h1 != bkey.h1 || bm_h2 != bkey.h2) {
                int exp = 0;
                fail_code.compare_exchange_strong(exp, 1, std::memory_order_relaxed);
                return;
            }
            uint8_t* dst = local_pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)]));
            std::memcpy(dst, pm.blk_data(pbs), size_t(layout_.block_bytes));
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t bg2 = bm->gen.load(std::memory_order_relaxed);
            if (bg2 != bg1) {
                int exp = 0;
                fail_code.compare_exchange_strong(exp, 1, std::memory_order_relaxed);
                return;
            }
            if (PrefixHash128::checksum64(dst, size_t(layout_.block_bytes)) != bm_csum) {
                int exp = 0;
                fail_code.compare_exchange_strong(exp, 2, std::memory_order_relaxed);
                return;
            }
        }
    };

    std::atomic<int> fail_code{0};
    if (local_pool.shm_share() && plan.num_new_blocks >= 16) {
        const int n_threads = std::min<int>(8, std::max<int>(2, plan.num_new_blocks / 16));
        std::vector<std::thread> workers;
        workers.reserve(size_t(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            const int kb = (plan.num_new_blocks * t) / n_threads;
            const int ke = (plan.num_new_blocks * (t + 1)) / n_threads;
            workers.emplace_back(copy_range, kb, ke, std::ref(fail_code));
        }
        copy_range(0, plan.num_new_blocks / n_threads, fail_code);
        for (auto& w : workers) w.join();
    } else {
        copy_range(0, plan.num_new_blocks, fail_code);
    }

    const int fc = fail_code.load(std::memory_order_relaxed);
    if (fc != 0) {
        local_dir.abort_save(plan);
        if (fc == 1) {
            ++stats_.peer_gen_conflicts;
            pm.cached_dir_epoch = 0;
        } else {
            ++stats_.peer_checksum_rejects;
        }
        return false;
    }
    bytes_copied += uint64_t(plan.num_new_blocks) * layout_.block_bytes;

    // 5. Final ckpt gen check + write local ckpt + commit into local Radix directory!
    std::atomic_thread_fence(std::memory_order_acquire);
    if (cm->gen.load(std::memory_order_relaxed) != g1) {
        local_dir.abort_save(plan);
        ++stats_.peer_gen_conflicts;
        pm.cached_dir_epoch = 0;
        return false;
    }
    std::memcpy(local_pool.ckpt_ptr(uint32_t(plan.ckpt_slot)), ckpt_tmp.data(), ckpt_bytes);
    local_dir.commit_save(plan, prompt.data());

    ++stats_.peer_hits;
    stats_.peer_bytes_copied += bytes_copied;
    stats_.last_restore_copy_ms = double(peer_monotonic_ns() - t0) * 1e-6;
    return true;
}

PrefixPeerStats PrefixPeerManager::stats() const noexcept {
    PrefixPeerStats s = stats_;
    s.peers_mounted = peers_.size();
    return s;
}

// ============================================================================
// PrefixDiskStore (Post-9 L2: Production NVMe Zero-Conversion mmap Persistence)
// ============================================================================

struct PrefixDiskStore::Impl {
    struct DiskBlockEntry {
        PrefixHash128 key{};
        PrefixHash128 mm_salt{};
        std::string path;
        uint64_t file_bytes = 0;
        uint32_t ref_count = 0;
        uint64_t lru_tick = 0;
        bool payload_verified = false;
    };

    struct DiskCkptEntry {
        std::string path;
        PrefixHash128 full_key{};
        int prefix_len = 0;
        bool full_40l = false;
        uint64_t file_bytes = 0;
        uint64_t lru_tick = 0;
        std::vector<PrefixHash128> block_keys;
    };

    struct PersistJob {
        std::vector<PrefixDiskStore::PendingBlockData> blocks;
        PrefixDiskStore::DiskCkptMeta meta;
        std::vector<uint8_t> ckpt_payload;
        uint64_t mem_bytes = 0;
    };

    mutable std::mutex mu;
    std::unordered_map<Hash128Key, DiskBlockEntry, Hash128KeyHasher> disk_blocks;
    std::unordered_map<Hash128Key, uint32_t, Hash128KeyHasher> in_flight_blocks;
    std::unordered_map<std::string, uint32_t> in_flight_ckpts;
    std::unordered_map<std::string, DiskCkptEntry> disk_ckpts;
    uint64_t disk_used_bytes = 0;
    uint64_t lru_clock = 0;
    uint64_t disk_evictions = 0;
    uint64_t disk_writes = 0;
    uint64_t disk_write_errors = 0;
    uint64_t disk_corrupt_rejects = 0;
    uint64_t disk_fingerprint_mismatches = 0;
    uint64_t disk_async_dropped = 0;
    double last_save_ms = 0.0;
    double last_load_ms = 0.0;

    // Async persistence worker state
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable done_cv;
    std::deque<PersistJob> queue;
    uint64_t queued_bytes = 0;
    bool worker_busy = false;
    bool stopping = false;
    std::thread worker_thread;
    std::atomic<uint64_t> async_pending{0};
};

PrefixDiskStore::PrefixDiskStore() : impl_(std::make_unique<Impl>()) {}

PrefixDiskStore::~PrefixDiskStore() {
    shutdown();
}

void PrefixDiskStore::init(const std::string& dir, const PrefixKvLayout& layout) {
    Config cfg;
    cfg.dir = dir;
    cfg.model_fingerprint = layout.model_fingerprint;
    init(cfg, layout);
}

void PrefixDiskStore::init(const Config& cfg, const PrefixKvLayout& layout) {
    shutdown();

    dir_.clear();
    layout_hash_ = layout.layout_hash;
    model_fp_ = (cfg.model_fingerprint.h1 != 0ull || cfg.model_fingerprint.h2 != 0ull)
                    ? cfg.model_fingerprint
                    : layout.model_fingerprint;
    max_disk_bytes_ = cfg.max_disk_bytes;
    async_writes_ = cfg.async_writes;
    io_threads_ = std::clamp<uint32_t>(cfg.io_threads, 1u, 16u);
    max_async_queue_bytes_ = std::max<uint64_t>(cfg.max_async_queue_bytes, 16ull << 20);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->disk_blocks.clear();
        impl_->in_flight_blocks.clear();
        impl_->in_flight_ckpts.clear();
        impl_->disk_ckpts.clear();
        impl_->disk_used_bytes = 0;
        impl_->lru_clock = 0;
        impl_->disk_evictions = 0;
        impl_->disk_writes = 0;
        impl_->disk_write_errors = 0;
        impl_->disk_corrupt_rejects = 0;
        impl_->disk_fingerprint_mismatches = 0;
        impl_->disk_async_dropped = 0;
        impl_->last_save_ms = 0.0;
        impl_->last_load_ms = 0.0;
    }

    if (cfg.dir.empty()) return;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(fs::path(cfg.dir) / "blocks", ec);
    if (ec) {
        std::fprintf(stderr, "[prefix_disk] WARNING: failed to create %s/blocks (%s), disabling L2/L3 NVMe cache\n",
                     cfg.dir.c_str(), ec.message().c_str());
        return;
    }
    fs::create_directories(fs::path(cfg.dir) / "ckpts", ec);
    if (ec) {
        std::fprintf(stderr, "[prefix_disk] WARNING: failed to create %s/ckpts (%s), disabling L2/L3 NVMe cache\n",
                     cfg.dir.c_str(), ec.message().c_str());
        return;
    }

    // Writability probe (fail-closed if directory is read-only / unwritable).
    const std::string probe_path = cfg.dir + "/.g2m_probe." + std::to_string(::getpid()) + "." +
                                   std::to_string(++tmp_seq_);
    const int pfd = ::open(probe_path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (pfd < 0) {
        std::fprintf(stderr, "[prefix_disk] WARNING: directory %s is not writable (%s), disabling L2/L3 NVMe cache\n",
                     cfg.dir.c_str(), std::strerror(errno));
        return;
    }
    ::close(pfd);
    ::unlink(probe_path.c_str());

    dir_ = cfg.dir;
    sweep_stale_tmp_files();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        bootstrap_index_locked();
        if (max_disk_bytes_ > 0 && impl_->disk_used_bytes > max_disk_bytes_) {
            enforce_budget_locked("");
        }
    }
    enabled_.store(true, std::memory_order_release);

    if (async_writes_) {
        {
            std::lock_guard<std::mutex> qlk(impl_->q_mu);
            impl_->stopping = false;
            impl_->worker_busy = false;
            impl_->queue.clear();
            impl_->queued_bytes = 0;
        }
        impl_->async_pending.store(0, std::memory_order_relaxed);
        impl_->worker_thread = std::thread([this]() {
            while (true) {
                Impl::PersistJob job;
                {
                    std::unique_lock<std::mutex> lk(impl_->q_mu);
                    impl_->q_cv.wait(lk, [&]() { return impl_->stopping || !impl_->queue.empty(); });
                    if (impl_->queue.empty()) {
                        if (impl_->stopping) break;
                        continue;
                    }
                    job = std::move(impl_->queue.front());
                    impl_->queue.pop_front();
                    impl_->queued_bytes = (impl_->queued_bytes >= job.mem_bytes)
                                              ? (impl_->queued_bytes - job.mem_bytes)
                                              : 0;
                    impl_->worker_busy = true;
                }
                (void)execute_persist_batch_sync(job.blocks, job.meta,
                                                 job.ckpt_payload.data(), job.ckpt_payload.size());
                {
                    const std::string cpath = ckpt_path(job.meta.full_key, job.meta.prefix_len, job.meta.full_40l);
                    std::lock_guard<std::mutex> mlk(impl_->mu);
                    for (const auto& bk : job.meta.block_keys) {
                        auto it = impl_->in_flight_blocks.find({bk.h1, bk.h2});
                        if (it != impl_->in_flight_blocks.end()) {
                            if (it->second <= 1u) impl_->in_flight_blocks.erase(it);
                            else --it->second;
                        }
                    }
                    auto cit = impl_->in_flight_ckpts.find(cpath);
                    if (cit != impl_->in_flight_ckpts.end()) {
                        if (cit->second <= 1u) impl_->in_flight_ckpts.erase(cit);
                        else --cit->second;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(impl_->q_mu);
                    impl_->worker_busy = false;
                    const uint64_t prev = impl_->async_pending.load(std::memory_order_relaxed);
                    if (prev > 0) impl_->async_pending.fetch_sub(1, std::memory_order_release);
                    if (impl_->queue.empty()) {
                        impl_->done_cv.notify_all();
                    }
                }
            }
        });
    }
}

void PrefixDiskStore::flush() {
    if (!impl_) return;
    std::unique_lock<std::mutex> lk(impl_->q_mu);
    impl_->done_cv.wait(lk, [&]() { return impl_->queue.empty() && !impl_->worker_busy; });
}

void PrefixDiskStore::shutdown() {
    if (!impl_) return;
    if (impl_->worker_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->q_mu);
            impl_->stopping = true;
        }
        impl_->q_cv.notify_all();
        impl_->worker_thread.join();
    }
    enabled_.store(false, std::memory_order_release);
}

bool PrefixDiskStore::enabled() const noexcept {
    return enabled_.load(std::memory_order_acquire);
}

uint64_t PrefixDiskStore::async_pending() const noexcept {
    return impl_ ? impl_->async_pending.load(std::memory_order_acquire) : 0ull;
}

PrefixDiskStats PrefixDiskStore::stats() const {
    PrefixDiskStats st;
    st.enabled = enabled();
    st.async_writes = async_writes_;
    st.disk_budget_bytes = max_disk_bytes_;
    st.disk_async_pending = async_pending();
    if (!impl_) return st;
    std::lock_guard<std::mutex> lk(impl_->mu);
    st.disk_used_bytes = impl_->disk_used_bytes;
    st.disk_blocks = impl_->disk_blocks.size();
    st.disk_ckpts = impl_->disk_ckpts.size();
    st.disk_evictions = impl_->disk_evictions;
    st.disk_writes = impl_->disk_writes;
    st.disk_write_errors = impl_->disk_write_errors;
    st.disk_corrupt_rejects = impl_->disk_corrupt_rejects;
    st.disk_fingerprint_mismatches = impl_->disk_fingerprint_mismatches;
    st.disk_async_dropped = impl_->disk_async_dropped;
    st.last_save_ms = impl_->last_save_ms;
    st.last_load_ms = impl_->last_load_ms;
    return st;
}

void PrefixDiskStore::record_load_ms(double ms) const noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->last_load_ms = ms;
}

void PrefixDiskStore::sweep_stale_tmp_files() const {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const char* sub : {"blocks", "ckpts"}) {
        for (const auto& ent : fs::directory_iterator(fs::path(dir_) / sub, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string name = ent.path().filename().string();
            if (name.find(".tmp.") != std::string::npos) {
                ::unlink(ent.path().c_str());
            }
        }
    }
}

void PrefixDiskStore::bootstrap_index_locked() {
    namespace fs = std::filesystem;
    std::error_code ec;
    constexpr int32_t kMaxCkptPrefixTokens = 4 * 1024 * 1024;  // 4M tokens header sanity bound

    struct ScannedBlock {
        Impl::DiskBlockEntry entry;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
    };
    struct ScannedCkpt {
        Impl::DiskCkptEntry entry;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
    };
    std::vector<ScannedBlock> scanned_blocks;
    std::vector<ScannedCkpt> scanned_ckpts;

    // 1. Scan blocks/ directory and collect all v2 blocks matching (layout_hash_, model_fp_)
    for (const auto& ent : fs::directory_iterator(fs::path(dir_) / "blocks", ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() < 4 || p.compare(p.size() - 4, 4, ".g2b") != 0) continue;
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            continue;
        }
        if (uint64_t(st.st_size) < sizeof(BlockFileHeader)) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        BlockFileHeader hdr{};
        const bool rd_ok = read_all_fd(fd, &hdr, sizeof(hdr));
        ::close(fd);
        if (!rd_ok || hdr.magic != kBlockFileMagic) {
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        if (hdr.version != kDiskFormatVersion) {
            ++impl_->disk_fingerprint_mismatches;
            continue;
        }
        if (compute_header_crc32(hdr) != hdr.header_crc32) {
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        if (hdr.layout_hash != layout_hash_ || hdr.model_fp_h1 != model_fp_.h1 || hdr.model_fp_h2 != model_fp_.h2) {
            ++impl_->disk_fingerprint_mismatches;
            continue;
        }
        if (uint64_t(st.st_size) != sizeof(BlockFileHeader) + hdr.payload_bytes) {
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        ScannedBlock sb;
        sb.entry.key = {hdr.key_h1, hdr.key_h2};
        sb.entry.mm_salt = {hdr.mm_salt_h1, hdr.mm_salt_h2};
        sb.entry.path = p;
        sb.entry.file_bytes = uint64_t(st.st_size);
        sb.entry.ref_count = 0;
        sb.mtime_sec = int64_t(st.st_mtim.tv_sec);
        sb.mtime_nsec = int64_t(st.st_mtim.tv_nsec);
        scanned_blocks.push_back(std::move(sb));
    }

    std::sort(scanned_blocks.begin(), scanned_blocks.end(),
              [](const ScannedBlock& a, const ScannedBlock& b) {
                  if (a.mtime_sec != b.mtime_sec) return a.mtime_sec < b.mtime_sec;
                  if (a.mtime_nsec != b.mtime_nsec) return a.mtime_nsec < b.mtime_nsec;
                  return a.entry.path < b.entry.path;
              });
    for (auto& sb : scanned_blocks) {
        sb.entry.lru_tick = ++impl_->lru_clock;
        impl_->disk_used_bytes += sb.entry.file_bytes;
        impl_->disk_blocks.emplace(Hash128Key{sb.entry.key.h1, sb.entry.key.h2}, std::move(sb.entry));
    }

    // 2. Scan ckpts/ directory, sort chronologically by nanosecond mtime (fixes cross-restart LRU order!),
    //    and build ref-counts for matching checkpoints
    for (const auto& ent : fs::directory_iterator(fs::path(dir_) / "ckpts", ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() < 4 || p.compare(p.size() - 4, 4, ".g2c") != 0) continue;
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            continue;
        }
        if (uint64_t(st.st_size) < sizeof(CkptFileHeader)) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        CkptFileHeader hdr{};
        const bool rd_ok = read_all_fd(fd, &hdr, sizeof(hdr));
        if (!rd_ok || hdr.magic != kCkptFileMagic) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        if (hdr.version != kDiskFormatVersion) {
            ::close(fd);
            ++impl_->disk_fingerprint_mismatches;
            continue;
        }
        if (compute_header_crc32(hdr) != hdr.header_crc32) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        if (hdr.layout_hash != layout_hash_ || hdr.model_fp_h1 != model_fp_.h1 || hdr.model_fp_h2 != model_fp_.h2) {
            ::close(fd);
            ++impl_->disk_fingerprint_mismatches;
            continue;
        }
        if (hdr.prefix_len < PrefixKvLayout::kBlockTokens || hdr.prefix_len > kMaxCkptPrefixTokens ||
            (hdr.prefix_len & 1) != 0 ||
            hdr.num_blocks != uint32_t(hdr.prefix_len / PrefixKvLayout::kBlockTokens)) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        const bool has_vl = (hdr.flags & kCkptFlagHasVl) != 0u;
        const uint64_t tok_bytes = uint64_t(hdr.prefix_len) * sizeof(int32_t);
        const uint64_t key_bytes = uint64_t(hdr.num_blocks) * sizeof(PrefixHash128);
        const uint64_t salt_bytes = has_vl ? (uint64_t(hdr.num_blocks) * sizeof(PrefixHash128)) : 0ull;
        const uint64_t mid_bytes = tok_bytes + key_bytes + salt_bytes;
        const uint64_t expect_sz = sizeof(CkptFileHeader) + mid_bytes + hdr.payload_bytes;
        if (uint64_t(st.st_size) != expect_sz) {
            ::close(fd);
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        std::vector<uint8_t> mid(static_cast<size_t>(mid_bytes));
        const bool mid_ok = read_all_fd(fd, mid.data(), mid.size());
        ::close(fd);
        if (!mid_ok ||
            PrefixHash128::checksum64(mid.data(), mid.size()) != hdr.meta_checksum ||
            PrefixHash128::crc32(mid.data(), mid.size()) != hdr.meta_crc32) {
            ++impl_->disk_corrupt_rejects;
            continue;
        }
        std::vector<PrefixHash128> bkeys(hdr.num_blocks);
        if (key_bytes > 0) std::memcpy(bkeys.data(), mid.data() + tok_bytes, size_t(key_bytes));

        ScannedCkpt sc;
        sc.entry.path = p;
        sc.entry.full_key = {hdr.full_h1, hdr.full_h2};
        sc.entry.prefix_len = hdr.prefix_len;
        sc.entry.full_40l = (hdr.flags & kCkptFlagFull40L) != 0u;
        sc.entry.file_bytes = uint64_t(st.st_size);
        sc.entry.block_keys = std::move(bkeys);
        sc.mtime_sec = int64_t(st.st_mtim.tv_sec);
        sc.mtime_nsec = int64_t(st.st_mtim.tv_nsec);
        scanned_ckpts.push_back(std::move(sc));
    }

    std::sort(scanned_ckpts.begin(), scanned_ckpts.end(),
              [](const ScannedCkpt& a, const ScannedCkpt& b) {
                  if (a.mtime_sec != b.mtime_sec) return a.mtime_sec < b.mtime_sec;
                  if (a.mtime_nsec != b.mtime_nsec) return a.mtime_nsec < b.mtime_nsec;
                  return a.entry.path < b.entry.path;
              });
    for (auto& sc : scanned_ckpts) {
        sc.entry.lru_tick = ++impl_->lru_clock;
        for (const auto& bk : sc.entry.block_keys) {
            auto bit = impl_->disk_blocks.find({bk.h1, bk.h2});
            if (bit != impl_->disk_blocks.end()) {
                ++bit->second.ref_count;
            }
        }
        impl_->disk_used_bytes += sc.entry.file_bytes;
        const std::string p = sc.entry.path;
        impl_->disk_ckpts.emplace(p, std::move(sc.entry));
    }
}

void PrefixDiskStore::enforce_budget_locked(const std::string& protected_ckpt_path) {
    if (max_disk_bytes_ == 0ull) return;
    auto is_block_inflight = [&](const Hash128Key& hk) noexcept -> bool {
        auto iit = impl_->in_flight_blocks.find(hk);
        return iit != impl_->in_flight_blocks.end() && iit->second > 0u;
    };
    while (impl_->disk_used_bytes > max_disk_bytes_) {
        std::string victim_path;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& [path, ce] : impl_->disk_ckpts) {
            if (path == protected_ckpt_path) continue;
            if (ce.lru_tick < best_tick) {
                best_tick = ce.lru_tick;
                victim_path = path;
            }
        }
        if (!victim_path.empty()) {
            auto it = impl_->disk_ckpts.find(victim_path);
            if (it != impl_->disk_ckpts.end()) {
                const auto ce = std::move(it->second);
                impl_->disk_ckpts.erase(it);
                ::unlink(ce.path.c_str());
                impl_->disk_used_bytes = (impl_->disk_used_bytes >= ce.file_bytes)
                                             ? (impl_->disk_used_bytes - ce.file_bytes)
                                             : 0ull;
                ++impl_->disk_evictions;
                for (const auto& bk : ce.block_keys) {
                    const Hash128Key hk{bk.h1, bk.h2};
                    auto bit = impl_->disk_blocks.find(hk);
                    if (bit != impl_->disk_blocks.end()) {
                        if (bit->second.ref_count > 0) --bit->second.ref_count;
                        if (bit->second.ref_count == 0 && !is_block_inflight(hk)) {
                            ::unlink(bit->second.path.c_str());
                            impl_->disk_used_bytes = (impl_->disk_used_bytes >= bit->second.file_bytes)
                                                         ? (impl_->disk_used_bytes - bit->second.file_bytes)
                                                         : 0ull;
                            impl_->disk_blocks.erase(bit);
                            ++impl_->disk_evictions;
                        }
                    }
                }
            }
            continue;
        }
        // Fallback: evict oldest unreferenced orphan block (never unlink blocks pinned by queued PersistJobs)
        Hash128Key orphan_key{};
        bool found_orphan = false;
        uint64_t best_btick = std::numeric_limits<uint64_t>::max();
        for (const auto& [hk, be] : impl_->disk_blocks) {
            if (be.ref_count == 0 && !is_block_inflight(hk) && be.lru_tick < best_btick) {
                best_btick = be.lru_tick;
                orphan_key = hk;
                found_orphan = true;
            }
        }
        if (!found_orphan) break;
        auto bit = impl_->disk_blocks.find(orphan_key);
        if (bit != impl_->disk_blocks.end()) {
            ::unlink(bit->second.path.c_str());
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= bit->second.file_bytes)
                                         ? (impl_->disk_used_bytes - bit->second.file_bytes)
                                         : 0ull;
            impl_->disk_blocks.erase(bit);
            ++impl_->disk_evictions;
        }
    }
}

std::string PrefixDiskStore::block_path(PrefixHash128 key) const {
    return dir_ + "/blocks/" + key.hex() + ".g2b";
}

std::string PrefixDiskStore::ckpt_path(PrefixHash128 full_key, int prefix_len, bool full_40l) const {
    return dir_ + "/ckpts/" + full_key.hex() + "_" + std::to_string(prefix_len) +
           (full_40l ? "_40l.g2c" : "_21l.g2c");
}

bool PrefixDiskStore::has_block_indexed(PrefixHash128 key) const {
    if (!enabled() || !impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->disk_blocks.find({key.h1, key.h2}) != impl_->disk_blocks.end();
}

bool PrefixDiskStore::has_block_verified(PrefixHash128 key) const {
    if (!enabled() || !impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->disk_blocks.find({key.h1, key.h2});
    return it != impl_->disk_blocks.end() && it->second.payload_verified;
}

bool PrefixDiskStore::has_block_verified_or_inflight(PrefixHash128 key) const {
    if (!enabled() || !impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->disk_blocks.find({key.h1, key.h2});
    if (it != impl_->disk_blocks.end() && it->second.payload_verified) return true;
    auto iit = impl_->in_flight_blocks.find({key.h1, key.h2});
    return iit != impl_->in_flight_blocks.end() && iit->second > 0u;
}

bool PrefixDiskStore::has_ckpt_verified(PrefixHash128 full_key, int prefix_len, bool full_40l) const {
    if (!enabled() || !impl_) return false;
    const std::string p = ckpt_path(full_key, prefix_len, full_40l);
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->disk_ckpts.find(p) != impl_->disk_ckpts.end();
}

bool PrefixDiskStore::has_ckpt_inflight(PrefixHash128 full_key, int prefix_len, bool full_40l) const {
    if (!enabled() || !impl_) return false;
    const std::string p = ckpt_path(full_key, prefix_len, full_40l);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->in_flight_ckpts.find(p);
    return it != impl_->in_flight_ckpts.end() && it->second > 0u;
}

bool PrefixDiskStore::has_block(PrefixHash128 key) const {
    if (!enabled()) return false;
    struct stat st{};
    return (::stat(block_path(key).c_str(), &st) == 0) && S_ISREG(st.st_mode);
}

bool PrefixDiskStore::write_atomic(const std::string& final_path,
                                   const void* hdr, size_t hdr_bytes,
                                   const void* mid, size_t mid_bytes,
                                   const void* payload, size_t payload_bytes,
                                   uint64_t* out_written_bytes) {
    const uint64_t seq = tmp_seq_.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    const std::string tmp_path =
        final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
    const int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) return false;
    bool ok = true;
    if (hdr && hdr_bytes > 0) ok = ok && write_all_fd(fd, hdr, hdr_bytes);
    if (mid && mid_bytes > 0) ok = ok && write_all_fd(fd, mid, mid_bytes);
    if (payload && payload_bytes > 0) ok = ok && write_all_fd(fd, payload, payload_bytes);
    if (ok) ok = (::fdatasync(fd) == 0);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (out_written_bytes) {
        *out_written_bytes = uint64_t(hdr_bytes) + uint64_t(mid_bytes) + uint64_t(payload_bytes);
    }
    return true;
}

bool PrefixDiskStore::save_block(PrefixHash128 key, const uint8_t* data, size_t bytes,
                                 PrefixHash128 mm_salt) {
    if (!enabled() || !data || bytes == 0) return false;
    const std::string path = block_path(key);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end() && it->second.mm_salt == mm_salt && it->second.payload_verified) {
            struct stat st{};
            if (::stat(path.c_str(), &st) == 0 && size_t(st.st_size) == sizeof(BlockFileHeader) + bytes) {
                it->second.lru_tick = ++impl_->lru_clock;
                return true;  // already persisted & verified for this (layout_hash, model_fp, mm_salt)
            }
        }
    }
    BlockFileHeader hdr;
    hdr.layout_hash = layout_hash_;
    hdr.model_fp_h1 = model_fp_.h1;
    hdr.model_fp_h2 = model_fp_.h2;
    hdr.key_h1 = key.h1;
    hdr.key_h2 = key.h2;
    hdr.mm_salt_h1 = mm_salt.h1;
    hdr.mm_salt_h2 = mm_salt.h2;
    hdr.payload_bytes = uint64_t(bytes);
    hdr.payload_checksum = PrefixHash128::checksum64(data, bytes);
    hdr.payload_crc32 = PrefixHash128::crc32(data, bytes);
    hdr.flags = (mm_salt.h1 != 0ull || mm_salt.h2 != 0ull) ? kBlockFlagHasVl : 0u;
    hdr.header_crc32 = compute_header_crc32(hdr);

    uint64_t written = 0;
    if (!write_atomic(path, &hdr, sizeof(hdr), nullptr, 0, data, bytes, &written)) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_write_errors;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end()) {
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - it->second.file_bytes)
                                         : 0ull;
            it->second.mm_salt = mm_salt;
            it->second.file_bytes = written;
            it->second.lru_tick = ++impl_->lru_clock;
            it->second.payload_verified = true;
        } else {
            Impl::DiskBlockEntry be;
            be.key = key;
            be.mm_salt = mm_salt;
            be.path = path;
            be.file_bytes = written;
            be.ref_count = 0;
            be.lru_tick = ++impl_->lru_clock;
            be.payload_verified = true;
            impl_->disk_blocks.emplace(Hash128Key{key.h1, key.h2}, std::move(be));
        }
        impl_->disk_used_bytes += written;
        ++impl_->disk_writes;
    }
    return true;
}

bool PrefixDiskStore::load_block(PrefixHash128 key, uint8_t* dst, size_t expected_bytes,
                                 PrefixHash128 expected_mm_salt) const {
    if (!enabled() || !dst || expected_bytes == 0) return false;
    const std::string path = block_path(key);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = (st.st_size > 0) ? uint64_t(st.st_size) : 0ull;
    if (fsz < sizeof(BlockFileHeader)) {
        ::close(fd);
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_corrupt_rejects;
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end()) {
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - it->second.file_bytes)
                                         : 0ull;
            impl_->disk_blocks.erase(it);
        }
        return false;
    }

    void* map = ::mmap(nullptr, size_t(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return false;
    (void)::madvise(map, size_t(fsz), MADV_WILLNEED | MADV_SEQUENTIAL);

    BlockFileHeader hdr{};
    std::memcpy(&hdr, map, sizeof(hdr));

    auto reject_corrupt = [&]() {
        ::munmap(map, size_t(fsz));
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_corrupt_rejects;
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end()) {
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - it->second.file_bytes)
                                         : 0ull;
            impl_->disk_blocks.erase(it);
        }
        return false;
    };
    auto reject_mismatch = [&]() {
        ::munmap(map, size_t(fsz));
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_fingerprint_mismatches;
        return false;
    };

    if (hdr.magic != kBlockFileMagic) return reject_corrupt();
    if (hdr.version != kDiskFormatVersion) return reject_mismatch();
    if (compute_header_crc32(hdr) != hdr.header_crc32) return reject_corrupt();
    if (hdr.layout_hash != layout_hash_ || hdr.model_fp_h1 != model_fp_.h1 || hdr.model_fp_h2 != model_fp_.h2) {
        return reject_mismatch();
    }
    if (hdr.mm_salt_h1 != expected_mm_salt.h1 || hdr.mm_salt_h2 != expected_mm_salt.h2) {
        ::munmap(map, size_t(fsz));
        return false;  // VL salt mismatch: fail-closed without deleting valid file
    }
    if (hdr.key_h1 != key.h1 || hdr.key_h2 != key.h2 ||
        hdr.payload_bytes != uint64_t(expected_bytes) ||
        fsz != sizeof(BlockFileHeader) + uint64_t(expected_bytes)) {
        return reject_corrupt();
    }

    // Zero-conversion raw copy from mmap page cache directly into /dev/shm block slot.
    std::memcpy(dst, static_cast<const uint8_t*>(map) + sizeof(BlockFileHeader), expected_bytes);
    ::munmap(map, size_t(fsz));

    if (PrefixHash128::checksum64(dst, expected_bytes) != hdr.payload_checksum ||
        PrefixHash128::crc32(dst, expected_bytes) != hdr.payload_crc32) {
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_corrupt_rejects;
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end()) {
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - it->second.file_bytes)
                                         : 0ull;
            impl_->disk_blocks.erase(it);
        }
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto it = impl_->disk_blocks.find({key.h1, key.h2});
        if (it != impl_->disk_blocks.end()) {
            it->second.lru_tick = ++impl_->lru_clock;
            it->second.payload_verified = true;
        }
    }
    return true;
}

bool PrefixDiskStore::save_ckpt(const DiskCkptMeta& meta, const uint8_t* payload, size_t payload_bytes) {
    if (!enabled() || !payload || payload_bytes == 0) return false;
    if (int(meta.tokens.size()) != meta.prefix_len) return false;
    const int n_blocks = meta.prefix_len / PrefixKvLayout::kBlockTokens;
    if (int(meta.block_keys.size()) != n_blocks) return false;

    const bool has_vl = meta.has_vl_salts && (int(meta.block_mm_salts.size()) == n_blocks);
    const std::string path = ckpt_path(meta.full_key, meta.prefix_len, meta.full_40l);
    const size_t tok_bytes = size_t(meta.prefix_len) * sizeof(int32_t);
    const size_t key_bytes = size_t(n_blocks) * sizeof(PrefixHash128);
    const size_t salt_bytes = has_vl ? (size_t(n_blocks) * sizeof(PrefixHash128)) : 0u;
    std::vector<uint8_t> mid(tok_bytes + key_bytes + salt_bytes);
    if (tok_bytes > 0) std::memcpy(mid.data(), meta.tokens.data(), tok_bytes);
    if (key_bytes > 0) std::memcpy(mid.data() + tok_bytes, meta.block_keys.data(), key_bytes);
    if (salt_bytes > 0) std::memcpy(mid.data() + tok_bytes + key_bytes, meta.block_mm_salts.data(), salt_bytes);

    CkptFileHeader hdr;
    hdr.flags = (meta.full_40l ? kCkptFlagFull40L : 0u) | (has_vl ? kCkptFlagHasVl : 0u);
    hdr.num_blocks = uint32_t(n_blocks);
    hdr.layout_hash = layout_hash_;
    hdr.model_fp_h1 = model_fp_.h1;
    hdr.model_fp_h2 = model_fp_.h2;
    hdr.anchor_h1 = meta.anchor_key.h1;
    hdr.anchor_h2 = meta.anchor_key.h2;
    hdr.full_h1 = meta.full_key.h1;
    hdr.full_h2 = meta.full_key.h2;
    hdr.tail_mm_salt_h1 = meta.tail_mm_salt.h1;
    hdr.tail_mm_salt_h2 = meta.tail_mm_salt.h2;
    hdr.prefix_len = meta.prefix_len;
    hdr.replay_min_pos = meta.replay_min_pos;
    hdr.payload_bytes = uint64_t(payload_bytes);
    hdr.meta_checksum = PrefixHash128::checksum64(mid.data(), mid.size());
    hdr.payload_checksum = PrefixHash128::checksum64(payload, payload_bytes);
    hdr.meta_crc32 = PrefixHash128::crc32(mid.data(), mid.size());
    hdr.payload_crc32 = PrefixHash128::crc32(payload, payload_bytes);
    hdr.header_crc32 = compute_header_crc32(hdr);

    uint64_t written = 0;
    if (!write_atomic(path, &hdr, sizeof(hdr), mid.data(), mid.size(), payload, payload_bytes, &written)) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_write_errors;
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto old_it = impl_->disk_ckpts.find(path);
        if (old_it != impl_->disk_ckpts.end()) {
            for (const auto& bk : old_it->second.block_keys) {
                auto bit = impl_->disk_blocks.find({bk.h1, bk.h2});
                if (bit != impl_->disk_blocks.end() && bit->second.ref_count > 0) {
                    --bit->second.ref_count;
                }
            }
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= old_it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - old_it->second.file_bytes)
                                         : 0ull;
            impl_->disk_ckpts.erase(old_it);
        }
        Impl::DiskCkptEntry ce;
        ce.path = path;
        ce.full_key = meta.full_key;
        ce.prefix_len = meta.prefix_len;
        ce.full_40l = meta.full_40l;
        ce.file_bytes = written;
        ce.lru_tick = ++impl_->lru_clock;
        ce.block_keys = meta.block_keys;
        for (const auto& bk : ce.block_keys) {
            auto bit = impl_->disk_blocks.find({bk.h1, bk.h2});
            if (bit != impl_->disk_blocks.end()) {
                ++bit->second.ref_count;
                bit->second.lru_tick = ce.lru_tick;
            }
        }
        impl_->disk_used_bytes += written;
        ++impl_->disk_writes;
        impl_->disk_ckpts.emplace(path, std::move(ce));
        enforce_budget_locked(path);
    }
    return true;
}

bool PrefixDiskStore::execute_persist_batch_sync(const std::vector<PendingBlockData>& blocks,
                                                 const DiskCkptMeta& meta,
                                                 const uint8_t* ckpt_payload, size_t ckpt_bytes) {
    if (!enabled()) return false;
    const uint64_t t0 = peer_monotonic_ns();
    std::atomic<bool> all_ok{true};
    if (!blocks.empty()) {
        const size_t n = blocks.size();
        const size_t n_thr = (n >= 4u && io_threads_ > 1u) ? std::min<size_t>(io_threads_, n) : 1u;
        auto run_range = [&](size_t b0, size_t b1) {
            for (size_t i = b0; i < b1; ++i) {
                if (!save_block(blocks[i].key, blocks[i].data.data(), blocks[i].data.size(), blocks[i].mm_salt)) {
                    all_ok.store(false, std::memory_order_relaxed);
                }
            }
        };
        if (n_thr > 1u) {
            std::vector<std::thread> workers;
            workers.reserve(n_thr - 1u);
            for (size_t t = 1; t < n_thr; ++t) {
                const size_t b0 = (n * t) / n_thr;
                const size_t b1 = (n * (t + 1)) / n_thr;
                workers.emplace_back(run_range, b0, b1);
            }
            run_range(0, n / n_thr);
            for (auto& w : workers) w.join();
        } else {
            run_range(0, n);
        }
        if (all_ok.load(std::memory_order_relaxed)) {
            fsync_dir_best_effort(dir_ + "/blocks");
        }
    }
    bool ok = all_ok.load(std::memory_order_relaxed);
    if (ok && ckpt_payload && ckpt_bytes > 0) {
        ok = save_ckpt(meta, ckpt_payload, ckpt_bytes);
        if (ok) fsync_dir_best_effort(dir_ + "/ckpts");
    }
    const double ms = double(peer_monotonic_ns() - t0) * 1e-6;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->last_save_ms = ms;
    }
    return ok;
}

bool PrefixDiskStore::persist_ckpt_batch(std::vector<PendingBlockData> blocks, DiskCkptMeta meta,
                                         std::vector<uint8_t> ckpt_payload) {
    if (!enabled() || ckpt_payload.empty()) return false;
    if (!async_writes_) {
        return execute_persist_batch_sync(blocks, meta, ckpt_payload.data(), ckpt_payload.size());
    }
    uint64_t mem_bytes = uint64_t(ckpt_payload.size());
    for (const auto& b : blocks) mem_bytes += uint64_t(b.data.size());
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        if (impl_->stopping) return false;
        if (!impl_->queue.empty() && impl_->queued_bytes + mem_bytes > max_async_queue_bytes_) {
            std::lock_guard<std::mutex> mlk(impl_->mu);
            ++impl_->disk_async_dropped;
            return false;
        }
        {
            const std::string cpath = ckpt_path(meta.full_key, meta.prefix_len, meta.full_40l);
            std::lock_guard<std::mutex> mlk(impl_->mu);
            // Pin ALL blocks referenced by meta.block_keys (including already-on-disk shared blocks!)
            // so enforce_budget_locked cannot unlink them while this PersistJob is queued/executing.
            for (const auto& bk : meta.block_keys) {
                ++impl_->in_flight_blocks[{bk.h1, bk.h2}];
            }
            ++impl_->in_flight_ckpts[cpath];
        }
        Impl::PersistJob job;
        job.blocks = std::move(blocks);
        job.meta = std::move(meta);
        job.ckpt_payload = std::move(ckpt_payload);
        job.mem_bytes = mem_bytes;
        impl_->queued_bytes += mem_bytes;
        impl_->queue.push_back(std::move(job));
        impl_->async_pending.fetch_add(1ull, std::memory_order_release);
    }
    impl_->q_cv.notify_one();
    return true;
}

std::vector<PrefixDiskStore::DiskCkptMeta> PrefixDiskStore::scan_ckpts() const {
    std::vector<DiskCkptMeta> out;
    if (!enabled()) return out;
    if (async_pending() > 0) {
        const_cast<PrefixDiskStore*>(this)->flush();
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(fs::path(dir_) / "ckpts", ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() < 4 || p.compare(p.size() - 4, 4, ".g2c") != 0) continue;

        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || uint64_t(st.st_size) < sizeof(CkptFileHeader)) {
            ::close(fd);
            continue;
        }
        CkptFileHeader hdr{};
        bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
        if (ok) {
            ok = (hdr.magic == kCkptFileMagic) &&
                 (hdr.version == kDiskFormatVersion) &&
                 (compute_header_crc32(hdr) == hdr.header_crc32) &&
                 (hdr.layout_hash == layout_hash_) &&
                 (hdr.model_fp_h1 == model_fp_.h1) &&
                 (hdr.model_fp_h2 == model_fp_.h2) &&
                 (hdr.prefix_len >= PrefixKvLayout::kBlockTokens) &&
                 (hdr.prefix_len <= 4 * 1024 * 1024) &&
                 ((hdr.prefix_len & 1) == 0) &&
                 (hdr.num_blocks == uint32_t(hdr.prefix_len / PrefixKvLayout::kBlockTokens));
        }
        const bool has_vl = (hdr.flags & kCkptFlagHasVl) != 0u;
        const uint64_t tok_bytes = uint64_t(hdr.prefix_len) * sizeof(int32_t);
        const uint64_t key_bytes = uint64_t(hdr.num_blocks) * sizeof(PrefixHash128);
        const uint64_t salt_bytes = has_vl ? (uint64_t(hdr.num_blocks) * sizeof(PrefixHash128)) : 0ull;
        const uint64_t mid_bytes = tok_bytes + key_bytes + salt_bytes;
        const uint64_t expected_file_sz = sizeof(CkptFileHeader) + mid_bytes + hdr.payload_bytes;
        if (ok && uint64_t(st.st_size) != expected_file_sz) ok = false;

        std::vector<uint8_t> mid;
        if (ok) {
            mid.resize(size_t(mid_bytes));
            ok = read_all_fd(fd, mid.data(), mid.size());
        }
        ::close(fd);
        if (!ok) continue;
        if (PrefixHash128::checksum64(mid.data(), mid.size()) != hdr.meta_checksum ||
            PrefixHash128::crc32(mid.data(), mid.size()) != hdr.meta_crc32) {
            continue;
        }

        DiskCkptMeta m;
        m.anchor_key = {hdr.anchor_h1, hdr.anchor_h2};
        m.full_key = {hdr.full_h1, hdr.full_h2};
        m.tail_mm_salt = {hdr.tail_mm_salt_h1, hdr.tail_mm_salt_h2};
        m.prefix_len = hdr.prefix_len;
        m.replay_min_pos = hdr.replay_min_pos;
        m.full_40l = (hdr.flags & kCkptFlagFull40L) != 0u;
        m.has_vl_salts = has_vl;
        m.payload_bytes = hdr.payload_bytes;
        m.tokens.resize(size_t(hdr.prefix_len));
        m.block_keys.resize(size_t(hdr.num_blocks));
        if (tok_bytes > 0) std::memcpy(m.tokens.data(), mid.data(), size_t(tok_bytes));
        if (key_bytes > 0) std::memcpy(m.block_keys.data(), mid.data() + tok_bytes, size_t(key_bytes));
        if (has_vl) {
            m.block_mm_salts.resize(size_t(hdr.num_blocks));
            if (salt_bytes > 0) std::memcpy(m.block_mm_salts.data(), mid.data() + tok_bytes + key_bytes, size_t(salt_bytes));
        } else {
            m.block_mm_salts.assign(size_t(hdr.num_blocks), PrefixHash128{});
        }
        m.file_path = p;

        // Verify all referenced block files exist in our verified index with matching mm_salt
        bool blocks_ok = true;
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            for (size_t i = 0; i < m.block_keys.size(); ++i) {
                const auto& bk = m.block_keys[i];
                auto bit = impl_->disk_blocks.find({bk.h1, bk.h2});
                if (bit == impl_->disk_blocks.end() || bit->second.mm_salt != m.block_mm_salts[i] ||
                    !has_block(bk)) {
                    blocks_ok = false;
                    break;
                }
            }
        }
        if (blocks_ok) out.push_back(std::move(m));
    }
    return out;
}

bool PrefixDiskStore::load_ckpt_payload(const DiskCkptMeta& meta, uint8_t* dst, size_t expected_bytes) const {
    if (!enabled() || !dst || expected_bytes == 0) return false;
    const std::string path = meta.file_path.empty()
                                 ? ckpt_path(meta.full_key, meta.prefix_len, meta.full_40l)
                                 : meta.file_path;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    auto drop_corrupt_ckpt_locked = [&]() {
        ++impl_->disk_corrupt_rejects;
        auto it = impl_->disk_ckpts.find(path);
        if (it != impl_->disk_ckpts.end()) {
            for (const auto& bk : it->second.block_keys) {
                auto bit = impl_->disk_blocks.find({bk.h1, bk.h2});
                if (bit != impl_->disk_blocks.end() && bit->second.ref_count > 0) {
                    --bit->second.ref_count;
                }
            }
            impl_->disk_used_bytes = (impl_->disk_used_bytes >= it->second.file_bytes)
                                         ? (impl_->disk_used_bytes - it->second.file_bytes)
                                         : 0ull;
            impl_->disk_ckpts.erase(it);
        }
    };
    const uint64_t fsz = (st.st_size > 0) ? uint64_t(st.st_size) : 0ull;
    if (fsz < sizeof(CkptFileHeader)) {
        ::close(fd);
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        drop_corrupt_ckpt_locked();
        return false;
    }
    void* map = ::mmap(nullptr, size_t(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return false;
    (void)::madvise(map, size_t(fsz), MADV_WILLNEED | MADV_SEQUENTIAL);

    CkptFileHeader hdr{};
    std::memcpy(&hdr, map, sizeof(hdr));

    auto reject_corrupt = [&]() {
        ::munmap(map, size_t(fsz));
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        drop_corrupt_ckpt_locked();
        return false;
    };
    auto reject_mismatch = [&]() {
        ::munmap(map, size_t(fsz));
        std::lock_guard<std::mutex> lk(impl_->mu);
        ++impl_->disk_fingerprint_mismatches;
        return false;
    };

    if (hdr.magic != kCkptFileMagic) return reject_corrupt();
    if (hdr.version != kDiskFormatVersion) return reject_mismatch();
    if (compute_header_crc32(hdr) != hdr.header_crc32) return reject_corrupt();
    if (hdr.layout_hash != layout_hash_ || hdr.model_fp_h1 != model_fp_.h1 || hdr.model_fp_h2 != model_fp_.h2) {
        return reject_mismatch();
    }
    const bool has_vl = (hdr.flags & kCkptFlagHasVl) != 0u;
    const uint64_t mid_bytes = uint64_t(hdr.prefix_len) * sizeof(int32_t) +
                               uint64_t(hdr.num_blocks) * sizeof(PrefixHash128) +
                               (has_vl ? uint64_t(hdr.num_blocks) * sizeof(PrefixHash128) : 0ull);
    const uint64_t payload_off = sizeof(CkptFileHeader) + mid_bytes;
    if (hdr.prefix_len != meta.prefix_len ||
        hdr.payload_bytes != uint64_t(expected_bytes) ||
        fsz != payload_off + uint64_t(expected_bytes)) {
        return reject_corrupt();
    }

    std::memcpy(dst, static_cast<const uint8_t*>(map) + payload_off, expected_bytes);
    ::munmap(map, size_t(fsz));

    if (PrefixHash128::checksum64(dst, expected_bytes) != hdr.payload_checksum ||
        PrefixHash128::crc32(dst, expected_bytes) != hdr.payload_crc32) {
        ::unlink(path.c_str());
        std::lock_guard<std::mutex> lk(impl_->mu);
        drop_corrupt_ckpt_locked();
        return false;
    }
    (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);  // persist LRU recency mtime across restarts
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto it = impl_->disk_ckpts.find(path);
        if (it != impl_->disk_ckpts.end()) {
            it->second.lru_tick = ++impl_->lru_clock;
        }
    }
    return true;
}

// ============================================================================
// PrefixRadixDir
// ============================================================================

void PrefixRadixDir::init(const PrefixKvLayout& layout, uint64_t budget_bytes,
                          uint32_t max_blocks, uint32_t max_ckpts,
                          PrefixShmPool* pool, PrefixDiskStore* disk) {
    layout_ = layout;
    budget_bytes_ = budget_bytes;
    max_blocks_ = max_blocks;
    max_ckpts_ = max_ckpts;
    live_block_bytes_ = 0;
    live_ckpt_bytes_ = 0;
    live_blocks_ = 0;
    live_ckpts_ = 0;
    disk_only_ckpts_ = 0;
    evictions_ = 0;
    disk_hits_ = 0;
    next_ckpt_id_ = 1;
    next_lease_id_ = 1;
    leased_blocks_ = 0;
    next_pin_id_ = 1;
    pinned_blocks_ = 0;
    skipped_waiting_unpins_ = 0;
    use_tick_ = 0;
    pool_ = pool;
    disk_ = (disk && disk->enabled()) ? disk : nullptr;

    nodes_.clear();
    free_node_ids_.clear();
    child_map_.clear();
    ckpts_.clear();
    leases_.clear();
    pins_.clear();
    free_block_slots_.clear();
    free_ckpt_slots_.clear();

    // Node 0 is synthetic root
    BlockNode root;
    root.alive = true;
    root.id = 0;
    root.key = PrefixHash128::seed();
    nodes_.push_back(std::move(root));

    free_block_slots_.reserve(max_blocks);
    for (int32_t s = int32_t(max_blocks) - 1; s >= 0; --s) free_block_slots_.push_back(s);
    free_ckpt_slots_.reserve(max_ckpts);
    for (int32_t s = int32_t(max_ckpts) - 1; s >= 0; --s) free_ckpt_slots_.push_back(s);

    digest_slots_cap_ = max_blocks;
    digest_slots_ = (max_blocks > 0u) ? std::make_unique<LiveBlockDigestSlot[]>(max_blocks) : nullptr;
    canon_slots_ = (max_blocks > 0u)
                       ? std::make_unique<LiveBlockDigestSlot[]>(size_t(max_blocks) * kMaxCanonKeysPerSlot)
                       : nullptr;
    digest_high_water_slot_.store(0u, std::memory_order_release);
    canon_high_water_block_.store(0u, std::memory_order_release);
    if (digest_initialized_once_) {
        digest_epoch_.fetch_add(1u, std::memory_order_release);
        canon_digest_epoch_.fetch_add(1u, std::memory_order_release);
    } else {
        digest_epoch_.store(0u, std::memory_order_release);
        canon_digest_epoch_.store(0u, std::memory_order_release);
        digest_initialized_once_ = true;
    }

    if (budget_bytes_ > 0 && disk_ && disk_->enabled()) {
        bootstrap_from_disk();
    }
}

void PrefixRadixDir::publish_digest_slot(uint32_t slot, PrefixHash128 key, uint64_t tick) noexcept {
    if (!digest_slots_ || slot >= digest_slots_cap_) return;
    LiveBlockDigestSlot& s = digest_slots_[slot];
    const uint64_t g = s.gen.load(std::memory_order_relaxed);
    const uint64_t w = ((g & ~3ull) + (((g & 3ull) == 0ull) ? 0ull : 4ull)) + 1ull;
    s.gen.store(w, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    s.h1.store(key.h1, std::memory_order_relaxed);
    s.h2.store(key.h2, std::memory_order_relaxed);
    s.tick.store(tick, std::memory_order_relaxed);
    s.gen.store(w + 1ull, std::memory_order_release);
    const uint32_t hi = digest_high_water_slot_.load(std::memory_order_relaxed);
    if (slot + 1u > hi) digest_high_water_slot_.store(slot + 1u, std::memory_order_release);
    digest_epoch_.fetch_add(1u, std::memory_order_release);
}

void PrefixRadixDir::unpublish_digest_slot(uint32_t slot) noexcept {
    unpublish_canon_slots(slot);
    if (!digest_slots_ || slot >= digest_slots_cap_) return;
    LiveBlockDigestSlot& s = digest_slots_[slot];
    const uint64_t g = s.gen.load(std::memory_order_relaxed);
    if ((g & 3ull) != 2ull) return;
    s.gen.store(g + 1ull, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    s.h1.store(0ull, std::memory_order_relaxed);
    s.h2.store(0ull, std::memory_order_relaxed);
    s.tick.store(0ull, std::memory_order_relaxed);
    s.gen.store(g + 2ull, std::memory_order_release);
    digest_epoch_.fetch_add(1u, std::memory_order_release);
}

void PrefixRadixDir::publish_canon_key_on_slot(uint32_t block_slot, PrefixHash128 key, uint64_t tick) noexcept {
    if (!canon_slots_ || block_slot >= digest_slots_cap_) return;
    const size_t base = size_t(block_slot) * kMaxCanonKeysPerSlot;
    size_t empty_idx = kMaxCanonKeysPerSlot;
    size_t victim_idx = 0u;
    uint64_t victim_tick = UINT64_MAX;
    for (size_t k = 0u; k < kMaxCanonKeysPerSlot; ++k) {
        LiveBlockDigestSlot& cs = canon_slots_[base + k];
        const uint64_t g = cs.gen.load(std::memory_order_relaxed);
        const uint64_t st = g & 3ull;
        if (st == 2ull) {
            if (cs.h1.load(std::memory_order_relaxed) == key.h1 &&
                cs.h2.load(std::memory_order_relaxed) == key.h2) {
                const uint64_t w = (g & ~3ull) + 4ull + 1ull;
                cs.gen.store(w, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_release);
                cs.tick.store(tick, std::memory_order_relaxed);
                cs.gen.store(w + 1ull, std::memory_order_release);
                return;
            }
            const uint64_t t = cs.tick.load(std::memory_order_relaxed);
            if (t < victim_tick) {
                victim_tick = t;
                victim_idx = k;
            }
        } else if (empty_idx == kMaxCanonKeysPerSlot) {
            empty_idx = k;
        }
    }
    const size_t chosen = (empty_idx < kMaxCanonKeysPerSlot) ? empty_idx : victim_idx;
    LiveBlockDigestSlot& cs = canon_slots_[base + chosen];
    const uint64_t g = cs.gen.load(std::memory_order_relaxed);
    const uint64_t w = ((g & ~3ull) + (((g & 3ull) == 0ull) ? 0ull : 4ull)) + 1ull;
    cs.gen.store(w, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    cs.h1.store(key.h1, std::memory_order_relaxed);
    cs.h2.store(key.h2, std::memory_order_relaxed);
    cs.tick.store(tick, std::memory_order_relaxed);
    cs.gen.store(w + 1ull, std::memory_order_release);
    const uint32_t hi = canon_high_water_block_.load(std::memory_order_relaxed);
    if (block_slot + 1u > hi) canon_high_water_block_.store(block_slot + 1u, std::memory_order_release);
    canon_digest_epoch_.fetch_add(1u, std::memory_order_release);
}

void PrefixRadixDir::unpublish_canon_slots(uint32_t block_slot) noexcept {
    if (!canon_slots_ || block_slot >= digest_slots_cap_) return;
    const size_t base = size_t(block_slot) * kMaxCanonKeysPerSlot;
    bool cleared_any = false;
    for (size_t k = 0u; k < kMaxCanonKeysPerSlot; ++k) {
        LiveBlockDigestSlot& cs = canon_slots_[base + k];
        const uint64_t g = cs.gen.load(std::memory_order_relaxed);
        if ((g & 3ull) != 2ull) continue;
        cs.gen.store(g + 1ull, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_release);
        cs.h1.store(0ull, std::memory_order_relaxed);
        cs.h2.store(0ull, std::memory_order_relaxed);
        cs.tick.store(0ull, std::memory_order_relaxed);
        cs.gen.store(g + 2ull, std::memory_order_release);
        cleared_any = true;
    }
    if (cleared_any) canon_digest_epoch_.fetch_add(1u, std::memory_order_release);
}

void PrefixRadixDir::attach_canon_bindings_to_chain(uint32_t tip_node, int n_blocks,
                                                    const std::vector<CanonKeyEntry>& bindings) noexcept {
    if (!canon_slots_ || tip_node == 0u || n_blocks <= 0 || bindings.empty()) return;
    std::vector<int32_t> chain_slots(size_t(n_blocks), -1);
    uint32_t u = tip_node;
    while (u != 0u && u < nodes_.size()) {
        const auto& n = nodes_[u];
        if (!n.alive) break;
        const int b = n.depth_blocks - 1;
        if (b >= 0 && b < n_blocks && n.block_slot >= 0) {
            chain_slots[size_t(b)] = n.block_slot;
        }
        u = n.parent_id;
    }
    for (const auto& cb : bindings) {
        if (cb.covering_block_idx < uint32_t(n_blocks)) {
            const int32_t bslot = chain_slots[cb.covering_block_idx];
            if (bslot >= 0) {
                publish_canon_key_on_slot(uint32_t(bslot), cb.key, ++use_tick_);
            }
        }
    }
}

uint32_t PrefixRadixDir::find_child(uint32_t parent_id, PrefixHash128 key, const int32_t* block_toks,
                                    PrefixHash128 mm_salt) const {
    const ChildLookupKey lk{parent_id, key.h1, key.h2};
    auto it = child_map_.find(lk);
    if (it == child_map_.end()) return 0;
    for (uint32_t nid : it->second) {
        const auto& n = nodes_[nid];
        if (!n.alive) continue;
        if (n.mm_salt != mm_salt) continue;
        if (std::memcmp(n.tokens.data(), block_toks, size_t(PrefixKvLayout::kBlockTokens) * sizeof(int32_t)) == 0) {
            return nid;
        }
    }
    return 0;
}

uint32_t PrefixRadixDir::alloc_block_node() {
    if (!free_node_ids_.empty()) {
        const uint32_t nid = free_node_ids_.back();
        free_node_ids_.pop_back();
        nodes_[nid] = BlockNode{};
        nodes_[nid].alive = true;
        nodes_[nid].id = nid;
        return nid;
    }
    const uint32_t nid = uint32_t(nodes_.size());
    BlockNode n;
    n.alive = true;
    n.id = nid;
    nodes_.push_back(std::move(n));
    return nid;
}

void PrefixRadixDir::pin_ram_chain(uint32_t tip_node, int delta) {
    if (tip_node == 0 || !nodes_[tip_node].alive) return;
    if (delta > 0) {
        nodes_[tip_node].ref_count += uint32_t(delta);
        nodes_[tip_node].ram_ref_count += uint32_t(delta);
    } else if (delta < 0) {
        const uint32_t d = uint32_t(-delta);
        nodes_[tip_node].ref_count = (nodes_[tip_node].ref_count >= d) ? (nodes_[tip_node].ref_count - d) : 0;
        nodes_[tip_node].ram_ref_count =
            (nodes_[tip_node].ram_ref_count >= d) ? (nodes_[tip_node].ram_ref_count - d) : 0;
    }
}

void PrefixRadixDir::release_ram_chain_if_unused(uint32_t node_id, std::vector<EvictedSlot>* out_evicted) {
    uint32_t cur = node_id;
    while (cur != 0) {
        auto& n = nodes_[cur];
        if (!n.alive || n.block_slot < 0 || n.ram_ref_count > 0 || n.lease_cnt > 0 || n.pin_cnt > 0) break;
        const int32_t slot = n.block_slot;
        n.block_slot = -1;
        unpublish_digest_slot(uint32_t(slot));
        if (pool_) pool_->release_block_slot(uint32_t(slot));
        free_block_slots_.push_back(slot);
        if (out_evicted) out_evicted->push_back({false, slot});
        if (live_blocks_ > 0) --live_blocks_;
        live_block_bytes_ = (live_block_bytes_ >= layout_.block_bytes) ? (live_block_bytes_ - layout_.block_bytes) : 0;

        const uint32_t par = n.parent_id;
        if (par != 0 && nodes_[par].ram_ref_count > 0) --nodes_[par].ram_ref_count;
        cur = par;
    }
}

void PrefixRadixDir::free_block_node_if_unused(uint32_t node_id, std::vector<EvictedSlot>* out_evicted) {
    uint32_t cur = node_id;
    while (cur != 0) {
        auto& n = nodes_[cur];
        if (!n.alive || n.ref_count > 0 || n.lease_cnt > 0 || n.pin_cnt > 0) break;
        if (n.block_slot >= 0) {
            const int32_t slot = n.block_slot;
            n.block_slot = -1;
            unpublish_digest_slot(uint32_t(slot));
            if (pool_) pool_->release_block_slot(uint32_t(slot));
            free_block_slots_.push_back(slot);
            if (out_evicted) out_evicted->push_back({false, slot});
            if (live_blocks_ > 0) --live_blocks_;
            live_block_bytes_ = (live_block_bytes_ >= layout_.block_bytes) ? (live_block_bytes_ - layout_.block_bytes) : 0;
            if (n.parent_id != 0 && nodes_[n.parent_id].ram_ref_count > 0) {
                --nodes_[n.parent_id].ram_ref_count;
            }
        }
        const ChildLookupKey lk{n.parent_id, n.key.h1, n.key.h2};
        auto it = child_map_.find(lk);
        if (it != child_map_.end()) {
            auto& vec = it->second;
            vec.erase(std::remove(vec.begin(), vec.end(), cur), vec.end());
            if (vec.empty()) child_map_.erase(it);
        }
        const uint32_t par = n.parent_id;
        n.alive = false;
        n.ckpt_ids.clear();
        free_node_ids_.push_back(cur);
        if (par != 0 && nodes_[par].ref_count > 0) --nodes_[par].ref_count;
        cur = par;
    }
}

void PrefixRadixDir::remove_ckpt_completely(uint64_t ckpt_id, std::vector<EvictedSlot>* out_evicted) {
    auto it = ckpts_.find(ckpt_id);
    if (it == ckpts_.end()) return;
    const CkptEntry c = std::move(it->second);
    ckpts_.erase(it);

    auto& anchor = nodes_[c.anchor_node];
    anchor.ckpt_ids.erase(std::remove(anchor.ckpt_ids.begin(), anchor.ckpt_ids.end(), ckpt_id), anchor.ckpt_ids.end());

    if (c.ckpt_slot >= 0) {
        if (pool_) pool_->release_ckpt_slot(uint32_t(c.ckpt_slot));
        free_ckpt_slots_.push_back(c.ckpt_slot);
        if (out_evicted) out_evicted->push_back({true, c.ckpt_slot});
        if (live_ckpts_ > 0) --live_ckpts_;
        live_ckpt_bytes_ = (live_ckpt_bytes_ >= c.real_bytes) ? (live_ckpt_bytes_ - c.real_bytes) : 0;
        if (anchor.ram_ref_count > 0) --anchor.ram_ref_count;
        release_ram_chain_if_unused(c.anchor_node, out_evicted);
    } else if (c.on_disk && disk_only_ckpts_ > 0) {
        --disk_only_ckpts_;
    }

    if (anchor.ref_count > 0) --anchor.ref_count;
    free_block_node_if_unused(c.anchor_node, out_evicted);
}

bool PrefixRadixDir::evict_one_lru(std::vector<EvictedSlot>* out_evicted, uint64_t protected_ckpt_id) {
    if (pool_ && pool_->is_owner()) {
        (void)pool_->reclaim_dead_peer_leases();
    }
    uint64_t victim_id = 0;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    for (const auto& [cid, c] : ckpts_) {
        if (!c.alive || c.ckpt_slot < 0) continue;
        if (cid == protected_ckpt_id) continue;
        if (c.anchor_node < nodes_.size() &&
            (nodes_[c.anchor_node].lease_cnt > 0 || nodes_[c.anchor_node].pin_cnt > 0)) continue;
        if (pool_ && pool_->is_ckpt_peer_leased(c.ckpt_slot)) continue;
        if (c.last_use < best_tick) {
            best_tick = c.last_use;
            victim_id = cid;
        }
    }
    if (victim_id == 0) return false;

    ++evictions_;
    auto it = ckpts_.find(victim_id);
    auto& c = it->second;
    const uint32_t anchor_id = c.anchor_node;
    const bool ckpt_backed_on_disk =
        disk_ && disk_->enabled() &&
        (disk_->has_ckpt_verified(c.full_key, c.prefix_len, c.full_40l) ||
         disk_->has_ckpt_inflight(c.full_key, c.prefix_len, c.full_40l));
    if (ckpt_backed_on_disk) {
        c.on_disk = true;
        uint32_t u = anchor_id;
        while (u != 0u && u < nodes_.size()) {
            if (disk_->has_block_verified_or_inflight(nodes_[u].key)) {
                nodes_[u].on_disk = true;
            }
            u = nodes_[u].parent_id;
        }
        // Evict from RAM/shm only; retain lightweight disk-backed metadata for lazy reload!
        const int32_t slot = c.ckpt_slot;
        c.ckpt_slot = -1;
        if (pool_) pool_->release_ckpt_slot(uint32_t(slot));
        free_ckpt_slots_.push_back(slot);
        if (out_evicted) out_evicted->push_back({true, slot});
        if (live_ckpts_ > 0) --live_ckpts_;
        ++disk_only_ckpts_;
        live_ckpt_bytes_ = (live_ckpt_bytes_ >= c.real_bytes) ? (live_ckpt_bytes_ - c.real_bytes) : 0;
        if (nodes_[anchor_id].ram_ref_count > 0) --nodes_[anchor_id].ram_ref_count;
        release_ram_chain_if_unused(anchor_id, out_evicted);
    } else {
        remove_ckpt_completely(victim_id, out_evicted);
    }
    return true;
}

bool PrefixRadixDir::ensure_capacity(uint64_t need_bytes, uint32_t need_block_slots, uint32_t need_ckpt_slots,
                                     std::vector<EvictedSlot>* out_evicted, uint64_t protected_ckpt_id) {
    if (need_bytes > budget_bytes_) return false;
    while ((live_block_bytes_ + live_ckpt_bytes_ + need_bytes > budget_bytes_) ||
           (free_block_slots_.size() < need_block_slots) ||
           (free_ckpt_slots_.size() < need_ckpt_slots)) {
        if (evict_one_lru(out_evicted, protected_ckpt_id)) continue;
        // Phase 6 W3.4 (H5): Proactively unpin oldest non-running session pin before failing capacity!
        if (unpin_idle_for_waiting(/*max_unpin=*/1u, out_evicted) == 0u) return false;
    }
    return true;
}

void PrefixRadixDir::bootstrap_from_disk() {
    if (!disk_ || !disk_->enabled()) return;
    auto metas = disk_->scan_ckpts();
    int loaded_meta = 0;
    for (auto& m : metas) {
        const int n_blocks = m.prefix_len / PrefixKvLayout::kBlockTokens;
        const uint64_t expect_bytes = layout_.ckpt_bytes(m.prefix_len, m.full_40l);
        if (m.payload_bytes != expect_bytes) continue;

        uint32_t cur = 0;
        PrefixHash128 kh = PrefixHash128::seed();
        bool chain_ok = true;
        for (int b = 0; b < n_blocks; ++b) {
            const int32_t* btoks = m.tokens.data() + size_t(b) * PrefixKvLayout::kBlockTokens;
            const PrefixHash128 bsalt = (size_t(b) < m.block_mm_salts.size())
                                            ? m.block_mm_salts[size_t(b)]
                                            : PrefixHash128{};
            kh = PrefixHash128::advance_with_salt(kh, btoks, PrefixKvLayout::kBlockTokens, bsalt);
            if (kh != m.block_keys[size_t(b)]) {
                chain_ok = false;
                break;
            }
            uint32_t child = find_child(cur, kh, btoks, bsalt);
            if (child == 0) {
                child = alloc_block_node();
                auto& cn = nodes_[child];
                cn.parent_id = cur;
                cn.depth_blocks = b + 1;
                cn.key = kh;
                cn.mm_salt = bsalt;
                cn.block_slot = -1;
                cn.on_disk = true;
                std::memcpy(cn.tokens.data(), btoks, size_t(PrefixKvLayout::kBlockTokens) * sizeof(int32_t));
                child_map_[{cur, kh.h1, kh.h2}].push_back(child);
                if (cur != 0) ++nodes_[cur].ref_count;
            } else {
                nodes_[child].on_disk = true;
            }
            cur = child;
        }
        if (!chain_ok || cur == 0) {
            if (cur != 0) free_block_node_if_unused(cur, nullptr);
            continue;
        }

        const int tail_len = m.prefix_len % PrefixKvLayout::kBlockTokens;
        const PrefixHash128 full_kh =
            (tail_len > 0)
                ? PrefixHash128::advance_with_salt(
                      kh, m.tokens.data() + size_t(n_blocks) * PrefixKvLayout::kBlockTokens,
                      tail_len, m.tail_mm_salt)
                : kh;
        if (full_kh != m.full_key) {
            free_block_node_if_unused(cur, nullptr);
            continue;
        }

        // Avoid duplicate checkpoint registration
        bool dup = false;
        for (uint64_t cid : nodes_[cur].ckpt_ids) {
            const auto& e = ckpts_[cid];
            if (e.prefix_len == m.prefix_len && e.full_40l == m.full_40l && e.full_key == full_kh &&
                e.tail_len == tail_len && e.tail_mm_salt == m.tail_mm_salt &&
                (tail_len == 0 || std::memcmp(e.tail_tokens.data(),
                                              m.tokens.data() + size_t(n_blocks) * PrefixKvLayout::kBlockTokens,
                                              size_t(tail_len) * sizeof(int32_t)) == 0)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const uint64_t cid = next_ckpt_id_++;
        CkptEntry e;
        e.alive = true;
        e.id = cid;
        e.anchor_node = cur;
        e.full_key = full_kh;
        e.tail_mm_salt = m.tail_mm_salt;
        e.prefix_len = m.prefix_len;
        e.tail_len = tail_len;
        e.replay_min_pos = m.replay_min_pos;
        e.full_40l = m.full_40l;
        e.ckpt_slot = -1;
        e.on_disk = true;
        e.real_bytes = expect_bytes;
        e.last_use = 0;
        e.disk_file_path = std::move(m.file_path);
        if (tail_len > 0) {
            e.tail_tokens.assign(m.tokens.begin() + n_blocks * PrefixKvLayout::kBlockTokens, m.tokens.end());
        }
        ckpts_.emplace(cid, std::move(e));
        nodes_[cur].ckpt_ids.push_back(cid);
        ++nodes_[cur].ref_count;
        ++disk_only_ckpts_;
        ++loaded_meta;
    }
    if (loaded_meta > 0) {
        const auto dst = disk_->stats();
        std::printf("[prefix_radix] L2/L3 NVMe scan: registered %d lazy checkpoints from %s "
                    "(disk_used=%.1f MiB, blocks=%llu, fp_mismatch=%llu, corrupt=%llu, 0 bytes preloaded)\n",
                    loaded_meta, disk_->dir().c_str(), double(dst.disk_used_bytes) / 1048576.0,
                    (unsigned long long)dst.disk_blocks,
                    (unsigned long long)dst.disk_fingerprint_mismatches,
                    (unsigned long long)dst.disk_corrupt_rejects);
    }
}

int PrefixRadixDir::probe_best_len(const std::vector<int32_t>& prompt, int replay_tail,
                                   const std::vector<VlPrefixSpan>* vl_spans) const {
    if (budget_bytes_ == 0 || ckpts_.empty()) return 0;
    const int total = int(prompt.size());
    if (total <= PrefixKvLayout::kBlockTokens) return 0;
    const int min_21l_suffix = (replay_tail > 0) ? replay_tail : 128;

    uint32_t cur = 0;
    PrefixHash128 kh = PrefixHash128::seed();
    int best_len = 0;
    const int max_blocks = (total - 1) / PrefixKvLayout::kBlockTokens;
    for (int b = 0; b < max_blocks; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        const int32_t* btoks = prompt.data() + size_t(blk_start);
        const PrefixHash128 bsalt = PrefixHash128::compute_range_mm_salt(blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        kh = PrefixHash128::advance_range(kh, btoks, blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        const uint32_t child = find_child(cur, kh, btoks, bsalt);
        if (child == 0) break;
        cur = child;
        const int base_len = (b + 1) * PrefixKvLayout::kBlockTokens;
        for (uint64_t cid : nodes_[cur].ckpt_ids) {
            auto it = ckpts_.find(cid);
            if (it == ckpts_.end() || !it->second.alive) continue;
            const auto& e = it->second;
            if (e.prefix_len >= total) continue;
            if (!e.full_40l && (total - e.prefix_len) < min_21l_suffix) continue;
            if (e.tail_len > 0) {
                if (std::memcmp(e.tail_tokens.data(), prompt.data() + base_len,
                                size_t(e.tail_len) * sizeof(int32_t)) != 0) {
                    continue;
                }
                const PrefixHash128 tsalt = PrefixHash128::compute_range_mm_salt(base_len, e.tail_len, vl_spans);
                if (e.tail_mm_salt != tsalt) continue;
            }
            if (e.prefix_len > best_len) best_len = e.prefix_len;
        }
    }
    return best_len;
}

bool PrefixRadixDir::has_resident_ckpt(const int32_t* prompt, int P, bool full_40l,
                                       const std::vector<VlPrefixSpan>* vl_spans) const {
    if (budget_bytes_ == 0 || P < PrefixKvLayout::kBlockTokens || (P & 1) != 0) return false;
    const int n_blocks = P / PrefixKvLayout::kBlockTokens;
    const int tail_len = P % PrefixKvLayout::kBlockTokens;
    uint32_t cur = 0;
    PrefixHash128 kh = PrefixHash128::seed();
    for (int b = 0; b < n_blocks; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        const int32_t* btoks = prompt + size_t(blk_start);
        const PrefixHash128 bsalt = PrefixHash128::compute_range_mm_salt(blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        kh = PrefixHash128::advance_range(kh, btoks, blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        const uint32_t child = find_child(cur, kh, btoks, bsalt);
        if (child == 0 || nodes_[child].block_slot < 0) return false;
        cur = child;
    }
    const int base_len = n_blocks * PrefixKvLayout::kBlockTokens;
    const PrefixHash128 tsalt = (tail_len > 0) ? PrefixHash128::compute_range_mm_salt(base_len, tail_len, vl_spans) : PrefixHash128{};
    const PrefixHash128 full_kh = (tail_len > 0) ? PrefixHash128::advance_range(kh, prompt + base_len, base_len, tail_len, vl_spans) : kh;
    for (uint64_t cid : nodes_[cur].ckpt_ids) {
        auto it = ckpts_.find(cid);
        if (it == ckpts_.end() || !it->second.alive || it->second.ckpt_slot < 0) continue;
        const auto& e = it->second;
        if (e.prefix_len == P && e.full_40l == full_40l && e.full_key == full_kh && e.tail_len == tail_len &&
            e.tail_mm_salt == tsalt &&
            (tail_len == 0 || std::memcmp(e.tail_tokens.data(), prompt + base_len, size_t(tail_len) * sizeof(int32_t)) == 0)) {
            return true;
        }
    }
    return false;
}

bool PrefixRadixDir::materialize_ckpt_from_disk(CkptEntry& ckpt, const std::vector<int32_t>& prompt,
                                                std::vector<EvictedSlot>* out_evicted, bool& out_corrupt) {
    out_corrupt = false;
    if (!disk_ || !disk_->enabled() || !pool_ || !pool_->active()) return false;
    const uint64_t ckpt_id = ckpt.id;
    const uint32_t anchor_id = ckpt.anchor_node;

    // Collect full chain root->anchor and identify missing (disk-only) blocks
    std::vector<uint32_t> chain;
    for (uint32_t u = anchor_id; u != 0; u = nodes_[u].parent_id) chain.push_back(u);
    std::reverse(chain.begin(), chain.end());

    uint32_t ram_tip = 0;
    std::vector<uint32_t> missing_nodes;
    for (uint32_t u : chain) {
        if (nodes_[u].block_slot >= 0) {
            ram_tip = u;
        } else {
            missing_nodes.push_back(u);
        }
    }
    const bool need_ckpt_load = (ckpt.ckpt_slot < 0);
    const uint64_t total_chain_bytes = uint64_t(chain.size()) * layout_.block_bytes + ckpt.real_bytes;
    if (total_chain_bytes > budget_bytes_ || uint32_t(chain.size()) > max_blocks_ || max_ckpts_ == 0u) {
        return false;
    }
    const uint64_t need_bytes =
        uint64_t(missing_nodes.size()) * layout_.block_bytes + (need_ckpt_load ? ckpt.real_bytes : 0ull);
    const uint32_t need_b_slots = uint32_t(missing_nodes.size());
    const uint32_t need_c_slots = need_ckpt_load ? 1u : 0u;

    // Pin existing RAM prefix + protect target ckpt before evicting LRU entries!
    if (ram_tip != 0) pin_ram_chain(ram_tip, +1);
    const bool cap_ok = ensure_capacity(need_bytes, need_b_slots, need_c_slots, out_evicted, ckpt_id);
    if (!cap_ok) {
        if (ram_tip != 0) {
            pin_ram_chain(ram_tip, -1);
            release_ram_chain_if_unused(ram_tip, out_evicted);
            free_block_node_if_unused(ram_tip, out_evicted);
        }
        return false;
    }

    // Ensure any queued async writes finish before attempting to read back from NVMe.
    if (disk_->async_pending() > 0) {
        disk_->flush();
    }
    const uint64_t t_load0 = peer_monotonic_ns();

    // Allocate slots & verify /dev/shm physical backing before loading from NVMe (SIGBUS-free on ENOSPC).
    // On dynamic /dev/shm pressure (ENOSPC while unbacked free slots exist), evict backed LRU checkpoints
    // (triggering FALLOC_FL_PUNCH_HOLE) and retry before failing closed.
    std::vector<std::pair<uint32_t, int32_t>> loaded_blocks;
    loaded_blocks.reserve(missing_nodes.size());
    std::vector<uint8_t*> dst_ptrs(missing_nodes.size(), nullptr);
    bool backing_ok = true;
    for (size_t i = 0; i < missing_nodes.size(); ++i) {
        const int32_t slot = free_block_slots_.back();
        free_block_slots_.pop_back();
        bool ok_slot = pool_->ensure_block_backed(uint32_t(slot));
        while (!ok_slot && evict_one_lru(out_evicted, ckpt.id)) {
            ok_slot = pool_->ensure_block_backed(uint32_t(slot));
        }
        if (!ok_slot) {
            free_block_slots_.push_back(slot);
            backing_ok = false;
            break;
        }
        loaded_blocks.push_back({missing_nodes[i], slot});
        dst_ptrs[i] = pool_->block_ptr(uint32_t(slot));  // materialize local buffer on main thread if !shm_share
    }
    int32_t loaded_ckpt_slot = -1;
    if (backing_ok && need_ckpt_load) {
        const int32_t cslot = free_ckpt_slots_.back();
        free_ckpt_slots_.pop_back();
        const uint64_t ckpt_slot_need =
            uint64_t(align4_u32(uint32_t(ckpt.real_bytes))) + uint64_t(chain.size()) * sizeof(uint32_t);
        bool ok_cslot = pool_->ensure_ckpt_backed(uint32_t(cslot), ckpt_slot_need);
        while (!ok_cslot && evict_one_lru(out_evicted, ckpt.id)) {
            ok_cslot = pool_->ensure_ckpt_backed(uint32_t(cslot), ckpt_slot_need);
        }
        if (!ok_cslot) {
            free_ckpt_slots_.push_back(cslot);
            backing_ok = false;
        } else {
            loaded_ckpt_slot = cslot;
        }
    }
    if (!backing_ok) {
        for (const auto& [u, slot] : loaded_blocks) {
            (void)u;
            pool_->release_block_slot(uint32_t(slot));
            free_block_slots_.push_back(slot);
        }
        if (loaded_ckpt_slot >= 0) {
            pool_->release_ckpt_slot(uint32_t(loaded_ckpt_slot));
            free_ckpt_slots_.push_back(loaded_ckpt_slot);
        }
        if (ram_tip != 0) {
            pin_ram_chain(ram_tip, -1);
            release_ram_chain_if_unused(ram_tip, out_evicted);
            free_block_node_if_unused(ram_tip, out_evicted);
        }
        return false;
    }

    std::atomic<bool> blocks_ok{true};
    if (!missing_nodes.empty()) {
        const size_t n = missing_nodes.size();
        const size_t cfg_thr = std::max<size_t>(1u, size_t(disk_->io_threads()));
        const size_t n_thr = (n >= 4u && cfg_thr > 1u) ? std::min<size_t>(cfg_thr, n) : 1u;
        auto load_range = [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                if (!blocks_ok.load(std::memory_order_relaxed)) return;
                const uint32_t u = loaded_blocks[i].first;
                if (!disk_->load_block(nodes_[u].key, dst_ptrs[i], size_t(layout_.block_bytes),
                                       nodes_[u].mm_salt)) {
                    blocks_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        };
        if (n_thr > 1u) {
            std::vector<std::thread> workers;
            workers.reserve(n_thr - 1u);
            for (size_t t = 1; t < n_thr; ++t) {
                const size_t i0 = (n * t) / n_thr;
                const size_t i1 = (n * (t + 1)) / n_thr;
                workers.emplace_back(load_range, i0, i1);
            }
            load_range(0, n / n_thr);
            for (auto& w : workers) w.join();
        } else {
            load_range(0, n);
        }
    }

    bool load_ok = blocks_ok.load(std::memory_order_relaxed);
    if (!load_ok) out_corrupt = true;

    if (load_ok && need_ckpt_load) {
        PrefixDiskStore::DiskCkptMeta dm;
        dm.full_key = ckpt.full_key;
        dm.prefix_len = ckpt.prefix_len;
        dm.full_40l = ckpt.full_40l;
        dm.file_path = ckpt.disk_file_path;
        if (!disk_->load_ckpt_payload(dm, pool_->ckpt_ptr(uint32_t(loaded_ckpt_slot)), size_t(ckpt.real_bytes))) {
            pool_->release_ckpt_slot(uint32_t(loaded_ckpt_slot));
            free_ckpt_slots_.push_back(loaded_ckpt_slot);
            loaded_ckpt_slot = -1;
            load_ok = false;
            out_corrupt = true;
        }
    } else if (!load_ok && loaded_ckpt_slot >= 0) {
        pool_->release_ckpt_slot(uint32_t(loaded_ckpt_slot));
        free_ckpt_slots_.push_back(loaded_ckpt_slot);
        loaded_ckpt_slot = -1;
    }
    disk_->record_load_ms(double(peer_monotonic_ns() - t_load0) * 1e-6);

    if (!load_ok) {
        for (const auto& [u, slot] : loaded_blocks) {
            (void)u;
            pool_->release_block_slot(uint32_t(slot));
            free_block_slots_.push_back(slot);
        }
        if (ram_tip != 0) {
            pin_ram_chain(ram_tip, -1);
            release_ram_chain_if_unused(ram_tip, out_evicted);
            free_block_node_if_unused(ram_tip, out_evicted);
        }
        (void)prompt;
        return false;
    }

    // Commit loaded blocks & checkpoint into RAM state
    for (const auto& [u, slot] : loaded_blocks) {
        nodes_[u].block_slot = slot;
        publish_digest_slot(uint32_t(slot), nodes_[u].key, ++use_tick_);
        const uint32_t par = nodes_[u].parent_id;
        if (par != 0) ++nodes_[par].ram_ref_count;
        ++live_blocks_;
        live_block_bytes_ += layout_.block_bytes;
        if (pool_ && pool_->is_owner()) {
            pool_->publish_block_meta(uint32_t(slot), nodes_[u].key, uint32_t(nodes_[u].depth_blocks), layout_.block_bytes);
        }
    }
    if (need_ckpt_load) {
        ckpt.ckpt_slot = loaded_ckpt_slot;
        ++nodes_[anchor_id].ram_ref_count;
        ++live_ckpts_;
        if (disk_only_ckpts_ > 0) --disk_only_ckpts_;
        live_ckpt_bytes_ += ckpt.real_bytes;
        if (pool_ && pool_->is_owner()) {
            std::vector<int32_t> bslots(chain.size(), -1);
            for (size_t i = 0; i < chain.size(); ++i) bslots[i] = nodes_[chain[i]].block_slot;
            pool_->publish_ckpt_meta(uint32_t(loaded_ckpt_slot), ckpt.full_key, nodes_[anchor_id].key,
                                     ckpt.prefix_len, ckpt.replay_min_pos, ckpt.full_40l,
                                     uint32_t(ckpt.real_bytes), bslots);
        }
    }
    if (ram_tip != 0) pin_ram_chain(ram_tip, -1);
    ++disk_hits_;
    return true;
}

PrefixRadixDir::MatchResult PrefixRadixDir::find_best(const std::vector<int32_t>& prompt, int replay_tail,
                                                      const std::vector<VlPrefixSpan>* vl_spans) {
    MatchResult res;
    if (budget_bytes_ == 0 || ckpts_.empty()) return res;
    const int total = int(prompt.size());
    if (total <= PrefixKvLayout::kBlockTokens) return res;
    const int min_21l_suffix = (replay_tail > 0) ? replay_tail : 128;

    // Collect all valid matching checkpoints ordered by (prefix_len DESC, full_40l DESC, resident DESC)
    struct Cand {
        uint64_t cid;
        int prefix_len;
        bool full_40l;
        bool resident;
    };
    std::vector<Cand> cands;

    uint32_t cur = 0;
    PrefixHash128 kh = PrefixHash128::seed();
    const int max_blocks = (total - 1) / PrefixKvLayout::kBlockTokens;
    for (int b = 0; b < max_blocks; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        const int32_t* btoks = prompt.data() + size_t(blk_start);
        const PrefixHash128 bsalt = PrefixHash128::compute_range_mm_salt(blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        kh = PrefixHash128::advance_range(kh, btoks, blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        const uint32_t child = find_child(cur, kh, btoks, bsalt);
        if (child == 0) break;
        cur = child;
        const int base_len = (b + 1) * PrefixKvLayout::kBlockTokens;
        for (uint64_t cid : nodes_[cur].ckpt_ids) {
            auto it = ckpts_.find(cid);
            if (it == ckpts_.end() || !it->second.alive) continue;
            const auto& e = it->second;
            if (e.prefix_len >= total) continue;
            if (!e.full_40l && (total - e.prefix_len) < min_21l_suffix) continue;
            if (e.tail_len > 0) {
                if (std::memcmp(e.tail_tokens.data(), prompt.data() + base_len,
                                size_t(e.tail_len) * sizeof(int32_t)) != 0) {
                    continue;
                }
                const PrefixHash128 tsalt = PrefixHash128::compute_range_mm_salt(base_len, e.tail_len, vl_spans);
                if (e.tail_mm_salt != tsalt) continue;
            }
            cands.push_back({cid, e.prefix_len, e.full_40l, e.ckpt_slot >= 0});
        }
    }
    if (cands.empty()) return res;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.prefix_len != b.prefix_len) return a.prefix_len > b.prefix_len;
        if (a.full_40l != b.full_40l) return a.full_40l;
        return a.resident && !b.resident;
    });

    for (const auto& cand : cands) {
        auto it = ckpts_.find(cand.cid);
        if (it == ckpts_.end() || !it->second.alive) continue;
        auto& e = it->second;
        bool from_disk = false;
        if (e.ckpt_slot < 0) {
            bool corrupt = false;
            if (!materialize_ckpt_from_disk(e, prompt, &res.evicted_slots, corrupt)) {
                if (corrupt) {
                    remove_ckpt_completely(cand.cid, &res.evicted_slots);
                }
                continue;
            }
            from_disk = true;
        }
        // Build block_slots vector [0 .. n_blocks - 1]
        const int n_blocks = e.prefix_len / PrefixKvLayout::kBlockTokens;
        std::vector<int32_t> bslots(size_t(n_blocks), -1);
        uint32_t u = e.anchor_node;
        bool chain_valid = true;
        for (int b = n_blocks - 1; b >= 0; --b) {
            if (u == 0 || !nodes_[u].alive || nodes_[u].block_slot < 0) {
                chain_valid = false;
                break;
            }
            bslots[size_t(b)] = nodes_[u].block_slot;
            u = nodes_[u].parent_id;
        }
        if (!chain_valid) continue;

        e.last_use = ++use_tick_;
        res.found = true;
        res.ckpt_id = e.id;
        res.prefix_len = e.prefix_len;
        res.replay_min_pos = e.replay_min_pos;
        res.full_40l = e.full_40l;
        res.from_disk = from_disk;
        res.ckpt_slot = e.ckpt_slot;
        res.ckpt_bytes = e.real_bytes;
        res.block_slots = std::move(bslots);
        return res;
    }
    return res;
}

PrefixRadixDir::SavePlan PrefixRadixDir::prepare_save(const int32_t* prompt, int P, int rmin, bool full_40l,
                                                      const std::vector<VlPrefixSpan>* vl_spans) {
    SavePlan plan;
    if (budget_bytes_ == 0 || !prompt || P < PrefixKvLayout::kBlockTokens) return plan;
    if (full_40l ? ((P & 1) != 0) : ((P % PrefixKvLayout::kBlockTokens) != 0)) return plan;

    const int n_blocks = P / PrefixKvLayout::kBlockTokens;
    const int tail_len = P % PrefixKvLayout::kBlockTokens;
    const uint64_t ckpt_b = layout_.ckpt_bytes(P, full_40l);
    if (ckpt_b > budget_bytes_) return plan;

    // Walk longest contiguous RAM-resident block prefix AND check for existing resident/disk checkpoint
    uint32_t ram_tip = 0;
    uint32_t tree_cur = 0;
    bool tree_matched = true;
    int ram_blocks = 0;
    PrefixHash128 kh = PrefixHash128::seed();
    PrefixHash128 ram_tip_kh = kh;
    std::vector<PrefixHash128> all_block_keys(static_cast<size_t>(n_blocks));
    std::vector<PrefixHash128> all_block_salts(static_cast<size_t>(n_blocks));
    bool any_vl_in_prefix = false;

    for (int b = 0; b < n_blocks; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        const int32_t* btoks = prompt + size_t(blk_start);
        const PrefixHash128 bsalt = PrefixHash128::compute_range_mm_salt(blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        if (bsalt.h1 != 0ull || bsalt.h2 != 0ull) any_vl_in_prefix = true;
        kh = PrefixHash128::advance_range(kh, btoks, blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        all_block_keys[size_t(b)] = kh;
        all_block_salts[size_t(b)] = bsalt;
        if (tree_matched) {
            const uint32_t child = find_child(tree_cur, kh, btoks, bsalt);
            if (child != 0) {
                tree_cur = child;
                if (ram_blocks == b && nodes_[child].block_slot >= 0) {
                    ram_tip = child;
                    ram_tip_kh = kh;
                    ram_blocks = b + 1;
                }
            } else {
                tree_matched = false;
            }
        }
    }

    const int base_len = n_blocks * PrefixKvLayout::kBlockTokens;
    const PrefixHash128 tsalt = (tail_len > 0) ? PrefixHash128::compute_range_mm_salt(base_len, tail_len, vl_spans) : PrefixHash128{};
    if (tsalt.h1 != 0ull || tsalt.h2 != 0ull) any_vl_in_prefix = true;
    const PrefixHash128 full_kh = (tail_len > 0) ? PrefixHash128::advance_range(kh, prompt + base_len, base_len, tail_len, vl_spans) : kh;

    uint64_t existing_disk_cid = 0;
    if (tree_matched && tree_cur != 0) {
        for (uint64_t cid : nodes_[tree_cur].ckpt_ids) {
            auto it = ckpts_.find(cid);
            if (it == ckpts_.end() || !it->second.alive) continue;
            auto& e = it->second;
            if (e.prefix_len == P && e.full_40l == full_40l && e.full_key == full_kh && e.tail_len == tail_len &&
                e.tail_mm_salt == tsalt &&
                (tail_len == 0 || std::memcmp(e.tail_tokens.data(), prompt + base_len, size_t(tail_len) * sizeof(int32_t)) == 0)) {
                if (e.ckpt_slot >= 0 && ram_blocks == n_blocks) {
                    // Exact checkpoint already RAM-resident! Just bump LRU.
                    e.last_use = ++use_tick_;
                    return plan;
                }
                existing_disk_cid = cid;
                break;
            }
        }
    }

    const int num_new_blocks = n_blocks - ram_blocks;
    const uint64_t total_chain_bytes = uint64_t(n_blocks) * layout_.block_bytes + ckpt_b;
    if (total_chain_bytes > budget_bytes_ || uint32_t(n_blocks) > max_blocks_ || max_ckpts_ == 0u) return plan;
    const uint64_t need_bytes = uint64_t(num_new_blocks) * layout_.block_bytes + ckpt_b;
    if (need_bytes > budget_bytes_) return plan;

    // Pin ram_tip BEFORE LRU eviction so reused ancestor blocks are NEVER evicted!
    if (ram_tip != 0) pin_ram_chain(ram_tip, +1);
    if (!ensure_capacity(need_bytes, uint32_t(num_new_blocks), 1u, &plan.evicted_slots, existing_disk_cid)) {
        if (ram_tip != 0) {
            pin_ram_chain(ram_tip, -1);
            release_ram_chain_if_unused(ram_tip, &plan.evicted_slots);
            free_block_node_if_unused(ram_tip, &plan.evicted_slots);
        }
        return plan;
    }

    // Ensure physical /dev/shm backing for the newly allocated checkpoint & block slots BEFORE
    // dispatching CMD_PREFIX_SAVE (SIGBUS-free fail-closed on ENOSPC without pre-allocating 32 GiB).
    // If /dev/shm shrinks dynamically while unbacked free slots exist, evict backed LRU checkpoints
    // (FALLOC_FL_PUNCH_HOLE) and retry so prefix saves never permanently wedge.
    const int32_t cand_cslot = free_ckpt_slots_.back();
    free_ckpt_slots_.pop_back();
    bool cslot_popped = true;
    const uint64_t ckpt_slot_need =
        uint64_t(align4_u32(uint32_t(ckpt_b))) + uint64_t(n_blocks) * sizeof(uint32_t);
    bool slots_backed = !pool_ || pool_->ensure_ckpt_backed(uint32_t(cand_cslot), ckpt_slot_need);
    while (!slots_backed && evict_one_lru(&plan.evicted_slots, existing_disk_cid)) {
        slots_backed = pool_->ensure_ckpt_backed(uint32_t(cand_cslot), ckpt_slot_need);
    }
    std::vector<int32_t> picked_bslots;
    if (slots_backed) {
        picked_bslots.reserve(size_t(num_new_blocks));
        for (int k = 0; k < num_new_blocks; ++k) {
            const int32_t bslot = free_block_slots_.back();
            free_block_slots_.pop_back();
            bool ok_b = !pool_ || pool_->ensure_block_backed(uint32_t(bslot));
            while (!ok_b && evict_one_lru(&plan.evicted_slots, existing_disk_cid)) {
                ok_b = pool_->ensure_block_backed(uint32_t(bslot));
            }
            if (!ok_b) {
                free_block_slots_.push_back(bslot);
                slots_backed = false;
                break;
            }
            picked_bslots.push_back(bslot);
        }
    }
    if (!slots_backed) {
        if (cslot_popped) {
            if (pool_) pool_->release_ckpt_slot(uint32_t(cand_cslot));
            free_ckpt_slots_.push_back(cand_cslot);
        }
        for (int32_t bs : picked_bslots) {
            if (pool_) pool_->release_block_slot(uint32_t(bs));
            free_block_slots_.push_back(bs);
        }
        if (ram_tip != 0) {
            pin_ram_chain(ram_tip, -1);
            release_ram_chain_if_unused(ram_tip, &plan.evicted_slots);
            free_block_node_if_unused(ram_tip, &plan.evicted_slots);
        }
        return plan;
    }

    plan.should_save = true;
    plan.ckpt_id = (existing_disk_cid != 0) ? existing_disk_cid : (next_ckpt_id_++);
    plan.prefix_len = P;
    plan.replay_min_pos = rmin;
    plan.full_40l = full_40l;
    plan.first_new_block = ram_blocks;
    plan.num_new_blocks = num_new_blocks;
    plan.ckpt_bytes = ckpt_b;
    plan.ckpt_slot = cand_cslot;
    plan.new_block_slots = std::move(picked_bslots);
    plan.new_block_keys.resize(size_t(num_new_blocks));
    plan.new_block_mm_salts.resize(size_t(num_new_blocks));
    for (int k = 0; k < num_new_blocks; ++k) {
        plan.new_block_keys[size_t(k)] = all_block_keys[size_t(ram_blocks + k)];
        plan.new_block_mm_salts[size_t(k)] = all_block_salts[size_t(ram_blocks + k)];
    }
    plan.existing_tip_node = ram_tip;
    plan.existing_tip_pinned = (ram_tip != 0);
    plan.existing_tip_key = ram_tip_kh;
    plan.full_key = full_kh;
    plan.tail_mm_salt = tsalt;
    plan.has_vl_spans = any_vl_in_prefix;
    plan.tail_len = tail_len;
    plan.overwrite_disk_ckpt = (existing_disk_cid != 0);
    plan.existing_disk_ckpt_id = existing_disk_cid;
    return plan;
}

void PrefixRadixDir::abort_save(const SavePlan& plan) {
    if (!plan.should_save) return;
    if (plan.ckpt_slot >= 0) {
        if (pool_) pool_->release_ckpt_slot(uint32_t(plan.ckpt_slot));
        free_ckpt_slots_.push_back(plan.ckpt_slot);
    }
    for (int32_t bs : plan.new_block_slots) {
        if (pool_) pool_->release_block_slot(uint32_t(bs));
        free_block_slots_.push_back(bs);
    }
    if (plan.existing_tip_pinned && plan.existing_tip_node != 0) {
        pin_ram_chain(plan.existing_tip_node, -1);
        release_ram_chain_if_unused(plan.existing_tip_node, nullptr);
        free_block_node_if_unused(plan.existing_tip_node, nullptr);
    }
}

bool PrefixRadixDir::capture_save_chain(const SavePlan& plan, std::vector<int32_t>& out_slots,
                                        std::vector<PrefixHash128>& out_keys,
                                        std::vector<PrefixHash128>& out_salts) const {
    out_slots.clear();
    out_keys.clear();
    out_salts.clear();
    if (!plan.should_save || plan.prefix_len < PrefixKvLayout::kBlockTokens) return false;
    const int n_blocks = plan.prefix_len / PrefixKvLayout::kBlockTokens;
    if (plan.first_new_block < 0 || plan.num_new_blocks < 0 ||
        plan.first_new_block + plan.num_new_blocks != n_blocks) {
        return false;
    }
    out_slots.assign(size_t(n_blocks), -1);
    out_keys.resize(size_t(n_blocks));
    out_salts.resize(size_t(n_blocks));

    uint32_t u = plan.existing_tip_node;
    for (int b = plan.first_new_block - 1; b >= 0; --b) {
        if (u == 0 || u >= nodes_.size() || !nodes_[u].alive || nodes_[u].block_slot < 0) {
            return false;
        }
        out_slots[size_t(b)] = nodes_[u].block_slot;
        out_keys[size_t(b)] = nodes_[u].key;
        out_salts[size_t(b)] = nodes_[u].mm_salt;
        u = nodes_[u].parent_id;
    }
    if (u != 0) return false;
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        const int b = plan.first_new_block + k;
        if (size_t(k) >= plan.new_block_slots.size() || size_t(k) >= plan.new_block_keys.size()) return false;
        out_slots[size_t(b)] = plan.new_block_slots[size_t(k)];
        out_keys[size_t(b)] = plan.new_block_keys[size_t(k)];
        out_salts[size_t(b)] = (size_t(k) < plan.new_block_mm_salts.size())
                                   ? plan.new_block_mm_salts[size_t(k)]
                                   : PrefixHash128{};
    }
    return true;
}

void PrefixRadixDir::commit_save(const SavePlan& plan, const int32_t* prompt,
                                 const std::vector<CanonKeyEntry>* canon_bindings) {
    commit_save_precomputed(plan, prompt, nullptr, false, 0ull, nullptr, false, false, canon_bindings);
}

void PrefixRadixDir::commit_save_precomputed(const SavePlan& plan, const int32_t* prompt,
                                             const std::vector<uint64_t>* precomputed_block_checksums,
                                             bool has_precomputed_ckpt_checksum, uint64_t precomputed_ckpt_checksum,
                                             const std::vector<int32_t>* expected_chain_slots,
                                             bool disk_already_handled, bool disk_persisted_sync,
                                             const std::vector<CanonKeyEntry>* canon_bindings) {
    if (!plan.should_save) return;

    uint32_t cur = plan.existing_tip_node;
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        const int b = plan.first_new_block + k;
        const int32_t* btoks = prompt + size_t(b) * PrefixKvLayout::kBlockTokens;
        const PrefixHash128 bkey = plan.new_block_keys[size_t(k)];
        const PrefixHash128 bsalt = (size_t(k) < plan.new_block_mm_salts.size())
                                        ? plan.new_block_mm_salts[size_t(k)]
                                        : PrefixHash128{};
        const int32_t bslot = plan.new_block_slots[size_t(k)];
        const bool has_bcsum = precomputed_block_checksums && size_t(k) < precomputed_block_checksums->size();

        uint32_t child = find_child(cur, bkey, btoks, bsalt);
        if (child == 0) {
            child = alloc_block_node();
            auto& cn = nodes_[child];
            cn.parent_id = cur;
            cn.depth_blocks = b + 1;
            cn.key = bkey;
            cn.mm_salt = bsalt;
            cn.block_slot = bslot;
            cn.on_disk = false;
            std::memcpy(cn.tokens.data(), btoks, size_t(PrefixKvLayout::kBlockTokens) * sizeof(int32_t));
            child_map_[{cur, bkey.h1, bkey.h2}].push_back(child);
            if (cur != 0) {
                ++nodes_[cur].ref_count;
                ++nodes_[cur].ram_ref_count;
            }
            ++live_blocks_;
            live_block_bytes_ += layout_.block_bytes;
            publish_digest_slot(uint32_t(bslot), bkey, ++use_tick_);
            if (pool_ && pool_->is_owner()) {
                if (has_bcsum) {
                    pool_->publish_block_meta_with_checksum(
                        uint32_t(bslot), bkey, uint32_t(b + 1), (*precomputed_block_checksums)[size_t(k)]);
                } else {
                    pool_->publish_block_meta(uint32_t(bslot), bkey, uint32_t(b + 1), layout_.block_bytes);
                }
            }
        } else {
            // Re-attaching RAM slot onto an existing disk-only node (or deduplicating an overlapping async commit)
            auto& cn = nodes_[child];
            if (cn.block_slot < 0) {
                cn.block_slot = bslot;
                if (cur != 0) ++nodes_[cur].ram_ref_count;
                ++live_blocks_;
                live_block_bytes_ += layout_.block_bytes;
                publish_digest_slot(uint32_t(bslot), bkey, ++use_tick_);
                if (pool_ && pool_->is_owner()) {
                    if (has_bcsum) {
                        pool_->publish_block_meta_with_checksum(
                            uint32_t(bslot), bkey, uint32_t(b + 1), (*precomputed_block_checksums)[size_t(k)]);
                    } else {
                        pool_->publish_block_meta(uint32_t(bslot), bkey, uint32_t(b + 1), layout_.block_bytes);
                    }
                }
            } else {
                if (pool_) pool_->release_block_slot(uint32_t(bslot));
                free_block_slots_.push_back(bslot);
            }
        }

        cur = child;
    }

    const int n_blocks = plan.prefix_len / PrefixKvLayout::kBlockTokens;
    const int base_len = n_blocks * PrefixKvLayout::kBlockTokens;

    if (canon_bindings && !canon_bindings->empty() && cur != 0u && n_blocks > 0) {
        attach_canon_bindings_to_chain(cur, n_blocks, *canon_bindings);
    }

    // Concurrent overlapping async commit dedup guard: if an identical resident checkpoint already landed on `cur`
    // while this SavePlan was finalizing off-thread, bump its LRU and release the duplicate `plan.ckpt_slot`!
    if (cur != 0) {
        for (uint64_t cid : nodes_[cur].ckpt_ids) {
            auto it = ckpts_.find(cid);
            if (it == ckpts_.end() || !it->second.alive) continue;
            auto& ex = it->second;
            if (ex.ckpt_slot >= 0 && ex.prefix_len == plan.prefix_len && ex.full_40l == plan.full_40l &&
                ex.full_key == plan.full_key && ex.tail_len == plan.tail_len &&
                ex.tail_mm_salt == plan.tail_mm_salt &&
                (plan.tail_len == 0 ||
                 std::memcmp(ex.tail_tokens.data(), prompt + base_len, size_t(plan.tail_len) * sizeof(int32_t)) == 0)) {
                ex.last_use = ++use_tick_;
                if (plan.ckpt_slot >= 0) {
                    if (pool_) pool_->release_ckpt_slot(uint32_t(plan.ckpt_slot));
                    free_ckpt_slots_.push_back(plan.ckpt_slot);
                }
                if (plan.existing_tip_pinned && plan.existing_tip_node != 0) {
                    pin_ram_chain(plan.existing_tip_node, -1);
                }
                return;
            }
        }
    }

    bool ckpt_on_disk = false;
    if (disk_ && disk_->enabled() && pool_ && pool_->active()) {
        if (disk_already_handled) {
            ckpt_on_disk = disk_persisted_sync ||
                           disk_->has_ckpt_verified(plan.full_key, plan.prefix_len, plan.full_40l);
            uint32_t u = cur;
            for (int b = n_blocks - 1; b >= 0 && u != 0; --b) {
                if (disk_persisted_sync || disk_->has_block_verified(nodes_[u].key)) {
                    nodes_[u].on_disk = true;
                }
                u = nodes_[u].parent_id;
            }
        } else {
            // Post-9 L2: batch unpersisted raw V41-FP4 blocks (with VL mm_salt isolation) + checkpoint
            // to the NVMe L2/L3 store (async background writer when enabled, zero scheduler stall).
            std::vector<PrefixHash128> bkeys(static_cast<size_t>(n_blocks));
            std::vector<PrefixHash128> bsalts(static_cast<size_t>(n_blocks));
            std::vector<PrefixDiskStore::PendingBlockData> pending_blocks;
            std::vector<uint32_t> pending_nodes;
            bool chain_complete = true;
            bool any_vl_salt = (plan.tail_mm_salt.h1 != 0ull || plan.tail_mm_salt.h2 != 0ull);
            uint32_t u = cur;
            for (int b = n_blocks - 1; b >= 0; --b) {
                bkeys[size_t(b)] = nodes_[u].key;
                bsalts[size_t(b)] = nodes_[u].mm_salt;
                if (nodes_[u].mm_salt.h1 != 0ull || nodes_[u].mm_salt.h2 != 0ull) any_vl_salt = true;
                if (!disk_->has_block_verified_or_inflight(nodes_[u].key)) {
                    nodes_[u].on_disk = false;
                    if (nodes_[u].block_slot >= 0) {
                        PrefixDiskStore::PendingBlockData pbd;
                        pbd.key = nodes_[u].key;
                        pbd.mm_salt = nodes_[u].mm_salt;
                        const uint8_t* src = pool_->block_ptr_const(uint32_t(nodes_[u].block_slot));
                        pbd.data.assign(src, src + size_t(layout_.block_bytes));
                        pending_blocks.push_back(std::move(pbd));
                        pending_nodes.push_back(u);
                    } else {
                        chain_complete = false;
                    }
                } else if (disk_->has_block_verified(nodes_[u].key)) {
                    nodes_[u].on_disk = true;
                }
                u = nodes_[u].parent_id;
            }
            if (chain_complete) {
                PrefixDiskStore::DiskCkptMeta dm;
                dm.anchor_key = nodes_[cur].key;
                dm.full_key = plan.full_key;
                dm.tail_mm_salt = plan.tail_mm_salt;
                dm.prefix_len = plan.prefix_len;
                dm.replay_min_pos = plan.replay_min_pos;
                dm.full_40l = plan.full_40l;
                dm.has_vl_salts = any_vl_salt;
                dm.payload_bytes = plan.ckpt_bytes;
                dm.tokens.assign(prompt, prompt + plan.prefix_len);
                dm.block_keys = std::move(bkeys);
                if (any_vl_salt) dm.block_mm_salts = std::move(bsalts);
                const uint8_t* csrc = pool_->ckpt_ptr_const(uint32_t(plan.ckpt_slot));
                std::vector<uint8_t> ckpt_copy(csrc, csrc + size_t(plan.ckpt_bytes));
                const bool queued_or_written =
                    disk_->persist_ckpt_batch(std::move(pending_blocks), std::move(dm), std::move(ckpt_copy));
                if (queued_or_written && !disk_->async_writes()) {
                    ckpt_on_disk = true;
                    for (uint32_t pn : pending_nodes) nodes_[pn].on_disk = true;
                } else {
                    ckpt_on_disk = disk_->has_ckpt_verified(plan.full_key, plan.prefix_len, plan.full_40l);
                    for (uint32_t pn : pending_nodes) {
                        if (disk_->has_block_verified(nodes_[pn].key)) nodes_[pn].on_disk = true;
                    }
                }
            }
        }
    }

    if (plan.overwrite_disk_ckpt && ckpts_.count(plan.existing_disk_ckpt_id)) {
        auto& e = ckpts_[plan.existing_disk_ckpt_id];
        e.ckpt_slot = plan.ckpt_slot;
        e.replay_min_pos = plan.replay_min_pos;
        e.real_bytes = plan.ckpt_bytes;
        e.last_use = ++use_tick_;
        e.on_disk = e.on_disk || ckpt_on_disk;
        ++nodes_[cur].ram_ref_count;
        ++live_ckpts_;
        if (disk_only_ckpts_ > 0) --disk_only_ckpts_;
        live_ckpt_bytes_ += plan.ckpt_bytes;
    } else {
        CkptEntry e;
        e.alive = true;
        e.id = plan.ckpt_id;
        e.anchor_node = cur;
        e.full_key = plan.full_key;
        e.tail_mm_salt = plan.tail_mm_salt;
        e.prefix_len = plan.prefix_len;
        e.tail_len = plan.tail_len;
        e.replay_min_pos = plan.replay_min_pos;
        e.full_40l = plan.full_40l;
        e.ckpt_slot = plan.ckpt_slot;
        e.on_disk = ckpt_on_disk;
        e.real_bytes = plan.ckpt_bytes;
        e.last_use = ++use_tick_;
        if (plan.tail_len > 0) {
            e.tail_tokens.assign(prompt + base_len, prompt + base_len + plan.tail_len);
        }
        ckpts_.emplace(e.id, std::move(e));
        nodes_[cur].ckpt_ids.push_back(plan.ckpt_id);
        ++nodes_[cur].ref_count;
        ++nodes_[cur].ram_ref_count;
        ++live_ckpts_;
        live_ckpt_bytes_ += plan.ckpt_bytes;
    }

    if (pool_ && pool_->is_owner() && plan.ckpt_slot >= 0 && cur != 0) {
        std::vector<int32_t> bslots(size_t(n_blocks), -1);
        uint32_t u = cur;
        bool ok_chain = true;
        for (int b = n_blocks - 1; b >= 0; --b) {
            if (u == 0 || !nodes_[u].alive || nodes_[u].block_slot < 0) {
                ok_chain = false;
                break;
            }
            bslots[size_t(b)] = nodes_[u].block_slot;
            u = nodes_[u].parent_id;
        }
        if (ok_chain) {
            const bool bslots_match =
                has_precomputed_ckpt_checksum && expected_chain_slots && (*expected_chain_slots == bslots);
            if (bslots_match) {
                pool_->publish_ckpt_meta_with_checksum(uint32_t(plan.ckpt_slot), plan.full_key, nodes_[cur].key,
                                                       plan.prefix_len, plan.replay_min_pos, plan.full_40l,
                                                       uint32_t(plan.ckpt_bytes), uint32_t(bslots.size()),
                                                       precomputed_ckpt_checksum);
            } else {
                pool_->publish_ckpt_meta(uint32_t(plan.ckpt_slot), plan.full_key, nodes_[cur].key,
                                         plan.prefix_len, plan.replay_min_pos, plan.full_40l,
                                         uint32_t(plan.ckpt_bytes), bslots);
            }
        }
    }

    if (plan.existing_tip_pinned && plan.existing_tip_node != 0) {
        pin_ram_chain(plan.existing_tip_node, -1);
    }
}

bool PrefixRadixDir::attach_interior_ckpt(const int32_t* prompt, int P, int rmin,
                                          const uint8_t* ckpt_blob, size_t ckpt_bytes,
                                          std::vector<EvictedSlot>* out_evicted,
                                          const std::vector<VlPrefixSpan>* vl_spans) {
    if (budget_bytes_ == 0 || !pool_ || !pool_->active() || !prompt || !ckpt_blob) return false;
    if (P < PrefixKvLayout::kBlockTokens || (P % PrefixKvLayout::kBlockTokens) != 0) return false;
    const uint64_t expect_b = layout_.ckpt_bytes(P, /*full_40l=*/false);
    const int n_blocks = P / PrefixKvLayout::kBlockTokens;
    const uint64_t total_chain_bytes = uint64_t(n_blocks) * layout_.block_bytes + expect_b;
    if (uint64_t(ckpt_bytes) != expect_b || total_chain_bytes > budget_bytes_ ||
        uint32_t(n_blocks) > max_blocks_ || max_ckpts_ == 0u) return false;

    uint32_t cur = 0;
    PrefixHash128 kh = PrefixHash128::seed();
    bool any_vl = false;
    for (int b = 0; b < n_blocks; ++b) {
        const int blk_start = b * PrefixKvLayout::kBlockTokens;
        const int32_t* btoks = prompt + size_t(blk_start);
        const PrefixHash128 bsalt = PrefixHash128::compute_range_mm_salt(blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        if (bsalt.h1 != 0ull || bsalt.h2 != 0ull) any_vl = true;
        kh = PrefixHash128::advance_range(kh, btoks, blk_start, PrefixKvLayout::kBlockTokens, vl_spans);
        const uint32_t child = find_child(cur, kh, btoks, bsalt);
        if (child == 0 || nodes_[child].block_slot < 0) return false;
        cur = child;
    }

    // Check dedup
    uint64_t existing_disk_cid = 0;
    for (uint64_t cid : nodes_[cur].ckpt_ids) {
        auto it = ckpts_.find(cid);
        if (it == ckpts_.end() || !it->second.alive) continue;
        auto& e = it->second;
        if (e.prefix_len == P && !e.full_40l && e.full_key == kh && e.tail_len == 0) {
            if (e.ckpt_slot >= 0) {
                e.last_use = ++use_tick_;
                return false;  // already resident
            }
            existing_disk_cid = cid;
            break;
        }
    }

    pin_ram_chain(cur, +1);
    if (!ensure_capacity(expect_b, 0u, 1u, out_evicted, existing_disk_cid)) {
        pin_ram_chain(cur, -1);
        release_ram_chain_if_unused(cur, out_evicted);
        free_block_node_if_unused(cur, out_evicted);
        return false;
    }

    const int32_t cslot = free_ckpt_slots_.back();
    free_ckpt_slots_.pop_back();
    const uint64_t ckpt_slot_need =
        uint64_t(align4_u32(uint32_t(expect_b))) + uint64_t(n_blocks) * sizeof(uint32_t);
    bool cslot_backed = !pool_ || pool_->ensure_ckpt_backed(uint32_t(cslot), ckpt_slot_need);
    while (!cslot_backed && evict_one_lru(out_evicted, existing_disk_cid)) {
        cslot_backed = pool_->ensure_ckpt_backed(uint32_t(cslot), ckpt_slot_need);
    }
    if (!cslot_backed) {
        free_ckpt_slots_.push_back(cslot);
        pin_ram_chain(cur, -1);
        release_ram_chain_if_unused(cur, out_evicted);
        free_block_node_if_unused(cur, out_evicted);
        return false;
    }
    std::memcpy(pool_->ckpt_ptr(uint32_t(cslot)), ckpt_blob, ckpt_bytes);

    bool ckpt_on_disk = false;
    if (disk_ && disk_->enabled()) {
        std::vector<PrefixHash128> bkeys(static_cast<size_t>(n_blocks));
        std::vector<PrefixHash128> bsalts(static_cast<size_t>(n_blocks));
        std::vector<PrefixDiskStore::PendingBlockData> pending_blocks;
        std::vector<uint32_t> pending_nodes;
        bool chain_complete = true;
        uint32_t u = cur;
        for (int b = n_blocks - 1; b >= 0; --b) {
            bkeys[size_t(b)] = nodes_[u].key;
            bsalts[size_t(b)] = nodes_[u].mm_salt;
            if (!disk_->has_block_verified_or_inflight(nodes_[u].key)) {
                nodes_[u].on_disk = false;
                if (nodes_[u].block_slot >= 0) {
                    PrefixDiskStore::PendingBlockData pbd;
                    pbd.key = nodes_[u].key;
                    pbd.mm_salt = nodes_[u].mm_salt;
                    const uint8_t* src = pool_->block_ptr_const(uint32_t(nodes_[u].block_slot));
                    pbd.data.assign(src, src + size_t(layout_.block_bytes));
                    pending_blocks.push_back(std::move(pbd));
                    pending_nodes.push_back(u);
                } else {
                    chain_complete = false;
                }
            } else if (disk_->has_block_verified(nodes_[u].key)) {
                nodes_[u].on_disk = true;
            }
            u = nodes_[u].parent_id;
        }
        if (chain_complete) {
            PrefixDiskStore::DiskCkptMeta dm;
            dm.anchor_key = kh;
            dm.full_key = kh;
            dm.prefix_len = P;
            dm.replay_min_pos = rmin;
            dm.full_40l = false;
            dm.has_vl_salts = any_vl;
            dm.payload_bytes = expect_b;
            dm.tokens.assign(prompt, prompt + P);
            dm.block_keys = std::move(bkeys);
            if (any_vl) dm.block_mm_salts = std::move(bsalts);
            std::vector<uint8_t> ckpt_copy(ckpt_blob, ckpt_blob + ckpt_bytes);
            const bool queued_or_written =
                disk_->persist_ckpt_batch(std::move(pending_blocks), std::move(dm), std::move(ckpt_copy));
            if (queued_or_written && !disk_->async_writes()) {
                ckpt_on_disk = true;
                for (uint32_t pn : pending_nodes) nodes_[pn].on_disk = true;
            } else {
                ckpt_on_disk = disk_->has_ckpt_verified(kh, P, /*full_40l=*/false);
                for (uint32_t pn : pending_nodes) {
                    if (disk_->has_block_verified(nodes_[pn].key)) nodes_[pn].on_disk = true;
                }
            }
        }
    }

    if (existing_disk_cid != 0 && ckpts_.count(existing_disk_cid)) {
        auto& e = ckpts_[existing_disk_cid];
        e.ckpt_slot = cslot;
        e.replay_min_pos = rmin;
        e.real_bytes = expect_b;
        e.last_use = ++use_tick_;
        e.on_disk = e.on_disk || ckpt_on_disk;
        ++nodes_[cur].ram_ref_count;
        ++live_ckpts_;
        if (disk_only_ckpts_ > 0) --disk_only_ckpts_;
        live_ckpt_bytes_ += expect_b;
    } else {
        const uint64_t cid = next_ckpt_id_++;
        CkptEntry e;
        e.alive = true;
        e.id = cid;
        e.anchor_node = cur;
        e.full_key = kh;
        e.prefix_len = P;
        e.tail_len = 0;
        e.replay_min_pos = rmin;
        e.full_40l = false;
        e.ckpt_slot = cslot;
        e.on_disk = ckpt_on_disk;
        e.real_bytes = expect_b;
        e.last_use = ++use_tick_;
        ckpts_.emplace(cid, std::move(e));
        nodes_[cur].ckpt_ids.push_back(cid);
        ++nodes_[cur].ref_count;
        ++nodes_[cur].ram_ref_count;
        ++live_ckpts_;
        live_ckpt_bytes_ += expect_b;
    }

    if (pool_ && pool_->is_owner() && cslot >= 0 && cur != 0) {
        std::vector<int32_t> bslots(size_t(n_blocks), -1);
        uint32_t u = cur;
        bool ok_chain = true;
        for (int b = n_blocks - 1; b >= 0; --b) {
            if (u == 0 || !nodes_[u].alive || nodes_[u].block_slot < 0) {
                ok_chain = false;
                break;
            }
            bslots[size_t(b)] = nodes_[u].block_slot;
            u = nodes_[u].parent_id;
        }
        if (ok_chain) {
            pool_->publish_ckpt_meta(uint32_t(cslot), kh, nodes_[cur].key,
                                     P, rmin, /*full_40l=*/false, uint32_t(expect_b), bslots);
        }
    }

    pin_ram_chain(cur, -1);
    return true;
}

uint64_t PrefixRadixDir::acquire_lease_for_ckpt(uint64_t ckpt_id) {
    auto it = ckpts_.find(ckpt_id);
    if (it == ckpts_.end() || !it->second.alive || it->second.ckpt_slot < 0) return 0ull;
    const uint32_t anchor = it->second.anchor_node;
    if (anchor == 0 || anchor >= nodes_.size() || !nodes_[anchor].alive) return 0ull;
    // Validate entire block chain is RAM-resident before leasing.
    for (uint32_t u = anchor; u != 0; u = nodes_[u].parent_id) {
        if (!nodes_[u].alive || nodes_[u].block_slot < 0) return 0ull;
    }
    for (uint32_t u = anchor; u != 0; u = nodes_[u].parent_id) {
        if (nodes_[u].lease_cnt == 0u) ++leased_blocks_;
        ++nodes_[u].lease_cnt;
    }
    const uint64_t lid = next_lease_id_++;
    leases_.emplace(lid, anchor);
    return lid;
}

void PrefixRadixDir::release_lease(uint64_t lease_id, std::vector<EvictedSlot>* out_evicted) {
    if (lease_id == 0ull) return;
    auto it = leases_.find(lease_id);
    if (it == leases_.end()) return;
    const uint32_t anchor = it->second;
    leases_.erase(it);
    for (uint32_t u = anchor; u != 0 && u < nodes_.size(); u = nodes_[u].parent_id) {
        if (nodes_[u].lease_cnt > 0u) {
            --nodes_[u].lease_cnt;
            if (nodes_[u].lease_cnt == 0u && leased_blocks_ > 0u) --leased_blocks_;
        }
    }
    if (anchor != 0 && anchor < nodes_.size()) {
        release_ram_chain_if_unused(anchor, out_evicted);
        free_block_node_if_unused(anchor, out_evicted);
    }
}

bool PrefixRadixDir::is_block_slot_leased(int32_t block_slot) const {
    if (block_slot < 0) return false;
    for (const auto& n : nodes_) {
        if (n.alive && n.block_slot == block_slot && n.lease_cnt > 0u) return true;
    }
    return false;
}

bool PrefixRadixDir::is_ancestor_node(uint32_t anc, uint32_t desc) const {
    if (anc == 0 || desc == 0 || anc >= nodes_.size() || desc >= nodes_.size()) return false;
    uint32_t cur = desc;
    while (cur != 0 && cur < nodes_.size()) {
        if (cur == anc) return true;
        cur = nodes_[cur].parent_id;
    }
    return false;
}

bool PrefixRadixDir::continues_anchor(uint32_t pinned_anchor, uint32_t matched_anchor, int tail_slack_blocks) const {
    if (pinned_anchor == 0 || matched_anchor == 0 ||
        pinned_anchor >= nodes_.size() || matched_anchor >= nodes_.size()) {
        return false;
    }
    if (!nodes_[pinned_anchor].alive || !nodes_[matched_anchor].alive) return false;
    if (is_ancestor_node(pinned_anchor, matched_anchor)) return true;
    const int slack = std::max(0, tail_slack_blocks);
    uint32_t cur = pinned_anchor;
    for (int hop = 1; hop <= slack && cur != 0 && cur < nodes_.size(); ++hop) {
        cur = nodes_[cur].parent_id;
        if (cur != 0 && is_ancestor_node(cur, matched_anchor)) return true;
    }
    return false;
}

void PrefixRadixDir::add_pin_chain(uint32_t anchor) {
    for (uint32_t u = anchor; u != 0 && u < nodes_.size(); u = nodes_[u].parent_id) {
        if (nodes_[u].pin_cnt == 0u) ++pinned_blocks_;
        ++nodes_[u].pin_cnt;
    }
}

void PrefixRadixDir::remove_pin_chain(uint32_t anchor, std::vector<EvictedSlot>* out_evicted) {
    for (uint32_t u = anchor; u != 0 && u < nodes_.size(); u = nodes_[u].parent_id) {
        if (nodes_[u].pin_cnt > 0u) {
            --nodes_[u].pin_cnt;
            if (nodes_[u].pin_cnt == 0u && pinned_blocks_ > 0u) --pinned_blocks_;
        }
    }
    if (anchor != 0 && anchor < nodes_.size()) {
        release_ram_chain_if_unused(anchor, out_evicted);
        free_block_node_if_unused(anchor, out_evicted);
    }
}

uint64_t PrefixRadixDir::acquire_pin(uint64_t owner_id, uint64_t ckpt_id, bool is_running) {
    if (owner_id == 0ull || ckpt_id == 0ull) return 0ull;
    auto it = ckpts_.find(ckpt_id);
    if (it == ckpts_.end() || !it->second.alive || it->second.ckpt_slot < 0) return 0ull;
    const uint32_t anchor = it->second.anchor_node;
    if (anchor == 0 || anchor >= nodes_.size() || !nodes_[anchor].alive) return 0ull;
    for (uint32_t u = anchor; u != 0; u = nodes_[u].parent_id) {
        if (!nodes_[u].alive || nodes_[u].block_slot < 0) return 0ull;
    }
    add_pin_chain(anchor);
    const uint64_t pid = next_pin_id_++;
    SessionPin sp;
    sp.pin_id = pid;
    sp.owner_id = owner_id;
    sp.anchor_node = anchor;
    sp.prefix_len = it->second.prefix_len;
    sp.last_use_tick = ++use_tick_;
    sp.is_running = is_running;
    pins_.emplace(pid, sp);
    return pid;
}

bool PrefixRadixDir::continues_pin(uint64_t pin_id, uint64_t ckpt_id, int tail_slack_blocks) const {
    if (pin_id == 0ull || ckpt_id == 0ull) return false;
    auto pit = pins_.find(pin_id);
    if (pit == pins_.end()) return false;
    auto cit = ckpts_.find(ckpt_id);
    if (cit == ckpts_.end() || !cit->second.alive) return false;
    return continues_anchor(pit->second.anchor_node, cit->second.anchor_node, tail_slack_blocks);
}

uint64_t PrefixRadixDir::inherit_pin(uint64_t owner_id, uint64_t prev_pin_id, uint64_t new_ckpt_id,
                                     bool is_running, int tail_slack_blocks,
                                     std::vector<EvictedSlot>* out_evicted) {
    if (owner_id == 0ull || prev_pin_id == 0ull || new_ckpt_id == 0ull) return 0ull;
    auto pit = pins_.find(prev_pin_id);
    if (pit == pins_.end()) return 0ull;
    if (pit->second.owner_id != owner_id) return 0ull;
    auto cit = ckpts_.find(new_ckpt_id);
    if (cit == ckpts_.end() || !cit->second.alive || cit->second.ckpt_slot < 0) return 0ull;
    const uint32_t new_anchor = cit->second.anchor_node;
    if (!continues_anchor(pit->second.anchor_node, new_anchor, tail_slack_blocks)) return 0ull;
    for (uint32_t u = new_anchor; u != 0; u = nodes_[u].parent_id) {
        if (!nodes_[u].alive || nodes_[u].block_slot < 0) return 0ull;
    }
    const uint32_t old_anchor = pit->second.anchor_node;
    if (new_anchor != old_anchor) {
        add_pin_chain(new_anchor);
        remove_pin_chain(old_anchor, out_evicted);
        pit->second.anchor_node = new_anchor;
    }
    pit->second.prefix_len = cit->second.prefix_len;
    pit->second.last_use_tick = ++use_tick_;
    pit->second.is_running = is_running;
    return prev_pin_id;
}

bool PrefixRadixDir::set_pin_running(uint64_t owner_id, uint64_t pin_id, bool is_running) {
    if (owner_id == 0ull || pin_id == 0ull) return false;
    auto pit = pins_.find(pin_id);
    if (pit == pins_.end() || pit->second.owner_id != owner_id) return false;
    pit->second.is_running = is_running;
    if (is_running) pit->second.last_use_tick = ++use_tick_;
    return true;
}

bool PrefixRadixDir::release_pin(uint64_t owner_id, uint64_t pin_id, std::vector<EvictedSlot>* out_evicted) {
    if (owner_id == 0ull || pin_id == 0ull) return false;
    auto pit = pins_.find(pin_id);
    if (pit == pins_.end() || pit->second.owner_id != owner_id) return false;
    const uint32_t anchor = pit->second.anchor_node;
    pins_.erase(pit);
    remove_pin_chain(anchor, out_evicted);
    return true;
}

size_t PrefixRadixDir::unpin_idle_for_waiting(size_t max_unpin, std::vector<EvictedSlot>* out_evicted) {
    std::vector<std::pair<uint64_t, uint64_t>> idle_list;
    idle_list.reserve(pins_.size());
    for (const auto& [pid, sp] : pins_) {
        if (!sp.is_running) idle_list.emplace_back(sp.last_use_tick, pid);
    }
    if (idle_list.empty()) return 0u;
    std::sort(idle_list.begin(), idle_list.end());
    const size_t n_rel = (max_unpin == 0u) ? idle_list.size() : std::min(max_unpin, idle_list.size());
    size_t released = 0u;
    for (size_t i = 0; i < n_rel; ++i) {
        auto pit = pins_.find(idle_list[i].second);
        if (pit == pins_.end() || pit->second.is_running) continue;
        const uint32_t anchor = pit->second.anchor_node;
        pins_.erase(pit);
        remove_pin_chain(anchor, out_evicted);
        ++released;
        ++skipped_waiting_unpins_;
    }
    return released;
}

bool PrefixRadixDir::has_pin(uint64_t pin_id) const {
    return (pin_id != 0ull) && (pins_.find(pin_id) != pins_.end());
}

PrefixRadixStats PrefixRadixDir::stats() const {
    PrefixRadixStats st;
    st.live_blocks = live_blocks_;
    st.live_ckpts = live_ckpts_;
    st.disk_only_ckpts = disk_only_ckpts_;
    st.live_block_bytes = live_block_bytes_;
    st.live_ckpt_bytes = live_ckpt_bytes_;
    st.used_bytes = live_block_bytes_ + live_ckpt_bytes_;
    st.budget_bytes = budget_bytes_;
    st.evictions = evictions_;
    st.disk_hits = disk_hits_;
    st.active_leases = leases_.size();
    st.leased_blocks = leased_blocks_;
    st.active_pins = pins_.size();
    uint64_t run_p = 0u;
    for (const auto& [pid, sp] : pins_) {
        if (sp.is_running) ++run_p;
    }
    st.running_pins = run_p;
    st.idle_pins = st.active_pins - run_p;
    st.pinned_blocks = pinned_blocks_;
    st.skipped_waiting_unpins = skipped_waiting_unpins_;
    return st;
}

void PrefixRadixDir::export_radix_digest(std::string_view sanitized_tenant,
                                         RadixDigestSnapshot& out,
                                         size_t max_hashes,
                                         bool include_bloom,
                                         size_t bloom_min_bits,
                                         uint32_t bloom_hashes) const {
    out = RadixDigestSnapshot{};
    out.schema_version = kRadixDigestSchemaVersion;
    out.hash_scheme = std::string(kHashSchemeTokenV1);
    out.block_tokens = uint32_t(PrefixKvLayout::kBlockTokens);
    const uint64_t ep = digest_epoch_.load(std::memory_order_acquire);
    out.epoch = ep;
    if (!digest_slots_ || digest_slots_cap_ == 0u) return;

    const uint32_t hi = std::min<uint32_t>(
        digest_high_water_slot_.load(std::memory_order_acquire), digest_slots_cap_);
    struct Item {
        PrefixHash128 key{};
        uint64_t tick = 0;
    };
    std::unordered_map<Hash128Key, uint64_t, Hash128KeyHasher> dedup;
    dedup.reserve(std::min<size_t>(size_t(hi), 8192u));

    for (uint32_t s = 0u; s < hi; ++s) {
        const LiveBlockDigestSlot& slot = digest_slots_[s];
        for (int attempt = 0; attempt < 3; ++attempt) {
            const uint64_t g1 = slot.gen.load(std::memory_order_acquire);
            if ((g1 & 3ull) != 2ull) break;
            const uint64_t h1 = slot.h1.load(std::memory_order_relaxed);
            const uint64_t h2 = slot.h2.load(std::memory_order_relaxed);
            const uint64_t tick = slot.tick.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t g2 = slot.gen.load(std::memory_order_relaxed);
            if (g1 == g2) {
                const PrefixHash128 raw_key{h1, h2};
                const PrefixHash128 key = sanitized_tenant.empty()
                                              ? raw_key
                                              : apply_radix_tenant_domain(raw_key, sanitized_tenant);
                const Hash128Key hk{key.h1, key.h2};
                auto it = dedup.find(hk);
                if (it == dedup.end()) dedup.emplace(hk, tick);
                else if (tick > it->second) it->second = tick;
                break;
            }
        }
    }

    if (dedup.empty()) return;
    std::vector<Item> items;
    items.reserve(dedup.size());
    for (const auto& [hk, tick] : dedup) {
        items.push_back({PrefixHash128{hk.h1, hk.h2}, tick});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.tick != b.tick) return a.tick > b.tick;
        if (a.key.h1 != b.key.h1) return a.key.h1 < b.key.h1;
        return a.key.h2 < b.key.h2;
    });

    out.total_cached_blocks = uint64_t(items.size());
    const size_t cap = std::min<size_t>(max_hashes, kRadixDigestMaxPrefixHashes);
    const size_t take_n = std::min<size_t>(items.size(), cap);
    out.prefix_hashes.reserve(take_n);
    for (size_t i = 0u; i < take_n; ++i) {
        out.prefix_hashes.push_back(items[i].key);
    }

    if (include_bloom && bloom_hashes >= 1u && bloom_hashes <= kRadixBloomMaxHashes) {
        const size_t min_b = std::clamp<size_t>(bloom_min_bits, 64u, kRadixBloomMaxBits);
        const size_t target_b = std::max<size_t>(min_b, items.size() * 10u);
        const size_t num_bits = next_pow2_clamped_radix(target_b, min_b, kRadixBloomMaxBits);
        if (RadixBloomFilter::init(out.bloom, num_bits, bloom_hashes)) {
            for (const auto& it : items) out.bloom.insert(it.key);
            out.has_bloom = true;
        }
    }
}

// Exports the live canonical v2 digest mirror.
// Trust-domain declaration (P1-12): canon_slots_ holds shared physical-slot keys without
// per-slot tenant ownership metadata; X-G2M-Tenant applies post-hoc domain separation for
// routing isolation within a trusted single-tenant / internal-cluster control plane.
void PrefixRadixDir::export_radix_digest_canon(std::string_view sanitized_tenant,
                                               RadixDigestSnapshot& out,
                                               size_t max_hashes,
                                               bool include_bloom,
                                               size_t bloom_min_bits,
                                               uint32_t bloom_hashes) const {
    out = RadixDigestSnapshot{};
    out.schema_version = kRadixDigestSchemaVersionV2;
    out.hash_scheme = std::string(kHashSchemeUtf8CanonV2);
    out.canon_spec_version = kCanonSpecVersionV2;
    out.block_tokens = uint32_t(PrefixKvLayout::kBlockTokens);
    const uint64_t ep = canon_digest_epoch_.load(std::memory_order_acquire);
    out.epoch = ep;
    if (!canon_slots_ || digest_slots_cap_ == 0u) return;

    const uint32_t hi_blk = std::min<uint32_t>(
        canon_high_water_block_.load(std::memory_order_acquire), digest_slots_cap_);
    const size_t total_slots = size_t(hi_blk) * kMaxCanonKeysPerSlot;
    struct Item {
        PrefixHash128 key{};
        uint64_t tick = 0;
    };
    std::unordered_map<Hash128Key, uint64_t, Hash128KeyHasher> dedup;
    dedup.reserve(std::min<size_t>(total_slots, 8192u));

    for (size_t s = 0u; s < total_slots; ++s) {
        const LiveBlockDigestSlot& slot = canon_slots_[s];
        for (int attempt = 0; attempt < 3; ++attempt) {
            const uint64_t g1 = slot.gen.load(std::memory_order_acquire);
            if ((g1 & 3ull) != 2ull) break;
            const uint64_t h1 = slot.h1.load(std::memory_order_relaxed);
            const uint64_t h2 = slot.h2.load(std::memory_order_relaxed);
            const uint64_t tick = slot.tick.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t g2 = slot.gen.load(std::memory_order_relaxed);
            if (g1 == g2) {
                const PrefixHash128 raw_key{h1, h2};
                const PrefixHash128 key = sanitized_tenant.empty()
                                              ? raw_key
                                              : apply_radix_tenant_domain_v2(raw_key, sanitized_tenant);
                const Hash128Key hk{key.h1, key.h2};
                auto it = dedup.find(hk);
                if (it == dedup.end()) dedup.emplace(hk, tick);
                else if (tick > it->second) it->second = tick;
                break;
            }
        }
    }

    if (dedup.empty()) return;
    std::vector<Item> items;
    items.reserve(dedup.size());
    for (const auto& [hk, tick] : dedup) {
        items.push_back({PrefixHash128{hk.h1, hk.h2}, tick});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.tick != b.tick) return a.tick > b.tick;
        if (a.key.h1 != b.key.h1) return a.key.h1 < b.key.h1;
        return a.key.h2 < b.key.h2;
    });

    out.total_cached_blocks = uint64_t(items.size());
    const size_t cap = std::min<size_t>(max_hashes, kRadixDigestMaxPrefixHashes);
    const size_t take_n = std::min<size_t>(items.size(), cap);
    out.prefix_hashes.reserve(take_n);
    for (size_t i = 0u; i < take_n; ++i) {
        out.prefix_hashes.push_back(items[i].key);
    }

    if (include_bloom && bloom_hashes >= 1u && bloom_hashes <= kRadixBloomMaxHashes) {
        const size_t min_b = std::clamp<size_t>(bloom_min_bits, 64u, kRadixBloomMaxBits);
        const size_t target_b = std::max<size_t>(min_b, items.size() * 10u);
        const size_t num_bits = next_pow2_clamped_radix(target_b, min_b, kRadixBloomMaxBits);
        if (RadixBloomFilter::init(out.bloom, num_bits, bloom_hashes)) {
            for (const auto& it : items) out.bloom.insert(it.key);
            out.has_bloom = true;
        }
    }
}

std::vector<size_t> PrefixRadixDir::lcp_cluster_order(const std::vector<const std::vector<int32_t>*>& prompts,
                                                      const std::vector<int>& hit_lens) {
    const size_t n = prompts.size();
    std::vector<size_t> order;
    order.reserve(n);
    if (n <= 1) {
        for (size_t i = 0; i < n; ++i) order.push_back(i);
        return order;
    }

    auto lcp_len = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
        const size_t lim = std::min(a.size(), b.size());
        size_t i = 0;
        // Fast block-stride scan first, then exact token mismatch
        while (i + 64 <= lim && std::memcmp(a.data() + i, b.data() + i, 64 * sizeof(int32_t)) == 0) {
            i += 64;
        }
        while (i < lim && a[i] == b[i]) ++i;
        return int(i);
    };

    std::vector<uint8_t> used(n, 0);
    auto pick_seed = [&]() -> size_t {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            if (best == n) {
                best = i;
                continue;
            }
            const int ha = hit_lens[i];
            const int hb = hit_lens[best];
            if (ha != hb) {
                if (ha > hb) best = i;
            } else if (prompts[i]->size() != prompts[best]->size()) {
                if (prompts[i]->size() < prompts[best]->size()) best = i;
            }
        }
        return best;
    };

    size_t prev = pick_seed();
    used[prev] = 1;
    order.push_back(prev);

    while (order.size() < n) {
        size_t best = n;
        int best_lcp = -1;
        for (size_t j = 0; j < n; ++j) {
            if (used[j]) continue;
            const int l = lcp_len(*prompts[prev], *prompts[j]);
            if (l < PrefixKvLayout::kBlockTokens) continue;
            if (best == n || l > best_lcp ||
                (l == best_lcp && hit_lens[j] > hit_lens[best]) ||
                (l == best_lcp && hit_lens[j] == hit_lens[best] && prompts[j]->size() < prompts[best]->size())) {
                best = j;
                best_lcp = l;
            }
        }
        if (best == n) {
            best = pick_seed();
        }
        used[best] = 1;
        order.push_back(best);
        prev = best;
    }
    return order;
}

}  // namespace g2m
