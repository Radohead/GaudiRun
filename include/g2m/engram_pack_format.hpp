// Compact single-file Engram table format (G2EP0001) supporting both:
//   - Layout 0 (DENSE_264, default P1): contiguous interleaved [256B E4M3FN | 8B E8M0] rows (0% overhead).
//   - Layout 1 (BLOCK4K_15ROWS, optional P2): 15 x 264B rows + 136B pad per 4096B block (0% 4K crossing).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace g2m {

static constexpr char kG2epMagic[8] = {'G', '2', 'E', 'P', '0', '0', '0', '1'};
static constexpr uint32_t kG2epVersion = 1;
static constexpr uint32_t kG2epRowBytes = 264;
static constexpr uint32_t kG2epWeightBytes = 256;
static constexpr uint32_t kG2epScaleBytes = 8;
static constexpr uint32_t kG2epBlock4kRows = 15;
static constexpr uint64_t kG2epBlock4kBytes = 4096;

enum G2epLayoutKind : uint32_t {
    kG2epLayoutDense264 = 0,     // P1 default: shard_offset + rid * 264
    kG2epLayoutBlock4k15 = 1,    // P2 optional: shard_offset + (rid/15)*4096 + (rid%15)*264
};

// Exact 4096-byte little-endian header at offset 0.
struct G2epHeader {
    char magic[8];               // offset 0:  "G2EP0001"
    uint32_t version;            // offset 8:  1
    uint32_t layout_kind;        // offset 12: G2epLayoutKind
    uint32_t n_layers;           // offset 16: 2
    uint32_t row_bytes;          // offset 20: 264
    uint32_t layer_ids[2];       // offset 24: {1, 14}
    uint64_t num_embeddings[2];  // offset 32: row counts
    uint64_t shard_offset[2];    // offset 48: 4096-byte aligned file byte offsets
    uint64_t shard_bytes[2];     // offset 64: exact byte length per layer region
    uint64_t src_file_size[2];   // offset 80: source safetensors file sizes
    uint8_t reserved[4096 - 96]; // offset 96..4095: zero padding
};
static_assert(sizeof(G2epHeader) == 4096, "G2epHeader must be exactly 4096 bytes");
static_assert(offsetof(G2epHeader, layer_ids) == 24, "layer_ids offset mismatch");
static_assert(offsetof(G2epHeader, shard_offset) == 48, "shard_offset offset mismatch");
static_assert(offsetof(G2epHeader, shard_bytes) == 64, "shard_bytes offset mismatch");

inline uint64_t g2ep_align_up_4k(uint64_t x) noexcept {
    return (x + 4095ull) & ~4095ull;
}

inline uint64_t g2ep_shard_bytes(uint32_t layout_kind, uint64_t num_rows) noexcept {
    if (layout_kind == kG2epLayoutBlock4k15) {
        const uint64_t n_blocks = (num_rows + kG2epBlock4kRows - 1ull) / kG2epBlock4kRows;
        return n_blocks * kG2epBlock4kBytes;
    }
    return num_rows * uint64_t(kG2epRowBytes);
}

inline uint64_t g2ep_row_offset(uint32_t layout_kind, uint64_t shard_off, uint64_t rid) noexcept {
    if (layout_kind == kG2epLayoutBlock4k15) {
        const uint64_t blk = rid / uint64_t(kG2epBlock4kRows);
        const uint64_t rem = rid % uint64_t(kG2epBlock4kRows);
        return shard_off + blk * kG2epBlock4kBytes + rem * uint64_t(kG2epRowBytes);
    }
    return shard_off + rid * uint64_t(kG2epRowBytes);
}

inline bool g2ep_valid_header(const G2epHeader& h) noexcept {
    if (std::memcmp(h.magic, kG2epMagic, 8) != 0) return false;
    if (h.version != kG2epVersion) return false;
    if (h.layout_kind != kG2epLayoutDense264 && h.layout_kind != kG2epLayoutBlock4k15) return false;
    if (h.n_layers != 2 || h.row_bytes != kG2epRowBytes) return false;
    for (int i = 0; i < 2; ++i) {
        if (h.num_embeddings[i] == 0) return false;
        if ((h.shard_offset[i] & 4095ull) != 0) return false;
        if (h.shard_bytes[i] < g2ep_shard_bytes(h.layout_kind, h.num_embeddings[i])) return false;
    }
    return true;
}

}  // namespace g2m
