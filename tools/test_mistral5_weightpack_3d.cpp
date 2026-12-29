// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit test for Mistral 5 28-layer contiguous 3D MoE WeightPack SSOT & Fail-Closed guards.
// Proves RED on wrong stride/gap/underflow/st2-overflow/MTP-overlap and GREEN on TP1/TP2/TP4 + tpc_validate.
#include "g2m/mistral5_weightpack_3d.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/tpc_validate.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace g2m;

#define CHECK(expr)                                                                              \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_THROWS(stmt)                                                                       \
    do {                                                                                         \
        bool threw_ = false;                                                                     \
        try {                                                                                    \
            stmt;                                                                                \
        } catch (const std::exception&) {                                                        \
            threw_ = true;                                                                       \
        }                                                                                        \
        if (!threw_) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: expected exception for: %s\n", __FILE__, __LINE__, #stmt); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// Real Mistral 5 Nano geometry: 40 blocks, 28 trunk MoE layers, 512 experts, D=768, moe_inter=4096.
std::vector<int> make_m5_moe_layer_idx() {
    std::vector<int> idx(40u, -1);
    int li = 0;
    // Mirror representative 28-of-40 MoE layout (non-contiguous block IDs + dense/none blocks).
    for (uint32_t b = 0; b < 40u; ++b) {
        if (b >= 3u && (b != 4u && b != 8u && b != 12u && b != 16u && b != 20u && b != 24u && b != 28u && b != 32u && b != 36u)) {
            idx[b] = li++;
        }
    }
    CHECK(li == 28);
    return idx;
}

struct MockEntry {
    std::string name;
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    uint64_t hbm_offset = 0;
};

constexpr uint64_t kAlign = 256ull;
uint64_t align_up(uint64_t x) { return (x + kAlign - 1ull) & ~(kAlign - 1ull); }

void verify_tp_mode(int tp_world) {
    const uint32_t L = 28u;
    const uint32_t E = 512u;
    const uint32_t D = 768u;
    const uint32_t mi_loc = 4096u / uint32_t(tp_world);
    const auto moe_idx = make_m5_moe_layer_idx();

    const uint64_t b_w1_wq = uint64_t(E) * uint64_t(mi_loc) * uint64_t(D / 2u);
    const uint64_t b_w1_bs = uint64_t(E) * uint64_t(mi_loc) * uint64_t(D / 32u);
    const uint64_t b_w2_wq = uint64_t(E) * uint64_t(D) * uint64_t(mi_loc / 2u);
    const uint64_t b_w2_bs = uint64_t(E) * uint64_t(D) * uint64_t(mi_loc / 32u);

    // Synthesize interleaved file order (as packed in .g2w: per-block weights + MTP.L0 + embed/lm_head).
    std::vector<MockEntry> entries;
    uint64_t foff = 0ull;
    auto push = [&](const std::string& name, uint64_t bytes) {
        entries.push_back(MockEntry{name, foff, bytes, 0ull});
        foff += align_up(bytes);
    };
    push("embed.weight", 4096ull);
    for (uint32_t b = 0; b < 40u; ++b) {
        const std::string p = "B" + std::to_string(b);
        push(p + ".attn_norm.weight", 6144ull);
        if (moe_idx[b] >= 0) {
            push(p + ".moe.w1.wq", b_w1_wq);
            push(p + ".moe.w1.bs", b_w1_bs);
            push(p + ".moe.w2.wq", b_w2_wq);
            push(p + ".moe.w2.bs", b_w2_bs);
            push(p + ".moe.norm", 1536ull);
        }
    }
    // Deliberately include MTP.L0 MoE weights to confirm strict separation from trunk 3D arenas.
    push("MTP.L0.moe.w1.wq", b_w1_wq);
    push("MTP.L0.moe.w1.bs", b_w1_bs);
    push("MTP.L0.moe.w2.wq", b_w2_wq);
    push("MTP.L0.moe.w2.bs", b_w2_bs);
    push("lm_head.weight", 8192ull);

    // Reproduce exact WeightPack::upload_filtered() sort + align_up arena assignment.
    std::sort(entries.begin(), entries.end(), [&](const MockEntry& a, const MockEntry& b) {
        const auto ka = m5_trunk_moe_sort_key(a.name, moe_idx);
        const auto kb = m5_trunk_moe_sort_key(b.name, moe_idx);
        if (ka != kb) return ka < kb;
        return a.file_offset < b.file_offset;
    });
    const uint64_t arena_base = 0x1001600200000000ull;
    uint64_t cur = 0ull;
    for (auto& e : entries) {
        cur = align_up(cur);
        e.hbm_offset = cur;
        cur += e.bytes;
    }
    auto find_addr = [&](const std::string& name) -> uint64_t {
        for (const auto& e : entries) {
            if (e.name == name) return arena_base + e.hbm_offset;
        }
        CHECK(false && "missing entry");
        return 0ull;
    };

    std::vector<uint64_t> a1w, a1s, a2w, a2s;
    std::vector<uint64_t> b1w, b1s, b2w, b2s;
    for (uint32_t b = 0; b < 40u; ++b) {
        if (moe_idx[b] < 0) continue;
        const std::string p = "B" + std::to_string(b);
        a1w.push_back(find_addr(p + ".moe.w1.wq"));
        a1s.push_back(find_addr(p + ".moe.w1.bs"));
        a2w.push_back(find_addr(p + ".moe.w2.wq"));
        a2s.push_back(find_addr(p + ".moe.w2.bs"));
        b1w.push_back(b_w1_wq);
        b1s.push_back(b_w1_bs);
        b2w.push_back(b_w2_wq);
        b2s.push_back(b_w2_bs);
    }
    const uint64_t mtp1w = find_addr("MTP.L0.moe.w1.wq");
    const uint64_t mtp1s = find_addr("MTP.L0.moe.w1.bs");
    const uint64_t mtp2w = find_addr("MTP.L0.moe.w2.wq");
    const uint64_t mtp2s = find_addr("MTP.L0.moe.w2.bs");

    // 1. Prove GREEN on exact contiguous 28-layer sorted arena + byte sizes + isolated MTP.L0.
    const M5PackedMoe3dLayout lay = validate_m5_packed_moe_3d(
        L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s, b1w, b1s, b2w, b2s);
    CHECK(lay.num_moe_layers == 28u);
    CHECK(lay.total_experts == 28u * 512u);
    CHECK(lay.w1_wq_base == a1w[0] && lay.w1_bs_base == a1s[0]);
    CHECK(lay.w2_wq_base == a2w[0] && lay.w2_bs_base == a2s[0]);
    CHECK(lay.w1_wq_layer_stride == b_w1_wq);
    CHECK(lay.w1_bs_layer_stride == b_w1_bs);
    CHECK(lay.w2_wq_layer_stride == b_w2_wq);
    CHECK(lay.w2_bs_layer_stride == b_w2_bs);

    // 2. Verify all 4 shared 3D TPC descriptors pass tpc_validate.hpp (st2 <= UINT32_MAX, dims=3).
    const DirectTpcTensor t_w1_wq = tpc_tensor_3d(lay.w1_wq_base, DType::U8, mi_loc, D / 2u, lay.total_experts);
    const DirectTpcTensor t_w1_bs = tpc_tensor_3d(lay.w1_bs_base, DType::U8, mi_loc, D / 32u, lay.total_experts);
    const DirectTpcTensor t_w2_wq = tpc_tensor_3d(lay.w2_wq_base, DType::U8, D, mi_loc / 2u, lay.total_experts);
    const DirectTpcTensor t_w2_bs = tpc_tensor_3d(lay.w2_bs_base, DType::U8, D, mi_loc / 32u, lay.total_experts);
    CHECK(validate_tpc_tensor_desc(t_w1_wq) == size_t(uint64_t(L) * b_w1_wq));
    CHECK(validate_tpc_tensor_desc(t_w1_bs) == size_t(uint64_t(L) * b_w1_bs));
    CHECK(validate_tpc_tensor_desc(t_w2_wq) == size_t(uint64_t(L) * b_w2_wq));
    CHECK(validate_tpc_tensor_desc(t_w2_bs) == size_t(uint64_t(L) * b_w2_bs));

    // 3. Prove RED: wrong stride (+256 B gap) at first, middle, and last adjacent layer pairs.
    for (uint32_t bad_li : {1u, 13u, 27u}) {
        {
            auto bad = a1w;
            for (uint32_t i = bad_li; i < L; ++i) bad[i] += 256ull;
            CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, bad, a1s, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s));
        }
        {
            auto bad = a1s;
            for (uint32_t i = bad_li; i < L; ++i) bad[i] += 256ull;
            CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, bad, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s));
        }
        {
            auto bad = a2w;
            for (uint32_t i = bad_li; i < L; ++i) bad[i] += 256ull;
            CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, bad, a2s, mtp1w, mtp1s, mtp2w, mtp2s));
        }
        {
            auto bad = a2s;
            for (uint32_t i = bad_li; i < L; ++i) bad[i] += 256ull;
            CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, bad, mtp1w, mtp1s, mtp2w, mtp2s));
        }
    }

    // 4. Prove RED: reversed layer order (underflow trap) & swapped adjacent layers.
    {
        auto rev = a1w;
        std::reverse(rev.begin(), rev.end());
        CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, rev, a1s, a2w, a2s));
    }
    {
        auto swp = a2w;
        std::swap(swp[12], swp[13]);
        CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, swp, a2s));
    }

    // 5. Prove RED: MTP.L0 overlapping any of the 4 trunk 3D arenas or misaligned MUST throw.
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, a2s, a1w[14], mtp1s, mtp2w, mtp2s));
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, a1s[0], mtp2w, mtp2s));
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, mtp1s, a2w[27], mtp2s));
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, mtp1s, mtp2w, a2s[5]));
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w + 64ull, mtp1s, mtp2w, mtp2s));

    // 6. Prove RED: pairwise overlap among the 4 trunk 3D arenas MUST throw.
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a1s, a1w, a2s, mtp1w, mtp1s, mtp2w, mtp2s));
    CHECK_THROWS(validate_m5_packed_moe_3d(L, E, mi_loc, D, a1w, a2s, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s));

    // 7. Prove RED: truncated final layer (li = L-1) byte size MUST throw even when all 27 address deltas match!
    {
        auto bad_b1w = b1w;
        bad_b1w[L - 1u] -= 256ull;
        CHECK_THROWS(validate_m5_packed_moe_3d(
            L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s, bad_b1w, b1s, b2w, b2s));
        auto bad_b2s = b2s;
        bad_b2s[L - 1u] += 256ull;
        CHECK_THROWS(validate_m5_packed_moe_3d(
            L, E, mi_loc, D, a1w, a1s, a2w, a2s, mtp1w, mtp1s, mtp2w, mtp2s, b1w, b1s, b2w, bad_b2s));
    }

    std::printf("[PASS] TP%d (mi_loc=%u, st2=%u, layer_stride=%.1f MiB, total_w1=%.2f GiB): sort + 27-pair contiguity + MTP isolation + prove-RED\n",
                tp_world, mi_loc, lay.w1_wq_st2,
                double(lay.w1_wq_layer_stride) / (1024.0 * 1024.0),
                double(uint64_t(L) * lay.w1_wq_layer_stride) / (1024.0 * 1024.0 * 1024.0));
}

}  // namespace

int main() {
    // 1. Sort-key truth table (trunk vs MTP.L0 vs non-MoE vs malformed names).
    {
        const auto moe_idx = make_m5_moe_layer_idx();
        CHECK(m5_trunk_moe_sort_key("B3.moe.w1.wq", moe_idx) == std::make_pair(0, 0));
        CHECK(m5_trunk_moe_sort_key("B3.moe.w1.bs", moe_idx) == std::make_pair(1, 0));
        CHECK(m5_trunk_moe_sort_key("B3.moe.w2.wq", moe_idx) == std::make_pair(2, 0));
        CHECK(m5_trunk_moe_sort_key("B3.moe.w2.bs", moe_idx) == std::make_pair(3, 0));
        CHECK(m5_trunk_moe_sort_key("B39.moe.w2.bs", moe_idx) == std::make_pair(3, 27));

        // MTP.L0 MUST NEVER be grouped into trunk 3D arenas!
        CHECK(m5_trunk_moe_sort_key("MTP.L0.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("MTP.L0.moe.w1.bs", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("MTP.L0.moe.w2.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("MTP.L0.moe.w2.bs", moe_idx) == std::make_pair(4, 0));

        // Non-MoE blocks, non-weight MoE tensors, and malformed names stay in bucket {4, 0}.
        CHECK(m5_trunk_moe_sort_key("B0.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B4.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B3.moe.norm", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B3.moe.gate", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B03.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B00.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B3x.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B40.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("B999999999999.moe.w1.wq", moe_idx) == std::make_pair(4, 0));
        CHECK(m5_trunk_moe_sort_key("embed.weight", moe_idx) == std::make_pair(4, 0));
        std::printf("[PASS] m5_trunk_moe_sort_key truth table (trunk vs MTP.L0 vs malformed)\n");
    }

    // 2. Full TP1 / TP2 / TP4 end-to-end sort + contiguity + tpc_validate + prove-RED suite.
    verify_tp_mode(1);
    verify_tp_mode(2);
    verify_tp_mode(4);

    // 3. Prove RED: Gaudi2 32-bit st2 overflow (> UINT32_MAX), misaligned base/dims, empty/overflow counts.
    {
        const std::vector<uint64_t> one = {0x100000000ull};
        // st2 = 131072 * (131072 / 2) = 8,589,934,592 > UINT32_MAX -> MUST throw!
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 1u, 131072u, 131072u, one, one, one, one));
        // Null base / unaligned base
        const std::vector<uint64_t> zbase = {0ull};
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, zbase, one, one, one));
        const std::vector<uint64_t> ubase = {0x100000080ull};
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, ubase, one, one, one));
        // Bad geometry (not multiple of 256, zero layers, zero experts)
        CHECK_THROWS(validate_m5_packed_moe_3d(0u, 512u, 1024u, 768u, {}, {}, {}, {}));
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 0u, 1024u, 768u, one, one, one, one));
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1000u, 768u, one, one, one, one));
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 700u, one, one, one, one));
        // Vector size mismatch
        const std::vector<uint64_t> two = {0x100000000ull, 0x200000000ull};
        CHECK_THROWS(validate_m5_packed_moe_3d(2u, 512u, 1024u, 768u, one, two, two, two));
        // Address wraparound
        const std::vector<uint64_t> near_max = {std::numeric_limits<uint64_t>::max() - 255ull};
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, near_max, one, one, one));
        // L=1 pairwise overlap & L=1 truncated byte size
        const std::vector<uint64_t> d1 = {0x100000000ull};
        const std::vector<uint64_t> d2 = {0x120000000ull};
        const std::vector<uint64_t> d3 = {0x140000000ull};
        const std::vector<uint64_t> d4 = {0x160000000ull};
        const std::vector<uint64_t> ok_wq = {uint64_t(512u) * 1024u * 384u};
        const std::vector<uint64_t> ok_bs = {uint64_t(512u) * 1024u * 24u};
        const std::vector<uint64_t> bad_wq = {uint64_t(512u) * 1024u * 384u - 256ull};
        (void)validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, d1, d2, d3, d4, 0ull, 0ull, 0ull, 0ull, ok_wq, ok_bs, ok_wq, ok_bs);
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, d1, d1, d3, d4));
        CHECK_THROWS(validate_m5_packed_moe_3d(1u, 512u, 1024u, 768u, d1, d2, d3, d4, 0ull, 0ull, 0ull, 0ull, bad_wq, ok_bs, ok_wq, ok_bs));
        std::printf("[PASS] Fail-Closed st2 > UINT32_MAX, alignment, overlap, truncation & wraparound prove-RED\n");
    }

    std::printf("[PASS] test_mistral5_weightpack_3d: all invariants passed.\n");
    return 0;
}
