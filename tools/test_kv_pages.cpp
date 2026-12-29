// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit tests for IdxPageAllocator and PagedKvBlockPool (ZERO SynapseAI dependency).
#include "g2m/kv_pages.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using namespace g2m;

#define CHECK(expr)                                                                             \
    do {                                                                                        \
        if (!(expr)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

// Simulate executing a GrowPlan on a byte buffer and verifying zero overlap corruption.
void apply_plan_and_verify(PagedKvBlockPool& pool, std::vector<uint8_t>& mem,
                           const std::vector<uint32_t>& slot_valid_rows,
                           uint32_t frame_bytes, uint32_t slot,
                           const PagedKvBlockPool::GrowPlan& plan) {
    auto copy_range = [&](uint32_t src_blk, uint32_t dst_blk, uint32_t n_blks) {
        if (src_blk == dst_blk || n_blks == 0u) return;
        const size_t bytes = size_t(n_blks) * size_t(frame_bytes);
        const size_t src_off = size_t(src_blk) * size_t(frame_bytes);
        const size_t dst_off = size_t(dst_blk) * size_t(frame_bytes);
        // Simulate hardware non-overlapping directional chunk copy (same algorithm as engine).
        if (dst_off < src_off) {
            const size_t gap = src_off - dst_off;
            size_t done = 0;
            while (done < bytes) {
                const size_t take = std::min(gap, bytes - done);
                std::memcpy(mem.data() + dst_off + done, mem.data() + src_off + done, take);
                done += take;
            }
        } else {
            const size_t gap = dst_off - src_off;
            size_t rem = bytes;
            while (rem > 0) {
                const size_t take = std::min(gap, rem);
                rem -= take;
                std::memcpy(mem.data() + dst_off + rem, mem.data() + src_off + rem, take);
            }
        }
    };
    for (const auto& mv : plan.compact_moves) {
        copy_range(mv.old_start_block, mv.new_start_block, mv.num_blocks);
    }
    if (plan.moved && plan.old_blocks > 0u && !plan.in_place && plan.old_start != plan.new_start) {
        copy_range(plan.old_start, plan.new_start, plan.old_blocks);
    }
    pool.commit_grow(slot, plan);
    CHECK(pool.check_invariants());
    // Verify every slot's filled bytes still match its deterministic pattern!
    for (uint32_t s = 0; s < pool.num_slots(); ++s) {
        const auto ext = pool.slot_extent(s);
        const uint32_t v = slot_valid_rows[s];
        if (v == 0u || ext.num_blocks == 0u) continue;
        const uint8_t* p = mem.data() + size_t(ext.start_block) * size_t(frame_bytes);
        for (uint32_t b = 0; b < v; ++b) {
            const uint8_t expect = uint8_t((s * 31u + b * 7u + 5u) & 0xFFu);
            CHECK(p[size_t(b) * size_t(frame_bytes)] == expect);
            CHECK(p[size_t(b) * size_t(frame_bytes) + size_t(frame_bytes) - 1u] == uint8_t(expect ^ 0xA5u));
        }
    }
}

void fill_slot_pattern(const PagedKvBlockPool& pool, std::vector<uint8_t>& mem,
                       uint32_t frame_bytes, uint32_t slot, uint32_t blocks) {
    const auto ext = pool.slot_extent(slot);
    CHECK(ext.num_blocks >= blocks);
    uint8_t* p = mem.data() + size_t(ext.start_block) * size_t(frame_bytes);
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t val = uint8_t((slot * 31u + b * 7u + 5u) & 0xFFu);
        std::memset(p + size_t(b) * size_t(frame_bytes), val, frame_bytes);
        p[size_t(b) * size_t(frame_bytes) + size_t(frame_bytes) - 1u] = uint8_t(val ^ 0xA5u);
    }
}

void test_dsv41_idx_page_allocator() {
    auto cfg = IdxPageAllocator::config();
    CHECK(cfg.frame_bytes == 557056u);
    CHECK(cfg.page_tokens == 8192u);
    CHECK(cfg.max_single_bank_frames == 3855u);
    CHECK(cfg.num_srcs == 4u);
    CHECK(cfg.max_pages_per_slot == 129u);

    IdxPageAllocator alloc;
    alloc.init(/*n_phys_slots=*/8, /*num_frames=*/3539, /*pool_base_addr=*/0x100000ull);
    CHECK(alloc.check_invariants());
    CHECK(alloc.free_frames() == 3539);
    CHECK(alloc.reserve_slot(0, 65536));
    std::vector<int> nf;
    std::vector<std::pair<int, int>> dirty;
    CHECK(alloc.ensure_mapped_for_tokens(0, 65536, &nf, &dirty));
    CHECK(alloc.check_invariants());

    // CoW share & split
    SharedIdxPageKey key{0x1234ull, 0x5678ull, 3, 0};
    CHECK(alloc.register_shared_page(3, 0, 0, key));
    CHECK(alloc.try_attach_shared_page(3, 1, 0, key, &dirty));
    CHECK(alloc.is_page_shared(3, 0, 0));
    CHECK(alloc.refcnt_of(alloc.page_of(3, 0, 0)) == 2u);
    int sp = -1, dp = -1;
    CHECK(alloc.cow_split_page(3, 1, 0, sp, dp, &dirty) == CowSplitStatus::SplitCopied);
    CHECK(sp != dp && sp >= 0 && dp >= 0);
    CHECK(!alloc.is_page_shared(3, 0, 0));
    CHECK(alloc.check_invariants());

    // High-end Solo borrow & release
    int sstart = -1;
    std::vector<FrameEvacMove> moves;
    CHECK(alloc.borrow_solo(KvGeometry::kSoloFramesDefault, 1000ull, 1, sstart, moves, dirty));
    CHECK(alloc.solo_leased());
    CHECK(alloc.check_invariants());
    alloc.release_solo(1001ull);
    CHECK(!alloc.solo_leased());

    alloc.release_slot(0);
    alloc.release_slot(1);
    CHECK(alloc.free_frames() == 3539);
    CHECK(alloc.check_invariants());
    std::cout << "[PASS] 1. DSV4.1 IdxPageAllocator geometry/CoW/Solo invariants\n";
}

void test_m5_block_pool_capacity_scenarios() {
    const auto cfg = PagedKvPoolConfig::block_256(/*num_layers=*/9u, /*head_dim=*/256u,
                                                  /*index_head_dim=*/128u, /*max_seq_len=*/1048576u);
    CHECK(cfg.page_tokens == 256u);
    CHECK(cfg.frame_bytes == 2949120ull);
    CHECK(cfg.max_pages_per_slot == 4096u);
    CHECK(cfg.num_srcs == 9u);
    CHECK(cfg.max_single_bank_frames == 0u);

    constexpr uint32_t kTotalBlocks = 25600u;  // 70.3125 GiB dynamic pool
    PagedKvBlockPool pool;
    pool.init(cfg, 8u, kTotalBlocks, 0x200000000ull);
    CHECK(pool.check_invariants());
    CHECK(pool.pool_bytes() == uint64_t(kTotalBlocks) * 2949120ull);

    // Scenario A: 6 x 1M simultaneous (6 * 4096 = 24576 <= 25600)
    for (uint32_t s = 0; s < 6u; ++s) {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(s, 1048576u, 16u, gp));
        CHECK(gp.ok && gp.new_blocks == 4096u);
        pool.commit_grow(s, gp);
        CHECK(pool.check_invariants());
    }
    CHECK(pool.used_blocks() == 24576u);
    // 7th 1M slot must fail-closed OOM with zero mutation
    {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(!pool.plan_ensure_slot(6u, 1048576u, 16u, gp));
        CHECK(!gp.ok);
        CHECK(pool.used_blocks() == 24576u);
        CHECK(pool.check_invariants());
    }
    // Release all and verify full coalescing
    for (uint32_t s = 0; s < 8u; ++s) pool.release_slot(s);
    CHECK(pool.used_blocks() == 0u && pool.free_blocks() == kTotalBlocks);
    CHECK(pool.check_invariants());

    // Scenario B: 8 x 768K simultaneous (8 * 3072 = 24576 <= 25600)
    for (uint32_t s = 0; s < 8u; ++s) {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(s, 786432u, 16u, gp));
        pool.commit_grow(s, gp);
    }
    CHECK(pool.used_blocks() == 24576u);
    CHECK(pool.check_invariants());
    for (uint32_t s = 0; s < 8u; ++s) pool.release_slot(s);

    // Scenario C: 1 x 1M + 7 x 512K (4096 + 14336 = 18432 <= 25600)
    {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(0u, 1048576u, 16u, gp));
        pool.commit_grow(0u, gp);
        for (uint32_t s = 1u; s < 8u; ++s) {
            CHECK(pool.plan_ensure_slot(s, 524288u, 16u, gp));
            pool.commit_grow(s, gp);
        }
        CHECK(pool.used_blocks() == 18432u);
        CHECK(pool.check_invariants());
    }

    // Admission reserve/deny
    pool.reset();
    CHECK(pool.reserve_slot(0u, 1048576u));
    CHECK(pool.admission_free_blocks() == kTotalBlocks - 4096u);
    CHECK(pool.reserve_slot(1u, 1048576u));
    CHECK(pool.reserve_slot(2u, 1048576u));
    CHECK(pool.reserve_slot(3u, 1048576u));
    CHECK(pool.reserve_slot(4u, 1048576u));
    CHECK(pool.reserve_slot(5u, 1048576u));
    CHECK(!pool.can_reserve(6u, 1048576u));
    CHECK(!pool.reserve_slot(6u, 1048576u));
    pool.release_reservation(0u);
    CHECK(pool.can_reserve(6u, 1048576u));
    std::cout << "[PASS] 2. Mistral 5 256-tok block pool capacity (6x1M, 8x768K, 1x1M+7x512K, admission)\n";
}

void test_compaction_data_preservation() {
    // Small scaled pool (100 blocks x 64B) to exercise Path 1, Path 2, Path 3A, and Path 3B (100% fill!).
    constexpr uint32_t kFrameB = 64u;
    constexpr uint32_t kTot = 100u;
    auto cfg = PagedKvPoolConfig::block_256(1u, 1u, 100u * 256u);
    cfg.frame_bytes = kFrameB;
    PagedKvBlockPool pool;
    pool.init(cfg, 6u, kTot, 0x1000ull);
    std::vector<uint8_t> mem(size_t(kTot) * size_t(kFrameB), 0);
    std::vector<uint32_t> valid(6u, 0u);

    // Fill: s0=10, s1=20, s2=10, s3=20, s4=15, s5=20 (total 95, 5 free)
    const uint32_t init_sz[6] = {10, 20, 10, 20, 15, 20};
    for (uint32_t s = 0; s < 6u; ++s) {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(s, init_sz[s] * 256u, 1u, gp));
        apply_plan_and_verify(pool, mem, valid, kFrameB, s, gp);
        fill_slot_pattern(pool, mem, kFrameB, s, init_sz[s]);
        valid[s] = init_sz[s];
    }
    CHECK(pool.used_blocks() == 95u);

    // Punch holes at s0 (10) and s4 (15) -> fragmented free space = 30 blocks, no single hole >= 30!
    pool.release_slot(0u);
    valid[0] = 0u;
    pool.release_slot(4u);
    valid[4] = 0u;
    CHECK(pool.free_blocks() == 30u);

    // Test Path 3B (split compaction + in-place grow to 100% pool fill!): grow s2 from 10 -> 40!
    // Total used after grow = 20 (s1) + 40 (s2) + 20 (s3) + 20 (s5) = 100 (EXACT 100%!)
    {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(2u, 40u * 256u, 1u, gp));
        CHECK(gp.ok && gp.moved && gp.in_place && gp.new_blocks == 40u);
        apply_plan_and_verify(pool, mem, valid, kFrameB, 2u, gp);
        CHECK(pool.used_blocks() == 100u && pool.free_blocks() == 0u);
        CHECK(pool.check_invariants());
    }

    // Release s1 (20) and s5 (20) -> 40 free fragmented; grow s3 from 20 -> 35 (Path 3A: left-pack + disjoint grow)
    pool.release_slot(1u);
    valid[1] = 0u;
    pool.release_slot(5u);
    valid[5] = 0u;
    {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(3u, 35u * 256u, 1u, gp));
        CHECK(gp.ok && gp.moved && gp.new_blocks == 35u);
        apply_plan_and_verify(pool, mem, valid, kFrameB, 3u, gp);
        CHECK(pool.used_blocks() == 75u && pool.free_blocks() == 25u);
    }

    // Path 2: in-place right expansion of s3 from 35 -> 50 (tail room at end = 25)
    {
        PagedKvBlockPool::GrowPlan gp;
        CHECK(pool.plan_ensure_slot(3u, 50u * 256u, 1u, gp));
        CHECK(gp.ok && gp.moved && gp.new_blocks == 50u);
        apply_plan_and_verify(pool, mem, valid, kFrameB, 3u, gp);
        CHECK(pool.used_blocks() == 90u);
    }
    std::cout << "[PASS] 3. Compaction data preservation (Path 1/2/3A/3B up to 100% fill)\n";
}

void test_dummy_sink_frame_under_100pct_pool_pressure() {
    // 10 user frames (0..9) + hidden dedicated sink frame 10 for discardable multi-DP dummy prefills.
    IdxPageAllocator alloc;
    alloc.init(/*n_phys_slots=*/5, /*num_frames=*/10, /*pool_base_addr=*/0x1000000ull,
               /*enforce_single_bank=*/true, /*sink_frame=*/10);
    CHECK(alloc.has_sink_frame() && alloc.sink_frame() == 10 && alloc.num_frames() == 10);
    CHECK(alloc.free_frames() == 10 && alloc.admission_free_pages() == 10);

    // Fill 100% of user frames (slot 0 takes 5 frames [16320 toks], slot 1 takes 5 frames [16320 toks] -> 0 free!).
    CHECK(alloc.ensure_mapped_for_tokens(0, 16320));
    CHECK(alloc.ensure_mapped_for_tokens(1, 16320));
    CHECK(alloc.free_frames() == 0 && alloc.admission_free_pages() == 0);
    CHECK(alloc.check_invariants());

    // Prove RED: regular user mapping on dummy_slot (slot 4) MUST fail when 0 user frames remain.
    CHECK(!alloc.ensure_mapped_for_tokens(4, 256));

    // Prove GREEN: dedicated sink mapping succeeds for 256 and 32768 tokens with 0 user frames consumed.
    std::vector<std::pair<int, int>> dirty;
    CHECK(alloc.map_slot_to_sink_for_tokens(4, 256, &dirty));
    CHECK(dirty.size() == 4u);
    CHECK(alloc.page_of(0, 4, 0) == 10 && alloc.page_of(3, 4, 0) == 10);
    CHECK(alloc.mapped_pages_of(4) == 0 && alloc.free_frames() == 0 && alloc.admission_free_pages() == 0);
    CHECK(alloc.freed_admission_pages_on_release(4) == 0);
    CHECK(alloc.check_invariants());

    dirty.clear();
    CHECK(alloc.map_slot_to_sink_for_tokens(4, 32768, &dirty));
    CHECK(alloc.page_of(3, 4, 4) == 10);  // ratio-1 page 4 maps to sink frame 10
    CHECK(alloc.is_sink_frame(10) && !alloc.is_sink_frame(0) && alloc.slot_has_sink_pages(4) && !alloc.slot_has_sink_pages(0));
    int src_p = -1, dst_p = -1;
    CHECK(alloc.cow_split_page(3, 4, 0, src_p, dst_p) == CowSplitStatus::ExclusiveNoOp);
    CHECK(alloc.check_invariants());

    // Fail-closed RED checks:
    // (a) Cannot map sink_frame onto a slot that already owns live user frames.
    CHECK(!alloc.map_slot_to_sink_for_tokens(0, 256));
    // (b) Cannot silently treat a sink-mapped slot as a normal user slot in ensure_mapped_for_tokens/src.
    CHECK(!alloc.ensure_mapped_for_tokens(4, 256));
    CHECK(!alloc.ensure_mapped_src(0, 4, 16));
    // (c) Cannot swap_slots a sink-mapped slot into a real user slot (prevents silent MoveSlot corruption).
    bool swap_threw = false;
    try {
        alloc.swap_slots(4, 0);
    } catch (const std::logic_error&) {
        swap_threw = true;
    }
    CHECK(swap_threw);
    CHECK(alloc.check_invariants());

    // Release dummy_slot -> clears all sink PT entries back to -1 without mutating user frames.
    std::vector<int> freed;
    dirty.clear();
    alloc.release_slot(4, &freed, &dirty);
    CHECK(freed.empty() && dirty.size() == 4u);
    CHECK(!alloc.slot_has_sink_pages(4));
    CHECK(alloc.page_of(0, 4, 0) == -1 && alloc.page_of(3, 4, 4) == -1);
    CHECK(alloc.mapped_pages_of(4) == 0 && alloc.free_frames() == 0);
    CHECK(alloc.check_invariants());

    // Release user slots -> exact 10/10 frame conservation.
    alloc.release_slot(0);
    alloc.release_slot(1);
    CHECK(alloc.free_frames() == 10 && alloc.admission_free_pages() == 10);
    CHECK(alloc.check_invariants());

    // Single-bank 32-bit AGU ceiling boundary check: user_frames=3854, sink_frame=3854 (total=3855) PASSES;
    // user_frames=3855, sink_frame=3855 (total=3856 > 3855) MUST throw.
    IdxPageAllocator max_ok;
    max_ok.init(5, KvGeometry::kMaxSingleBankFrames - 1, 0x2000000ull, true, KvGeometry::kMaxSingleBankFrames - 1);
    CHECK(max_ok.has_sink_frame() && max_ok.sink_frame() == KvGeometry::kMaxSingleBankFrames - 1);
    bool agu_threw = false;
    try {
        IdxPageAllocator over_agu;
        over_agu.init(5, KvGeometry::kMaxSingleBankFrames, 0x2000000ull, true, KvGeometry::kMaxSingleBankFrames);
    } catch (const std::invalid_argument&) {
        agu_threw = true;
    }
    CHECK(agu_threw);
    std::cout << "[PASS] 4. Multi-DP dummy_slot sink frame under 100% user KV pool pressure + fail-closed guards\n";
}

}  // namespace

int main() {
    test_dsv41_idx_page_allocator();
    test_m5_block_pool_capacity_scenarios();
    test_compaction_data_preservation();
    test_dummy_sink_frame_under_100pct_pool_pressure();
    std::cout << "[PASS] test_kv_pages all tests passed\n";
    return 0;
}
