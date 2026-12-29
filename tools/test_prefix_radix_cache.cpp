// Unit tests for Phase 2 Block-Shared Content-Hash Radix Prefix Cache,
// lazy POSIX /dev/shm pool, L3 disk persistence, LCP clustering, and bit-exact SWA codec.
#include "g2m/compact_kv_codec.hpp"
#include "g2m/prefix_radix_cache.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace g2m;

namespace {

// Reference original pack/unpack formulas before Phase 2 optimization
void ref_pack_swa_row_g32(const uint16_t* bf16_row, uint8_t* dst_528) {
    std::memset(dst_528, 0, compact_kv::kSwaRowBytes);
    for (int g = 0; g < compact_kv::kSwaScaleGroups; ++g) {
        const int base = g * compact_kv::kSwaGroup;
        float amax = 1.0e-4f;
        for (int i = 0; i < compact_kv::kSwaGroup; ++i) {
            const float v = std::fabs(compact_kv::bf16_to_f32(bf16_row[base + i]));
            if (v > amax) amax = v;
        }
        const uint8_t eb = compact_kv::ue8m0_encode_ceil_u8(amax * (1.0f / 448.0f));
        const float isc = compact_kv::f32_from_bits(uint32_t(254 - int(eb)) << 23);
        dst_528[compact_kv::kSwaDim + g] = eb;
        for (int i = 0; i < compact_kv::kSwaGroup; ++i) {
            dst_528[base + i] = compact_kv::e4m3fn_encode_signed_u8(compact_kv::bf16_to_f32(bf16_row[base + i]) * isc);
        }
    }
}

void ref_unpack_swa_row_g32(const uint8_t* src_528, uint16_t* bf16_row) {
    const uint8_t* vals = src_528;
    const uint8_t* scales = src_528 + compact_kv::kSwaDim;
    for (int g = 0; g < compact_kv::kSwaScaleGroups; ++g) {
        const int base = g * compact_kv::kSwaGroup;
        const float scale = compact_kv::bf16_to_f32(compact_kv::selected_ue8m0_to_bf16(scales[g]));
        for (int i = 0; i < compact_kv::kSwaGroup; ++i) {
            const float q = compact_kv::bf16_to_f32(compact_kv::selected_e4m3fn_to_bf16(vals[base + i]));
            bf16_row[base + i] = compact_kv::f32_to_bf16_rne(q * scale);
        }
    }
}

void test_swa_codec_bit_exact() {
    // 1. Exhaustive sweep over all 65,536 BF16 values (128 rows x 512 elems)
    uint16_t row[512];
    uint8_t ref_p[528], opt_p[528];
    uint16_t ref_u[512], opt_u[512];
    for (int r = 0; r < 128; ++r) {
        for (int i = 0; i < 512; ++i) {
            row[i] = uint16_t(r * 512 + i);
        }
        ref_pack_swa_row_g32(row, ref_p);
        compact_kv::pack_swa_row_g32(row, opt_p);
        assert(std::memcmp(ref_p, opt_p, 528) == 0);
        ref_unpack_swa_row_g32(opt_p, ref_u);
        compact_kv::unpack_swa_row_g32(opt_p, opt_u);
        assert(std::memcmp(ref_u, opt_u, sizeof(ref_u)) == 0);
    }

    // 2. Random normal/subnormal/zero/NaN/Inf mixed rows
    std::mt19937 rng(42);
    for (int trial = 0; trial < 256; ++trial) {
        for (int i = 0; i < 512; ++i) {
            if ((trial % 8) == 0) row[i] = 0x0000u;
            else if ((trial % 8) == 1) row[i] = 0x8000u;
            else if ((trial % 8) == 2 && (i % 32) == 7) row[i] = 0x7fc0u;  // qNaN
            else if ((trial % 8) == 3 && (i % 32) == 0) row[i] = 0x7f80u;  // +Inf
            else row[i] = uint16_t(rng() & 0xffffu);
        }
        ref_pack_swa_row_g32(row, ref_p);
        compact_kv::pack_swa_row_g32(row, opt_p);
        assert(std::memcmp(ref_p, opt_p, 528) == 0);
        ref_unpack_swa_row_g32(opt_p, ref_u);
        compact_kv::unpack_swa_row_g32(opt_p, opt_u);
        assert(std::memcmp(ref_u, opt_u, sizeof(ref_u)) == 0);
    }
    std::printf("[PASS] test_swa_codec_bit_exact (all 65536 BF16 + 256 edge rows)\n");
}

void test_layout_accounting() {
    const auto lay_hbm = PrefixKvLayout::make(true, true, true, true, false);
    [[maybe_unused]] const auto lay_off = PrefixKvLayout::make(true, true, true, true, true);
    assert(lay_hbm.block_bytes == 256ull * 890ull);
    assert(lay_hbm.block_bytes == 227840ull);
    assert(lay_off.block_bytes == 227840ull);
    assert(lay_hbm.layout_hash == lay_off.layout_hash);

    const uint64_t c21 = lay_hbm.ckpt_bytes(8192, false);
    assert(c21 == 21ull * 134ull * 528ull + 6ull * 4096ull);
    const uint64_t c40_aligned = lay_hbm.ckpt_bytes(8192, true);
    assert(c40_aligned == 40ull * 134ull * 528ull + 3ull * 256ull * 512ull * 2ull + 6ull * 4096ull);
    [[maybe_unused]] const uint64_t c40_unaligned = lay_hbm.ckpt_bytes(10000, true);
    assert(c40_unaligned == c40_aligned + 16ull * 890ull);
    std::printf("[PASS] test_layout_accounting (block=%llu B = 890 B/tok, ckpt21=%llu B, ckpt40=%llu B)\n",
                (unsigned long long)lay_hbm.block_bytes,
                (unsigned long long)c21,
                (unsigned long long)c40_aligned);
}

void fill_pattern(uint8_t* dst, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        dst[i] = uint8_t((x * 0x2545f4914f6cdd1dull) >> 56);
    }
}

[[maybe_unused]] bool verify_pattern(const uint8_t* src, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        if (src[i] != uint8_t((x * 0x2545f4914f6cdd1dull) >> 56)) return false;
    }
    return true;
}

std::vector<int32_t> make_prompt(int len, int32_t tag, const std::vector<int32_t>* prefix = nullptr) {
    std::vector<int32_t> out(static_cast<size_t>(len));
    int start = 0;
    if (prefix) {
        start = std::min(len, int(prefix->size()));
        std::memcpy(out.data(), prefix->data(), size_t(start) * sizeof(int32_t));
    }
    for (int i = start; i < len; ++i) {
        out[size_t(i)] = static_cast<int32_t>(
            (static_cast<uint32_t>(tag) * 1000003u + static_cast<uint32_t>(i) * 97u + 13u) & 0x1ffffu);
    }
    return out;
}

void test_shm_pool_lazy_and_sharing() {
    const auto lay = PrefixKvLayout::make(true, true, true, true, false);
    const std::string shm_name = "/g2m_pfx_unit_" + std::to_string(::getpid());
    uint64_t eff_budget = 0;
    auto cfg = PrefixShmPool::plan_pool(lay, 256ull << 20, /*shm_share=*/true, shm_name, eff_budget);
    assert(eff_budget > 0 && cfg.max_blocks > 0 && cfg.max_ckpts > 0);

    PrefixShmPool owner, worker;
    owner.create_owner(cfg);
    worker.attach_worker(cfg);

    // Only compact metadata header/directory tables are pre-backed on startup (no SIGBUS overcommit);
    // block/checkpoint data regions stay sparse until per-slot allocation.
    const std::string shm_path = "/dev/shm" + shm_name;
    struct stat st{};
    assert(::stat(shm_path.c_str(), &st) == 0);
    const blkcnt_t startup_blocks = st.st_blocks;
    const uint64_t meta_bytes = std::min<uint64_t>(cfg.block_data_off, cfg.total_bytes);
    [[maybe_unused]] const uint64_t meta_ceil = ((meta_bytes + 4095ull) & ~4095ull) + 4096ull;
    assert(uint64_t(startup_blocks) * 512ull <= meta_ceil);
    assert(uint64_t(startup_blocks) * 512ull < cfg.total_bytes / 4ull);

    // Owner writes block 5 and ckpt 2 -> worker sees identical bytes zero-copy!
    fill_pattern(owner.block_ptr(5), size_t(lay.block_bytes), 1005);
    fill_pattern(owner.ckpt_ptr(2), size_t(lay.ckpt_bytes(8192, false)), 2002);
    assert(verify_pattern(worker.block_ptr_const(5), size_t(lay.block_bytes), 1005));
    assert(verify_pattern(worker.ckpt_ptr_const(2), size_t(lay.ckpt_bytes(8192, false)), 2002));

    assert(::stat(shm_path.c_str(), &st) == 0);
    [[maybe_unused]] const blkcnt_t used_blocks = st.st_blocks;
    assert(used_blocks > startup_blocks);

    // Punch holes -> physical blocks drop back down!
    owner.release_block_slot(5);
    owner.release_ckpt_slot(2);
    assert(::stat(shm_path.c_str(), &st) == 0);
    assert(st.st_blocks < used_blocks);

    worker.detach();
    owner.detach();
    // Clean unlink on detach!
    assert(::stat(shm_path.c_str(), &st) != 0);
    std::printf("[PASS] test_shm_pool_lazy_and_sharing (startup_meta_bytes=%llu sparse, zero-copy worker read, punch-hole, clean unlink)\n",
                static_cast<unsigned long long>(uint64_t(startup_blocks) * 512ull));
}

void save_synthetic(PrefixRadixDir& dir, PrefixShmPool& pool, const PrefixKvLayout& lay,
                    const std::vector<int32_t>& prompt, int P, int rmin, bool full_40l,
                    std::vector<PrefixRadixDir::EvictedSlot>* all_evs = nullptr) {
    auto plan = dir.prepare_save(prompt.data(), P, rmin, full_40l);
    if (all_evs) all_evs->insert(all_evs->end(), plan.evicted_slots.begin(), plan.evicted_slots.end());
    assert(plan.should_save);
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        const uint64_t bseed = plan.new_block_keys[size_t(k)].h1 ^ plan.new_block_keys[size_t(k)].h2;
        fill_pattern(pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)])), size_t(lay.block_bytes), bseed);
    }
    const uint64_t cseed = plan.full_key.h1 ^ (full_40l ? 0x40404040ull : 0x21212121ull) ^ uint64_t(P);
    fill_pattern(pool.ckpt_ptr(uint32_t(plan.ckpt_slot)), size_t(plan.ckpt_bytes), cseed);
    dir.commit_save(plan, prompt.data());
}

void verify_match_data(const PrefixRadixDir::MatchResult& mr, [[maybe_unused]] const PrefixShmPool& pool,
                       [[maybe_unused]] const PrefixKvLayout& lay, const std::vector<int32_t>& prompt) {
    assert(mr.found);
    const int n_blocks = mr.prefix_len / PrefixKvLayout::kBlockTokens;
    assert(int(mr.block_slots.size()) == n_blocks);
    PrefixHash128 kh = PrefixHash128::seed();
    for (int b = 0; b < n_blocks; ++b) {
        kh = PrefixHash128::advance(kh, prompt.data() + size_t(b) * PrefixKvLayout::kBlockTokens,
                                    PrefixKvLayout::kBlockTokens);
        [[maybe_unused]] const uint64_t bseed = kh.h1 ^ kh.h2;
        assert(verify_pattern(pool.block_ptr_const(uint32_t(mr.block_slots[size_t(b)])),
                              size_t(lay.block_bytes), bseed));
    }
    const int tail_len = mr.prefix_len % PrefixKvLayout::kBlockTokens;
    const PrefixHash128 full_kh =
        (tail_len > 0) ? PrefixHash128::advance(kh, prompt.data() + size_t(n_blocks) * PrefixKvLayout::kBlockTokens, tail_len) : kh;
    [[maybe_unused]] const uint64_t cseed = full_kh.h1 ^ (mr.full_40l ? 0x40404040ull : 0x21212121ull) ^ uint64_t(mr.prefix_len);
    assert(verify_pattern(pool.ckpt_ptr_const(uint32_t(mr.ckpt_slot)), size_t(mr.ckpt_bytes), cseed));
}

void test_radix_sharing_interior_and_unaligned() {
    const auto lay = PrefixKvLayout::make(true, true, true, true, false);
    const std::string shm_name = "/g2m_pfx_unit_radix_" + std::to_string(::getpid());
    uint64_t eff_budget = 0;
    auto cfg = PrefixShmPool::plan_pool(lay, 128ull << 20, true, shm_name, eff_budget);
    PrefixShmPool pool;
    pool.create_owner(cfg);

    PrefixRadixDir dir;
    dir.init(lay, 128ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, nullptr);

    // Prompt A: 16500 tokens (unaligned tail=116)
    auto pA = make_prompt(16500, 1);
    save_synthetic(dir, pool, lay, pA, 8192, 8192, false);
    // Attach interior checkpoints {2048, 4096, 6144} at 0 extra global KV cost!
    for (int ip : {2048, 4096, 6144}) {
        const size_t cb = size_t(lay.ckpt_bytes(ip, false));
        std::vector<uint8_t> blob(cb);
        PrefixHash128 kh = PrefixHash128::seed();
        for (int b = 0; b < ip / 256; ++b) kh = PrefixHash128::advance(kh, pA.data() + size_t(b) * 256, 256);
        fill_pattern(blob.data(), cb, kh.h1 ^ 0x21212121ull ^ uint64_t(ip));
        assert(dir.attach_interior_ckpt(pA.data(), ip, ip, blob.data(), blob.size()));
    }
    save_synthetic(dir, pool, lay, pA, 16384, 16384, false);
    save_synthetic(dir, pool, lay, pA, 16500, 16244, true);

    // Prompt B branches off Prompt A at 8192!
    auto pB_pre = std::vector<int32_t>(pA.begin(), pA.begin() + 8192);
    auto pB = make_prompt(16384, 2, &pB_pre);
    save_synthetic(dir, pool, lay, pB, 16384, 16384, false);

    [[maybe_unused]] const auto st = dir.stats();
    // 64 blocks from A + 32 new blocks from B = 96 blocks total (0 duplication of shared 32 blocks!)
    assert(st.live_blocks == 96);
    assert(st.live_ckpts == 7);  // 2048, 4096, 6144, 8192, 16384(A), 16500(A), 16384(B)
    assert(st.live_block_bytes == 96ull * lay.block_bytes);
    assert(st.used_bytes == st.live_block_bytes + st.live_ckpt_bytes);

    // 1. Unaligned full_40l hit + continuation (16500 -> 17000)
    auto q_unaligned = make_prompt(17000, 3, &pA);
    auto m1 = dir.find_best(q_unaligned, 256);
    assert(m1.found && m1.prefix_len == 16500 && m1.full_40l && m1.replay_min_pos == 16244);
    verify_match_data(m1, pool, lay, q_unaligned);

    // 2. Interior 4096 hit when query diverges at 4500 (suffix = 500 >= 256)
    auto q_int_pre = std::vector<int32_t>(pA.begin(), pA.begin() + 4500);
    auto q_int = make_prompt(5000, 4, &q_int_pre);
    auto m2 = dir.find_best(q_int, 256);
    assert(m2.found && m2.prefix_len == 4096 && !m2.full_40l);
    verify_match_data(m2, pool, lay, q_int);

    // 3. 21L suffix guard: query matches 4096 tokens, total = 4150 (suffix=54 < 256) -> MUST fall back to 2048!
    auto q_short_tail = make_prompt(4150, 5, &q_int_pre);
    auto m3 = dir.find_best(q_short_tail, 256);
    assert(m3.found && m3.prefix_len == 2048 && !m3.full_40l);
    verify_match_data(m3, pool, lay, q_short_tail);

    // 4. Tail mismatch on unaligned 16500 -> MUST NOT hit 16500, MUST hit 16384!
    auto q_bad_tail = q_unaligned;
    q_bad_tail[16450] ^= 1;  // flip 1 token inside tail [16384..16500)
    auto m4 = dir.find_best(q_bad_tail, 256);
    assert(m4.found && m4.prefix_len == 16384 && !m4.full_40l);
    verify_match_data(m4, pool, lay, q_bad_tail);

    // 5. Exact 1-token mutation in block 0 -> MUST miss completely!
    auto q_bad_blk0 = q_unaligned;
    q_bad_blk0[17] ^= 1;
    auto m5 = dir.find_best(q_bad_blk0, 256);
    assert(!m5.found);

    pool.detach();
    std::printf("[PASS] test_radix_sharing_interior_and_unaligned (96 shared blocks = 0x dup, exact tail/interior/mismatch checks)\n");
}

void test_tight_budget_lru_eviction_stress() {
    const auto lay = PrefixKvLayout::make(true, true, true, true, false);
    const uint64_t budget = 16ull << 20;  // tight 16 MiB!
    uint64_t eff_budget = 0;
    auto cfg = PrefixShmPool::plan_pool(lay, budget, /*shm_share=*/false, "", eff_budget);
    PrefixShmPool pool;
    pool.create_owner(cfg);

    PrefixRadixDir dir;
    dir.init(lay, budget, cfg.max_blocks, cfg.max_ckpts, &pool, nullptr);

    auto shared_sys = make_prompt(2048, 777);
    std::vector<std::vector<int32_t>> saved;
    std::vector<PrefixRadixDir::EvictedSlot> evs;

    for (int i = 0; i < 60; ++i) {
        const bool use_sys = (i % 3 != 0);
        const int len = use_sys ? (2048 + ((i % 6) + 1) * 256 + ((i % 2) ? 34 : 0)) : (512 + (i % 8) * 256);
        auto p = make_prompt(len, 100 + i, use_sys ? &shared_sys : nullptr);
        const bool f40 = ((len % 256) != 0) || ((i % 2) == 0);
        auto plan = dir.prepare_save(p.data(), len, std::max(0, len - 256), f40);
        evs.insert(evs.end(), plan.evicted_slots.begin(), plan.evicted_slots.end());
        if (plan.should_save) {
            if (i % 11 == 0) {
                // Exercise abort_save rollback path!
                dir.abort_save(plan);
            } else {
                for (int k = 0; k < plan.num_new_blocks; ++k) {
                    const uint64_t bseed = plan.new_block_keys[size_t(k)].h1 ^ plan.new_block_keys[size_t(k)].h2;
                    fill_pattern(pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)])), size_t(lay.block_bytes), bseed);
                }
                const uint64_t cseed = plan.full_key.h1 ^ (f40 ? 0x40404040ull : 0x21212121ull) ^ uint64_t(len);
                fill_pattern(pool.ckpt_ptr(uint32_t(plan.ckpt_slot)), size_t(plan.ckpt_bytes), cseed);
                dir.commit_save(plan, p.data());
                saved.push_back(p);
            }
        }
        [[maybe_unused]] const auto st = dir.stats();
        assert(st.used_bytes <= budget);
        assert(st.live_blocks <= cfg.max_blocks);
        assert(st.live_ckpts <= cfg.max_ckpts);

        // Probe last saved prompt + 64 new tokens -> verify intact bytes!
        if (!saved.empty()) {
            auto q = make_prompt(int(saved.back().size()) + 300, 9999, &saved.back());
            auto mr = dir.find_best(q, 256);
            assert(mr.found);
            verify_match_data(mr, pool, lay, q);
        }
    }
    const auto st = dir.stats();
    assert(st.evictions > 0);
    assert(!evs.empty());
    pool.detach();
    std::printf("[PASS] test_tight_budget_lru_eviction_stress (evictions=%llu, used=%llu/%llu B, local_evict_events=%zu)\n",
                (unsigned long long)st.evictions, (unsigned long long)st.used_bytes,
                (unsigned long long)budget, evs.size());
}

void test_disk_l3_persistence_and_corrupt_fallback() {
    namespace fs = std::filesystem;
    const std::string disk_dir = "/tmp/g2m_pfx_unit_disk_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(disk_dir, ec);

    const auto lay = PrefixKvLayout::make(true, true, true, true, false);
    const std::string shm1 = "/g2m_pfx_unit_d1_" + std::to_string(::getpid());
    auto pA = make_prompt(4200, 31);  // 16 blocks + 104 tail

    // Server Run 1: populate cache and persist to L3 disk
    {
        uint64_t eff_b = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, shm1, eff_b);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        disk.init(disk_dir, lay);
        assert(disk.enabled());
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        save_synthetic(dir, pool, lay, pA, 2048, 2048, false);
        save_synthetic(dir, pool, lay, pA, 4096, 4096, false);
        save_synthetic(dir, pool, lay, pA, 4200, 3944, true);
        pool.detach();
    }

    // Server Run 2: fresh pool & dir (simulating restart!) — lazy scan MUST preload 0 bytes!
    const std::string shm2 = "/g2m_pfx_unit_d2_" + std::to_string(::getpid());
    {
        uint64_t eff_b = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, shm2, eff_b);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        disk.init(disk_dir, lay);
        assert(disk.enabled());
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);

        [[maybe_unused]] const auto st0 = dir.stats();
        assert(st0.live_blocks == 0 && st0.live_ckpts == 0 && st0.used_bytes == 0);
        assert(st0.disk_only_ckpts == 3);

        // Query hits 4200 full_40l lazily from disk!
        auto q = make_prompt(4500, 32, &pA);
        auto mr = dir.find_best(q, 256);
        assert(mr.found && mr.from_disk && mr.prefix_len == 4200 && mr.full_40l && mr.replay_min_pos == 3944);
        verify_match_data(mr, pool, lay, q);

        [[maybe_unused]] const auto st1 = dir.stats();
        assert(st1.disk_hits == 1);
        assert(st1.live_blocks == 16 && st1.live_ckpts == 1);
        assert(st1.disk_only_ckpts == 2);

        // Second query hits RAM directly (from_disk == false)!
        auto mr2 = dir.find_best(q, 256);
        assert(mr2.found && !mr2.from_disk && mr2.prefix_len == 4200);
        pool.detach();
    }

    // Corrupt block 10 on disk -> Server Run 3 MUST gracefully reject 4200 & 4096 and fall back to 2048!
    {
        PrefixHash128 kh = PrefixHash128::seed();
        for (int b = 0; b <= 10; ++b) kh = PrefixHash128::advance(kh, pA.data() + size_t(b) * 256, 256);
        const std::string bad_blk = disk_dir + "/blocks/" + kh.hex() + ".g2b";
        std::fstream f(bad_blk, std::ios::in | std::ios::out | std::ios::binary);
        assert(f.good());
        f.seekp(128);
        char byte = 0;
        f.read(&byte, 1);
        byte ^= 0x55;
        f.seekp(128);
        f.write(&byte, 1);
        f.close();
    }

    const std::string shm3 = "/g2m_pfx_unit_d3_" + std::to_string(::getpid());
    {
        uint64_t eff_b = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, shm3, eff_b);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        disk.init(disk_dir, lay);
        assert(disk.enabled());
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        auto q = make_prompt(4500, 33, &pA);
        auto mr = dir.find_best(q, 256);
        assert(mr.found && mr.from_disk && mr.prefix_len == 2048 && !mr.full_40l);
        verify_match_data(mr, pool, lay, q);
        // Recompute & re-save 4200 after corrupt block purge -> MUST heal L3 disk cleanly!
        save_synthetic(dir, pool, lay, pA, 4200, 3944, true);
        pool.detach();
    }

    // Server Run 4: fresh restart -> MUST reload healed 4200 from L3 disk!
    const std::string shm4 = "/g2m_pfx_unit_d4_" + std::to_string(::getpid());
    {
        uint64_t eff_b = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, shm4, eff_b);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixDiskStore disk;
        disk.init(disk_dir, lay);
        assert(disk.enabled());
        PrefixRadixDir dir;
        dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        auto q = make_prompt(4500, 34, &pA);
        auto mr = dir.find_best(q, 256);
        assert(mr.found && mr.from_disk && mr.prefix_len == 4200 && mr.full_40l);
        verify_match_data(mr, pool, lay, q);
        pool.detach();
    }

    fs::remove_all(disk_dir, ec);
    std::printf("[PASS] test_disk_l3_persistence_and_corrupt_fallback (0-byte lazy startup, exact restart reload, corrupt block fallback + self-heal)\n");
}

void test_oversized_continuation_preserves_cache() {
    namespace fs = std::filesystem;
    const auto lay = PrefixKvLayout::make(true, true, true, true, false);
    const uint64_t budget = 16ull << 20;  // 16 MiB

    // 1. Oversized continuation in prepare_save() must NOT wipe existing 12K resident prefix!
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, budget, false, "", eff);
        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixRadixDir dir;
        dir.init(lay, budget, cfg.max_blocks, cfg.max_ckpts, &pool, nullptr);

        auto p12 = make_prompt(12288, 71);
        save_synthetic(dir, pool, lay, p12, 12288, 12288, false);
        [[maybe_unused]] const auto st_before = dir.stats();

        auto p20 = make_prompt(20480, 72, &p12);  // total ~18.8 MiB > 16 MiB, incremental ~8.3 MiB <= 16 MiB
        auto plan = dir.prepare_save(p20.data(), 20480, 20480, false);
        assert(!plan.should_save);
        [[maybe_unused]] const auto st_after = dir.stats();
        assert(st_after.live_blocks == st_before.live_blocks);
        assert(st_after.live_ckpts == st_before.live_ckpts);
        assert(st_after.evictions == 0);
        auto mr = dir.find_best(p20, 256);
        assert(mr.found && mr.prefix_len == 12288);
        verify_match_data(mr, pool, lay, p20);
        pool.detach();
    }

    // 2. Oversized L3 disk checkpoint materialization must NOT evict resident RAM cache!
    const std::string disk_dir = "/tmp/g2m_pfx_unit_ovdisk_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(disk_dir, ec);
    auto p20 = make_prompt(20480, 81);
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, "/g2m_ov1_" + std::to_string(::getpid()), eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk; disk.init(disk_dir, lay);
        PrefixRadixDir dir; dir.init(lay, 64ull << 20, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        save_synthetic(dir, pool, lay, p20, 20480, 20480, false);
        pool.detach();
    }
    {
        uint64_t eff = 0;
        auto cfg = PrefixShmPool::plan_pool(lay, budget, true, "/g2m_ov2_" + std::to_string(::getpid()), eff);
        PrefixShmPool pool; pool.create_owner(cfg);
        PrefixDiskStore disk; disk.init(disk_dir, lay);
        PrefixRadixDir dir; dir.init(lay, budget, cfg.max_blocks, cfg.max_ckpts, &pool, &disk);
        save_synthetic(dir, pool, lay, p20, 12288, 12288, false);
        [[maybe_unused]] const auto st0 = dir.stats();
        auto q = make_prompt(21000, 82, &p20);
        auto mr = dir.find_best(q, 256);
        [[maybe_unused]] const auto st1 = dir.stats();
        assert(mr.found && !mr.from_disk && mr.prefix_len == 12288);
        assert(st1.evictions == 0 && st1.disk_hits == 0 && st1.live_ckpts == st0.live_ckpts);
        verify_match_data(mr, pool, lay, q);
        pool.detach();
    }
    fs::remove_all(disk_dir, ec);
    std::printf("[PASS] test_oversized_continuation_preserves_cache (prepare_save + disk_materialize preserve RAM cache with 0 evictions)\n");
}

void test_lcp_cluster_order() {
    auto sysA = make_prompt(2048, 1);
    auto sysB = make_prompt(1024, 2);
    auto a1 = make_prompt(2500, 10, &sysA);
    auto b1 = make_prompt(1500, 20, &sysB);
    auto c1 = make_prompt(1200, 30);
    auto a2 = make_prompt(2600, 11, &sysA);
    auto b2 = make_prompt(1600, 21, &sysB);
    auto a3 = make_prompt(2400, 12, &sysA);

    std::vector<const std::vector<int32_t>*> ptrs = {&a1, &b1, &c1, &a2, &b2, &a3};
    std::vector<int> hits = {0, 0, 0, 0, 0, 0};
    auto ord = PrefixRadixDir::lcp_cluster_order(ptrs, hits);
    assert(ord.size() == 6);

    // Find positions of A={0,3,5} and B={1,4}: each cluster MUST be contiguous!
    int pos[6];
    for (int i = 0; i < 6; ++i) pos[ord[size_t(i)]] = i;
    const int minA = std::min({pos[0], pos[3], pos[5]});
    const int maxA = std::max({pos[0], pos[3], pos[5]});
    assert(maxA - minA == 2);
    const int minB = std::min(pos[1], pos[4]);
    const int maxB = std::max(pos[1], pos[4]);
    assert(maxB - minB == 1);
    std::printf("[PASS] test_lcp_cluster_order (A-group contiguous [%d..%d], B-group contiguous [%d..%d])\n",
                minA, maxA, minB, maxB);
}

}  // namespace

int main() {
    test_swa_codec_bit_exact();
    test_layout_accounting();
    test_shm_pool_lazy_and_sharing();
    test_radix_sharing_interior_and_unaligned();
    test_tight_budget_lru_eviction_stress();
    test_disk_l3_persistence_and_corrupt_fallback();
    test_oversized_continuation_preserves_cache();
    test_lcp_cluster_order();
    std::printf("ALL PREFIX RADIX CACHE UNIT TESTS PASSED!\n");
    return 0;
}
