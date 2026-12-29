// SPDX-License-Identifier: Apache-2.0
// L0 offline unit test for Mistral5PrefixCache (7 invariants, ZERO Synapse dependency).
#include "g2m/mistral5_prefix_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <vector>

using namespace g2m;

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

M5PrefixLayout make_tiny_layout(uint32_t tp_rank = 0u, uint32_t has_mtp = 1u) {
    M5PrefixLayout l;
    l.n_mqa = 2u;
    l.has_mtp = has_mtp;
    l.n_gdp = 2u;
    l.head_dim = 8u;
    l.index_head_dim = 4u;
    l.hidden = 16u;
    l.gdp_conv_layer_bytes = 64u;
    l.gdp_ssm_layer_bytes = 128u;
    l.tp_rank = tp_rank;
    l.tp_world = 4u;
    return l;
}

std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> v(n);
    for (size_t i = 0u; i < n; ++i) v[i] = int32_t((i * 131u + uint32_t(seed) * 17u) % 50000u + 100u);
    return v;
}

std::vector<uint8_t> fill_pattern(size_t bytes, uint8_t tag) {
    std::vector<uint8_t> out(bytes);
    for (size_t i = 0u; i < bytes; ++i) out[i] = uint8_t((i * 37u + tag * 13u) & 0xFFu);
    return out;
}

M5BoundarySnapshot make_snap(const M5PrefixLayout& l, uint32_t plen, uint8_t tag) {
    M5BoundarySnapshot s;
    s.prefix_len = plen;
    s.tail_kv = fill_pattern(size_t(l.tail_kv_bytes(plen)), uint8_t(tag + 1));
    s.gdp_conv = fill_pattern(size_t(l.gdp_conv_bytes()), uint8_t(tag + 2));
    s.gdp_ssm = fill_pattern(size_t(l.gdp_ssm_bytes()), uint8_t(tag + 3));
    if (l.has_mtp) {
        s.last_h.resize(l.hidden);
        for (uint32_t i = 0u; i < l.hidden; ++i) s.last_h[i] = uint16_t(0x3C00u + (i + tag) * 7u);
    }
    return s;
}

void flip_one_byte(const std::string& path, size_t offset) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.is_open());
    f.seekg(std::streamoff(offset));
    char c = 0;
    f.read(&c, 1);
    c ^= 0x55;
    f.seekp(std::streamoff(offset));
    f.write(&c, 1);
    f.close();
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "test_m5_prefix_cache_l0";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    // 3. Verify MTP row-count math on real Mistral 5 layout (block 0 = 255, block >= 1 = 256).
    {
        M5PrefixLayout real;
        real.n_mqa = 8u;
        real.has_mtp = 1u;
        real.head_dim = 256u;
        real.index_head_dim = 128u;
        CHECK(real.row_bytes_per_mqa() == 1280ull);
        CHECK(real.layer_block_bytes() == 256ull * 1280ull);
        CHECK(real.block_bytes() == 9ull * 256ull * 1280ull);
        CHECK(real.tail_mtp_rows(0u) == 0u);
        CHECK(real.tail_mtp_rows(1u) == 0u);
        CHECK(real.tail_mtp_rows(255u) == 254u);
        CHECK(real.tail_mtp_rows(256u) == 0u);
        CHECK(real.tail_mtp_rows(257u) == 1u);
        CHECK(real.tail_mtp_rows(511u) == 255u);
        std::cout << "[PASS] 3. MTP block/tail row count math\n";
    }

    // 1. Exact & partial prefix match + incremental missing block reuse.
    const M5PrefixLayout lay = make_tiny_layout();
    {
        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 64ull << 20;
        Mistral5PrefixCache pc(lay, cfg);

        auto toks = make_tokens(600u, 7);
        auto k317 = compute_m5_prefix_keys(toks.data(), 317u);
        auto miss317 = pc.missing_block_indices(k317);
        CHECK(miss317.size() == 1u && miss317[0] == 0u);
        std::vector<std::vector<uint8_t>> b317 = {fill_pattern(size_t(lay.block_bytes()), 1)};
        pc.insert_checkpoint(k317, miss317, std::move(b317), make_snap(lay, 317u, 11));

        M5PrefixMatch m;
        CHECK(pc.match_longest(toks.data(), 599u, nullptr, m));
        CHECK(m.prefix_len == 317u && m.block_keys.size() == 1u);

        auto k549 = compute_m5_prefix_keys(toks.data(), 549u);
        auto miss549 = pc.missing_block_indices(k549);
        CHECK(miss549.size() == 1u && miss549[0] == 1u);  // block 0 reused!
        std::vector<std::vector<uint8_t>> b549 = {fill_pattern(size_t(lay.block_bytes()), 2)};
        pc.insert_checkpoint(k549, miss549, std::move(b549), make_snap(lay, 549u, 22));

        CHECK(pc.match_longest(toks.data(), 599u, nullptr, m));
        CHECK(m.prefix_len == 549u && m.block_keys.size() == 2u);
        CHECK(pc.match_longest(toks.data(), 400u, nullptr, m));
        CHECK(m.prefix_len == 317u);
        std::cout << "[PASS] 1. Text exact/partial match & zero re-export of shared blocks\n";
    }

    // 2. Multimodal VL SHA-256 salt isolation (identical token IDs, different image hash).
    {
        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = 64ull << 20;
        Mistral5PrefixCache pc(lay, cfg);

        std::vector<int32_t> vl_toks(320u, 10);
        vl_toks[0] = 1;
        for (size_t i = 280u; i < 320u; ++i) vl_toks[i] = int32_t(500 + i);

        VlPrefixSpan img_a;
        img_a.start_pos = 10;
        img_a.n_tokens = 256;
        img_a.sha256.fill(0xAAu);

        VlPrefixSpan img_b = img_a;
        img_b.sha256.fill(0xBBu);

        std::vector<VlPrefixSpan> va = {img_a}, vb = {img_b};
        auto ka = compute_m5_prefix_keys(vl_toks.data(), 319u, &va);
        auto kb = compute_m5_prefix_keys(vl_toks.data(), 319u, &vb);
        CHECK(ka.block_keys[0] != kb.block_keys[0]);
        CHECK(ka.full_key != kb.full_key);

        auto miss_a = pc.missing_block_indices(ka);
        pc.insert_checkpoint(ka, miss_a, {fill_pattern(size_t(lay.block_bytes()), 3)}, make_snap(lay, 319u, 33));

        M5PrefixMatch m;
        CHECK(pc.match_longest(vl_toks.data(), 319u, &va, m) && m.prefix_len == 319u);
        CHECK(!pc.match_longest(vl_toks.data(), 319u, &vb, m));
        CHECK(!pc.match_longest(vl_toks.data(), 319u, nullptr, m));
        std::cout << "[PASS] 2. Multimodal VL SHA-256 salt isolation\n";
    }

    // 4. Exact byte-budget LRU eviction.
    {
        auto toks1 = make_tokens(300u, 1);
        auto toks2 = make_tokens(300u, 2);
        auto k1 = compute_m5_prefix_keys(toks1.data(), 290u);
        auto k2 = compute_m5_prefix_keys(toks2.data(), 290u);
        auto s1 = make_snap(lay, 290u, 1);
        const uint64_t one_entry = lay.block_bytes() + s1.byte_size();

        M5PrefixCacheConfig cfg;
        cfg.ram_budget_bytes = one_entry + 1024u;
        Mistral5PrefixCache pc(lay, cfg);

        pc.insert_checkpoint(k1, {0u}, {fill_pattern(size_t(lay.block_bytes()), 10)}, std::move(s1));
        pc.insert_checkpoint(k2, {0u}, {fill_pattern(size_t(lay.block_bytes()), 20)}, make_snap(lay, 290u, 2));

        const auto st = pc.stats();
        CHECK(st.used_bytes <= cfg.ram_budget_bytes);
        CHECK(st.num_ckpts == 1u && st.num_blocks == 1u);
        M5PrefixMatch m;
        CHECK(!pc.match_longest(toks1.data(), 299u, nullptr, m));
        CHECK(pc.match_longest(toks2.data(), 299u, nullptr, m) && m.prefix_len == 290u);
        std::cout << "[PASS] 4. Exact byte-budget LRU eviction\n";
    }

    // 5, 6, 7. NVMe L2 persistence, reload, fingerprint/salt/rank/mtp reject, and bit-flip reject.
    {
        auto toks = make_tokens(560u, 99);
        auto k520 = compute_m5_prefix_keys(toks.data(), 520u);
        auto blk0_ref = fill_pattern(size_t(lay.block_bytes()), 41);
        auto blk1_ref = fill_pattern(size_t(lay.block_bytes()), 42);
        auto snap_ref = make_snap(lay, 520u, 43);

        M5PrefixCacheConfig wcfg;
        wcfg.ram_budget_bytes = 64ull << 20;
        wcfg.disk_dir = tmp_dir.string();
        wcfg.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v1", true);
        wcfg.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v1", false);
        wcfg.write_shared_blocks_to_disk = true;
        {
            Mistral5PrefixCache writer(lay, wcfg);
            auto s_copy = snap_ref;
            writer.insert_checkpoint(k520, {0u, 1u}, {blk0_ref, blk1_ref}, std::move(s_copy));
            CHECK(writer.stats().disk_writes == 1u);
        }

        // 5. Cold-RAM reload with matching fingerprint.
        {
            Mistral5PrefixCache reader(lay, wcfg);
            M5PrefixMatch m;
            CHECK(reader.match_longest(toks.data(), 559u, nullptr, m));
            CHECK(m.prefix_len == 520u);
            M5RestoreBundle rb;
            CHECK(reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_hits == 1u);
            CHECK(rb.block_ptrs.size() == 2u);
            CHECK(std::memcmp(rb.block_ptrs[0], blk0_ref.data(), blk0_ref.size()) == 0);
            CHECK(std::memcmp(rb.block_ptrs[1], blk1_ref.data(), blk1_ref.size()) == 0);
            CHECK(rb.snap && rb.snap->tail_kv == snap_ref.tail_kv);
            CHECK(rb.snap->gdp_conv == snap_ref.gdp_conv);
            CHECK(rb.snap->gdp_ssm == snap_ref.gdp_ssm);
            CHECK(rb.snap->last_h == snap_ref.last_h);
            std::cout << "[PASS] 5. NVMe L2 persistence & bit-exact reload\n";
        }

        // 6. Fail-closed reject on salt, tp_rank, and has_mtp mismatches.
        {
            auto bad_salt = wcfg;
            bad_salt.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v2", true);
            bad_salt.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay, "salt_v2", false);
            Mistral5PrefixCache r_salt(lay, bad_salt);
            M5PrefixMatch m;
            CHECK(!r_salt.match_longest(toks.data(), 559u, nullptr, m));

            auto lay_r1 = make_tiny_layout(1u, 1u);
            auto bad_rank = wcfg;
            bad_rank.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_r1, "salt_v1", true);
            Mistral5PrefixCache r_rank(lay_r1, bad_rank);
            CHECK(!r_rank.match_longest(toks.data(), 559u, nullptr, m));

            auto lay_nomtp = make_tiny_layout(0u, 0u);
            auto bad_mtp = wcfg;
            bad_mtp.model_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_nomtp, "salt_v1", true);
            bad_mtp.block_fp = compute_m5_model_fingerprint("fake_model.g2w", lay_nomtp, "salt_v1", false);
            Mistral5PrefixCache r_mtp(lay_nomtp, bad_mtp);
            CHECK(!r_mtp.match_longest(toks.data(), 559u, nullptr, m));
            std::cout << "[PASS] 6. Fail-closed salt / tp_rank / has_mtp mismatch rejection\n";
        }

        // 7a. Bit-flip corruption in .m5b block file.
        {
            const std::string blk_file = tmp_dir.string() + "/b_" + k520.block_keys[1].hex() + ".m5b";
            flip_one_byte(blk_file, 80u);
            Mistral5PrefixCache reader(lay, wcfg);
            M5RestoreBundle rb;
            CHECK(!reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_corrupt_rejects >= 1u);
        }

        // 7b. Bit-flip corruption in .m5c checkpoint file.
        {
            const std::string ckpt_file = tmp_dir.string() + "/c_" + k520.full_key.hex() + "_r0.m5c";
            flip_one_byte(ckpt_file, 140u);
            Mistral5PrefixCache reader(lay, wcfg);
            M5RestoreBundle rb;
            CHECK(!reader.prepare_restore(k520, rb));
            CHECK(reader.stats().disk_corrupt_rejects >= 1u);
            std::cout << "[PASS] 7. Fail-closed CRC32 bit-flip corruption rejection (.m5b & .m5c)\n";
        }
    }

    // 8. Zero-copy PCIe slab DevVA staging + balanced map/unmap lifecycle.
    {
        int map_calls = 0;
        int unmap_calls = 0;
        uint64_t next_va = 0x100000000ull;
        M5PrefixCacheConfig zcfg;
        zcfg.ram_budget_bytes = 64ull << 20;
        zcfg.map_host_pcie = [&](void*, size_t bytes) -> uint64_t {
            ++map_calls;
            const uint64_t va = next_va;
            next_va += uint64_t(bytes);
            return va;
        };
        zcfg.unmap_host_pcie = [&](uint64_t va) {
            CHECK(va >= 0x100000000ull);
            ++unmap_calls;
        };
        {
            Mistral5PrefixCache zpc(lay, zcfg);
            auto toks = make_tokens(560u, 77);
            auto k520 = compute_m5_prefix_keys(toks.data(), 520u);
            std::vector<uint32_t> miss;
            auto bufs = zpc.acquire_missing_blocks(k520, miss);
            CHECK(miss.size() == 2u && bufs.size() == 2u);
            CHECK(bufs[0].dev_va != 0ull && bufs[1].dev_va != 0ull && bufs[0].dev_va != bufs[1].dev_va);
            auto ref0 = fill_pattern(size_t(lay.block_bytes()), 81);
            auto ref1 = fill_pattern(size_t(lay.block_bytes()), 82);
            std::memcpy(bufs[0].host_ptr, ref0.data(), ref0.size());
            std::memcpy(bufs[1].host_ptr, ref1.data(), ref1.size());
            zpc.commit_checkpoint(k520, miss, std::move(bufs), make_snap(lay, 520u, 83));

            M5RestoreBundle rb;
            CHECK(zpc.prepare_restore(k520, rb));
            CHECK(rb.block_dev_vas.size() == 2u);
            CHECK(rb.block_dev_vas[0] != 0ull && rb.block_dev_vas[1] != 0ull);
            CHECK(std::memcmp(rb.block_ptrs[0], ref0.data(), ref0.size()) == 0);
            CHECK(std::memcmp(rb.block_ptrs[1], ref1.data(), ref1.size()) == 0);

            // Verify uncommitted release returns slots cleanly (no leak/extra map).
            auto toks2 = make_tokens(560u, 88);
            auto k2 = compute_m5_prefix_keys(toks2.data(), 520u);
            std::vector<uint32_t> miss2;
            auto bufs2 = zpc.acquire_missing_blocks(k2, miss2);
            CHECK(bufs2.size() == 2u);
            zpc.release_uncommitted_blocks(bufs2);
            CHECK(map_calls == 1);
        }
        CHECK(map_calls >= 1 && map_calls == unmap_calls);
        std::cout << "[PASS] 8. Zero-copy PCIe slab DevVA staging & balanced map/unmap\n";
    }

    // 9. M5-Serve P2: Single-copy host RAM verification (zero decoded_snaps_ duplicate, zero leak across restores/eviction).
    {
        M5PrefixLayout hlay;
        hlay.n_mqa = 2u;
        hlay.has_mtp = 1u;
        hlay.n_gdp = 4u;
        hlay.head_dim = 8u;
        hlay.index_head_dim = 4u;
        hlay.hidden = 16u;
        hlay.gdp_conv_layer_bytes = 1024u;
        hlay.gdp_ssm_layer_bytes = 1u << 20;  // 4 MiB SSM state per checkpoint
        hlay.tp_rank = 0u;
        hlay.tp_world = 1u;

        M5PrefixCacheConfig hcfg;
        hcfg.ram_budget_bytes = 64ull << 20;
        const uint64_t expected_single_snap =
            hlay.gdp_conv_bytes() + hlay.gdp_ssm_bytes() + hlay.last_h_bytes() + 40u;

        const auto m0 = mallinfo2();
        Mistral5PrefixCache hpc(hlay, hcfg);
        std::vector<M5PrefixKeys> hkeys;
        for (int i = 0; i < 6; ++i) {
            std::vector<int32_t> toks(256u);
            for (size_t k = 0u; k < 256u; ++k) toks[k] = int32_t(100 + i * 500 + int(k));
            auto keys = compute_m5_prefix_keys(toks.data(), 256u);
            hkeys.push_back(keys);
            M5BoundarySnapshot snap;
            snap.prefix_len = 256u;
            snap.gdp_conv.assign(size_t(hlay.gdp_conv_bytes()), uint8_t(i + 1));
            snap.gdp_ssm.assign(size_t(hlay.gdp_ssm_bytes()), uint8_t(i + 2));
            snap.last_h.assign(hlay.hidden, uint16_t(0x3C00u + i));
            std::vector<std::vector<uint8_t>> blk = {
                std::vector<uint8_t>(size_t(hlay.block_bytes()), uint8_t(i + 3))};
            hpc.insert_checkpoint(keys, {0u}, std::move(blk), std::move(snap));
        }
        const auto m1 = mallinfo2();
        const uint64_t heap_delta = (m1.uordblks >= m0.uordblks) ? uint64_t(m1.uordblks - m0.uordblks) : 0ull;
        const uint64_t mmap_delta = (m1.hblkhd >= m0.hblkhd) ? uint64_t(m1.hblkhd - m0.hblkhd) : 0ull;
        const uint64_t total_live = heap_delta + mmap_delta;
        const uint64_t expected_snaps_only = 6ull * expected_single_snap;
        CHECK(hpc.stats().decoded_resident_bytes == 0u);
        CHECK(total_live <= expected_snaps_only + (4ull << 20));

        // Repeated on-demand restores must stay bit-exact and free transient decoded snapshot immediately.
        for (int r = 0; r < 10; ++r) {
            M5RestoreBundle rb;
            CHECK(hpc.prepare_restore(hkeys[size_t(r % 6)], rb));
            CHECK(rb.snap != nullptr && rb.snap->gdp_ssm[0] == uint8_t((r % 6) + 2));
            CHECK(rb.snap.use_count() == 1);  // owned solely by caller bundle!
        }
        CHECK(hpc.stats().decoded_resident_bytes == 0u);
        std::cout << "[PASS] 9. Single-copy snapshot host RAM (total_live=" << total_live
                  << " vs 1x=" << expected_snaps_only << ", decoded_resident=0, use_count=1)\n";
    }

    // 10. Y4: 64-tok grid Junction Snapshot discovery, VL-span isolation, non-256 restore, & eviction zero-leak.
    {
        M5PrefixCacheConfig jcfg;
        auto toks_a = make_tokens(4096u, 11);
        auto k_end = compute_m5_prefix_keys(toks_a.data(), 4096u);
        auto s_end = make_snap(lay, 4096u, 5);
        const uint64_t blk_b = lay.block_bytes();
        // Budget holds ~2 checkpoints (~2 * 16 blks + snaps); force eviction of junction checkpoint at the end.
        jcfg.ram_budget_bytes = uint64_t(20u) * blk_b + 65536u;
        Mistral5PrefixCache jpc(lay, jcfg);

        // Prompt A runs [0..4096), records grid, saves only at 4096 (no checkpoint at 1664 yet).
        jpc.record_prompt_grid(toks_a.data(), toks_a.size());
        std::vector<std::vector<uint8_t>> blks_a(k_end.block_keys.size());
        for (size_t i = 0; i < blks_a.size(); ++i) blks_a[i] = fill_pattern(size_t(blk_b), uint8_t(i + 1));
        jpc.insert_checkpoint(k_end, {0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u},
                              std::move(blks_a), std::move(s_end));

        // Prompt B shares [0..1700) with A then diverges at 1700 -> normal match_longest is 0,
        // Y4 suggest_junction MUST snap down to floor(1700, 64) == 1664 (6 * 256 + 128).
        std::vector<int32_t> toks_b = toks_a;
        for (size_t i = 1700u; i < toks_b.size(); ++i) toks_b[i] += 77777;
        M5PrefixMatch m;
        CHECK(!jpc.match_longest(toks_b.data(), toks_b.size() - 1u, nullptr, m));
        const uint32_t jpos = jpc.suggest_junction(toks_b.data(), toks_b.size() - 1u, nullptr, 0u);
        CHECK(jpos == 1664u && M5PrefixLayout::is_junction_aligned(jpos));
        // Min-gain gate: restored_len=1024 leaves only 640 < 1024 gain -> returns 0.
        CHECK(jpc.suggest_junction(toks_b.data(), toks_b.size() - 1u, nullptr, 1024u) == 0u);

        // Save the 64-tok junction checkpoint at 1664 (6 full blocks + 128-row tail_kv) marked is_junction=true.
        auto kj = compute_m5_prefix_keys(toks_b.data(), jpos);
        auto miss_j = jpc.missing_block_indices(kj);
        CHECK(miss_j.empty());  // All 6 full blocks already reused from Prompt A!
        auto sj_ref = make_snap(lay, jpos, 77);
        auto sj_ins = sj_ref;
        jpc.insert_checkpoint(kj, miss_j, {}, std::move(sj_ins), /*is_junction=*/true);
        CHECK(jpc.is_junction(kj.full_key));
        CHECK(jpc.stats().junction_ckpts == 1u);
        // Once saved, suggest_junction MUST return 0 (no duplicate save).
        CHECK(jpc.suggest_junction(toks_b.data(), toks_b.size() - 1u, nullptr, 0u) == 0u);

        // Prompt C shares [0..1664) -> match_longest hits 1664 and prepare_restore recovers exact 128-row tail_kv!
        std::vector<int32_t> toks_c(toks_b.begin(), toks_b.begin() + 2000);
        for (size_t i = 1664u; i < toks_c.size(); ++i) toks_c[i] += 55555;
        CHECK(jpc.match_longest(toks_c.data(), toks_c.size() - 1u, nullptr, m));
        CHECK(m.prefix_len == 1664u && m.block_keys.size() == 6u);
        M5RestoreBundle rbj;
        CHECK(jpc.prepare_restore(kj, rbj));
        CHECK(rbj.snap && rbj.snap->prefix_len == 1664u);
        CHECK(rbj.snap->tail_kv == sj_ref.tail_kv);
        CHECK(rbj.snap->gdp_ssm == sj_ref.gdp_ssm);
        CHECK(rbj.snap->last_h == sj_ref.last_h);

        // VL-span boundary guard: image spanning [1600, 1792) must NOT be split at 1664; floors safely to 1600!
        VlPrefixSpan vl_img{};
        vl_img.start_pos = 1600;
        vl_img.n_tokens = 192;
        vl_img.sha256.fill(0x5Au);
        std::vector<VlPrefixSpan> vls = {vl_img};
        jpc.record_prompt_grid(toks_a.data(), toks_a.size(), &vls);
        const uint32_t j_vl = jpc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls, 0u);
        CHECK(j_vl == 1600u && M5PrefixLayout::is_junction_aligned(j_vl));

        // Eviction must drop junction_keys_ cleanly (zero leak).
        for (int i = 0; i < 6; ++i) {
            auto td = make_tokens(2560u, 300 + i);
            auto kd = compute_m5_prefix_keys(td.data(), 2560u);
            auto missd = jpc.missing_block_indices(kd);
            std::vector<std::vector<uint8_t>> bds(missd.size(), fill_pattern(size_t(blk_b), uint8_t(i + 9)));
            jpc.insert_checkpoint(kd, missd, std::move(bds), make_snap(lay, 2560u, uint8_t(i + 9)));
        }
        CHECK(!jpc.has_checkpoint(kj.full_key));
        CHECK(!jpc.is_junction(kj.full_key));
        CHECK(jpc.stats().junction_ckpts == 0u);
        CHECK(jpc.stats().used_bytes <= jcfg.ram_budget_bytes);
        std::cout << "[PASS] 10. Y4 64-tok Junction discovery, VL non-split, non-256 restore & eviction cleanup\n";
    }

    // 11. Y4: Pure-function snapshot retention policy (thin(): 64-tok junctions + 32K spacing + last 4 recent).
    {
        const std::vector<uint32_t> pos = {0u, 4096u, 1664u, 8192u, 1664u, 32768u, 40960u,
                                           45056u, 49152u, 53248u, 57344u, 65536u, 70000u};
        const std::vector<uint32_t> junctions = {1664u, 8192u};
        const auto kept = Mistral5PrefixCache::plan_retained_snapshots(pos, 65536u, junctions);
        // Expected: 1664 (junction), 8192 (junction), 40960 (8192+32768), and last 4 (49152,53248,57344,65536).
        const std::vector<uint32_t> exp = {1664u, 8192u, 40960u, 49152u, 53248u, 57344u, 65536u};
        CHECK(kept == exp);
        std::cout << "[PASS] 11. Y4 plan_retained_snapshots thin() exact retention truth table\n";
    }

    // 12. Y4 P2-1: Unified 256-tok mm_salt granularity between record_prompt_grid / suggest_junction
    // and compute_m5_prefix_keys / has_checkpoint (previously 64-tok mm_salt failed has_checkpoint!).
    {
        M5PrefixCacheConfig pcfg;
        pcfg.ram_budget_bytes = 64ull << 20;
        Mistral5PrefixCache ppc(lay, pcfg);

        auto toks_a = make_tokens(4096u, 51);
        VlPrefixSpan img_early{};
        img_early.start_pos = 10;
        img_early.n_tokens = 256;  // spans [10, 266) -> crosses 64/128/192 AND 256 boundaries!
        img_early.sha256.fill(0x3Cu);
        std::vector<VlPrefixSpan> vls_a = {img_early};

        ppc.record_prompt_grid(toks_a.data(), toks_a.size(), &vls_a);
        auto k_end = compute_m5_prefix_keys(toks_a.data(), 4096u, &vls_a);
        std::vector<std::vector<uint8_t>> blks_end(k_end.block_keys.size(),
                                                   fill_pattern(size_t(lay.block_bytes()), 61));
        ppc.insert_checkpoint(k_end, {0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u},
                              std::move(blks_end), make_snap(lay, 4096u, 61));

        // Divergent prompt with SAME early VL image -> must discover unsaved junction at 1664.
        std::vector<int32_t> toks_b = toks_a;
        for (size_t i = 1700u; i < toks_b.size(); ++i) toks_b[i] += 33333;
        const uint32_t j_before = ppc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls_a, 0u);
        CHECK(j_before == 1664u);

        // Different VL image SHA-256 -> must NOT match prompt A's grid!
        VlPrefixSpan img_other = img_early;
        img_other.sha256.fill(0x7Eu);
        std::vector<VlPrefixSpan> vls_other = {img_other};
        CHECK(ppc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls_other, 0u) == 0u);

        // Save checkpoint at 1664 using standard 256-tok compute_m5_prefix_keys -> suggest_junction MUST now return 0!
        // (Proves RED before P2-1 fix where 64-tok mm_salt != 256-tok mm_salt caused has_checkpoint miss.)
        auto kj = compute_m5_prefix_keys(toks_b.data(), j_before, &vls_a);
        auto miss_j = ppc.missing_block_indices(kj);
        CHECK(miss_j.empty());
        ppc.insert_checkpoint(kj, miss_j, {}, make_snap(lay, j_before, 62), /*is_junction=*/true);
        CHECK(ppc.has_checkpoint(kj.full_key));
        const uint32_t j_after = ppc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls_a, 0u);
        CHECK(j_after == 0u);

        // Also test a VL span ending inside the final <256 tail [1536, 1664): e.g. [1550, 1620).
        VlPrefixSpan img_tail{};
        img_tail.start_pos = 1550;
        img_tail.n_tokens = 70;
        img_tail.sha256.fill(0x91u);
        std::vector<VlPrefixSpan> vls_tail = {img_early, img_tail};
        ppc.record_prompt_grid(toks_a.data(), toks_a.size(), &vls_tail);
        CHECK(ppc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls_tail, 0u) == 1664u);
        auto kj2 = compute_m5_prefix_keys(toks_b.data(), 1664u, &vls_tail);
        auto miss_j2 = ppc.missing_block_indices(kj2);
        std::vector<std::vector<uint8_t>> b2(miss_j2.size(), fill_pattern(size_t(lay.block_bytes()), 63));
        ppc.insert_checkpoint(kj2, miss_j2, std::move(b2), make_snap(lay, 1664u, 63), /*is_junction=*/true);
        CHECK(ppc.suggest_junction(toks_b.data(), toks_b.size() - 1u, &vls_tail, 0u) == 0u);
        std::cout << "[PASS] 12. Y4 P2-1 unified 256-tok mm_salt parity in record_prompt_grid & suggest_junction\n";
    }

    // 13. Y4 P2-1: VL span crossing jpos boundary retreats jpos = s0 with 100% span conservation (zero drops).
    {
        // (a) Single crossing span [1600, 1792) vs jpos=1664 -> retreats to 1600, span preserved in tail.
        const M5VlSpanRange s_single[3] = {
            {100, 256},    // [100, 356) -> head
            {1600, 192},   // [1600, 1792) crosses 1664 -> retreats jpos to 1600 -> tail
            {1900, 128},   // [1900, 2028) -> tail
        };
        const auto sp_a = plan_m5_junction_vl_split(1664u, 0u, s_single, 3u);
        CHECK(sp_a.retreated && sp_a.aligned_jpos == 1600u);
        CHECK(sp_a.head_indices.size() == 1u && sp_a.head_indices[0] == 0u);
        CHECK(sp_a.tail_indices.size() == 2u && sp_a.tail_indices[0] == 1u && sp_a.tail_indices[1] == 2u);
        CHECK(sp_a.head_indices.size() + sp_a.tail_indices.size() == 3u);

        // (b) Non-64-aligned crossing span [1590, 1782) vs jpos=1664 -> retreats to 1590.
        const M5VlSpanRange s_unaligned[1] = {{1590, 192}};
        const auto sp_b = plan_m5_junction_vl_split(1664u, 0u, s_unaligned, 1u);
        CHECK(sp_b.retreated && sp_b.aligned_jpos == 1590u);
        CHECK(sp_b.head_indices.empty() && sp_b.tail_indices.size() == 1u && sp_b.tail_indices[0] == 0u);

        // (c) Chained overlapping spans [1500, 1620) + [1600, 1792) -> fixed-point retreat 1664 -> 1600 -> 1500.
        const M5VlSpanRange s_chain[3] = {
            {1600, 192},
            {1500, 120},
            {200, 100},
        };
        const auto sp_c = plan_m5_junction_vl_split(1664u, 0u, s_chain, 3u);
        CHECK(sp_c.retreated && sp_c.aligned_jpos == 1500u);
        CHECK(sp_c.head_indices.size() == 1u && sp_c.head_indices[0] == 2u);
        CHECK(sp_c.tail_indices.size() == 2u);
        CHECK(sp_c.head_indices.size() + sp_c.tail_indices.size() == 3u);

        // (d) Span starting <= cur_pos crosses jpos -> aligned_jpos == 0 (caller clears junction, runs unsplit).
        const M5VlSpanRange s_at_cur[1] = {{0, 256}};
        const auto sp_d1 = plan_m5_junction_vl_split(64u, 0u, s_at_cur, 1u);
        CHECK(sp_d1.aligned_jpos == 0u && sp_d1.retreated);
        const M5VlSpanRange s_before_cur[1] = {{100, 200}};
        const auto sp_d2 = plan_m5_junction_vl_split(192u, 128u, s_before_cur, 1u);
        CHECK(sp_d2.aligned_jpos == 0u && sp_d2.retreated);

        // (e) Exact boundary touches (s1 == jpos -> head, s0 == jpos -> tail) -> no retreat, 100% preserved.
        const M5VlSpanRange s_touch[2] = {{1408, 256}, {1664, 256}};
        const auto sp_e = plan_m5_junction_vl_split(1664u, 0u, s_touch, 2u);
        CHECK(!sp_e.retreated && sp_e.aligned_jpos == 1664u);
        CHECK(sp_e.head_indices.size() == 1u && sp_e.head_indices[0] == 0u);
        CHECK(sp_e.tail_indices.size() == 1u && sp_e.tail_indices[0] == 1u);

        // (f) Degenerate negative start_pos does not right-shift s1 past jpos ([-20, 84) -> [0, 64) <= 64).
        const M5VlSpanRange s_neg[1] = {{-20, 84}};
        const auto sp_f = plan_m5_junction_vl_split(64u, 0u, s_neg, 1u);
        CHECK(!sp_f.retreated && sp_f.aligned_jpos == 64u);
        CHECK(sp_f.head_indices.size() == 1u && sp_f.tail_indices.empty());
        std::cout << "[PASS] 13. Y4 P2-1 VL-span crossing jpos retreat & 100% conservation\n";
    }

    fs::remove_all(tmp_dir, ec);
    std::cout << "[PASS] test_mistral5_prefix_cache: all 13 invariants passed.\n";
    return 0;
}
