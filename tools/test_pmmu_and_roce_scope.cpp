// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit tests for:
//   1. THP 2 MiB Host PMMU classification & degradation tracking (G2-BUG-31)
//   2. Compute EDMA 0xfff0_... Host PMMU fail-fast guards (G2-BUG-06)
//   3. >1 GiB PDMA chunking helper (pdma_copy_chunked) boundary & error propagation
//   4. Partition --modules-scoped RoceHealthMonitor isolation (red-green bidirectional mock sysfs)
#include "g2m/pmmu_guards.hpp"
#include "g2m/sram_code_pool.hpp"
#include "g2m/telemetry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void write_text(const std::filesystem::path& p, const std::string& content) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f << content;
}

void test_pmmu_hugepage_classification() {
    // Valid 2 MiB THP Host PMMU pool: (va >> 47) == 0x1ffe1
    require(g2m::is_hugepage_mapped(0xfff0800000000000ull), "0xfff0_8000_... must classify as 2 MiB THP");
    require(g2m::is_hugepage_mapped(0xfff0fffffffff000ull), "0xfff0_ffff_... must classify as 2 MiB THP");
    require(!g2m::is_4k_pmmu_mapped(0xfff0800000000000ull), "0xfff0_8000_... must not classify as 4 KiB");

    // 4 KiB PMMU fallback pool: (va >> 47) == 0x1ffe0
    require(!g2m::is_hugepage_mapped(0xfff0000000000000ull), "0xfff0_0000_... must NOT classify as 2 MiB THP");
    require(!g2m::is_hugepage_mapped(0xfff07fffffffe000ull), "0xfff0_7fff_... must NOT classify as 2 MiB THP");
    require(g2m::is_4k_pmmu_mapped(0xfff0000000000000ull), "0xfff0_0000_... must classify as 4 KiB pool");

    // HBM, SRAM, null
    require(!g2m::is_hugepage_mapped(0x1001000000000000ull), "HBM VA must not classify as THP Host PMMU");
    require(!g2m::is_hugepage_mapped(0x1000000000000000ull), "SRAM VA must not classify as THP Host PMMU");
    require(!g2m::is_hugepage_mapped(0ull), "null VA must not classify as THP Host PMMU");

    // Red-green atomic counter tracking
    g2m::HostPcieMapAtomicCounters ctr;
    require(!ctr.record(0xfff0800000200000ull, 4ull << 20), "2 MiB hit must not warn");
    require(ctr.record(0xfff0000000100000ull, 4ull << 20), "RED: >=2 MiB 4 KiB fallback MUST warn");
    require(!ctr.record(0xfff0000000200000ull, 4096u), "<2 MiB 4 KiB map should track without large-warn");
    require(!ctr.record(0ull, 4ull << 20), "map failure tracked separately without 4k-warn");
    require(ctr.record(0x2000000000000000ull, 4ull << 20), "unexpected non-0x1ffe1 VA >=2 MiB warns");

    const auto st = ctr.snapshot();
    require(st.calls == 5u, "calls == 5");
    require(st.hits_2m == 1u, "hits_2m == 1");
    require(st.fallbacks_4k == 2u, "fallbacks_4k == 2");
    require(st.fallbacks_4k_large == 1u, "fallbacks_4k_large == 1");
    require(st.other_va == 1u, "other_va == 1");
    require(st.map_failures == 1u, "map_failures == 1");
    require(st.bytes_2m == (4ull << 20), "bytes_2m == 4 MiB");
    require(st.bytes_4k == (4ull << 20) + 4096u, "bytes_4k exact sum");
    std::printf("[PASS] 1. THP 2 MiB Host PMMU classification & degradation tracking\n");
}

void test_edma_host_pmmu_guard() {
    // True cases (must intercept)
    require(g2m::range_touches_host_pmmu(0xfff0000000000000ull, 4096u), "touches lower edge of PMMU");
    require(g2m::range_touches_host_pmmu(0xfff0800000000000ull, 2ull << 20), "inside 2M PMMU pool");
    require(g2m::range_touches_host_pmmu(0xfff0ffffffffffffull, 1u), "last byte of PMMU");
    require(g2m::range_touches_host_pmmu(0xffefffffffe00000ull, 4ull << 20), "crosses lower PMMU boundary");
    require(g2m::range_touches_host_pmmu(0xfff0ffffffffff00ull, 512u), "crosses upper PMMU boundary");
    require(g2m::range_touches_host_pmmu(0xffffffffffffff80ull, 256u), "64-bit wraparound fails closed");

    // False cases (must allow)
    require(!g2m::range_touches_host_pmmu(0x1001000010000000ull, 64ull << 20), "HBM range allowed");
    require(!g2m::range_touches_host_pmmu(0x1000000000000000ull, 48ull << 20), "SRAM range allowed");
    require(!g2m::range_touches_host_pmmu(0xffeffffffffff000ull, 4096u), "ends exactly at 0xffefffff_ffffffff");
    require(!g2m::range_touches_host_pmmu(0xfff1000000000000ull, 4096u), "starts right after PMMU");
    require(!g2m::range_touches_host_pmmu(0xfff0000000000000ull, 0u), "zero-byte range touches no bytes");

    auto expect_throw = [](uint64_t src, uint64_t dst, uint64_t bytes, const char* needle, const char* label) {
        bool threw = false;
        try {
            g2m::require_edma_non_host_pmmu(src, dst, bytes, "unit_test_edma");
        } catch (const std::invalid_argument& e) {
            threw = (std::string(e.what()).find(needle) != std::string::npos);
        }
        require(threw, label);
    };

    // RED: inject 0xfff0 in src, dst, spanning range, 0-byte base, and overflow
    expect_throw(0xfff0000000001000ull, 0x1001000010000000ull, 4096u, "G2-BUG-06",
                 "RED: src in 0xfff0 intercepted");
    expect_throw(0x1001000010000000ull, 0xfff0800000000000ull, 4096u, "G2-BUG-06",
                 "RED: dst in 0xfff0 intercepted");
    expect_throw(0xffefffffffff0000ull, 0x1001000010000000ull, 2ull << 20, "G2-BUG-06",
                 "RED: src crossing into 0xfff0 intercepted");
    expect_throw(0xfff0000000000000ull, 0x1001000010000000ull, 0u, "G2-BUG-06",
                 "RED: 0-byte descriptor pointing at 0xfff0 intercepted");
    expect_throw(0xffffffffffffff80ull, 0x1001000010000000ull, 256u, "overflows",
                 "RED: uint64 wraparound intercepted");

    // GREEN: HBM <-> SRAM allowed
    g2m::require_edma_non_host_pmmu(0x1001000010000000ull, 0x1000000000000000ull, 4ull << 20, "unit_test_edma");
    std::printf("[PASS] 2. Compute EDMA 0xfff0_... Host PMMU fail-fast guard (red-green)\n");
}

void test_pdma_copy_chunked() {
    constexpr size_t k1G = 1ull << 30;
    struct Chunk { uint64_t src; uint64_t dst; size_t len; };

    auto run_case = [&](size_t total, const std::vector<size_t>& expect_lens, const char* label) {
        std::vector<Chunk> got;
        const uint64_t base_s = 0xfff0800000000000ull;
        const uint64_t base_d = 0x1001000020000000ull;
        g2m::pdma_copy_chunked(base_s, base_d, total, [&](uint64_t s, uint64_t d, size_t n) {
            got.push_back(Chunk{s, d, n});
        });
        require(got.size() == expect_lens.size(), label);
        size_t off = 0u;
        for (size_t i = 0; i < expect_lens.size(); ++i) {
            require(got[i].src == base_s + off, "chunk src contiguous");
            require(got[i].dst == base_d + off, "chunk dst contiguous");
            require(got[i].len == expect_lens[i], "chunk len exact");
            off += expect_lens[i];
        }
        require(off == total, "chunk sum equals total");
    };

    run_case(0u, {}, "0B produces 0 chunks");
    run_case(512ull << 20, {512ull << 20}, "<1G produces 1 chunk");
    run_case(k1G, {k1G}, "==1G produces 1 chunk");
    run_case(k1G + 64u, {k1G, 64u}, "1G+64B produces [1G, 64B]");
    run_case((2ull * k1G) + (512ull << 20), {k1G, k1G, 512ull << 20}, "2.5G produces [1G, 1G, 0.5G]");

    // Real buffer round-trip across non-aligned boundary
    std::vector<uint8_t> src(300u), dst(300u, 0u);
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t((i * 37u + 11u) & 0xffu);
    g2m::pdma_copy_chunked(
        reinterpret_cast<uint64_t>(src.data()),
        reinterpret_cast<uint64_t>(dst.data()),
        src.size(),
        [](uint64_t s, uint64_t d, size_t n) {
            std::memcpy(reinterpret_cast<void*>(d), reinterpret_cast<const void*>(s), n);
        },
        64u);
    require(src == dst, "chunked memcpy round-trip bit-exact");

    // Error propagation stops immediately
    size_t calls = 0u;
    bool caught_err = false;
    try {
        g2m::pdma_copy_chunked(
            0x1000u, 0x2000u, (2ull * k1G) + 128u,
            [&](uint64_t, uint64_t, size_t) {
                ++calls;
                if (calls == 2u) throw std::runtime_error("injected pdma error");
            });
    } catch (const std::runtime_error& e) {
        caught_err = (std::string(e.what()).find("injected pdma error") != std::string::npos);
    }
    require(caught_err && calls == 2u, "error on chunk 2 propagates immediately without running chunk 3");

    // Invalid max_chunk_bytes and overflow rejected
    bool caught_zero = false;
    try {
        g2m::pdma_copy_chunked(0x1000u, 0x2000u, 64u, [](uint64_t, uint64_t, size_t) {}, 0u);
    } catch (const std::invalid_argument&) {
        caught_zero = true;
    }
    require(caught_zero, "max_chunk_bytes==0 rejected");

    bool caught_ovf = false;
    try {
        g2m::pdma_copy_chunked(0xffffffffffffffc0ull, 0x2000u, 128u, [](uint64_t, uint64_t, size_t) {});
    } catch (const std::invalid_argument&) {
        caught_ovf = true;
    }
    require(caught_ovf, "pdma_copy_chunked overflow rejected");
    std::printf("[PASS] 3. >1 GiB PDMA chunking boundaries, bit-exactness & error propagation\n");
}

void test_roce_partition_scoping() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("g2m_test_roce_scope_" + std::to_string(::getpid()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{root};
    std::error_code ec;
    fs::remove_all(root, ec);

    // Build mock sysfs mirroring real Gaudi2 HL-225 mapping:
    //   hbl_0 -> mod=6 (bdf 0000:01:00.0)   [m4..m7 partition]
    //   hbl_6 -> mod=0 (bdf 0000:07:00.0)   [m0..m3 partition]
    //   hbl_3 -> mod=2 via device/accel/accel3/device/module_id fallback [m0..m3 partition]
    //   hbl_9 -> missing module_id          [must be skipped when scoped!]
    const fs::path pci0 = root / "real_pci" / "0000:01:00.0";
    const fs::path pci6 = root / "real_pci" / "0000:07:00.0";
    write_text(pci0 / "module_id", "6\n");
    write_text(pci6 / "module_id", "0\n");

    const fs::path ib_root = root / "infiniband";
    fs::create_directories(ib_root / "hbl_0");
    fs::create_directories(ib_root / "hbl_6");
    fs::create_symlink(pci0, ib_root / "hbl_0" / "device");
    fs::create_symlink(pci6, ib_root / "hbl_6" / "device");

    write_text(ib_root / "hbl_0" / "ports" / "6" / "hw_counters" / "cw_uncorrect_accum", "22000\n");
    write_text(ib_root / "hbl_0" / "ports" / "6" / "hw_counters" / "cw_corrected_accum", "0\n");
    write_text(ib_root / "hbl_0" / "ports" / "6" / "hw_counters" / "pcs_link_toggles", "0\n");

    write_text(ib_root / "hbl_6" / "ports" / "1" / "hw_counters" / "cw_uncorrect_accum", "100\n");
    write_text(ib_root / "hbl_6" / "ports" / "1" / "hw_counters" / "cw_corrected_accum", "0\n");
    write_text(ib_root / "hbl_6" / "ports" / "1" / "hw_counters" / "pcs_link_toggles", "0\n");

    write_text(ib_root / "hbl_3" / "device" / "accel" / "accel3" / "device" / "module_id", "2\n");
    write_text(ib_root / "hbl_3" / "ports" / "5" / "hw_counters" / "cw_uncorrect_accum", "50\n");
    write_text(ib_root / "hbl_3" / "ports" / "5" / "hw_counters" / "pcs_link_toggles", "0\n");

    write_text(ib_root / "hbl_9" / "ports" / "1" / "hw_counters" / "cw_uncorrect_accum", "777\n");

    g2m::RoceHealthMonitor mon_03(ib_root.string(), 2000, {3, 0, 2, 1, 0});  // unsorted + dup test
    g2m::RoceHealthMonitor mon_47(ib_root.string(), 2000, {4, 5, 6, 7});
    g2m::RoceHealthMonitor mon_all(ib_root.string(), 2000);

    {
        const auto s03 = mon_03.refresh_now();
        require(s03.available && s03.devices_scanned == 2u && s03.ports_scanned == 2u,
                "mon_03 scans only hbl_3 + hbl_6");
        require(s03.unmapped_devices_skipped == 1u, "mon_03 skips unmapped hbl_9 fail-closed");
        require(s03.scoped_modules == (std::vector<int>{0, 1, 2, 3}), "scoped_modules sorted & deduplicated");
        require(!s03.degraded && s03.uncorrectable_delta == 0u, "mon_03 clean at baseline");
        require(s03.port_deltas.empty(), "mon_03 port_deltas empty at baseline");
        require(s03.devices.size() == 2u && s03.devices[0].name == "hbl_3" && s03.devices[0].module_id == 2,
                "mon_03 device[0] is hbl_3(mod=2)");
        require(s03.devices[1].name == "hbl_6" && s03.devices[1].module_id == 0 &&
                    s03.devices[1].bdf == "0000:07:00.0",
                "mon_03 device[1] is hbl_6(mod=0, bdf=0000:07:00.0)");

        const auto s47 = mon_47.refresh_now();
        require(s47.available && s47.devices_scanned == 1u && s47.ports_scanned == 1u,
                "mon_47 scans only hbl_0");
        require(s47.unmapped_devices_skipped == 1u, "mon_47 skips unmapped hbl_9 fail-closed");
        require(!s47.degraded, "mon_47 clean at baseline");

        const auto sall = mon_all.refresh_now();
        require(sall.available && sall.devices_scanned == 4u && sall.unmapped_devices_skipped == 0u,
                "unscoped monitor scans all 4 devices");
    }

    // Inject noise in m4..m7 (hbl_0:mod=6 +17) and unmapped hbl_9 (+100).
    write_text(ib_root / "hbl_0" / "ports" / "6" / "hw_counters" / "cw_uncorrect_accum", "22017\n");
    write_text(ib_root / "hbl_9" / "ports" / "1" / "hw_counters" / "cw_uncorrect_accum", "877\n");
    {
        const auto s03 = mon_03.refresh_now();
        require(!s03.degraded && s03.uncorrectable_delta == 0u,
                "GREEN: healthy m0..m3 partition ignores hbl_0(mod=6) and unmapped hbl_9 noise");
        require(s03.port_deltas.empty(), "GREEN: healthy m0..m3 port_deltas stays empty");
        const auto s47 = mon_47.refresh_now();
        require(s47.degraded && s47.uncorrectable_delta == 17u,
                "RED: m4..m7 partition catches exact +17 delta on hbl_0(mod=6)");
        require(s47.port_deltas.size() == 1u && s47.port_deltas[0].id == "hbl_0:p6" &&
                    s47.port_deltas[0].module_id == 6 && s47.port_deltas[0].uncorrectable_delta == 17u,
                "RED: m4..m7 port_deltas pinpoints hbl_0:p6=+17");
        const auto sall = mon_all.refresh_now();
        require(sall.degraded && sall.uncorrectable_delta == 117u,
                "unscoped monitor sees combined +117 delta");
        require(sall.port_deltas.size() == 2u && sall.port_deltas[0].id == "hbl_9:p1" &&
                    sall.port_deltas[0].uncorrectable_delta == 100u && sall.port_deltas[1].id == "hbl_0:p6",
                "unscoped port_deltas sorted desc by uncorrectable_delta");
    }

    // Inject fault directly inside m0..m3 (hbl_6:mod=0 +5) -> mon_03 MUST turn degraded!
    write_text(ib_root / "hbl_6" / "ports" / "1" / "hw_counters" / "cw_uncorrect_accum", "105\n");
    {
        const auto s03 = mon_03.refresh_now();
        require(s03.degraded && s03.uncorrectable_delta == 5u,
                "RED: m0..m3 catches exact +5 delta on its own hbl_6(mod=0)");
        require(s03.port_deltas.size() == 1u && s03.port_deltas[0].id == "hbl_6:p1" &&
                    s03.port_deltas[0].module_id == 0 && s03.port_deltas[0].uncorrectable_delta == 5u,
                "RED: m0..m3 port_deltas pinpoints hbl_6:p1=+5");
        const auto s47 = mon_47.refresh_now();
        require(s47.degraded && s47.uncorrectable_delta == 17u,
                "m4..m7 delta unaffected by m0..m3 fault");
        const auto sall = mon_all.refresh_now();
        require(sall.uncorrectable_delta == 122u, "unscoped sees exact +122 total");
    }

    // Inject link toggle on accel-fallback device hbl_3(mod=2).
    write_text(ib_root / "hbl_3" / "ports" / "5" / "hw_counters" / "pcs_link_toggles", "1\n");
    {
        const auto s03 = mon_03.refresh_now();
        require(s03.degraded && s03.link_toggles_delta == 1u,
                "mon_03 catches link toggle on accel-fallback hbl_3(mod=2)");
        require(s03.port_deltas.size() == 2u && s03.port_deltas[0].id == "hbl_6:p1" &&
                    s03.port_deltas[1].id == "hbl_3:p5" && s03.port_deltas[1].link_toggles_delta == 1u,
                "mon_03 port_deltas includes toggle offender hbl_3:p5 sorted after hbl_6:p1");
        const auto s47 = mon_47.refresh_now();
        require(s47.link_toggles_delta == 0u, "mon_47 link_toggles_delta stays 0");
    }

    std::printf("[PASS] 4. Partition --modules-scoped RoceHealthMonitor isolation (red-green)\n");
}

void test_sram_code_pool() {
    // 48.0000 MiB and 47.9980 MiB (real HL-225 tpc_barrier_in_sram=true -2 KiB)
    constexpr uint64_t kBase = 0x1000fffffd000000ull;
    const auto p48 = g2m::compute_sram_code_pool_plan(kBase, 48ull << 20, 2ull << 20);
    require(p48.data_sram_bytes == (46ull << 20) && p48.code_bytes == (2ull << 20) &&
                p48.code_base == kBase + (46ull << 20) && (p48.code_base & 255ull) == 0ull,
            "48 MiB -> 46 MiB data + 2 MiB code");

    const auto p_real = g2m::compute_sram_code_pool_plan(kBase, 50329600ull, 2560ull << 10);
    require(p_real.code_bytes == (2560ull << 10) &&
                p_real.data_sram_bytes == 50329600ull - (2560ull << 10) &&
                (p_real.code_base & 255ull) == 0ull &&
                g2m::same_4g_va_window(p_real.code_base, size_t(p_real.code_bytes)),
            "47.9980 MiB (tpc_barrier_in_sram=true) -> 45.4980 MiB data + 2.5 MiB code in same 4 GiB window");

    // 25% cap enforcement & fail-closed boundaries
    const auto p_cap = g2m::compute_sram_code_pool_plan(kBase, 48ull << 20, 20ull << 20);
    require(p_cap.code_bytes == (12ull << 20), "code pool capped at <=25% of SRAM");
    const auto p_bad = g2m::compute_sram_code_pool_plan(0ull, 48ull << 20, 2ull << 20);
    require(p_bad.code_bytes == 0ull && p_bad.data_sram_bytes == (48ull << 20), "null sram_base disables carve");
    const auto p_ovf = g2m::compute_sram_code_pool_plan(0xfffffffffffff000ull, 16384ull, 4096ull);
    require(p_ovf.code_bytes == 0ull, "VA overflow disables carve");

    // 256 B bump allocator, exact-byte dedup, and HBM spill counter
    g2m::SramCodeBumpPool pool(p48.code_base, 1024u, p48.data_sram_bytes);
    const uint64_t a1 = pool.try_alloc(300u);
    require(a1 == p48.code_base, "first alloc starts at base");
    const uint8_t blob1[4] = {1, 2, 3, 4};
    const uint8_t blob2[4] = {1, 2, 3, 5};
    pool.record_dedup(blob1, sizeof(blob1), a1);
    require(pool.find_dedup(blob1, sizeof(blob1)) == a1, "exact-byte dedup hit");
    require(pool.find_dedup(blob2, sizeof(blob2)) == 0ull, "distinct bytes do not alias");
    const uint64_t a2 = pool.try_alloc(512u);
    require(a2 == p48.code_base + 512u, "300 B rounded up to 512 B (256 B align)");
    require(pool.try_alloc(256u) == 0ull, "RED: exhausted pool returns 0 (never overflows)");
    pool.record_hbm_spill(256u);
    const auto st = pool.stats();
    require(st.used_bytes == 1024u && st.sram_kernels == 2u && st.dedup_hits == 1u &&
                st.hbm_spill_count == 1u && st.hbm_spill_bytes == 256u && st.evictions == 0u,
            "SramCodeBumpPool telemetry exact");
    std::printf("[PASS] 5. SramCodePool plan (25%% cap, 256B align, 47.998 MiB), dedup & spill telemetry\n");
}

}  // namespace

int main() {
    test_pmmu_hugepage_classification();
    test_edma_host_pmmu_guard();
    test_pdma_copy_chunked();
    test_roce_partition_scoping();
    test_sram_code_pool();
    std::printf("[ALL PASS] test_pmmu_and_roce_scope (%d checks)\n", g_checks);
    return 0;
}
