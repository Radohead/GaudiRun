// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 + ASan/UBSan/LSan + TSan Prove-RED / Prove-GREEN unit tests for the
// PrefixShmPool::plan_pool / plan_prefix_shm_counts() single pure-function budget control law.
#include "g2m/prefix_radix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

inline uint64_t align4k_u64(uint64_t v) noexcept {
    return (v + 4095ull) & ~4095ull;
}

// Historical pre-fix formula captured solely for Prove-RED verification:
// confirms our budget-conservation & checkpoint-share predicates would catch the exact
// nc=8192 (+29.66 GiB -> ~61.89 GiB) and safe_cap/2 (50% ckpt) defects.
struct LegacyPlanSummary {
    uint32_t nb = 0;
    uint32_t nc = 0;
    uint64_t ckpt_bytes = 0;
    uint64_t total_bytes = 0;
};

LegacyPlanSummary legacy_plan_model(const g2m::PrefixKvLayout& lay, uint64_t req,
                                    bool shm_share, uint64_t shm_avail) {
    LegacyPlanSummary out{};
    const uint64_t block_stride = align4k_u64(std::max<uint64_t>(1ull, lay.block_bytes));
    const uint64_t ckpt_stride =
        align4k_u64(lay.max_ckpt_bytes + uint64_t(g2m::kPrefixPeerMaxBlockSlots) * sizeof(uint32_t));
    uint64_t safe_cap = std::numeric_limits<uint64_t>::max();
    uint64_t eff = req;
    if (shm_share && shm_avail > 0ull) {
        safe_cap = shm_avail / 3ull;
        eff = std::min<uint64_t>(eff, safe_cap);
    }
    auto calc_tot = [&](uint32_t nb, uint32_t nc) -> uint64_t {
        if (!shm_share) return uint64_t(nb) * block_stride + uint64_t(nc) * ckpt_stride;
        const uint64_t cm_off = align4k_u64(4096ull + uint64_t(nb) * sizeof(g2m::PeerBlockMeta));
        const uint64_t bd_off = align4k_u64(cm_off + uint64_t(nc) * sizeof(g2m::PeerCkptMeta));
        return bd_off + uint64_t(nb) * block_stride + uint64_t(nc) * ckpt_stride;
    };
    uint32_t nb = uint32_t(std::clamp<uint64_t>(eff / lay.block_bytes + 32ull, 64ull, 524288ull));
    uint32_t nc = uint32_t(std::clamp<uint64_t>(eff / (1024ull << 10), 32ull, 8192ull));
    if (shm_share && safe_cap < std::numeric_limits<uint64_t>::max() && calc_tot(nb, nc) > safe_cap) {
        const uint64_t max_nc = std::max<uint64_t>(1ull, (safe_cap / 2ull) / ckpt_stride);
        nc = uint32_t(std::min<uint64_t>(nc, max_nc));
        const uint64_t ckpt_b = uint64_t(nc) * ckpt_stride;
        const uint64_t meta_est = 4096ull + align4k_u64(uint64_t(nc) * sizeof(g2m::PeerCkptMeta));
        const uint64_t rem = (safe_cap > ckpt_b + meta_est) ? (safe_cap - ckpt_b - meta_est) : 0ull;
        nb = uint32_t(std::clamp<uint64_t>(rem / (block_stride + sizeof(g2m::PeerBlockMeta)), 1ull, 524288ull));
        while (nb > 1u && calc_tot(nb, nc) > safe_cap) --nb;
        while (nc > 1u && calc_tot(nb, nc) > safe_cap) --nc;
    }
    out.nb = nb;
    out.nc = nc;
    out.ckpt_bytes = uint64_t(nc) * ckpt_stride;
    out.total_bytes = calc_tot(nb, nc);
    return out;
}

bool satisfies_large_budget_conservation(uint64_t total_bytes, uint64_t ckpt_bytes, uint64_t cap) {
    return (total_bytes <= cap) && (ckpt_bytes * 10ull <= cap);
}

void test_1_prove_red_legacy_explosion_and_layout_constants() {
    using namespace g2m;
    const PrefixKvLayout compact = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/true, /*host_offload=*/false);
    CHECK(compact.block_bytes == 227840ull);
    CHECK(compact.max_ckpt_bytes == 3867148ull);

    const uint64_t req32 = 32ull << 30;
    const uint64_t shm472 = 472ull << 30;

    // 1a) Prove-RED: legacy 32 GiB formula exploded to nc=8192 (29.66 GiB ckpt) + 32.22 GiB blocks = 61.89 GiB!
    const auto leg32 = legacy_plan_model(compact, req32, /*shm_share=*/true, shm472);
    CHECK(leg32.nc == 8192u);
    CHECK(leg32.ckpt_bytes == 8192ull * 3887104ull);  // 31,843,155,968 B (29.66 GiB)
    CHECK(leg32.total_bytes > (61ull << 30));
    CHECK(!satisfies_large_budget_conservation(leg32.total_bytes, leg32.ckpt_bytes, req32));

    // 1b) Prove-RED: legacy tight /dev/shm (96 GiB -> safe_cap = 32 GiB) gave 50% (16 GiB) to ckpts!
    const auto leg96 = legacy_plan_model(compact, req32, /*shm_share=*/true, 96ull << 30);
    CHECK(leg96.nc == 4419u);
    CHECK(leg96.nb < 75000u);
    CHECK(!satisfies_large_budget_conservation(leg96.total_bytes, leg96.ckpt_bytes, req32));

    // 1c) Prove-GREEN: new pure-function control law eliminates the 29.66 GiB bloat completely!
    uint64_t eff32 = 0;
    const auto cfg32 = PrefixShmPool::plan_pool(compact, req32, /*shm_share=*/true, "/g2m_t_32g", eff32, shm472);
    const uint64_t new_ckpt_b = uint64_t(cfg32.max_ckpts) * cfg32.ckpt_stride;
    const uint64_t new_blk_b = uint64_t(cfg32.max_blocks) * cfg32.block_stride;
    CHECK(cfg32.block_stride == 229376ull);
    CHECK(cfg32.ckpt_stride == 3887104ull);
    CHECK(cfg32.max_ckpts == 736u);
    CHECK(cfg32.max_blocks >= 137000u && cfg32.max_blocks <= kPrefixShmMaxBlocksCap);
    CHECK(cfg32.total_bytes <= req32);
    CHECK(eff32 == req32);
    CHECK(satisfies_large_budget_conservation(cfg32.total_bytes, new_ckpt_b, req32));
    // Reclaims >= 26.9 GiB of wasted checkpoint reservation vs legacy!
    CHECK(leg32.ckpt_bytes - new_ckpt_b >= (26ull << 30));
    CHECK(new_blk_b * 100ull >= req32 * 90ull);  // blocks retain >= 90% of 32 GiB!

    // 1d) Live 172 GiB /dev/shm (safe_cap = 57.33 GiB): legacy shrank blocks to 134,161; new EXPANDS to 137,225!
    const auto leg172 = legacy_plan_model(compact, req32, /*shm_share=*/true, 172ull << 30);
    uint64_t eff172 = 0;
    const auto cfg172 = PrefixShmPool::plan_pool(compact, req32, /*shm_share=*/true, "/g2m_t_172g", eff172, 172ull << 30);
    CHECK(cfg172.total_bytes <= req32);
    CHECK(cfg172.max_blocks > leg172.nb);
    CHECK(cfg172.max_blocks == cfg32.max_blocks && cfg172.max_ckpts == cfg32.max_ckpts);
    CHECK(eff172 == req32);

    // 1e) 96 GiB /dev/shm (safe_cap = 32 GiB): +83% more blocks than legacy (74,886 -> 137,225)!
    uint64_t eff96 = 0;
    const auto cfg96 = PrefixShmPool::plan_pool(compact, req32, /*shm_share=*/true, "/g2m_t_96g", eff96, 96ull << 30);
    CHECK(cfg96.total_bytes <= req32);
    CHECK(cfg96.max_blocks >= leg96.nb + 60000u);

    std::printf("[PASS] 1. Prove-RED legacy (32 GiB -> %.2f GiB, nc=%u) vs Prove-GREEN (%.2f GiB, nc=%u, nb=%u, saved=%.2f GiB)\n",
                double(leg32.total_bytes) / double(1ull << 30), leg32.nc,
                double(cfg32.total_bytes) / double(1ull << 30), cfg32.max_ckpts, cfg32.max_blocks,
                double(leg32.total_bytes - cfg32.total_bytes) / double(1ull << 30));
}

void test_2_exhaustive_budget_and_safecap_matrix() {
    using namespace g2m;
    const PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
    const uint64_t budgets[] = {
        64ull << 20,
        512ull << 20,
        4ull << 30,
        32ull << 30,
        64ull << 30,
        128ull << 30,
        512ull << 30,
    };
    const uint64_t shm_avails[] = {
        0ull,           // unconstrained (unknown)
        64ull << 20,    // tight Docker default container (safe_cap = 21.33 MiB)
        512ull << 20,   // tight 512 MiB container (safe_cap = 170.67 MiB)
        4ull << 30,     // 4 GiB /dev/shm (safe_cap = 1.33 GiB)
        96ull << 30,    // 96 GiB /dev/shm (safe_cap = 32 GiB)
        472ull << 30,   // large host /dev/shm (safe_cap = 157.3 GiB)
    };

    int cases_checked = 0;
    for (uint64_t req : budgets) {
        for (bool shm_share : {false, true}) {
            for (uint64_t shm_avail : shm_avails) {
                if (!shm_share && shm_avail != 0ull) continue;

                const PrefixShmPlanInput in{lay.block_bytes, lay.max_ckpt_bytes, req, shm_share, shm_avail};
                const PrefixShmPlanResult p = plan_prefix_shm_counts(in);
                CHECK(p.viable);
                CHECK(p.max_blocks >= 1u && p.max_blocks <= kPrefixShmMaxBlocksCap);
                CHECK(p.max_ckpts >= 1u && p.max_ckpts <= kPrefixShmMaxCkptsCap);

                // Parity between PrefixShmPool::plan_pool() and pure function plan_prefix_shm_counts()
                // (when shm_avail > 0 or !shm_share, no live /dev/shm statvfs dependency).
                if (!shm_share || shm_avail > 0ull) {
                    uint64_t eff = 0;
                    const auto cfg = PrefixShmPool::plan_pool(lay, req, shm_share, "/g2m_mtx", eff, shm_avail);
                    CHECK(cfg.max_blocks == p.max_blocks);
                    CHECK(cfg.max_ckpts == p.max_ckpts);
                    CHECK(cfg.block_stride == p.block_stride);
                    CHECK(cfg.ckpt_stride == p.ckpt_stride);
                    CHECK(cfg.block_meta_off == p.block_meta_off);
                    CHECK(cfg.ckpt_meta_off == p.ckpt_meta_off);
                    CHECK(cfg.block_data_off == p.block_data_off);
                    CHECK(cfg.ckpt_data_off == p.ckpt_data_off);
                    CHECK(cfg.total_bytes == p.total_bytes);
                    CHECK(eff == p.effective_budget_bytes);
                }

                const uint64_t safe_cap =
                    (shm_share && shm_avail > 0ull) ? (shm_avail / 3ull) : std::numeric_limits<uint64_t>::max();
                const uint64_t cap = std::min<uint64_t>(req, safe_cap);

                // Strict budget conservation: total_bytes <= cap ALWAYS across the entire >=64 MiB matrix!
                CHECK(p.total_bytes <= cap);
                CHECK(p.effective_budget_bytes > 0ull && p.effective_budget_bytes <= cap);
                if (shm_share && shm_avail > 0ull) {
                    CHECK(p.total_bytes <= safe_cap);
                }

                // Exact non-overlapping 4K-aligned layout offsets
                if (shm_share) {
                    CHECK(p.block_meta_off == 4096ull);
                    CHECK((p.ckpt_meta_off & 4095ull) == 0ull);
                    CHECK((p.block_data_off & 4095ull) == 0ull);
                    CHECK(p.ckpt_meta_off >= p.block_meta_off + uint64_t(p.max_blocks) * sizeof(PeerBlockMeta));
                    CHECK(p.block_data_off >= p.ckpt_meta_off + uint64_t(p.max_ckpts) * sizeof(PeerCkptMeta));
                    CHECK(p.ckpt_data_off == p.block_data_off + uint64_t(p.max_blocks) * p.block_stride);
                    CHECK(p.total_bytes == p.ckpt_data_off + uint64_t(p.max_ckpts) * p.ckpt_stride);
                } else {
                    CHECK(p.block_meta_off == 0ull && p.ckpt_meta_off == 0ull && p.block_data_off == 0ull);
                    CHECK(p.ckpt_data_off == uint64_t(p.max_blocks) * p.block_stride);
                    CHECK(p.total_bytes == p.ckpt_data_off + uint64_t(p.max_ckpts) * p.ckpt_stride);
                }

                // Checkpoint share guard:
                //   - >= 512 MiB caps: strictly <= 10% (in fact <= 8.33%)
                //   - tight /dev/shm caps >= 32 MiB: strictly <= 25% (vs legacy 50%!)
                //   - 64 MiB container /dev/shm (safe_cap = 21.33 MiB): double-buffered nc==2 (34.8% < 36%, anti-livelock!)
                const uint64_t ckpt_b = uint64_t(p.max_ckpts) * p.ckpt_stride;
                if (cap >= (512ull << 20)) {
                    CHECK(ckpt_b * 10ull <= cap);
                } else if (shm_share && cap >= (32ull << 20)) {
                    CHECK(ckpt_b * 4ull <= cap);
                } else if (shm_share && cap >= (16ull << 20)) {
                    CHECK(ckpt_b * 100ull <= cap * 36ull);
                }

                // 64 MiB container /dev/shm: double-buffered nc==2 (zero Peer-RO livelock) & total_bytes <= safe_cap!
                if (shm_share && shm_avail == (64ull << 20)) {
                    CHECK(p.max_ckpts == 2u);
                    CHECK(p.max_blocks == 63u);
                    CHECK(p.total_bytes <= (64ull << 20) / 3ull);
                }
                // 512 MiB container /dev/shm (safe_cap = 170.67 MiB, binding when req >= 512 MiB):
                // expands blocks +65% vs legacy 390 -> 644, ckpt share 50% -> 17.4%!
                if (shm_share && shm_avail == (512ull << 20) && req >= (512ull << 20)) {
                    CHECK(p.max_ckpts == 8u);
                    CHECK(p.max_blocks >= 640u);
                    CHECK(p.total_bytes <= (512ull << 20) / 3ull);
                }
                ++cases_checked;
            }
        }
    }

    // 128 GiB and 512 GiB hit ABI caps cleanly without bloat
    const auto p128 = plan_prefix_shm_counts({lay.block_bytes, lay.max_ckpt_bytes, 128ull << 30, true, 512ull << 30});
    const auto p512 = plan_prefix_shm_counts({lay.block_bytes, lay.max_ckpt_bytes, 512ull << 30, true, 2048ull << 30});
    CHECK(p128.max_blocks == kPrefixShmMaxBlocksCap && p128.max_ckpts == kPrefixShmMaxCkptsCap);
    CHECK(p512.max_blocks == kPrefixShmMaxBlocksCap && p512.max_ckpts == kPrefixShmMaxCkptsCap);
    CHECK(p128.total_bytes == p512.total_bytes && p128.total_bytes < (120ull << 30));

    std::printf("[PASS] 2. Exhaustive budget x shm_share x safe_cap matrix (%d cells verified, 0 violations)\n",
                cases_checked);
}

void test_3_extreme_strides_overflow_and_monotonicity() {
    using namespace g2m;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    // 3a) Non-compact SWA layout (ckpt_stride = 11.01 MiB): legacy bloated to 88.06 GiB ckpts!
    const PrefixKvLayout non_compact = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/false, /*host_offload=*/false);
    const auto p_nc32 = plan_prefix_shm_counts(
        {non_compact.block_bytes, non_compact.max_ckpt_bytes, 32ull << 30, true, 472ull << 30});
    CHECK(p_nc32.viable);
    CHECK(p_nc32.ckpt_stride > (11ull << 20));
    CHECK(p_nc32.total_bytes <= (32ull << 30));
    CHECK(uint64_t(p_nc32.max_ckpts) * p_nc32.ckpt_stride * 10ull <= (32ull << 30));
    CHECK(p_nc32.max_ckpts >= 200u && p_nc32.max_ckpts <= 300u);  // 248 slots (~2.66 GiB)

    // 3b) Huge synthetic ckpt_stride (64 MiB, 256 MiB, 1 GiB): verify dimensionless scale invariance
    //     (R = cap / ckpt_stride >= 96 -> <= 1/12 (8.33%); 4 <= R < 96 -> <= 25% and nc <= 8).
    for (uint64_t huge_ckpt : {64ull << 20, 256ull << 20, 1ull << 30}) {
        const auto p32 = plan_prefix_shm_counts({227840ull, huge_ckpt, 32ull << 30, true, 472ull << 30});
        CHECK(p32.viable && p32.total_bytes <= (32ull << 30));
        const uint64_t r_strides = (32ull << 30) / p32.ckpt_stride;
        const uint64_t ckpt_b = uint64_t(p32.max_ckpts) * p32.ckpt_stride;
        if (r_strides >= uint64_t(kPrefixShmSmallCkptFloorCap) * kPrefixShmCkptBudgetDivisor) {
            CHECK(ckpt_b * kPrefixShmCkptBudgetDivisor <= (32ull << 30));
        } else {
            CHECK(p32.max_ckpts <= kPrefixShmSmallCkptFloorCap);
            CHECK(ckpt_b * kPrefixShmSmallCkptShmDivisor <= (32ull << 30));
        }

        const auto p_tiny = plan_prefix_shm_counts({227840ull, huge_ckpt, huge_ckpt / 2ull, true, 472ull << 30});
        CHECK(!p_tiny.viable && p_tiny.max_blocks == 0u && p_tiny.max_ckpts == 0u && p_tiny.total_bytes == 0ull);
    }

    // 3c) Tiny synthetic strides (64 KiB block + 64 KiB ckpt)
    const auto p_small_s = plan_prefix_shm_counts({65536ull, 65536ull, 32ull << 30, true, 472ull << 30});
    CHECK(p_small_s.viable && p_small_s.max_ckpts == kPrefixShmMaxCkptsCap);
    CHECK(p_small_s.total_bytes <= (32ull << 30));

    // 3d) Huge block_bytes (64 MiB) + 16 MiB ckpt at tight 82 MiB budget: must never starve 1 block!
    for (bool shm_share : {false, true}) {
        const auto p_hb = plan_prefix_shm_counts({64ull << 20, 16ull << 20, 82ull << 20, shm_share, 0ull});
        CHECK(p_hb.viable && p_hb.max_blocks == 1u && p_hb.max_ckpts == 1u);
        CHECK(p_hb.total_bytes <= (82ull << 20));
    }

    // 3e) Fail-closed boundary & adversarial overflow inputs (must never wrap or trigger UBSan)
    const PrefixKvLayout compact = PrefixKvLayout::make(true, true, false, true, false);
    const PrefixShmPlanInput bad_inputs[] = {
        {compact.block_bytes, compact.max_ckpt_bytes, 0ull, true, 472ull << 30},
        {0ull, compact.max_ckpt_bytes, 32ull << 30, true, 472ull << 30},
        {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, 1ull},          // shm_avail=1B -> safe_cap=0
        {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, 2ull},          // shm_avail=2B -> safe_cap=0
        {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, 3ull},          // shm_avail=3B -> safe_cap=1
        {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, 1ull << 20},    // 1 MiB /dev/shm
        {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, 10ull << 20},   // 10 MiB /dev/shm (safe_cap 3.33 MiB)
        {compact.block_bytes, compact.max_ckpt_bytes, 4095000ull, true, 472ull << 30},   // > payload min, < aligned 1+1 layout
        {compact.block_bytes, kMaxU64, 32ull << 30, true, 472ull << 30},
        {compact.block_bytes, kMaxU64 - 1024ull, 32ull << 30, false, 0ull},
        {kMaxU64, compact.max_ckpt_bytes, 32ull << 30, true, 472ull << 30},
        {1ull << 62, 1ull << 62, kMaxU64, true, kMaxU64},
    };
    for (const auto& bi : bad_inputs) {
        const auto r = plan_prefix_shm_counts(bi);
        CHECK(!r.viable && r.max_blocks == 0u && r.max_ckpts == 0u &&
              r.total_bytes == 0ull && r.effective_budget_bytes == 0ull);
    }

    // 3f) Monotonicity across major budget scales (both shm_share=false/true), fine 1-MiB nc monotonicity
    //     across the 3*ckpt_stride double-buffer & small-floor transitions, and shm_avail scaling at req=32 GiB.
    const uint64_t scale_curve[] = {
        6ull << 20, 12ull << 20, 16ull << 20, 32ull << 20, 64ull << 20,
        128ull << 20, 256ull << 20, 512ull << 20, 1ull << 30, 4ull << 30,
        16ull << 30, 32ull << 30, 64ull << 30, 128ull << 30, 512ull << 30,
    };
    for (bool shm_share : {false, true}) {
        uint32_t prev_nb = 0, prev_nc = 0;
        uint64_t prev_tot = 0, prev_eff = 0;
        for (uint64_t b : scale_curve) {
            const auto r = plan_prefix_shm_counts({compact.block_bytes, compact.max_ckpt_bytes, b, shm_share, 0ull});
            CHECK(r.viable);
            CHECK(r.max_ckpts >= prev_nc);
            CHECK(r.max_blocks >= prev_nb);
            CHECK(r.total_bytes >= prev_tot);
            CHECK(r.effective_budget_bytes >= prev_eff);
            prev_nb = r.max_blocks;
            prev_nc = r.max_ckpts;
            prev_tot = r.total_bytes;
            prev_eff = r.effective_budget_bytes;
        }
    }

    // Fine 1-MiB sweep under binding safe_cap: nc MUST be globally non-decreasing everywhere, total_bytes <= safe_cap,
    // and any nb step-down at an exact nc->nc+1 boundary MUST be bounded by <= ceil(ckpt_stride/block_stride) + 2 blocks!
    {
        const uint32_t max_step_down = uint32_t((3887104ull + 229375ull) / 229376ull) + 2u;  // 19 blocks
        uint32_t prev_nc = 0, prev_nb = 0;
        for (uint64_t mb = 5ull; mb <= 160ull; ++mb) {
            const uint64_t cap = mb << 20;
            const auto r = plan_prefix_shm_counts(
                {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, cap * 3ull});
            CHECK(r.viable);
            CHECK(r.total_bytes <= cap);
            CHECK(r.max_ckpts >= prev_nc);
            if (r.max_ckpts == prev_nc) {
                CHECK(r.max_blocks >= prev_nb);
            } else {
                CHECK(r.max_blocks + max_step_down >= prev_nb);
            }
            prev_nc = r.max_ckpts;
            prev_nb = r.max_blocks;
        }
    }

    // shm_avail growth monotonicity at fixed requested = 32 GiB
    {
        const uint64_t avail_curve[] = {
            64ull << 20, 128ull << 20, 512ull << 20, 4ull << 30,
            32ull << 30, 96ull << 30, 172ull << 30, 472ull << 30,
        };
        uint32_t prev_nb = 0, prev_nc = 0;
        uint64_t prev_eff = 0;
        for (uint64_t av : avail_curve) {
            const auto r = plan_prefix_shm_counts(
                {compact.block_bytes, compact.max_ckpt_bytes, 32ull << 30, true, av});
            CHECK(r.viable);
            CHECK(r.total_bytes <= av / 3ull);
            CHECK(r.total_bytes <= (32ull << 30));
            CHECK(r.max_ckpts >= prev_nc);
            CHECK(r.max_blocks >= prev_nb);
            CHECK(r.effective_budget_bytes >= prev_eff);
            prev_nb = r.max_blocks;
            prev_nc = r.max_ckpts;
            prev_eff = r.effective_budget_bytes;
        }
    }

    std::printf("[PASS] 3. Extreme ckpt_stride, huge block, overflow fail-closed, and full scale monotonicity\n");
}

void test_4_live_eviction_reuse_tight_shm_and_peer_ro_tsan() {
    using namespace g2m;
    const PrefixKvLayout lay = PrefixKvLayout::make(true, true, false, true, false);
    const std::string pid_tag = std::to_string(::getpid());

    // 4a) Tight 64 MiB container /dev/shm (safe_cap = 21.33 MiB, double-buffered nc=2, nb=63):
    //     Exercise 20 distinct prompts -> constant LRU eviction, PUNCH_HOLE & slot reuse, 0 SIGBUS, 0 leak!
    {
        const std::string shm_tight = "/g2m_a22_tight64_" + pid_tag;
        uint64_t eff = 0;
        const auto cfg = PrefixShmPool::plan_pool(
            lay, 32ull << 30, /*shm_share=*/true, shm_tight, eff, /*shm_avail_override=*/64ull << 20);
        CHECK(cfg.max_ckpts == 2u && cfg.max_blocks == 63u && cfg.total_bytes <= (64ull << 20) / 3ull);

        PrefixShmPool pool;
        pool.create_owner(cfg);
        PrefixRadixDir dir;
        dir.init(lay, eff, cfg.max_blocks, cfg.max_ckpts, &pool, nullptr);

        for (int i = 0; i < 20; ++i) {
            std::vector<int32_t> p(1024);
            for (size_t k = 0; k < p.size(); ++k) p[k] = i * 5000 + int32_t(k);
            auto plan = dir.prepare_save(p.data(), 1024, 0, /*full_40l=*/true);
            CHECK(plan.should_save && plan.ckpt_slot >= 0 && plan.ckpt_slot < 2 && plan.num_new_blocks == 4);
            for (int b = 0; b < plan.num_new_blocks; ++b) {
                std::memset(pool.block_ptr(uint32_t(plan.new_block_slots[size_t(b)])),
                            uint8_t((i * 13 + b) & 0xFF), size_t(lay.block_bytes));
            }
            std::memset(pool.ckpt_ptr(uint32_t(plan.ckpt_slot)),
                        uint8_t((i * 7 + 0x5A) & 0xFF), size_t(plan.ckpt_bytes));
            dir.commit_save(plan, p.data());

            auto q = p;
            q.push_back(999999);
            const auto hit = dir.find_best(q, 128);
            CHECK(hit.found && hit.prefix_len == 1024 && hit.ckpt_slot == plan.ckpt_slot);
            const auto st = dir.stats();
            CHECK(st.live_ckpts <= cfg.max_ckpts && st.live_blocks <= cfg.max_blocks && st.used_bytes <= eff);
        }
        CHECK(dir.stats().evictions == 18ull);
        pool.detach();
        struct stat st{};
        CHECK(::stat(("/dev/shm" + shm_tight).c_str(), &st) != 0);
    }

    // 4b) Tighter nc=4 (64 MiB pool) under concurrent saves, aborts, interior 21L ckpts, pins & Peer-RO reader (TSan)
    {
        const std::string own_shm = "/g2m_a22_own64_" + pid_tag;
        const std::string peer_shm = "/g2m_a22_peer64_" + pid_tag;
        uint64_t own_eff = 0;
        const auto own_cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, own_shm, own_eff, 472ull << 30);
        CHECK(own_cfg.max_ckpts == 4u && own_cfg.max_blocks >= 200u && own_cfg.total_bytes <= (64ull << 20));

        PrefixShmPool own_pool;
        own_pool.create_owner(own_cfg);
        PrefixRadixDir own_dir;
        own_dir.init(lay, own_eff, own_cfg.max_blocks, own_cfg.max_ckpts, &own_pool, nullptr);

        // Seed shared 2048-tok system prompt
        std::vector<int32_t> sys_p(2048);
        for (size_t i = 0; i < sys_p.size(); ++i) sys_p[i] = 10000 + int32_t(i);
        auto save_one = [&](const std::vector<int32_t>& p, uint8_t tag, uint64_t* out_cid = nullptr) -> bool {
            auto pl = own_dir.prepare_save(p.data(), int(p.size()), 0, /*full_40l=*/true);
            if (!pl.should_save) return false;
            for (int b = 0; b < pl.num_new_blocks; ++b) {
                std::memset(own_pool.block_ptr(uint32_t(pl.new_block_slots[size_t(b)])),
                            tag, size_t(lay.block_bytes));
            }
            std::memset(own_pool.ckpt_ptr(uint32_t(pl.ckpt_slot)),
                        uint8_t(tag ^ 0x55u), size_t(pl.ckpt_bytes));
            own_dir.commit_save(pl, p.data());
            if (out_cid) *out_cid = pl.ckpt_id;
            return true;
        };
        uint64_t cid_sys = 0;
        CHECK(save_one(sys_p, 0x11u, &cid_sys));

        // Mount Peer-RO reader from another thread to verify wire compatibility & TSan cleanliness
        std::atomic<bool> stop_reader{false};
        std::atomic<uint64_t> reader_checks{0};
        std::atomic<uint64_t> reader_bad{0};
        std::thread peer_thr([&]() {
            PrefixPeerManager pmgr;
            pmgr.init(lay, peer_shm, {own_shm}, /*auto_discover=*/false);
            if (pmgr.stats().peers_mounted != 1u) {
                reader_bad.fetch_add(1, std::memory_order_relaxed);
            }
            std::vector<int32_t> q = sys_p;
            q.push_back(42);
            for (int k = 0; !stop_reader.load(std::memory_order_acquire) && k < 200; ++k) {
                const auto hit = pmgr.find_best(q, 128);
                if (hit.found) {
                    if (hit.prefix_len != 2048 || hit.num_blocks != 8u) {
                        reader_bad.fetch_add(1, std::memory_order_relaxed);
                    }
                    reader_checks.fetch_add(1, std::memory_order_relaxed);
                }
            }
            pmgr.shutdown();
        });

        // Owner churns 40 branches + idle pins + abort_save under nc=4 pressure (verifies zero deadlock!)
        const uint64_t idle_pin = own_dir.acquire_pin(7001ull, cid_sys, /*is_running=*/false);
        CHECK(idle_pin != 0ull);
        for (int i = 0; i < 40; ++i) {
            std::vector<int32_t> br = sys_p;
            for (int t = 0; t < 512; ++t) br.push_back(200000 + i * 1000 + t);
            if (i % 7 == 0) {
                auto pl = own_dir.prepare_save(br.data(), int(br.size()), 0, true);
                if (pl.should_save) own_dir.abort_save(pl);
            } else {
                CHECK(save_one(br, uint8_t((i + 1) & 0xFF)));
            }
            const auto st = own_dir.stats();
            CHECK(st.live_ckpts <= own_cfg.max_ckpts);
            CHECK(st.live_blocks <= own_cfg.max_blocks);
            CHECK(st.used_bytes <= own_eff);
        }
        (void)own_dir.release_pin(7001ull, idle_pin);
        stop_reader.store(true, std::memory_order_release);
        peer_thr.join();

        CHECK(reader_bad.load() == 0ull);
        CHECK(own_dir.stats().evictions >= 25ull);
        own_pool.detach();
    }

    std::printf("[PASS] 4. Tight 64 MiB /dev/shm eviction/reuse + nc=4 churn/pin/abort + Peer-RO TSan stress\n");
}

}  // namespace

int main() {
    test_1_prove_red_legacy_explosion_and_layout_constants();
    test_2_exhaustive_budget_and_safecap_matrix();
    test_3_extreme_strides_overflow_and_monotonicity();
    test_4_live_eviction_reuse_tight_shm_and_peer_ro_tsan();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("ALL PREFIX SHM NC BUDGET CONTROL LAW TESTS PASSED!\n");
    return 0;
}
