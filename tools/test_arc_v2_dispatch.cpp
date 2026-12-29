// SPDX-License-Identifier: Apache-2.0
// Pure-host L0 unit test for include/g2m/arc_v2_dispatch.hpp (prove-RED then GREEN).
// Covers Level 1 (GRT_ARC1 v2, opcodes 9/10/11) and Level 2A (GRT_ARC1 v3, opcodes 12/13),
// plus an offline state-machine simulator matching tools/arc_asm/op12_13_common.inc
// (128-expert 93%-sparse 28L x 80 = 2,240 dispatches, 512-expert M5, empty rank,
// overflow guard + FIFO-full resume cursor, and strict G2-BUG-55 swtc=1 closure check).
//
// Compile & run standalone (zero SDK / zero HPU):
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Iinclude tools/test_arc_v2_dispatch.cpp -o test_arc_v2_dispatch && ./test_arc_v2_dispatch

#include "g2m/arc_v2_dispatch.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace g2m::arc_v2;

void check_cond(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] test_arc_v2_dispatch:%d: %s\n", line, expr);
    std::abort();
  }
}
#undef assert
#define assert(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void write_le32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v & 0xFFu);
  p[1] = uint8_t((v >> 8) & 0xFFu);
  p[2] = uint8_t((v >> 16) & 0xFFu);
  p[3] = uint8_t((v >> 24) & 0xFFu);
}

std::vector<uint8_t> make_fake_eng_image(bool with_cap, uint32_t ver = kCapVersionV2,
                                         uint32_t flags = kCapRequiredFlagsV2) {
  std::vector<uint8_t> img(0x802Cu + 0x40000u, 0u);
  for (size_t i = 0; i < 4; ++i) write_le32(img.data() + i * 4u, kEngFwUuid[i]);
  write_le32(img.data() + 0x10u, kExpectedSpecsVersion);
  write_le32(img.data() + 0x20u, kExpectedEngHbmOffset);
  if (with_cap) {
    const size_t off = size_t(kExpectedEngHbmOffset) + size_t(kCapHbmOffset);
    std::memcpy(img.data() + off, kCapMagic, sizeof(kCapMagic));
    write_le32(img.data() + off + 8u, ver);
    write_le32(img.data() + off + 12u, flags);
  }
  return img;
}

template <typename Fn>
void expect_throws(const char* label, Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "[FAIL] prove-RED missed expected exception: %s\n", label);
    std::abort();
  }
}

void write_msg_long_pkt(uint8_t* dst, uint32_t val, uint64_t addr, bool swtc = false) {
  write_le32(dst, val);
  const uint32_t ctl = (0x03u << 24) | (1u << 29) | (swtc ? (1u << 30) : 0u) | (1u << 31);
  write_le32(dst + 4u, ctl);
  write_le32(dst + 8u, uint32_t(addr & 0xFFFFFFFFu));
  write_le32(dst + 12u, uint32_t(addr >> 32));
}

void write_nop_pkt(uint8_t* dst, bool swtc = false) {
  write_le32(dst, 0u);
  const uint32_t ctl = (0x0Au << 24) | (1u << 29) | (swtc ? (1u << 30) : 0u) | (1u << 31);
  write_le32(dst + 4u, ctl);
}

// Mirrors tools/arc_asm/op12_13_common.inc state machine:
//   * 16 KiB DCCM pred_cache (0x80003000..0x80006FFF)
//   * 128 x uint16_t sob_exp (0x80007E00)
//   * 16 B resume cursor (0x80007F00)
//   * 8-entry Static-CQ FIFO with explicit consumer drain & FIFO-full yield/resume
//   * G2-BUG-55 80-dispatch stall detector (every engine MUST execute swtc=1 per dispatch)
struct OfflineEngineSim {
  uint8_t eng_id = 0u;
  uint64_t recipe_base[8]{};
  std::vector<uint8_t> hbm_win;      // 256 MiB logical model (sparse backing sized per test)
  std::array<uint8_t, 64u * 256u> pred_cache{};
  std::array<uint16_t, 128u> sob_exp{};
  MoeDispatchCursorLayout cursor{};
  struct CqEntry {
    uint32_t ptr_lo = 0u;
    uint32_t size = 0u;
  };
  std::array<CqEntry, 8u> cq{};
  uint32_t cq_pi = 0u;
  uint32_t cq_ci = 0u;
  std::vector<CqEntry> executed_log;
  uint32_t epochs_without_swtc = 0u;
  bool current_epoch_saw_swtc = false;
  uint32_t total_epochs = 0u;
  uint32_t fifo_full_yields = 0u;
  uint32_t overflow_triggers = 0u;

  void exec_load_pred_hbm(const EngArcCmdLoadPredHbm& cmd) {
    const uint8_t cpu_idx = uint8_t((cmd.word0 >> 8) & 0xFFu);
    if (cpu_idx != eng_id && cpu_idx != 0xFEu) return;
    const uint32_t num_bytes = (((cmd.word0 >> 16) & 0x3Fu) + 1u) << 8;
    const uint32_t dst_off = ((cmd.word0 >> 22) & 0x3Fu) << 8;
    assert(dst_off + num_bytes <= pred_cache.size());
    assert((cmd.hbm_byte_off & 255u) == 0u);
    const bool use_r5 = ((cmd.word0 >> 6) & 1u) != 0u;
    const uint8_t addr_idx = uint8_t((cmd.word0 >> 28) & 0x7u);
    uint64_t src_off = 0u;
    if (use_r5) {
      assert(uint64_t(cmd.hbm_byte_off) + num_bytes <= kArcHbmWinBytes);
      src_off = cmd.hbm_byte_off;
    } else {
      const uint64_t eff = recipe_base[addr_idx] + cmd.hbm_byte_off;
      const uint64_t win_off = eff & 0x0FFFFFFFull;
      assert(win_off + num_bytes <= kArcHbmWinBytes);
      src_off = eff - recipe_base[4];
    }
    assert(src_off + num_bytes <= hbm_win.size());
    if ((cmd.word0 >> 5) & 1u) sob_exp.fill(0u);
    std::memcpy(pred_cache.data() + dst_off, hbm_win.data() + src_off, num_bytes);
  }

  // Returns true when completed (r12 += 12), false when yielded on FIFO full (retry).
  bool step_moe_dispatch(const EngArcCmdMoeDispatch& cmd) {
    const uint8_t cpu_idx = uint8_t((cmd.word0 >> 10) & 0xFFu);
    if (cpu_idx != eng_id && cpu_idx != 0xFEu) return true;
    const uint32_t mode = (cmd.word0 >> 5) & 0x3u;
    if (mode == 3u) return true;  // fail-closed reject

    const uint32_t e_count = ((cmd.word0 >> 18) & 0x1FFu) + 1u;
    const uint32_t num_tiers = ((cmd.word0 >> 7) & 0x7u) + 1u;
    const uint32_t pred_base = ((cmd.word2 >> 24) & 0xFFu) << 8;
    assert(pred_base + sizeof(MoePredHeader) + e_count * 2u <= pred_cache.size());

    const uint8_t addr_idx = uint8_t((cmd.word0 >> 27) & 0x7u);
    const uint32_t table_abs_lo = uint32_t(recipe_base[addr_idx]) + cmd.table_off;
    const uint32_t stride = ((cmd.word0 >> 30) & 1u) ? 256u : 128u;
    const bool has_sob_inc = ((cmd.word0 >> 31) & 1u) != 0u;
    const uint32_t m_cap = cmd.word2 & 0xFFFu;
    const uint32_t sob_slot = (cmd.word2 >> 12) & 0x7Fu;
    const uint32_t sob_inc = (cmd.word2 >> 19) & 0x1Fu;

    MoePredHeader hdr{};
    std::memcpy(&hdr, pred_cache.data() + pred_base, sizeof(hdr));
    const auto read_cnt = [&](uint32_t e) -> uint16_t {
      uint16_t v = 0u;
      std::memcpy(&v, pred_cache.data() + pred_base + sizeof(hdr) + e * 2u, 2u);
      return v;
    };

    auto try_push_overflow = [&]() -> bool {
      if (hdr.overflow_bytes == 0u || hdr.overflow_bytes > 8191u) {
        cursor.last_overflow_fired = 1u;
        cursor.cursor_e = 0u;
        cursor.active_flag = 0u;
        return true;
      }
      if (((cq_pi - cq_ci) & 0xFu) == 8u) {
        cursor.active_flag = 2u;
        ++fifo_full_yields;
        return false;
      }
      cq[cq_pi & 7u] = {table_abs_lo + hdr.overflow_off, hdr.overflow_bytes};
      cq_pi = (cq_pi + 1u) & 0xFu;
      if (has_sob_inc) sob_exp[sob_slot] = uint16_t(sob_exp[sob_slot] + hdr.overflow_credits);
      cursor.dispatched_cnt = 1u;
      cursor.last_overflow_fired = 1u;
      cursor.cursor_e = 0u;
      cursor.active_flag = 0u;
      ++overflow_triggers;
      return true;
    };

    uint32_t start_e = 0u;
    if (cursor.active_flag == 1u) {
      start_e = cursor.cursor_e;
    } else if (cursor.active_flag == 2u) {
      return try_push_overflow();
    } else {
      cursor.cursor_e = 0u;
      cursor.dispatched_cnt = 0u;
      cursor.last_overflow_fired = 0u;
      if (mode == 2u) {
        for (uint32_t e = 0; e < e_count; ++e) {
          if (read_cnt(e) > m_cap) return try_push_overflow();
        }
      }
    }

    for (uint32_t e = start_e; e < e_count; ++e) {
      const uint16_t c = read_cnt(e);
      if (c == 0u) continue;
      uint32_t tier = num_tiers - 1u;
      for (uint32_t t = 0; t + 1u < num_tiers; ++t) {
        if (c <= hdr.tier_max[t]) {
          tier = t;
          break;
        }
      }
      if (hdr.desc_bytes == 0u || hdr.desc_bytes > stride) continue;
      if (((cq_pi - cq_ci) & 0xFu) == 8u) {
        cursor.cursor_e = e;
        cursor.active_flag = 1u;
        ++fifo_full_yields;
        return false;
      }
      const uint32_t ptr_lo = table_abs_lo + (e * num_tiers + tier) * stride;
      cq[cq_pi & 7u] = {ptr_lo, hdr.desc_bytes};
      cq_pi = (cq_pi + 1u) & 0xFu;
      ++cursor.dispatched_cnt;
      if (has_sob_inc) sob_exp[sob_slot] = uint16_t(sob_exp[sob_slot] + sob_inc);
    }
    cursor.cursor_e = 0u;
    cursor.active_flag = 0u;
    return true;
  }

  void drain_cq_entries(uint32_t max_n) {
    uint32_t n = 0u;
    while (cq_ci != cq_pi && n < max_n) {
      executed_log.push_back(cq[cq_ci & 7u]);
      cq_ci = (cq_ci + 1u) & 0xFu;
      ++n;
    }
  }

  void end_epoch(bool emit_swtc) {
    current_epoch_saw_swtc = emit_swtc;
    if (!current_epoch_saw_swtc) {
      ++epochs_without_swtc;
      if (epochs_without_swtc >= 80u) {
        throw std::runtime_error("G2-BUG-55 deadlock simulated at 80th dispatch without swtc=1");
      }
    } else {
      epochs_without_swtc = 0u;
    }
    ++total_epochs;
  }
};

void run_offline_moe_sim_suite() {
  constexpr uint16_t kE = 128u;
  constexpr uint8_t kTiers = 6u;
  constexpr uint16_t kTierMax[kTiers] = {8u, 16u, 32u, 64u, 128u, 256u};
  constexpr uint32_t kStride = 128u;
  constexpr uint32_t kDescBytes = 24u;  // MSG_LONG(16) + NOP(8, swtc=0)
  constexpr uint32_t kPredOff = 0u;
  constexpr uint32_t kTableOff = 4096u;
  constexpr uint32_t kOvOff = kE * kTiers * kStride;
  constexpr uint64_t kRecipeBase4 = 0x1000000050000000ull;

  OfflineEngineSim sim{};
  sim.recipe_base[4] = kRecipeBase4;
  sim.hbm_win.assign(kTableOff + kOvOff + 256u, 0u);

  // Populate clean read-only (e x tier) table (swtc=0 everywhere) + overflow desc.
  for (uint32_t e = 0; e < kE; ++e) {
    for (uint32_t t = 0; t < kTiers; ++t) {
      uint8_t* p = sim.hbm_win.data() + kTableOff + (e * kTiers + t) * kStride;
      write_msg_long_pkt(p, (e << 8) | t, 0x1000007FF8000000ull, /*swtc=*/false);
      write_nop_pkt(p + 16u, /*swtc=*/false);
    }
  }
  uint8_t* ovp = sim.hbm_win.data() + kTableOff + kOvOff;
  write_msg_long_pkt(ovp, 0xDEAD0001u, 0x1000007FF8000000ull, /*swtc=*/false);
  write_nop_pkt(ovp + 16u, /*swtc=*/false);

  // Prove-RED: injecting swtc=1 into any entry MUST be rejected by validate_moe_desc_table_no_swtc.
  validate_moe_desc_table_no_swtc(sim.hbm_win.data() + kTableOff, kOvOff, kE, kTiers, kDescBytes, false);
  {
    std::vector<uint8_t> bad_tbl(sim.hbm_win.begin() + kTableOff, sim.hbm_win.begin() + kTableOff + kOvOff);
    write_nop_pkt(bad_tbl.data() + (17u * kTiers + 3u) * kStride + 16u, /*swtc=*/true);
    expect_throws("G2-BUG-55 mid-stream swtc=1 in table", [&]() {
      validate_moe_desc_table_no_swtc(bad_tbl.data(), bad_tbl.size(), kE, kTiers, kDescBytes, false);
    });
    // Also prove a MSG_LONG payload word with bit 30 set does NOT false-positive (exact packet walker).
    std::vector<uint8_t> tricky_tbl(sim.hbm_win.begin() + kTableOff, sim.hbm_win.begin() + kTableOff + kOvOff);
    write_msg_long_pkt(tricky_tbl.data(), 0x40000000u, 0x4000000040000000ull, /*swtc=*/false);
    validate_moe_desc_table_no_swtc(tricky_tbl.data(), tricky_tbl.size(), kE, kTiers, kDescBytes, false);
  }

  // 1. 128-expert, ~93%-sparse (avg ~9 active experts/layer), 28L x 80 steps = 2,240 dispatches.
  const MoePredHeader hdr = build_moe_pred_header(kTierMax, kTiers, kDescBytes, false,
                                                  kOvOff, kDescBytes, /*overflow_credits=*/48u);
  const auto lp12 = encode_load_pred_hbm(0u, 2u, 0u, kPredOff, 4u, false, false, true);
  const auto md13 = encode_moe_dispatch(0u, MoeDispatchMode::OverflowGuard, kTiers, kE,
                                        kTableOff, 256u, 3u, 1u, 4u, false, true, 0u, false);
  uint32_t lcg = 0x12345678u;
  auto next_u32 = [&]() { lcg = lcg * 1664525u + 1013904223u; return lcg; };

  uint64_t total_jobs_expected = 0u;
  uint64_t total_empty_epochs = 0u;
  for (uint32_t disp = 0; disp < 2240u; ++disp) {
    std::memset(sim.hbm_win.data() + kPredOff, 0, 512u);
    std::memcpy(sim.hbm_win.data() + kPredOff, &hdr, sizeof(hdr));
    uint32_t exp_jobs = 0u;
    uint32_t exp_sob = 0u;
    bool force_empty = (disp % 17u == 0u);
    bool force_ov = (disp % 41u == 0u);
    bool force_dense_fifo = (disp % 29u == 0u);  // >8 active => exercises FIFO-full yield & resume!
    std::vector<uint32_t> expected_ptrs;
    for (uint32_t e = 0; e < kE; ++e) {
      uint16_t cnt = 0u;
      if (force_ov && e == 73u) {
        cnt = 300u;
      } else if (!force_empty && force_dense_fifo && e < 24u) {
        cnt = uint16_t(1u + (e % 200u));
      } else if (!force_empty && (next_u32() % 100u) < 7u) {  // ~93% sparse!
        cnt = uint16_t(1u + (next_u32() % 256u));
      }
      std::memcpy(sim.hbm_win.data() + kPredOff + sizeof(hdr) + e * 2u, &cnt, 2u);
    }
    if (force_ov) {
      expected_ptrs.push_back(uint32_t(kRecipeBase4) + kTableOff + kOvOff);
      exp_sob = 48u;
      exp_jobs = 1u;
    } else {
      for (uint32_t e = 0; e < kE; ++e) {
        uint16_t cnt = 0u;
        std::memcpy(&cnt, sim.hbm_win.data() + kPredOff + sizeof(hdr) + e * 2u, 2u);
        if (cnt == 0u) continue;
        uint32_t tier = kTiers - 1u;
        for (uint32_t t = 0; t + 1u < kTiers; ++t) {
          if (cnt <= kTierMax[t]) { tier = t; break; }
        }
        expected_ptrs.push_back(uint32_t(kRecipeBase4) + kTableOff + (e * kTiers + tier) * kStride);
        ++exp_sob;
        ++exp_jobs;
      }
    }
    if (exp_jobs == 0u) ++total_empty_epochs;
    sim.executed_log.clear();
    sim.exec_load_pred_hbm(lp12);
    // Simulate FIFO backpressure: drain 3 entries per retry tick until opcode completes.
    int guard_ticks = 0;
    while (!sim.step_moe_dispatch(md13)) {
      sim.drain_cq_entries(3u);
      assert(++guard_ticks < 256);
    }
    sim.drain_cq_entries(16u);
    sim.end_epoch(/*emit_swtc=*/true);

    assert(sim.cursor.active_flag == 0u && sim.cursor.cursor_e == 0u);
    assert(sim.sob_exp[3] == exp_sob);
    assert(sim.executed_log.size() == exp_jobs);
    for (size_t i = 0; i < expected_ptrs.size(); ++i) {
      assert(sim.executed_log[i].ptr_lo == expected_ptrs[i]);
      assert(sim.executed_log[i].size == kDescBytes);
    }
    total_jobs_expected += exp_jobs;
  }
  assert(sim.total_epochs == 2240u);
  assert(sim.fifo_full_yields > 0u);
  assert(sim.overflow_triggers > 0u);
  assert(total_empty_epochs > 0u);

  // 2. Prove-RED on G2-BUG-55: omitting swtc=1 MUST trip the 80-dispatch stall detector!
  OfflineEngineSim bad_sim{};
  expect_throws("G2-BUG-55 stall without swtc=1", [&]() {
    for (int i = 0; i < 81; ++i) bad_sim.end_epoch(/*emit_swtc=*/false);
  });

  // 3. Prove-RED on overflow retry cursor (active_flag == 2) when FIFO is full!
  sim.cq_pi = 8u;
  sim.cq_ci = 0u;
  std::memset(sim.hbm_win.data() + kPredOff, 0, 512u);
  std::memcpy(sim.hbm_win.data() + kPredOff, &hdr, sizeof(hdr));
  const uint16_t ov_cnt = 400u;
  std::memcpy(sim.hbm_win.data() + kPredOff + sizeof(hdr) + 10u * 2u, &ov_cnt, 2u);
  sim.exec_load_pred_hbm(lp12);
  sim.executed_log.clear();
  assert(!sim.step_moe_dispatch(md13));
  assert(sim.cursor.active_flag == 2u);
  sim.drain_cq_entries(8u);
  sim.executed_log.clear();
  assert(sim.step_moe_dispatch(md13));
  assert(sim.cursor.active_flag == 0u && sim.cursor.last_overflow_fired == 1u);
  assert(sim.sob_exp[3] == 48u);

  // 4. Mistral 5 512-expert TP4 (8 tiers, 1,088 B pred table = 5 lines in DCCM) simulation!
  constexpr uint16_t kM5E = 512u;
  constexpr uint8_t kM5Tiers = 8u;
  constexpr uint16_t kM5TierMax[kM5Tiers] = {4u, 8u, 16u, 32u, 64u, 96u, 128u, 256u};
  const MoePredHeader m5_hdr = build_moe_pred_header(kM5TierMax, kM5Tiers, 16u, false);
  const auto m5_lp = encode_load_pred_hbm(0u, 5u, 0u, 0u, 4u, /*use_region5=*/true, false, true);
  const auto m5_md = encode_moe_dispatch(0u, MoeDispatchMode::W13All, kM5Tiers, kM5E,
                                         4096u, 256u, 5u, 2u, 4u, false, true, 0u, false);
  sim.hbm_win.assign(4096u + size_t(kM5E) * kM5Tiers * 128u, 0u);
  std::memcpy(sim.hbm_win.data(), &m5_hdr, sizeof(m5_hdr));
  uint32_t m5_active = 0u;
  for (uint32_t e = 0; e < kM5E; ++e) {
    const uint16_t c = (e % 16u == 0u) ? uint16_t(1u + (e % 256u)) : 0u;
    std::memcpy(sim.hbm_win.data() + sizeof(m5_hdr) + e * 2u, &c, 2u);
    if (c > 0u) ++m5_active;
  }
  sim.cq_pi = 0u;
  sim.cq_ci = 0u;
  sim.executed_log.clear();
  sim.exec_load_pred_hbm(m5_lp);
  int m5_ticks = 0;
  while (!sim.step_moe_dispatch(m5_md)) {
    sim.drain_cq_entries(4u);
    assert(++m5_ticks < 64);
  }
  sim.drain_cq_entries(16u);
  assert(sim.executed_log.size() == m5_active);
  assert(sim.sob_exp[5] == m5_active * 2u);

  std::printf("[PASS] offline MoE sim: 2240 dispatches (128E ~93%% sparse), jobs=%llu, empty=%llu, yields=%u, ov=%u, M5-512E=%u active.\n",
              static_cast<unsigned long long>(total_jobs_expected),
              static_cast<unsigned long long>(total_empty_epochs),
              sim.fifo_full_yields, sim.overflow_triggers, m5_active);
}

}  // namespace

int main() {
  // 1. Capability parsing: stock, valid v2, valid v3, corrupt version, missing flags, truncated.
  auto stock_img = make_fake_eng_image(false);
  auto cap_stock = parse_arc_v2_cap_image(stock_img.data(), stock_img.size());
  assert(!cap_stock.valid && !cap_stock.v3_valid && cap_stock.status == ArcCapStatus::StockFirmware);

  auto v2_img = make_fake_eng_image(true, kCapVersionV2, kCapRequiredFlagsV2);
  auto cap_v2 = parse_arc_v2_cap_image(v2_img.data(), v2_img.size());
  assert(cap_v2.valid && !cap_v2.v3_valid && cap_v2.status == ArcCapStatus::ValidV2);

  auto v3_img = make_fake_eng_image(true, kCapVersionV3, kCapRequiredFlagsV3);
  auto cap_v3 = parse_arc_v2_cap_image(v3_img.data(), v3_img.size());
  assert(cap_v3.valid && cap_v3.v3_valid && cap_v3.status == ArcCapStatus::ValidV3);

  auto v3_half = make_fake_eng_image(true, kCapVersionV3, kCapRequiredFlagsV2);
  assert(parse_arc_v2_cap_image(v3_half.data(), v3_half.size()).status ==
         ArcCapStatus::MissingRequiredFlags);

  auto bad_ver = make_fake_eng_image(true, 1u, kCapRequiredFlagsV2);
  assert(parse_arc_v2_cap_image(bad_ver.data(), bad_ver.size()).status ==
         ArcCapStatus::CorruptMagicOrVersion);

  auto bad_flags = make_fake_eng_image(true, kCapVersionV2, 0x3u);
  assert(parse_arc_v2_cap_image(bad_flags.data(), bad_flags.size()).status ==
         ArcCapStatus::MissingRequiredFlags);

  assert(parse_arc_v2_cap_image(nullptr, 0u).status == ArcCapStatus::TruncatedImage);

  // 2. Hybrid policy truth table & resource collision guards (prove-RED).
  ArcV2Policy pol{};
  SegmentShape sparse{0.80, 16u, 4u, 0u};
  SegmentShape dense_skip{0.05, 8u, 4u, 0u};
  SegmentShape dense_waits{0.80, 512u, 4u, 0u};
  SegmentShape overflow_lines{0.80, 8u, 65u, 0u};
  SegmentShape unsafe_sram{0.80, 8u, 2u, uint32_t(kDefaultDataSramUsable2p5M - 256u)};

  assert(select_dispatch_mode(pol, cap_v2, cap_v2, sparse).mode == DispatchMode::StockQman);
  pol.opt_in_enabled = true;
  assert(select_dispatch_mode(pol, cap_stock, cap_v2, sparse).reason ==
         RouteReason::CapabilityUnavailable);
  assert(select_dispatch_mode(pol, cap_v2, cap_v2, dense_skip).reason ==
         RouteReason::DenseSkipRatioGuard);
  assert(select_dispatch_mode(pol, cap_v2, cap_v2, dense_waits).reason ==
         RouteReason::DenseActiveWaitGuard);
  assert(select_dispatch_mode(pol, cap_v2, cap_v2, overflow_lines).reason ==
         RouteReason::PredLinesOverflow);
  assert(select_dispatch_mode(pol, cap_v2, cap_v2, unsafe_sram).reason ==
         RouteReason::SramRangeUnsafe);

  auto ok = select_dispatch_mode(pol, cap_v2, cap_v2, sparse);
  assert(ok.mode == DispatchMode::ArcV2CondDispatch &&
         ok.reason == RouteReason::SparseArcV2Eligible);
  // v3 image remains 100% backward-compatible with Level 1 v2 routing.
  assert(select_dispatch_mode(pol, cap_v3, cap_v3, sparse).mode == DispatchMode::ArcV2CondDispatch);

  // Level 2 MoE dispatch router truth table.
  MoeSegmentShape mshape{0.93, 8u, 128u, 6u, 0u, 2u, true, true};
  ArcV2Policy pol_off{};
  assert(select_moe_dispatch_mode(pol_off, cap_v3, cap_v3, mshape).mode == DispatchMode::StockQman);
  assert(select_moe_dispatch_mode(pol, cap_v2, cap_v3, mshape).reason ==
         RouteReason::V3CapabilityUnavailable);
  MoeSegmentShape m_dense = mshape; m_dense.expected_skip_ratio = 0.05;
  assert(select_moe_dispatch_mode(pol, cap_v3, cap_v3, m_dense).reason ==
         RouteReason::DenseSkipRatioGuard);
  MoeSegmentShape m_swtc_bad = mshape; m_swtc_bad.epoch_swtc_closed = false;
  assert(select_moe_dispatch_mode(pol, cap_v3, cap_v3, m_swtc_bad).reason ==
         RouteReason::MoeGeometryInvalid);
  MoeSegmentShape m_hbm_bad = mshape; m_hbm_bad.pred_hbm_byte_off = kArcHbmWinBytes - 256u;
  assert(select_moe_dispatch_mode(pol, cap_v3, cap_v3, m_hbm_bad).reason ==
         RouteReason::HbmWindowUnsafe);
  auto m_ok = select_moe_dispatch_mode(pol, cap_v3, cap_v3, mshape);
  assert(m_ok.mode == DispatchMode::ArcV3MoeDispatch &&
         m_ok.reason == RouteReason::SparseArcV3MoeEligible);

  ArcV2Telemetry tel{};
  tel.record(ok);
  tel.record(m_ok);
  tel.record(select_dispatch_mode(pol, cap_v2, cap_v2, dense_waits));
  tel.record(select_dispatch_mode(pol, cap_stock, cap_v2, sparse));
  tel.record(select_moe_dispatch_mode(pol, cap_v2, cap_v2, mshape));
  assert(tel.arc_v2_segments.load() == 1u);
  assert(tel.arc_v3_moe_segments.load() == 1u);
  assert(tel.stock_qman_segments.load() == 3u);
  assert(tel.dense_guard_fallbacks.load() == 1u);
  assert(tel.cap_rejects.load() == 2u);

  for (uint32_t f : {59u, 60u, 61u, 62u, 63u}) {
    expect_throws("reserved fence", [&]() { validate_arc_v2_resources(f, 57u, 4u); });
  }
  for (uint32_t rb : {5u, 6u, 7u}) {
    expect_throws("reserved recipe_base", [&]() { validate_arc_v2_resources(58u, 57u, rb); });
  }

  // 3. Wire-format encoding (opcodes 9/10/11/12/13) & 256B chunk packing guard.
  auto cd = encode_cond_desc(3u, 256u, 4u, 0x1234u, 63u, 7u, 12u, true, false, true);
  assert(cd.cmd_type == kEcbCmdCondDesc && cd.yield == 1u && cd.has_sob_inc == 1u);
  auto ws = encode_wait_sob_exp(15u, sob_mmio_to_arc_lbu(kGaudi2CfgBase + 0x4500000ull),
                                12u, false, true, true);
  assert((ws.word0 & 0xFu) == kEcbCmdWaitSob && ws.sob_lbu_addr == 0xFC500000u);
  expect_throws("WAIT_SOB rejects wrong CFG-subtracted LBU 0xF4500000", [&]() {
    (void)encode_wait_sob_exp(15u, 0xF4500000u, 12u, false, true, true);
  });
  expect_throws("sob_mmio_to_arc_lbu rejects address above 128 MiB CFG", [&]() {
    (void)sob_mmio_to_arc_lbu(kGaudi2CfgBase + 0x08000000ull);
  });
  auto lp = encode_load_pred(0u, 64u, 0u, 0u, kDefaultDataSramUsable2p5M, false, true);
  assert((lp.word0 & 0xFu) == kEcbCmdLoadPred && lp.sram_byte_off == 0u);
  expect_throws("unaligned LOAD_PRED", [&]() {
    (void)encode_load_pred(0u, 1u, 0u, 128u, kDefaultDataSramUsable2p5M, false, false);
  });
  expect_throws("LOAD_PRED overflows SRAM code pool", [&]() {
    (void)encode_load_pred(0u, 2u, 0u, uint32_t(kDefaultDataSramUsable2p5M - 256u),
                           kDefaultDataSramUsable2p5M, false, false);
  });

  // OPCODE 12 encoding + prove-RED.
  auto lp12 = encode_load_pred_hbm(0xFEu, 5u, 0u, 0x1000u, 4u, true, false, true);
  assert((lp12.word0 & 0xFu) == kEcbCmdLoadPredHbm);
  assert(((lp12.word0 >> 6) & 1u) == 1u);
  assert(((lp12.word0 >> 8) & 0xFFu) == 0xFEu);
  assert(((lp12.word0 >> 16) & 0x3Fu) == 4u);
  assert(((lp12.word0 >> 28) & 0x7u) == 4u);
  assert(lp12.hbm_byte_off == 0x1000u);
  expect_throws("OP12 unaligned hbm_byte_off", [&]() {
    (void)encode_load_pred_hbm(0u, 1u, 0u, 128u);
  });
  expect_throws("OP12 256 MiB wrap", [&]() {
    (void)encode_load_pred_hbm(0u, 2u, 0u, kArcHbmWinBytes - 256u);
  });
  expect_throws("OP12 reserved recipe_base 5", [&]() {
    (void)encode_load_pred_hbm(0u, 1u, 0u, 0u, 5u);
  });
  expect_throws("OP12 DCCM pred_cache overflow", [&]() {
    (void)encode_load_pred_hbm(0u, 2u, 63u, 0u);
  });

  // OPCODE 13 encoding + prove-RED.
  auto md13 = encode_moe_dispatch(2u, MoeDispatchMode::OverflowGuard, 8u, 512u,
                                  0x2000u, 256u, 11u, 3u, 4u, true, true, 0u, false);
  assert((md13.word0 & 0xFu) == kEcbCmdMoeDispatch);
  assert(((md13.word0 >> 5) & 0x3u) == 2u);
  assert(((md13.word0 >> 7) & 0x7u) == 7u);
  assert(((md13.word0 >> 10) & 0xFFu) == 2u);
  assert(((md13.word0 >> 18) & 0x1FFu) == 511u);
  assert(((md13.word0 >> 27) & 0x7u) == 4u);
  assert(((md13.word0 >> 30) & 1u) == 1u);
  assert(((md13.word0 >> 31) & 1u) == 1u);
  assert(md13.table_off == 0x2000u);
  assert((md13.word2 & 0xFFFu) == 256u && ((md13.word2 >> 12) & 0x7Fu) == 11u &&
         ((md13.word2 >> 19) & 0x1Fu) == 3u);
  expect_throws("OP13 e_count=0", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 6u, 0u, 0u, 64u, 0u, 1u);
  });
  expect_throws("OP13 e_count=513", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 6u, 513u, 0u, 64u, 0u, 1u);
  });
  expect_throws("OP13 num_tiers=9", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 9u, 128u, 0u, 64u, 0u, 1u);
  });
  expect_throws("OP13 mode=3 reserved", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::ReservedReject, 6u, 128u, 0u, 64u, 0u, 1u);
  });
  expect_throws("OP13 unaligned table_off", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 6u, 128u, 32u, 64u, 0u, 1u);
  });
  expect_throws("OP13 pred table DCCM overflow", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 6u, 512u, 0u, 64u, 0u, 1u, 4u, false, true, 60u);
  });
  expect_throws("OP13 reserved recipe_base 6", [&]() {
    (void)encode_moe_dispatch(0u, MoeDispatchMode::W13All, 6u, 128u, 0u, 64u, 0u, 1u, 6u);
  });
  expect_throws("non-monotonic tier_max", [&]() {
    const uint16_t bad_t[3] = {8u, 32u, 16u};
    (void)build_moe_pred_header(bad_t, 3u, 64u, false);
  });
  expect_throws("desc_bytes > entry stride", [&]() {
    const uint16_t ok_t[2] = {8u, 16u};
    (void)build_moe_pred_header(ok_t, 2u, 136u, false);
  });
  expect_throws("G2-BUG-55 open epoch rejected", [&]() {
    validate_epoch_swtc_closed(4u, {true, true, true, true}, {true, true, false, true});
  });

  // Pack mixed opcodes 12 + 13 + 9 + 10 into 256 B chunks.
  ArcEcbChunkPacker packer;
  packer.append(lp);
  packer.append(lp12);
  packer.append(md13);
  for (int i = 0; i < 24; ++i) {
    packer.append(cd);
  }
  packer.append(ws);
  auto packed = packer.finalize(true);
  assert(packed.size() >= kArcPrefetchMinBytes && (packed.size() & 255u) == 0u);
  uint32_t hdr0 = read_le32(packed.data());
  assert((hdr0 & 0xFu) == kEcbCmdListSize && (hdr0 >> 8) == uint32_t(packed.size()));

  // 4. Offline state-machine simulation suite.
  run_offline_moe_sim_suite();

  std::printf("[PASS] test_arc_v2_dispatch passed (v2+v3+OP12/13+sim, packed=%zu B).\n",
              packed.size());
  return 0;
}