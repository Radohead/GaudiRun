// SPDX-License-Identifier: Apache-2.0
// Pure-host Engine ARC V2 capability probe, hybrid Stock-QMAN / ARC-V2 dispatch
// router, resource-collision guards, and 256B-aligned ECB chunk encoder.
//
// Zero SCAL, Synapse, or RDMA header dependencies so every invariant can be
// exhaustively verified in pure-CPU L0 tests.
//
// Key design rules:
//   * Stock QMAN remains the unconditional default path (opt-in only).
//   * Dense segments (low skip ratio or high active WAIT_SOB count) are routed
//     back to Stock QMAN hardware fences to avoid the known +179 us polling tax.
//   * SynapseAI 1.24.x uses ECB_CMD_STATIC_DESC_V2 = 5 (older headers used 4);
//     custom opcodes 9/10/11 remain orthogonal to both.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m::arc_v2 {

inline constexpr char kCapMagic[8] = {'G', 'R', 'T', '_', 'A', 'R', 'C', '1'};
inline constexpr uint32_t kCapVersionV2 = 2u;
inline constexpr uint32_t kCapVersionV3 = 3u;
inline constexpr uint32_t kCapFlagCondDesc = 1u << 0;
inline constexpr uint32_t kCapFlagWaitSob = 1u << 1;
inline constexpr uint32_t kCapFlagLoadPred = 1u << 2;
inline constexpr uint32_t kCapFlagLoadPredHbm = 1u << 3;
inline constexpr uint32_t kCapFlagMoeDispatch = 1u << 4;
inline constexpr uint32_t kCapRequiredFlagsV2 =
    kCapFlagCondDesc | kCapFlagWaitSob | kCapFlagLoadPred;
inline constexpr uint32_t kCapRequiredFlagsV3 =
    kCapRequiredFlagsV2 | kCapFlagLoadPredHbm | kCapFlagMoeDispatch;
inline constexpr uint32_t kCapHbmOffset = 0x5FF0u;
inline constexpr uint32_t kCapV3RedirVma = 0x40006018u;
inline constexpr uint32_t kCapV3ExtVma = 0x40006400u;
inline constexpr uint32_t kExpectedEngHbmOffset = 0x802Cu;
inline constexpr uint32_t kExpectedSpecsVersion = 0x1Au;
inline constexpr uint32_t kEngFwUuid[4] = {
    0x8535BF20u, 0x8E5640A3u, 0xA4EAA098u, 0x2C1B6DF2u,
};

// SynapseAI 1.24.x Engine ARC ECB opcodes (verified against stock firmware).
// Note: older open-source headers enumerated STATIC_DESC_V2 = 4 (without SCHED_DMA_V2).
inline constexpr uint8_t kEcbCmdListSize = 0u;
inline constexpr uint8_t kEcbCmdNop = 1u;
inline constexpr uint8_t kSynapse124StaticDescV2 = 5u;
inline constexpr uint8_t kEcbCmdCondDesc = 9u;
inline constexpr uint8_t kEcbCmdWaitSob = 10u;
inline constexpr uint8_t kEcbCmdLoadPred = 11u;
inline constexpr uint8_t kEcbCmdLoadPredHbm = 12u;
inline constexpr uint8_t kEcbCmdMoeDispatch = 13u;

inline constexpr uint32_t kArcHbmWinBytes = 0x10000000u;  // 256 MiB ARC_REGION5/6 window
inline constexpr uint32_t kArcMaxMoeExperts = 512u;       // Covers DSV4.1 (48/96/128/384) & M5 (512)
inline constexpr uint32_t kArcMaxMoeTiers = 8u;
inline constexpr uint32_t kArcMaxMoeSobInc = 31u;
inline constexpr uint32_t kArcMoeCursorDccm = 0x80007F00u;
inline constexpr uint32_t kArcMoeSaveRegsDccm = 0x80007F10u;
inline constexpr uint32_t kArcPredCacheDccm = 0x80003000u;
inline constexpr uint32_t kArcSobExpDccm = 0x80007E00u;

inline constexpr uint32_t kArcMaxPredLines = 64u;     // 64 * 256 B = 16 KiB DCCM pred_cache
inline constexpr uint32_t kArcPredLineBytes = 256u;
inline constexpr uint16_t kArcPredAlways = 0x0FFFu;
inline constexpr uint32_t kArcMaxSobSlots = 128u;
inline constexpr uint32_t kArcMaxSobInc = 8191u;
inline constexpr size_t kArcMaxEngineEcbBytes = 128u * 1024u;
inline constexpr size_t kArcPrefetchMinBytes = 512u;
inline constexpr uint64_t kGaudi2CfgBase = 0x1000007FF8000000ull;
inline constexpr uint64_t kGaudi2LbuWindowBase = 0x1000007FF0000000ull;  // ARC_REGION15_LBU (0xF000_0000)
inline constexpr uint64_t kGaudi2CfgSize = 0x08000000ull;                // 128 MiB CFG [0xF800_0000..0xFFFF_FFFF]

// Coexistence guard constants aligned with mme_attention0/1 and C4 W6.5-PF Lane 1.
inline constexpr uint32_t kFenceReservedC4Lane1 = 59u;
inline constexpr uint32_t kFenceReservedCommTpcWait = 60u;
inline constexpr uint32_t kFenceReservedCommTpcDone = 61u;
inline constexpr uint32_t kFenceReservedHclWait0 = 62u;
inline constexpr uint32_t kFenceReservedChain = 63u;
inline constexpr uint32_t kRecipeBaseReservedMmeAttn1 = 5u;
inline constexpr uint32_t kRecipeBaseReservedMmeAttn0 = 6u;
inline constexpr uint32_t kRecipeBaseReservedTpcNop = 7u;

inline constexpr uint64_t kDefaultDataSramUsable2p5M =
    (48ull << 20) - 2048ull - (2560ull << 10);  // 47,708,160 B (45.4980 MiB)

enum class ArcCapStatus : uint8_t {
  ValidV2 = 0,
  ValidV3,
  TruncatedImage,
  BadUuidOrSpecs,
  UnexpectedHbmOffset,
  StockFirmware,  // zeroed capability slot (expected on unmodified SynapseAI)
  CorruptMagicOrVersion,
  MissingRequiredFlags,
};

struct ArcV2Capability {
  bool valid = false;     // true for ValidV2 and ValidV3 (backward-compatible)
  bool v3_valid = false;  // true only for ValidV3 (OPCODE 12/13 present)
  ArcCapStatus status = ArcCapStatus::StockFirmware;
  uint32_t version = 0u;
  uint32_t flags = 0u;
  uint32_t specs_version = 0u;
  uint32_t hbm_offset = 0u;
};

struct alignas(4) EngArcCmdCondDesc {
  uint32_t cmd_type : 4;    // = 9
  uint32_t yield : 1;
  uint32_t invert : 1;
  uint32_t has_sob_inc : 1;
  uint32_t reserved : 1;
  uint32_t cpu_index : 8;   // 0..N-1 or 0xFE
  uint32_t size : 13;       // bytes (0 = sob_exp-only)
  uint32_t addr_index : 3;  // recipe_base[addr_index]
  uint32_t addr_offset;
  uint32_t pred_and_sob;    // pred_word_idx:12 | (sob_slot:7 << 12) | (sob_inc:13 << 19)
};
static_assert(sizeof(EngArcCmdCondDesc) == 12u, "EngArcCmdCondDesc must be 12 bytes");

struct alignas(4) EngArcCmdWaitSob {
  uint32_t word0;
  uint32_t sob_lbu_addr;  // ARC_REGION15_LBU (0xFxxxxxxx)
};
static_assert(sizeof(EngArcCmdWaitSob) == 8u, "EngArcCmdWaitSob must be 8 bytes");

struct alignas(4) EngArcCmdLoadPred {
  uint32_t word0;
  uint32_t sram_byte_off;  // 256 B aligned offset within data_sram_usable
};
static_assert(sizeof(EngArcCmdLoadPred) == 8u, "EngArcCmdLoadPred must be 8 bytes");

// OPCODE 12: LOAD_PRED_HBM (8 B, zero SRAM — maps ARC_REGION6 via recipe_base[addr_index]
// or reads ARC_REGION5 hbm_shared directly when use_region5=1).
struct alignas(4) EngArcCmdLoadPredHbm {
  uint32_t word0;
  uint32_t hbm_byte_off;  // 256 B aligned, bounded inside 256 MiB HBM window
};
static_assert(sizeof(EngArcCmdLoadPredHbm) == 8u, "EngArcCmdLoadPredHbm must be 8 bytes");

enum class MoeDispatchMode : uint8_t {
  W13All = 0,
  W2All = 1,
  OverflowGuard = 2,
  ReservedReject = 3,
};

// OPCODE 13: MOE_DISPATCH (12 B, read-only (e x tier) descriptor table, zero WAR).
// Never sets swtc=1 mid-stream; callers must append a trailing swtc=1 epilogue &
// run fill_idle_engines_swtc() to prevent G2-BUG-55 deadlocks.
struct alignas(4) EngArcCmdMoeDispatch {
  uint32_t word0;
  uint32_t table_off;  // 64 B aligned offset inside recipe_base[addr_index]
  uint32_t word2;      // m_cap:12 | (sob_slot:7 << 12) | (sob_inc_per_job:5 << 19) | (pred_slot_base:8 << 24)
};
static_assert(sizeof(EngArcCmdMoeDispatch) == 12u, "EngArcCmdMoeDispatch must be 12 bytes");

// 64 B metadata header placed at pred_cache + pred_slot_base * 256, immediately
// followed by uint16_t cnt[e_count] (e_count <= 512 => <= 1,088 B total).
struct alignas(4) MoePredHeader {
  uint16_t tier_max[kArcMaxMoeTiers]{};  // monotonic inclusive upper bounds
  uint32_t desc_bytes = 0u;              // exact QMAN desc byte length (<= 128 or 256)
  uint32_t overflow_off = 0u;            // offset from table_off to moe_glob fallback desc
  uint32_t overflow_bytes = 0u;          // exact byte length of moe_glob fallback desc
  uint32_t overflow_credits = 0u;        // sob_exp increment when overflow fires
  uint32_t reserved[8]{};
};
static_assert(sizeof(MoePredHeader) == 64u, "MoePredHeader must be 64 bytes");
static_assert(offsetof(MoePredHeader, desc_bytes) == 16u, "desc_bytes offset must match ARC asm");
static_assert(offsetof(MoePredHeader, overflow_off) == 20u, "overflow_off offset must match ARC asm");
static_assert(offsetof(MoePredHeader, overflow_bytes) == 24u, "overflow_bytes offset must match ARC asm");
static_assert(offsetof(MoePredHeader, overflow_credits) == 28u, "overflow_credits offset must match ARC asm");

// DCCM layout at 0x80007F00 for FIFO-full resume state & diagnostics.
struct alignas(4) MoeDispatchCursorLayout {
  uint32_t cursor_e = 0u;
  uint32_t active_flag = 0u;          // 0=fresh, 1=resume loop, 2=retry overflow
  uint32_t dispatched_cnt = 0u;
  uint32_t last_overflow_fired = 0u;
};
static_assert(sizeof(MoeDispatchCursorLayout) == 16u, "MoeDispatchCursorLayout must be 16 bytes");

inline uint32_t read_le32(const uint8_t* p) noexcept {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

// Inspects an in-memory Engine ARC firmware binary (`eng_tpc_cmpt.bin` or `eng_mme_cmpt.bin`).
// Never throws on stock firmware; returns `ArcCapStatus::StockFirmware` cleanly.
inline ArcV2Capability parse_arc_v2_cap_image(const uint8_t* data, size_t size) noexcept {
  ArcV2Capability cap{};
  if (!data || size < 0x2Cu) {
    cap.status = ArcCapStatus::TruncatedImage;
    return cap;
  }
  for (size_t i = 0; i < 4; ++i) {
    if (read_le32(data + i * 4u) != kEngFwUuid[i]) {
      cap.status = ArcCapStatus::BadUuidOrSpecs;
      return cap;
    }
  }
  cap.specs_version = read_le32(data + 0x10u);
  if (cap.specs_version != kExpectedSpecsVersion) {
    cap.status = ArcCapStatus::BadUuidOrSpecs;
    return cap;
  }
  cap.hbm_offset = read_le32(data + 0x20u);
  if (cap.hbm_offset != kExpectedEngHbmOffset) {
    cap.status = ArcCapStatus::UnexpectedHbmOffset;
    return cap;
  }
  const size_t cap_pos = size_t(cap.hbm_offset) + size_t(kCapHbmOffset);
  if (cap_pos + 16u > size) {
    cap.status = ArcCapStatus::TruncatedImage;
    return cap;
  }
  bool all_zero = true;
  for (size_t i = 0; i < 16u; ++i) {
    if (data[cap_pos + i] != 0u) {
      all_zero = false;
      break;
    }
  }
  if (all_zero) {
    cap.status = ArcCapStatus::StockFirmware;
    return cap;
  }
  if (std::memcmp(data + cap_pos, kCapMagic, sizeof(kCapMagic)) != 0) {
    cap.status = ArcCapStatus::CorruptMagicOrVersion;
    return cap;
  }
  cap.version = read_le32(data + cap_pos + 8u);
  cap.flags = read_le32(data + cap_pos + 12u);
  if (cap.version == kCapVersionV2) {
    if ((cap.flags & kCapRequiredFlagsV2) != kCapRequiredFlagsV2) {
      cap.status = ArcCapStatus::MissingRequiredFlags;
      return cap;
    }
    cap.valid = true;
    cap.v3_valid = false;
    cap.status = ArcCapStatus::ValidV2;
    return cap;
  }
  if (cap.version == kCapVersionV3) {
    if ((cap.flags & kCapRequiredFlagsV3) != kCapRequiredFlagsV3) {
      cap.status = ArcCapStatus::MissingRequiredFlags;
      return cap;
    }
    cap.valid = true;
    cap.v3_valid = true;
    cap.status = ArcCapStatus::ValidV3;
    return cap;
  }
  cap.status = ArcCapStatus::CorruptMagicOrVersion;
  return cap;
}

inline constexpr bool is_reserved_compute_fence(uint32_t fence_id) noexcept {
  return fence_id == kFenceReservedC4Lane1 || fence_id == kFenceReservedCommTpcWait ||
         fence_id == kFenceReservedCommTpcDone || fence_id == kFenceReservedHclWait0 ||
         fence_id == kFenceReservedChain;
}

inline constexpr bool is_reserved_recipe_base(uint32_t base_idx) noexcept {
  return base_idx == kRecipeBaseReservedMmeAttn1 ||
         base_idx == kRecipeBaseReservedMmeAttn0 ||
         base_idx == kRecipeBaseReservedTpcNop;
}

inline void validate_arc_v2_resources(uint32_t fence_pred_ready, uint32_t fence_moe_done,
                                      uint32_t recipe_base_idx) {
  if (fence_pred_ready >= 64u || fence_moe_done >= 64u || fence_pred_ready == fence_moe_done) {
    throw std::invalid_argument("arc_v2: invalid or duplicate scheduler fence IDs");
  }
  if (is_reserved_compute_fence(fence_pred_ready) || is_reserved_compute_fence(fence_moe_done)) {
    throw std::invalid_argument(
        "arc_v2: fence collides with mme_attention0/1 or C4 W6.5-PF reserved fences [59..63]");
  }
  if (recipe_base_idx > 7u || is_reserved_recipe_base(recipe_base_idx)) {
    throw std::invalid_argument(
        "arc_v2: recipe_base collides with mme_attention0/1 or tpc_nop [5..7]");
  }
}

inline void validate_load_pred_sram_span(uint32_t sram_byte_off, uint32_t num_lines,
                                         uint64_t data_sram_usable_bytes) {
  if (num_lines == 0u || num_lines > kArcMaxPredLines) {
    throw std::invalid_argument("arc_v2: LOAD_PRED num_lines must be in [1..64]");
  }
  if ((sram_byte_off & (kArcPredLineBytes - 1u)) != 0u) {
    throw std::invalid_argument("arc_v2: LOAD_PRED sram_byte_off must be 256B aligned");
  }
  const uint64_t span = uint64_t(num_lines) * kArcPredLineBytes;
  if (uint64_t(sram_byte_off) > data_sram_usable_bytes ||
      span > data_sram_usable_bytes - uint64_t(sram_byte_off)) {
    throw std::out_of_range(
        "arc_v2: LOAD_PRED span exceeds data_sram_usable (protects SRAM code pool & tpc_nop)");
  }
}

inline uint32_t sob_mmio_to_arc_lbu(uint64_t sob_mmio) {
  if (sob_mmio < kGaudi2CfgBase || (sob_mmio - kGaudi2CfgBase) >= kGaudi2CfgSize) {
    throw std::out_of_range("arc_v2: SOB MMIO address outside Gaudi2 CFG region");
  }
  // ARC_REGION15_LBU (0xF000_0000) maps 0x1000_007F_F000_0000 (256 MiB), NOT CFG_BASE (0xF800_0000).
  // Matches sched_arc_cmd_lbw_write_t::dst_addr = uint32_t(mmio_addr).
  return 0xF0000000u + static_cast<uint32_t>(sob_mmio - kGaudi2LbuWindowBase);
}

inline EngArcCmdCondDesc encode_cond_desc(uint8_t cpu_index, uint16_t size, uint8_t addr_index,
                                          uint32_t addr_offset, uint16_t pred_word_idx,
                                          uint8_t sob_slot, uint16_t sob_inc, bool yield_bit,
                                          bool invert, bool has_sob_inc) {
  if (cpu_index == 0xFFu) {
    throw std::invalid_argument("arc_v2: COND_DESC cpu_index 0xFF is invalid");
  }
  if (size > 0x1FFFu || addr_index > 7u || pred_word_idx > kArcPredAlways ||
      sob_slot >= kArcMaxSobSlots || sob_inc > kArcMaxSobInc) {
    throw std::invalid_argument("arc_v2: COND_DESC field out of bit-width bounds");
  }
  EngArcCmdCondDesc cmd{};
  cmd.cmd_type = kEcbCmdCondDesc;
  cmd.yield = yield_bit ? 1u : 0u;
  cmd.invert = invert ? 1u : 0u;
  cmd.has_sob_inc = has_sob_inc ? 1u : 0u;
  cmd.reserved = 0u;
  cmd.cpu_index = cpu_index;
  cmd.size = size;
  cmd.addr_index = addr_index;
  cmd.addr_offset = addr_offset;
  cmd.pred_and_sob = uint32_t(pred_word_idx & 0xFFFu) |
                     (uint32_t(sob_slot & 0x7Fu) << 12) |
                     (uint32_t(sob_inc & 0x1FFFu) << 19);
  return cmd;
}

inline EngArcCmdWaitSob encode_wait_sob_exp(uint8_t sob_slot, uint32_t sob_lbu_addr,
                                            uint16_t pred_word_idx, bool yield_bit,
                                            bool cond_gate, bool invert) {
  if (sob_slot >= kArcMaxSobSlots || pred_word_idx > kArcPredAlways) {
    throw std::invalid_argument("arc_v2: WAIT_SOB field out of bit-width bounds");
  }
  if (sob_lbu_addr < 0xF8000000u) {
    throw std::invalid_argument("arc_v2: WAIT_SOB address must reside in Gaudi2 CFG LBU [0xF8000000..0xFFFFFFFF]");
  }
  EngArcCmdWaitSob cmd{};
  cmd.word0 = uint32_t(kEcbCmdWaitSob) |
              (yield_bit ? (1u << 4) : 0u) |
              (1u << 5) |
              (cond_gate ? (1u << 6) : 0u) |
              (invert ? (1u << 7) : 0u) |
              (uint32_t(sob_slot & 0x7Fu) << 8) |
              (uint32_t(pred_word_idx & 0xFFFu) << 16);
  cmd.sob_lbu_addr = sob_lbu_addr;
  return cmd;
}

inline EngArcCmdLoadPred encode_load_pred(uint8_t cpu_index, uint8_t num_lines,
                                          uint8_t dst_line_slot, uint32_t sram_byte_off,
                                          uint64_t data_sram_usable_bytes, bool yield_bit,
                                          bool reset_sobs) {
  if (cpu_index == 0xFFu) {
    throw std::invalid_argument("arc_v2: LOAD_PRED cpu_index 0xFF is invalid");
  }
  if (uint32_t(dst_line_slot) + uint32_t(num_lines) > kArcMaxPredLines) {
    throw std::invalid_argument("arc_v2: LOAD_PRED DCCM pred_cache overflow (>64 lines)");
  }
  validate_load_pred_sram_span(sram_byte_off, num_lines, data_sram_usable_bytes);
  EngArcCmdLoadPred cmd{};
  cmd.word0 = uint32_t(kEcbCmdLoadPred) |
              (yield_bit ? (1u << 4) : 0u) |
              (reset_sobs ? (1u << 5) : 0u) |
              (uint32_t(cpu_index) << 8) |
              (uint32_t((num_lines - 1u) & 0x3Fu) << 16) |
              (uint32_t(dst_line_slot & 0x3Fu) << 22);
  cmd.sram_byte_off = sram_byte_off;
  return cmd;
}

inline EngArcCmdLoadPredHbm encode_load_pred_hbm(uint8_t cpu_index, uint8_t num_lines,
                                                 uint8_t dst_line_slot, uint32_t hbm_byte_off,
                                                 uint8_t addr_index = 4u,
                                                 bool use_region5 = false,
                                                 bool yield_bit = false,
                                                 bool reset_sobs = false) {
  if (cpu_index == 0xFFu) {
    throw std::invalid_argument("arc_v3: LOAD_PRED_HBM cpu_index 0xFF is invalid");
  }
  if (num_lines == 0u || num_lines > kArcMaxPredLines) {
    throw std::invalid_argument("arc_v3: LOAD_PRED_HBM num_lines must be in [1..64]");
  }
  if (uint32_t(dst_line_slot) + uint32_t(num_lines) > kArcMaxPredLines) {
    throw std::invalid_argument("arc_v3: LOAD_PRED_HBM DCCM pred_cache overflow (>64 lines)");
  }
  if ((hbm_byte_off & (kArcPredLineBytes - 1u)) != 0u) {
    throw std::invalid_argument("arc_v3: LOAD_PRED_HBM hbm_byte_off must be 256B aligned");
  }
  if (addr_index > 7u || is_reserved_recipe_base(addr_index)) {
    throw std::invalid_argument("arc_v3: LOAD_PRED_HBM recipe_base collides with reserved [5..7]");
  }
  const uint64_t span = uint64_t(num_lines) * kArcPredLineBytes;
  if (uint64_t(hbm_byte_off) > kArcHbmWinBytes || span > kArcHbmWinBytes - uint64_t(hbm_byte_off)) {
    throw std::out_of_range("arc_v3: LOAD_PRED_HBM crosses 256 MiB HBM window boundary");
  }
  EngArcCmdLoadPredHbm cmd{};
  cmd.word0 = uint32_t(kEcbCmdLoadPredHbm) |
              (yield_bit ? (1u << 4) : 0u) |
              (reset_sobs ? (1u << 5) : 0u) |
              (use_region5 ? (1u << 6) : 0u) |
              (uint32_t(cpu_index) << 8) |
              (uint32_t((num_lines - 1u) & 0x3Fu) << 16) |
              (uint32_t(dst_line_slot & 0x3Fu) << 22) |
              (uint32_t(addr_index & 0x7u) << 28);
  cmd.hbm_byte_off = hbm_byte_off;
  return cmd;
}

inline EngArcCmdMoeDispatch encode_moe_dispatch(uint8_t cpu_index, MoeDispatchMode mode,
                                                uint8_t num_tiers, uint16_t e_count,
                                                uint32_t table_off, uint16_t m_cap,
                                                uint8_t sob_slot, uint8_t sob_inc_per_job,
                                                uint8_t addr_index = 4u,
                                                bool entry_size_256 = false,
                                                bool has_sob_inc = true,
                                                uint8_t pred_slot_base = 0u,
                                                bool yield_bit = false) {
  if (cpu_index == 0xFFu) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH cpu_index 0xFF is invalid");
  }
  if (mode == MoeDispatchMode::ReservedReject) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH mode 3 is reserved");
  }
  if (num_tiers == 0u || num_tiers > kArcMaxMoeTiers) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH num_tiers must be in [1..8]");
  }
  if (e_count == 0u || e_count > kArcMaxMoeExperts) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH e_count must be in [1..512]");
  }
  if (addr_index > 7u || is_reserved_recipe_base(addr_index)) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH recipe_base collides with reserved [5..7]");
  }
  if ((table_off & 63u) != 0u) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH table_off must be 64B aligned");
  }
  if (m_cap > 0xFFFu || sob_slot >= kArcMaxSobSlots || sob_inc_per_job > kArcMaxMoeSobInc) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH word2 field out of bounds");
  }
  if (pred_slot_base >= kArcMaxPredLines) {
    throw std::invalid_argument("arc_v3: MOE_DISPATCH pred_slot_base >= 64");
  }
  const uint64_t pred_end =
      uint64_t(pred_slot_base) * kArcPredLineBytes + sizeof(MoePredHeader) + uint64_t(e_count) * 2ull;
  if (pred_end > uint64_t(kArcMaxPredLines) * kArcPredLineBytes) {
    throw std::out_of_range("arc_v3: MOE_DISPATCH pred table overflows 16 KiB DCCM pred_cache");
  }
  EngArcCmdMoeDispatch cmd{};
  cmd.word0 = uint32_t(kEcbCmdMoeDispatch) |
              (yield_bit ? (1u << 4) : 0u) |
              (uint32_t(static_cast<uint8_t>(mode) & 0x3u) << 5) |
              (uint32_t((num_tiers - 1u) & 0x7u) << 7) |
              (uint32_t(cpu_index) << 10) |
              (uint32_t((e_count - 1u) & 0x1FFu) << 18) |
              (uint32_t(addr_index & 0x7u) << 27) |
              (entry_size_256 ? (1u << 30) : 0u) |
              (has_sob_inc ? (1u << 31) : 0u);
  cmd.table_off = table_off;
  cmd.word2 = uint32_t(m_cap & 0xFFFu) |
              (uint32_t(sob_slot & 0x7Fu) << 12) |
              (uint32_t(sob_inc_per_job & 0x1Fu) << 19) |
              (uint32_t(pred_slot_base) << 24);
  return cmd;
}

inline MoePredHeader build_moe_pred_header(const uint16_t* tier_max, uint8_t num_tiers,
                                           uint32_t desc_bytes, bool entry_size_256,
                                           uint32_t overflow_off = 0u,
                                           uint32_t overflow_bytes = 0u,
                                           uint32_t overflow_credits = 0u) {
  if (!tier_max || num_tiers == 0u || num_tiers > kArcMaxMoeTiers) {
    throw std::invalid_argument("arc_v3: invalid tier_max or num_tiers");
  }
  const uint32_t stride = entry_size_256 ? 256u : 128u;
  if (desc_bytes == 0u || desc_bytes > stride || (desc_bytes & 7u) != 0u) {
    throw std::invalid_argument("arc_v3: desc_bytes must be non-zero, 8B-aligned, and <= entry stride");
  }
  if (overflow_bytes > 8191u || (overflow_bytes != 0u && (overflow_bytes & 7u) != 0u)) {
    throw std::invalid_argument("arc_v3: overflow_bytes invalid");
  }
  for (uint8_t t = 0; t < num_tiers; ++t) {
    if (tier_max[t] == 0u || (t > 0u && tier_max[t] < tier_max[t - 1u])) {
      throw std::invalid_argument("arc_v3: tier_max must be positive and non-decreasing");
    }
  }
  MoePredHeader hdr{};
  for (uint8_t t = 0; t < num_tiers; ++t) hdr.tier_max[t] = tier_max[t];
  hdr.desc_bytes = desc_bytes;
  hdr.overflow_off = overflow_off;
  hdr.overflow_bytes = overflow_bytes;
  hdr.overflow_credits = overflow_credits;
  return hdr;
}

// Fail-closed G2-BUG-55 guard: walks real Gaudi2 QMAN packets (exact packet lengths)
// and rejects any packet with swtc=1 (bit 30 of header ctl word) or unknown opcode.
inline bool qman_desc_has_swtc(const uint8_t* desc, size_t bytes) noexcept {
  if (!desc || bytes == 0u || (bytes & 7u) != 0u) return true;  // fail-closed on malformed desc
  size_t off = 0u;
  while (off < bytes) {
    if (off + 8u > bytes) return true;
    const uint32_t lo = read_le32(desc + off);
    const uint32_t hi = read_le32(desc + off + 4u);
    const uint32_t opcode = (hi >> 24) & 0x1Fu;
    const bool swtc = ((hi >> 30) & 0x1u) != 0u;
    if (swtc) return true;
    size_t pkt_len = 0u;
    switch (opcode) {
      case 0x01u:  // PACKET_WREG_32
      case 0x04u:  // PACKET_MSG_SHORT
      case 0x08u:  // PACKET_FENCE
      case 0x0Au:  // PACKET_NOP
      case 0x0Bu:  // PACKET_STOP
      case 0x0Cu:  // PACKET_ARB_POINT
      case 0x0Du:  // PACKET_WAIT
        pkt_len = 8u;
        break;
      case 0x02u:  // PACKET_WREG_BULK
        pkt_len = 8u + size_t(lo & 0xFFFFu) * 8u;
        break;
      case 0x03u:  // PACKET_MSG_LONG
      case 0x05u:  // PACKET_CP_DMA
      case 0x07u:  // PACKET_MSG_PROT
      case 0x0Fu:  // PACKET_LOAD_AND_EXE
        pkt_len = 16u;
        break;
      case 0x09u:  // PACKET_LIN_DMA
        pkt_len = 24u;
        break;
      default:
        return true;  // fail-closed on unrecognized/variable-length QMAN opcode
    }
    if (pkt_len == 0u || pkt_len > bytes - off) return true;
    off += pkt_len;
  }
  return false;
}

inline void validate_moe_desc_table_no_swtc(const uint8_t* table, size_t table_bytes,
                                            uint16_t e_count, uint8_t num_tiers,
                                            uint32_t desc_bytes, bool entry_size_256) {
  const uint32_t stride = entry_size_256 ? 256u : 128u;
  if (!table || e_count == 0u || num_tiers == 0u || desc_bytes == 0u || desc_bytes > stride) {
    throw std::invalid_argument("arc_v3: invalid MOE_DISPATCH descriptor table geometry");
  }
  const size_t min_bytes = size_t(e_count) * size_t(num_tiers) * size_t(stride);
  if (table_bytes < min_bytes) {
    throw std::out_of_range("arc_v3: MOE_DISPATCH descriptor table truncated");
  }
  for (size_t slot = 0; slot < size_t(e_count) * size_t(num_tiers); ++slot) {
    if (qman_desc_has_swtc(table + slot * stride, desc_bytes)) {
      throw std::logic_error(
          "arc_v3: G2-BUG-55 guard rejected mid-stream swtc=1 inside MOE_DISPATCH table");
    }
  }
}

// Fail-closed G2-BUG-55 check: every engine in a Static-CQ cluster epoch must be non-empty
// and end with a trailing swtc=1 epilogue so Lower QMAN switches back to Dynamic CQ.
inline void validate_epoch_swtc_closed(uint32_t num_engines,
                                       const std::vector<bool>& engine_non_empty,
                                       const std::vector<bool>& engine_ends_with_swtc) {
  if (num_engines == 0u || engine_non_empty.size() != num_engines ||
      engine_ends_with_swtc.size() != num_engines) {
    throw std::invalid_argument("arc_v3: G2-BUG-55 swtc closure vector size mismatch");
  }
  for (uint32_t e = 0; e < num_engines; ++e) {
    if (!engine_non_empty[e] || !engine_ends_with_swtc[e]) {
      throw std::logic_error(
          "arc_v3: G2-BUG-55 guard — engine missing trailing PACKET_NOP(swtc=1) in epoch");
    }
  }
}

// Pure-function hybrid dispatch router (separates policy from side effects).
enum class DispatchMode : uint8_t {
  StockQman = 0,
  ArcV2CondDispatch = 1,
  ArcV3MoeDispatch = 2,
};

enum class RouteReason : uint8_t {
  OptInDisabled = 0,
  CapabilityUnavailable,
  DenseSkipRatioGuard,
  DenseActiveWaitGuard,
  PredLinesOverflow,
  SramRangeUnsafe,
  SparseArcV2Eligible,
  V3CapabilityUnavailable,
  HbmWindowUnsafe,
  MoeGeometryInvalid,
  SparseArcV3MoeEligible,
};

struct ArcV2Policy {
  bool opt_in_enabled = false;
  double min_skip_ratio = 0.25;
  uint32_t max_dense_active_waits = 64u;
  uint64_t data_sram_usable_bytes = kDefaultDataSramUsable2p5M;
  uint32_t fence_pred_ready = 58u;
  uint32_t fence_moe_done = 57u;
  uint32_t recipe_base_idx = 4u;
};

struct SegmentShape {
  double expected_skip_ratio = 0.0;
  uint32_t active_wait_count = 0u;
  uint32_t unique_pred_lines = 0u;
  uint32_t pred_sram_byte_off = 0u;
};

struct DispatchDecision {
  DispatchMode mode = DispatchMode::StockQman;
  RouteReason reason = RouteReason::OptInDisabled;
};

struct ArcV2Telemetry {
  std::atomic<uint64_t> stock_qman_segments{0};
  std::atomic<uint64_t> arc_v2_segments{0};
  std::atomic<uint64_t> arc_v3_moe_segments{0};
  std::atomic<uint64_t> dense_guard_fallbacks{0};
  std::atomic<uint64_t> cap_rejects{0};

  void record(DispatchDecision d) noexcept {
    if (d.mode == DispatchMode::ArcV3MoeDispatch) {
      arc_v3_moe_segments.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    if (d.mode == DispatchMode::ArcV2CondDispatch) {
      arc_v2_segments.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    stock_qman_segments.fetch_add(1u, std::memory_order_relaxed);
    if (d.reason == RouteReason::DenseSkipRatioGuard ||
        d.reason == RouteReason::DenseActiveWaitGuard) {
      dense_guard_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    } else if (d.reason == RouteReason::CapabilityUnavailable ||
               d.reason == RouteReason::V3CapabilityUnavailable) {
      cap_rejects.fetch_add(1u, std::memory_order_relaxed);
    }
  }
};

struct MoeSegmentShape {
  double expected_skip_ratio = 0.0;
  uint32_t active_wait_count = 0u;
  uint16_t e_count = 0u;
  uint8_t num_tiers = 0u;
  uint32_t pred_hbm_byte_off = 0u;
  uint32_t pred_num_lines = 0u;
  bool table_swtc_free = false;
  bool epoch_swtc_closed = false;
};

// Pure-function router for Level 2 autonomous OPCODE 12/13 MoE dispatch.
// Dense pipelines unconditionally fall back to Stock QMAN hardware fences.
inline DispatchDecision select_moe_dispatch_mode(const ArcV2Policy& pol,
                                                 const ArcV2Capability& cap_tpc,
                                                 const ArcV2Capability& cap_mme,
                                                 const MoeSegmentShape& seg) {
  if (!pol.opt_in_enabled) {
    return {DispatchMode::StockQman, RouteReason::OptInDisabled};
  }
  validate_arc_v2_resources(pol.fence_pred_ready, pol.fence_moe_done, pol.recipe_base_idx);
  if (!cap_tpc.v3_valid || !cap_mme.v3_valid) {
    return {DispatchMode::StockQman, RouteReason::V3CapabilityUnavailable};
  }
  if (seg.e_count == 0u || seg.e_count > kArcMaxMoeExperts ||
      seg.num_tiers == 0u || seg.num_tiers > kArcMaxMoeTiers ||
      !seg.table_swtc_free || !seg.epoch_swtc_closed) {
    return {DispatchMode::StockQman, RouteReason::MoeGeometryInvalid};
  }
  if (seg.pred_num_lines == 0u || seg.pred_num_lines > kArcMaxPredLines) {
    return {DispatchMode::StockQman, RouteReason::PredLinesOverflow};
  }
  const uint64_t need_bytes = sizeof(MoePredHeader) + uint64_t(seg.e_count) * 2ull;
  const uint64_t pred_bytes = uint64_t(seg.pred_num_lines) * kArcPredLineBytes;
  if (pred_bytes < need_bytes ||
      (seg.pred_hbm_byte_off & (kArcPredLineBytes - 1u)) != 0u ||
      uint64_t(seg.pred_hbm_byte_off) > kArcHbmWinBytes ||
      pred_bytes > kArcHbmWinBytes - uint64_t(seg.pred_hbm_byte_off)) {
    return {DispatchMode::StockQman, RouteReason::HbmWindowUnsafe};
  }
  if (seg.expected_skip_ratio < pol.min_skip_ratio) {
    return {DispatchMode::StockQman, RouteReason::DenseSkipRatioGuard};
  }
  if (seg.active_wait_count > pol.max_dense_active_waits) {
    return {DispatchMode::StockQman, RouteReason::DenseActiveWaitGuard};
  }
  return {DispatchMode::ArcV3MoeDispatch, RouteReason::SparseArcV3MoeEligible};
}

inline DispatchDecision select_dispatch_mode(const ArcV2Policy& pol,
                                             const ArcV2Capability& cap_tpc,
                                             const ArcV2Capability& cap_mme,
                                             const SegmentShape& seg) {
  if (!pol.opt_in_enabled) {
    return {DispatchMode::StockQman, RouteReason::OptInDisabled};
  }
  // Fail-closed resource check whenever opt-in is enabled.
  validate_arc_v2_resources(pol.fence_pred_ready, pol.fence_moe_done, pol.recipe_base_idx);
  if (!cap_tpc.valid || !cap_mme.valid) {
    return {DispatchMode::StockQman, RouteReason::CapabilityUnavailable};
  }
  if (seg.unique_pred_lines > kArcMaxPredLines) {
    return {DispatchMode::StockQman, RouteReason::PredLinesOverflow};
  }
  if (seg.unique_pred_lines > 0u) {
    const uint64_t span = uint64_t(seg.unique_pred_lines) * kArcPredLineBytes;
    if ((seg.pred_sram_byte_off & (kArcPredLineBytes - 1u)) != 0u ||
        uint64_t(seg.pred_sram_byte_off) > pol.data_sram_usable_bytes ||
        span > pol.data_sram_usable_bytes - uint64_t(seg.pred_sram_byte_off)) {
      return {DispatchMode::StockQman, RouteReason::SramRangeUnsafe};
    }
  }
  if (seg.expected_skip_ratio < pol.min_skip_ratio) {
    return {DispatchMode::StockQman, RouteReason::DenseSkipRatioGuard};
  }
  if (seg.active_wait_count > pol.max_dense_active_waits) {
    return {DispatchMode::StockQman, RouteReason::DenseActiveWaitGuard};
  }
  return {DispatchMode::ArcV2CondDispatch, RouteReason::SparseArcV2Eligible};
}

// 256B-chunk-safe Static-ECB stream packer (never splits an 8B/12B cmd across 256B).
class ArcEcbChunkPacker {
 public:
  ArcEcbChunkPacker() {
    buf_.reserve(kArcPrefetchMinBytes);
    // Reserve chunk-0 4B ECB_CMD_LIST_SIZE header (topology_start = 1).
    const uint32_t hdr = uint32_t(kEcbCmdListSize) | (1u << 5);
    append_raw(&hdr, sizeof(hdr));
  }

  template <typename T>
  void append(const T& cmd) {
    static_assert(sizeof(T) == 8u || sizeof(T) == 12u, "ECB cmd must be 8 or 12 bytes");
    const size_t in_chunk = buf_.size() & 255u;
    if (in_chunk + sizeof(T) > 256u) {
      pad_to_chunk_end(256u - in_chunk);
    }
    if (buf_.size() + sizeof(T) > kArcMaxEngineEcbBytes) {
      throw std::overflow_error("arc_v2: single-engine Static ECB exceeded 128 KiB");
    }
    append_raw(&cmd, sizeof(T));
  }

  std::vector<uint8_t> finalize(bool ensure_prefetch_pad = true) {
    const size_t rem = buf_.size() & 255u;
    if (rem != 0u) pad_to_chunk_end(256u - rem);
    if (ensure_prefetch_pad && buf_.size() < kArcPrefetchMinBytes) {
      pad_to_chunk_end(256u);
    }
    const uint32_t list_sz = uint32_t(buf_.size());
    if (list_sz > kArcMaxEngineEcbBytes) {
      throw std::overflow_error("arc_v2: finalized Static ECB exceeded 128 KiB");
    }
    const uint32_t hdr = uint32_t(kEcbCmdListSize) | (1u << 5) | (list_sz << 8);
    std::memcpy(buf_.data(), &hdr, sizeof(hdr));
    return buf_;
  }

 private:
  void append_raw(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf_.insert(buf_.end(), b, b + n);
  }

  void pad_to_chunk_end(size_t rem_bytes) {
    if ((rem_bytes & 3u) != 0u || rem_bytes < 4u) {
      throw std::logic_error("arc_v2: unaligned ECB chunk remainder");
    }
    const uint32_t dwords = uint32_t((rem_bytes / 4u) - 1u);
    const uint32_t nop = uint32_t(kEcbCmdNop) | (dwords << 9);
    append_raw(&nop, sizeof(nop));
    if (rem_bytes > 4u) {
      buf_.insert(buf_.end(), rem_bytes - 4u, 0u);
    }
  }

  std::vector<uint8_t> buf_;
};

}  // namespace g2m::arc_v2
