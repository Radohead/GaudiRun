// SPDX-License-Identifier: Apache-2.0
// Native Gaudi2 MME descriptor synthesizer (ICD-V2-1: MmeTemplate::synthesize).
// Ported from GaudiRT (Apache-2.0) src/mme_desc.cpp into Layer-1 g2m_runtime.
//
// Pure host C++20: ZERO SynapseAI / SCAL / hl-thunk headers and ZERO dependency on
// gaudirt::Graph/Runtime. Every descriptor is synthesized with base_addr = 0 and the
// per-descriptor relative byte offsets are carried in MmeDesc::off_a/off_b/off_c0/off_c1
// so a single template is reusable across arbitrary caller base addresses (including
// hot-patched addresses) — PatchedAddr addends are applied by DirectPlan/DirectDynMmeSet.
#include "g2m/direct_mme.hpp"

#include "hw/mme_regs.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {
namespace {

using namespace hw;

// Gaudi2 MME Scratchpad Buffer capacity is 2,768 cachelines (0xAD0 * 128 B).
// Use 2,560 CLs per SB for comfortable headroom and 240 max SB repeat steps.
constexpr uint32_t kSbMaxCachelines = 2560u;
constexpr uint32_t kSbMaxRepeatSteps = 240u;
constexpr uint32_t kCachelineBytes = 128u;
constexpr uint32_t kMaxConvLoopSteps = 256u;
constexpr uint32_t kMaxOuterLoopBatches = 256u;
constexpr uint32_t kEuAccumBanks = 4u;  // double_accums=1 => 4 full-size EU FP32 accumulator banks

MmeDType to_mme_dtype(DType dt) {
  switch (dt) {
    case DType::F16:    return MmeDType::FP16;
    case DType::BF16:   return MmeDType::BF16;
    case DType::F32:    return MmeDType::FP32;
    case DType::F8:     return MmeDType::FP8_143;
    case DType::F8_152: return MmeDType::FP8_152;
    default:
      throw std::invalid_argument("Unsupported Gaudi2 MME element type");
  }
}

MmeHwDType to_hw_dtype(DType dt) { return to_mme_hw_dtype(to_mme_dtype(dt)); }

MmeReductionDType to_hw_reduction_dtype(DType dt) {
  return to_mme_reduction_dtype(to_mme_dtype(dt));
}

bool is_fp8(DType dt) { return dt == DType::F8 || dt == DType::F8_152; }

uint32_t mme_dtype_bytes(DType dt) {
  switch (dt) {
    case DType::F8:
    case DType::F8_152: return 1u;
    case DType::F16:
    case DType::BF16:   return 2u;
    case DType::F32:    return 4u;
    default:
      throw std::invalid_argument("Unsupported Gaudi2 MME element size");
  }
}

void validate_mme_input_dtype(DType dt) {
  switch (dt) {
    case DType::BF16:
    case DType::F16:
    case DType::F8:
    case DType::F8_152:
      return;
    default:
      throw std::invalid_argument(
          "Gaudi2 MME GEMM supports BF16, F16, FP8_143 (F8), and FP8_152 (F8_152) inputs "
          "(FP32 input is not supported; FP32 output remains supported)");
  }
}

void validate_mme_output_dtype(DType dt) {
  switch (dt) {
    case DType::BF16:
    case DType::F16:
    case DType::F32:
    case DType::F8:
    case DType::F8_152:
      return;
    default:
      throw std::invalid_argument(
          "Gaudi2 MME GEMM output supports BF16, F16, F32, FP8_143 (F8), and FP8_152 (F8_152)");
  }
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

uint64_t div_ceil_u64(uint64_t a, uint64_t b) {
  return (a == 0ull) ? 0ull : (1ull + (a - 1ull) / b);
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* field_name) {
  if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME layout 64-bit overflow in ") + field_name);
  }
  return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* field_name) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME layout 64-bit overflow in ") + field_name);
  }
  return a + b;
}

uint64_t matrix_span_elems(uint32_t rows, uint32_t fcd, uint32_t ld,
                           const char* field_name) {
  if (rows == 0u || fcd == 0u) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME matrix span requires rows/fcd > 0 in ") + field_name);
  }
  const uint64_t row_off =
      checked_mul_u64(static_cast<uint64_t>(rows - 1u), ld, field_name);
  return checked_add_u64(row_off, fcd, field_name);
}

uint32_t checked_u32(uint64_t val, const char* field_name) {
  if (val > UINT32_MAX) {
    throw std::invalid_argument(
        std::string("Gaudi2 MME descriptor 32-bit field overflow in ") +
        field_name + " (value=" + std::to_string(val) + ")");
  }
  return static_cast<uint32_t>(val);
}

// Table-driven hardware description of Gaudi2's 3 native systolic geometries.
struct GeometrySpec {
  MmeGeometry kind;
  uint32_t tile_m;
  uint32_t tile_n;

  uint32_t a_sb_count;
  uint8_t a_sbs[4];
  uint8_t agu_reads_a;

  uint32_t b_sb_count;
  uint8_t b_sbs[4];
  uint8_t agu_reads_b;

  bool hx2;
  uint32_t eus_master;
  uint32_t eus_slave;

  // Output AGU layout across 2 COUT ports x {master, slave}:
  //   4w1h: 4 FCD x 1 spatial (master: cols 0,128; slave: cols 256,384)
  //   2w2h: 2 FCD x 2 spatial (master: (0,0),(128,0); slave: (0,N),(128,N))
  //   1w4h: 1 FCD x 4 spatial (master: (0,0),(0,2N); slave: (0,N),(0,3N))
  uint32_t cout_roi_fcd;
  uint32_t cout_spatial_stride_rows;
};

constexpr GeometrySpec kGeoSpecs[3] = {
    // 4w1h: 128 x 512 per core (A: 1 SB shared, B: 4 SBs local)
    {
        MmeGeometry::G_4w1h,
        128u, 512u,
        1u, {0, 0, 0, 0}, 0x01u,
        4u, {2, 3, 4, 1}, 0x1Eu,
        false, kEuCtrl4w1hMaster, kEuCtrl4w1hSlave,
        256u, 1u,
    },
    // 2w2h: 256 x 256 per core (A: 2 SBs local, B: 2 SBs shared)
    {
        MmeGeometry::G_2w2h,
        256u, 256u,
        2u, {0, 4, 0, 0}, 0x11u,
        2u, {2, 3, 0, 0}, 0x0Cu,
        false, kEuCtrl2w2hMaster, kEuCtrl2w2hSlave,
        256u, 2u,
    },
    // 1w4h: 512 x 128 per core (A: 4 SBs local, B: 1 SB shared, hx2=1)
    {
        MmeGeometry::G_1w4h,
        512u, 128u,
        4u, {2, 4, 3, 1}, 0x1Eu,
        1u, {0, 0, 0, 0}, 0x01u,
        true, kEuCtrl1w4hMaster, kEuCtrl1w4hSlave,
        128u, 4u,
    },
};

const GeometrySpec& get_geo_spec(MmeGeometry g) {
  switch (g) {
    case MmeGeometry::G_4w1h: return kGeoSpecs[0];
    case MmeGeometry::G_2w2h: return kGeoSpecs[1];
    case MmeGeometry::G_1w4h: return kGeoSpecs[2];
    default:
      throw std::invalid_argument("Expected concrete MmeGeometry");
  }
}

bool is_a_cl_aligned(const GemmParams& p, uint32_t in_bytes) {
  const uint32_t a_fcd = p.trans_a ? p.M : p.K;
  const uint32_t eff_lda = (p.lda == 0u) ? a_fcd : p.lda;
  if ((static_cast<uint64_t>(eff_lda) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  if (p.batch > 1u && p.stride_a > 0 &&
      (static_cast<uint64_t>(p.stride_a) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  return true;
}

uint64_t a_sb_cachelines(const GeometrySpec& geo, const GemmParams& p,
                         uint32_t tile_m_eff, uint32_t k_len, uint32_t in_bytes) {
  // Verified on Gaudi2 silicon: if row stride lda*in_bytes is not 128B-aligned,
  // every 128B AGU fetch straddles 2 CLs and doubles SB occupancy
  // (deadlocking above 2768 CLs on ReuseA, e.g. M=256, K=1424/4304 BF16).
  const uint64_t cl_mult = is_a_cl_aligned(p, in_bytes) ? 1ull : 2ull;
  if (p.trans_a) {
    // trans_a: A is row-major [K, M] (M contiguous); each 128B AGU fetch covers one
    // K row (BF16/F16: 64 M cols, FP8: 2 interleaved K rows). Exact dual of
    // b_sb_cachelines(!trans_b).
    const uint64_t base_cls =
        is_fp8(p.dtype_in) ? div_ceil_u64(k_len, 2ull) : static_cast<uint64_t>(k_len);
    return base_cls * cl_mult;
  }
  const uint64_t rows_per_stream =
      (geo.kind == MmeGeometry::G_1w4h)
          ? div_ceil_u64(std::min(tile_m_eff, 256u), 4ull)
          : div_ceil_u64(tile_m_eff, 2ull * geo.a_sb_count);
  const uint64_t cls_per_row =
      div_ceil_u64(static_cast<uint64_t>(k_len) * in_bytes, kCachelineBytes);
  return rows_per_stream * cls_per_row * cl_mult;
}

bool is_b_cl_aligned(const GemmParams& p, uint32_t in_bytes) {
  const uint32_t b_fcd = p.trans_b ? p.K : p.N;
  const uint32_t eff_ldb = (p.ldb == 0u) ? b_fcd : p.ldb;
  if ((static_cast<uint64_t>(eff_ldb) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  if (p.batch > 1u && p.stride_b > 0 &&
      (static_cast<uint64_t>(p.stride_b) * in_bytes) % kCachelineBytes != 0ull) {
    return false;
  }
  return true;
}

uint64_t b_sb_cachelines(const GeometrySpec& /*geo*/, const GemmParams& p,
                         bool fp8_in, uint32_t k_len, uint32_t in_bytes) {
  const uint64_t cl_mult = is_b_cl_aligned(p, in_bytes) ? 1ull : 2ull;
  if (p.trans_b) {
    // Each B SB half holds 64 rows x ceil(k_len * in_bytes / 128) CLs (x2 if
    // row stride ldb*in_bytes is not 128B-aligned).
    return 64ull * div_ceil_u64(static_cast<uint64_t>(k_len) * in_bytes,
                                kCachelineBytes) * cl_mult;
  }
  // For !trans_b, each SB half fetches 128B per step (1 row for BF16/FP16,
  // 2 rows interleaved for FP8). Verified on Gaudi2 silicon: if row stride
  // N*in_bytes is not 128B-aligned, each step straddles 2 CLs and doubles SB
  // occupancy (deadlocking above 2768 CLs when K > 1376 BF16).
  const uint64_t base_cls =
      fp8_in ? div_ceil_u64(k_len, 2ull) : static_cast<uint64_t>(k_len);
  return base_cls * cl_mult;
}

enum class ReuseMode : uint8_t {
  None = 0,
  ReuseA = 1,  // Iterate N tiles (conv.dim[1]), keep A in SB
  ReuseB = 2,  // Iterate M tiles (conv.dim[0]), keep B in SB
};

// Single-core tile plan. addr_* hold byte offsets relative to the caller-supplied
// base addresses (base_addr is synthesized as 0, offsets are stored in MmeDesc).
struct CoreTilePlan {
  uint64_t addr_a = 0;
  uint64_t addr_b = 0;
  uint64_t addr_c = 0;

  uint32_t row_base = 0;     // Starting M row (M-tile index * tile_m)
  uint32_t m_rows = 0;       // Total valid rows covered by this core's activation
  uint32_t m_tile_step = 0;  // Row stride per conv.dim[0] step (= geo.tile_m or 2*geo.tile_m)
  uint32_t m_steps = 1;      // Number of M steps (conv.dim[0])

  uint32_t col_base = 0;     // Starting N column
  uint32_t col_stride = 0;   // Column stride per conv.dim[1] step
  uint32_t n_steps = 1;      // Number of N steps (conv.dim[1])

  uint32_t k_len = 0;        // Active K elements in this activation (<= p.K)

  uint32_t batch_count = 1;
  uint32_t stride_a = 0;     // Elements between batches (0 = broadcast)
  uint32_t stride_b = 0;
  uint32_t stride_c = 0;

  ReuseMode reuse = ReuseMode::None;
  bool accum_en = false;     // Retain EU FP32 accumulators from prior K-chunk
  bool store_en = true;      // Write COUT0 to memory
  uint8_t roll_accum = 0;    // Accumulator bank advance for K-chunking
  bool rmw_add = false;      // AXI RMW C += A @ B (only when store_en == true)
  bool apply_relu = false;   // ReLU activation (only when store_en == true)
  bool active = true;
};

struct BuiltDesc {
  std::array<uint32_t, 182> words{};
  uint64_t off_a = 0;
  uint64_t off_b = 0;
  uint64_t off_c0 = 0;
  uint64_t off_c1 = 0;
};

struct Activation {
  BuiltDesc mme[2];
};

struct ResolvedLayout {
  uint32_t in_bytes = 0;
  uint32_t out_bytes = 0;
  uint32_t eff_lda = 0;
  uint32_t eff_ldb = 0;
  uint32_t eff_ldc = 0;
  uint64_t stride_a = 0;
  uint64_t stride_b = 0;
  uint64_t stride_c = 0;
  uint64_t a_mat_elems = 0;
  uint64_t b_mat_elems = 0;
  uint64_t c_mat_elems = 0;
};

BuiltDesc build_core_desc(const GemmParams& p, const GeometrySpec& geo,
                          const ResolvedLayout& lay, const CoreTilePlan& plan) {
  MmeDescRegs r{};

  const uint32_t N = p.N;
  const uint32_t eff_lda = lay.eff_lda;
  const uint32_t eff_ldb = lay.eff_ldb;
  const uint32_t eff_ldc = lay.eff_ldc;
  const uint32_t k_len = plan.k_len;
  const bool fp8_in = is_fp8(p.dtype_in);
  const uint32_t in_bytes = lay.in_bytes;

  const uint32_t eff_m_steps = plan.active ? std::max(1u, plan.m_steps) : 1u;
  const uint32_t eff_n_steps = plan.active ? std::max(1u, plan.n_steps) : 1u;
  const uint32_t eff_batches = plan.active ? std::max(1u, plan.batch_count) : 1u;
  const uint32_t eff_m_rows =
      plan.active ? plan.m_rows : std::min(std::max(1u, plan.m_rows), geo.tile_m);

  const uint32_t single_m = std::min(geo.tile_m, eff_m_rows);
  const bool do_reuse_a = plan.active && (plan.reuse == ReuseMode::ReuseA) &&
                          (eff_n_steps > 1u) && (eff_n_steps <= kSbMaxRepeatSteps) &&
                          (a_sb_cachelines(geo, p, single_m, k_len, in_bytes) <= kSbMaxCachelines);
  const bool do_reuse_b = plan.active && (plan.reuse == ReuseMode::ReuseB) &&
                          (eff_m_steps > 1u) && (eff_m_steps <= kSbMaxRepeatSteps) &&
                          (b_sb_cachelines(geo, p, fp8_in, k_len, in_bytes) <= kSbMaxCachelines);

  // Per-descriptor relative byte offsets. Base addresses stay 0 in the register
  // block; the strip / row / batch deltas are surfaced via MmeDesc::off_*.
  //   - !trans_a: shifting the M row strip is a byte offset into row-major A[M, K].
  //   -  trans_a: A is row-major [K, M]; the M strip lives in agu_in roi_base_offset[0]
  //               (same trick as trans_b B using col_base with off_b == 0).
  //   -  trans_b: shifting the N strip is a byte offset into row-major B[N, K].
  const uint64_t a_row_byte_off =
      (plan.active && !p.trans_a)
          ? static_cast<uint64_t>(plan.row_base) * eff_lda * in_bytes
          : 0ull;
  const uint64_t c_row_byte_off =
      plan.active ? static_cast<uint64_t>(plan.row_base) * eff_ldc * lay.out_bytes : 0ull;
  const uint64_t b_strip_byte_off =
      (plan.active && p.trans_b)
          ? static_cast<uint64_t>(plan.col_base) * eff_ldb * in_bytes
          : 0ull;

  // 1. Base addresses (0xB008 .. 0xB024): always 0 in synthesized descriptors.
  r.base_addr.cout1 = 0ull;
  r.base_addr.cout0 = 0ull;
  r.base_addr.a     = 0ull;
  r.base_addr.b     = 0ull;

  // 2. Brains control (0xB028 .. 0xB02C)
  auto make_brain = [](uint8_t loop_mask, bool en = true) {
    MmeBrainUnit u{};
    u.loop_mask = loop_mask & 0x3Fu;
    u.master_en = en ? 1u : 0u;
    u.slave_en  = en ? 1u : 0u;
    return u;
  };
  r.brains.agu_a    = make_brain(do_reuse_a ? kLoopConv1 : kLoopNone);
  r.brains.agu_b    = make_brain(do_reuse_b ? kLoopConv0 : kLoopNone);
  r.brains.agu_out0 = make_brain(kLoopNone);
  r.brains.agu_out1 = make_brain(kLoopNone);
  r.brains.eu       = make_brain(kLoopNone);
  r.brains.ap       = make_brain(kLoopNone);
  // shuffle_a = 1 matches verified Gaudi2 transA=1 (A row-major [M, K]); trans_a
  // (HW transA=0, A row-major [K, M]) disables the M<->K shuffle.
  r.brains.shuffle_a     = p.trans_a ? 0u : 1u;
  r.brains.sb_a_cache_en = 1u;
  r.brains.sb_b_cache_en = 1u;
  r.brains.relu_en       = (plan.apply_relu && plan.store_en) ? 1u : 0u;

  // 3. Header (0xB030 .. 0xB034)
  r.header.trans_a       = p.trans_a ? 0u : 1u;
  r.header.trans_b       = p.trans_b ? 1u : 0u;
  r.header.accum_en      = plan.accum_en ? 1u : 0u;
  r.header.roll_accum    = plan.roll_accum & 0x7u;
  r.header.agu_reads_a   = geo.agu_reads_a;
  r.header.agu_reads_b   = geo.agu_reads_b;
  r.header.double_accums = 1u;  // 4 full-size EU FP32 accumulator banks (standard GEMM)
  r.header.store_en0     = plan.store_en ? 1u : 0u;
  r.header.store_en1     = 0u;
  r.header.data_type_in  = static_cast<uint32_t>(to_hw_dtype(p.dtype_in));
  r.header.data_type_out = static_cast<uint32_t>(to_hw_dtype(p.dtype_out));
  r.header.hx2           = geo.hx2 ? 1u : 0u;
  r.header.partial_height_loop_a = kLoopConv0;
  r.header.partial_height_loop_b = kLoopConv1;

  // 4. Crossbar routing control (0xB038 .. 0xB03C)
  r.ctrl.eus[0].raw = geo.eus_master;
  r.ctrl.eus[1].raw = geo.eus_slave;

  // 5. Tensor A descriptor (0xB040 .. 0xB094)
  const uint32_t a_streams = 2u * geo.a_sb_count;
  uint32_t a_batch_total = 0u;
  if (!p.trans_a) {
    // A is row-major [batch, M, K] (row stride eff_lda): dim0 = K, dim1 = M rows.
    const uint32_t a_mat_elems = checked_u32(
        matrix_span_elems(eff_m_rows, k_len, eff_lda, "tensor_a.valid_elements[1]"),
        "tensor_a.valid_elements[1]");
    a_batch_total = checked_u32(
        (eff_batches > 1u && plan.stride_a > 0u)
            ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_a + a_mat_elems)
            : static_cast<uint64_t>(a_mat_elems),
        "tensor_a.valid_elements[2]");
    // 1w4h (hx2=1) splits 512 rows into two 256-row halves (SB{2,4}=rows 0..255,
    // SB{3,1}=rows 256..511), each 4-way interleaved with spatial stride 4*eff_lda.
    const uint32_t a_spatial_stride_rows =
        (geo.kind == MmeGeometry::G_1w4h) ? 4u : a_streams;
    r.tensor_a.valid_elements[0] = k_len;
    r.tensor_a.valid_elements[1] = a_mat_elems;
    r.tensor_a.valid_elements[2] = a_batch_total;
    r.tensor_a.valid_elements[3] = a_batch_total;
    r.tensor_a.valid_elements[4] = a_batch_total;
    r.tensor_a.loop_stride[0] = 0u;
    r.tensor_a.loop_stride[1] =
        (eff_m_steps > 1u)
            ? checked_u32(static_cast<uint64_t>(plan.m_tile_step) * eff_lda,
                          "tensor_a.loop_stride[1]")
            : 0u;
    r.tensor_a.loop_stride[2] = plan.stride_a;
    r.tensor_a.loop_stride[3] = a_batch_total;
    r.tensor_a.loop_stride[4] = a_batch_total;
    r.tensor_a.roi_size[0] = k_len;
    r.tensor_a.roi_size[1] = a_mat_elems;
    r.tensor_a.roi_size[2] = a_batch_total;
    r.tensor_a.roi_size[3] = a_batch_total;
    r.tensor_a.spatial_strides[0] = checked_u32(
        static_cast<uint64_t>(a_spatial_stride_rows) * eff_lda,
        "tensor_a.spatial_strides[0]");
    r.tensor_a.spatial_strides[1] = a_mat_elems;
    r.tensor_a.spatial_strides[2] = a_batch_total;
    r.tensor_a.spatial_strides[3] = a_batch_total;
  } else {
    // A is row-major [batch, K, M] (row stride eff_lda): dim0 = M (contiguous),
    // dim1 = K rows. Exact dual of the !trans_b operand B descriptor.
    const uint32_t a_mat_elems = checked_u32(
        matrix_span_elems(k_len, p.M, eff_lda, "tensor_a.valid_elements[1]"),
        "tensor_a.valid_elements[1]");
    a_batch_total = checked_u32(
        (eff_batches > 1u && plan.stride_a > 0u)
            ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_a + a_mat_elems)
            : static_cast<uint64_t>(a_mat_elems),
        "tensor_a.valid_elements[2]");
    r.tensor_a.valid_elements[0] = p.M;
    r.tensor_a.valid_elements[1] = a_mat_elems;
    r.tensor_a.valid_elements[2] = a_batch_total;
    r.tensor_a.valid_elements[3] = a_batch_total;
    r.tensor_a.valid_elements[4] = a_batch_total;
    r.tensor_a.loop_stride[0] = (eff_m_steps > 1u) ? plan.m_tile_step : 0u;
    r.tensor_a.loop_stride[1] = 0u;
    r.tensor_a.loop_stride[2] = plan.stride_a;
    r.tensor_a.loop_stride[3] = a_batch_total;
    r.tensor_a.loop_stride[4] = a_batch_total;
    r.tensor_a.roi_size[0] = fp8_in ? 128u : 64u;
    r.tensor_a.roi_size[1] = a_mat_elems;
    r.tensor_a.roi_size[2] = a_batch_total;
    r.tensor_a.roi_size[3] = a_batch_total;
    r.tensor_a.spatial_strides[0] = checked_u32(
        fp8_in ? (2ull * eff_lda) : static_cast<uint64_t>(eff_lda),
        "tensor_a.spatial_strides[0]");
    r.tensor_a.spatial_strides[1] = a_mat_elems;
    r.tensor_a.spatial_strides[2] = a_batch_total;
    r.tensor_a.spatial_strides[3] = a_batch_total;
  }

  // 6. Tensor B descriptor (0xB098 .. 0xB0EC) (row stride eff_ldb)
  uint64_t b_mat_elems64 = 0ull;
  if (p.trans_b) {
    const uint64_t max_b_rows =
        static_cast<uint64_t>(eff_n_steps - 1u) * plan.col_stride + geo.tile_n;
    const uint64_t b_rows_avail =
        plan.active ? static_cast<uint64_t>(N - plan.col_base)
                    : static_cast<uint64_t>(N);
    const uint32_t b_rows = static_cast<uint32_t>(std::min(b_rows_avail, max_b_rows));
    b_mat_elems64 = matrix_span_elems(b_rows, k_len, eff_ldb, "tensor_b.valid_elements[1]");
  } else {
    b_mat_elems64 = matrix_span_elems(k_len, N, eff_ldb, "tensor_b.valid_elements[1]");
  }
  const uint32_t b_mat_elems =
      checked_u32(b_mat_elems64, "tensor_b.valid_elements[1]");
  const uint32_t b_batch_total = checked_u32(
      (eff_batches > 1u && plan.stride_b > 0u)
          ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_b + b_mat_elems)
          : static_cast<uint64_t>(b_mat_elems),
      "tensor_b.valid_elements[2]");
  if (!p.trans_b) {
    r.tensor_b.valid_elements[0] = N;
    r.tensor_b.valid_elements[1] = b_mat_elems;
    r.tensor_b.valid_elements[2] = b_batch_total;
    r.tensor_b.valid_elements[3] = b_batch_total;
    r.tensor_b.valid_elements[4] = b_batch_total;
    r.tensor_b.loop_stride[0] = plan.col_stride;
    r.tensor_b.loop_stride[1] = 0u;
    r.tensor_b.loop_stride[2] = plan.stride_b;
    r.tensor_b.loop_stride[3] = b_batch_total;
    r.tensor_b.loop_stride[4] = b_batch_total;
    r.tensor_b.roi_size[0] = fp8_in ? 128u : 64u;
    r.tensor_b.roi_size[1] = b_mat_elems;
    r.tensor_b.roi_size[2] = b_batch_total;
    r.tensor_b.roi_size[3] = b_batch_total;
    r.tensor_b.spatial_strides[0] = checked_u32(
        fp8_in ? (2ull * eff_ldb) : static_cast<uint64_t>(eff_ldb),
        "tensor_b.spatial_strides[0]");
    r.tensor_b.spatial_strides[1] = b_mat_elems;
    r.tensor_b.spatial_strides[2] = b_batch_total;
    r.tensor_b.spatial_strides[3] = b_batch_total;
  } else {
    r.tensor_b.valid_elements[0] = k_len;
    r.tensor_b.valid_elements[1] = b_mat_elems;
    r.tensor_b.valid_elements[2] = b_batch_total;
    r.tensor_b.valid_elements[3] = b_batch_total;
    r.tensor_b.valid_elements[4] = b_batch_total;
    r.tensor_b.loop_stride[0] = 0u;
    r.tensor_b.loop_stride[1] =
        (eff_n_steps > 1u)
            ? checked_u32(static_cast<uint64_t>(plan.col_stride) * eff_ldb,
                          "tensor_b.loop_stride[1]")
            : 0u;
    r.tensor_b.loop_stride[2] = plan.stride_b;
    r.tensor_b.loop_stride[3] = b_batch_total;
    r.tensor_b.loop_stride[4] = b_batch_total;
    r.tensor_b.roi_size[0] = k_len;
    r.tensor_b.roi_size[1] = b_mat_elems;
    r.tensor_b.roi_size[2] = b_batch_total;
    r.tensor_b.roi_size[3] = b_batch_total;
    r.tensor_b.spatial_strides[0] = eff_ldb;
    r.tensor_b.spatial_strides[1] = b_mat_elems;
    r.tensor_b.spatial_strides[2] = b_batch_total;
    r.tensor_b.spatial_strides[3] = b_batch_total;
  }

  // 7. Tensor COUT descriptor (0xB0F0 .. 0xB144) (row stride eff_ldc)
  const uint32_t c_mat_elems = checked_u32(
      matrix_span_elems(eff_m_rows, N, eff_ldc, "tensor_cout.valid_elements[1]"),
      "tensor_cout.valid_elements[1]");
  const uint32_t c_batch_total = checked_u32(
      (eff_batches > 1u && plan.stride_c > 0u)
          ? (static_cast<uint64_t>(eff_batches - 1u) * plan.stride_c + c_mat_elems)
          : static_cast<uint64_t>(c_mat_elems),
      "tensor_cout.valid_elements[2]");
  r.tensor_cout.valid_elements[0] = N;
  r.tensor_cout.valid_elements[1] = c_mat_elems;
  r.tensor_cout.valid_elements[2] = c_batch_total;
  r.tensor_cout.valid_elements[3] = c_batch_total;
  r.tensor_cout.valid_elements[4] = c_batch_total;
  r.tensor_cout.loop_stride[0] = plan.col_stride;
  r.tensor_cout.loop_stride[1] =
      (eff_m_steps > 1u)
          ? checked_u32(static_cast<uint64_t>(plan.m_tile_step) * eff_ldc,
                        "tensor_cout.loop_stride[1]")
          : 0u;
  r.tensor_cout.loop_stride[2] = plan.stride_c;
  r.tensor_cout.loop_stride[3] = c_batch_total;
  r.tensor_cout.loop_stride[4] = c_batch_total;
  r.tensor_cout.roi_size[0] = geo.cout_roi_fcd;
  r.tensor_cout.roi_size[1] = c_mat_elems;
  r.tensor_cout.roi_size[2] = c_batch_total;
  r.tensor_cout.roi_size[3] = c_batch_total;
  const uint32_t cout_stride_rows =
      (p.trans_a && geo.kind == MmeGeometry::G_2w2h) ? 1u
      : (p.trans_a && geo.kind == MmeGeometry::G_1w4h) ? 2u
      : geo.cout_spatial_stride_rows;
  r.tensor_cout.spatial_strides[0] = checked_u32(
      static_cast<uint64_t>(cout_stride_rows) * eff_ldc,
      "tensor_cout.spatial_strides[0]");
  r.tensor_cout.spatial_strides[1] = c_mat_elems;
  r.tensor_cout.spatial_strides[2] = c_batch_total;
  r.tensor_cout.spatial_strides[3] = c_batch_total;

  // 8. Sync object (0xB148 .. 0xB158): signal color 0 once per activation (outer_loop end).
  // Matches Gaudi2 master-waits-for-slave signaling (ctrl == 0x0001BF7F).
  r.sync_object.signal_mask0 = 0x3Fu;
  r.sync_object.signal_en0 = 1u;
  r.sync_object.signal_mask1 = 0x3Fu;
  r.sync_object.signal_en1 = 0u;
  r.sync_object.master_wait_for_slv = 1u;
  r.sync_object.slave_send_less2m = 1u;
  r.sync_object.slave_signal_en = 0u;
  r.sync_object.so0_addr = 0u;
  r.sync_object.so0_val.value = 1u;
  r.sync_object.so0_val.op = 1u;  // ADD +1
  r.sync_object.so1_addr = 0u;
  r.sync_object.so1_val.value = 1u;
  r.sync_object.so1_val.op = 1u;

  // OOB coordinate on unused dim 3 cleanly masks out an idle core (even across batches).
  const uint32_t oob_a = plan.active ? 0u : a_batch_total;
  const uint32_t oob_b = plan.active ? 0u : b_batch_total;
  const uint32_t oob_c = plan.active ? 0u : c_batch_total;

  // FCD-routed operand AGU_IN mapping (B for !trans_b, A for trans_a):
  //   BF16/F16: 64 contiguous FCD columns per stream; master = first half, slave = second half.
  //   FP8:      128 FCD columns per port, 2-row interleave (spatial_strides[0] = 2*eff_ld).
  auto fill_fcd_operand_agu = [&](const uint8_t* sbs, uint32_t sb_count,
                                  uint32_t fcd_base, uint32_t eff_ld, uint32_t oob,
                                  const char* field_name) {
    if (!fp8_in) {
      for (uint32_t slave = 0; slave < 2u; ++slave) {
        for (uint32_t i = 0; i < sb_count; ++i) {
          const uint8_t sb = sbs[i];
          const uint32_t fcd = checked_u32(
              static_cast<uint64_t>(fcd_base) +
                  static_cast<uint64_t>(slave * sb_count + i) * 64ull,
              field_name);
          r.agu_in[sb][slave].roi_base_offset[0] = fcd;
          r.agu_in[sb][slave].roi_base_offset[1] = 0u;
          r.agu_in[sb][slave].roi_base_offset[3] = oob;
        }
      }
      return;
    }
    if (sb_count == 1u) {
      // Shared single SB: master reads row 0, slave reads row 1 (2-row K interleave).
      const uint8_t sb = sbs[0];
      r.agu_in[sb][0].roi_base_offset[0] = fcd_base;
      r.agu_in[sb][0].roi_base_offset[1] = 0u;
      r.agu_in[sb][0].roi_base_offset[3] = oob;
      r.agu_in[sb][1].roi_base_offset[0] = fcd_base;
      r.agu_in[sb][1].roi_base_offset[1] = eff_ld;
      r.agu_in[sb][1].roi_base_offset[3] = oob;
      return;
    }
    // 2w2h (sb_count=2): 1 FCD strip/half x 2 spatial rows
    // 4w1h (sb_count=4): 2 FCD strips/half x 2 spatial rows
    const uint32_t fcd_per_half = sb_count / 2u;
    for (uint32_t slave = 0; slave < 2u; ++slave) {
      for (uint32_t i = 0; i < sb_count; ++i) {
        const uint8_t sb = sbs[i];
        const uint32_t fcd_idx = slave * fcd_per_half + (i / 2u);
        const uint32_t row_off = (i % 2u) * eff_ld;
        r.agu_in[sb][slave].roi_base_offset[0] = checked_u32(
            static_cast<uint64_t>(fcd_base) + static_cast<uint64_t>(fcd_idx) * 128ull,
            field_name);
        r.agu_in[sb][slave].roi_base_offset[1] = row_off;
        r.agu_in[sb][slave].roi_base_offset[3] = oob;
      }
    }
  };

  // 9. AGU_IN port programming (0xB15C .. 0xB220)
  // Operand A:
  if (!p.trans_a) {
    //   - 4w1h / 2w2h: interleaved rows 0 .. a_streams-1 with stride a_streams*K.
    //   - 1w4h (hx2=1): two 256-row halves (SB{2,4} = rows 0..3 + 4t;
    //                   SB{3,1} = rows 256..259 + 4t).
    for (uint32_t s = 0; s < a_streams; ++s) {
      const uint8_t sb = geo.a_sbs[s / 2u];
      const uint32_t slave = s % 2u;
      const uint32_t row_off =
          (geo.kind == MmeGeometry::G_1w4h)
              ? ((s < 4u) ? s : (256u + (s - 4u)))
              : s;
      r.agu_in[sb][slave].roi_base_offset[0] = 0u;
      r.agu_in[sb][slave].roi_base_offset[1] = checked_u32(
          static_cast<uint64_t>(row_off) * eff_lda, "agu_in_a.roi_base_offset[1]");
      r.agu_in[sb][slave].roi_base_offset[2] = 0u;
      r.agu_in[sb][slave].roi_base_offset[3] = oob_a;
      r.agu_in[sb][slave].roi_base_offset[4] = 0u;
    }
  } else {
    // trans_a: A is row-major [K, M]; the M strip start (row_base) is routed
    // through agu_in.roi_base_offset[0] (dual of !trans_b operand B).
    fill_fcd_operand_agu(geo.a_sbs, geo.a_sb_count, plan.row_base, eff_lda, oob_a,
                         "agu_in_a.roi_base_offset[0]");
  }

  // Operand B: mapped onto {b_sbs[i]} x {master, slave}.
  if (!p.trans_b) {
    fill_fcd_operand_agu(geo.b_sbs, geo.b_sb_count, plan.col_base, eff_ldb, oob_b,
                         "agu_in_b.roi_base_offset[0]");
  } else {
    // trans_b: row-major B[N, K], base_addr.b shifted by b_strip_byte_off;
    // each stream reads 64 consecutive rows relative to col_base.
    for (uint32_t slave = 0; slave < 2u; ++slave) {
      for (uint32_t i = 0; i < geo.b_sb_count; ++i) {
        const uint8_t sb = geo.b_sbs[i];
        const uint32_t n_row_rel = (slave * geo.b_sb_count + i) * 64u;
        r.agu_in[sb][slave].roi_base_offset[0] = 0u;
        r.agu_in[sb][slave].roi_base_offset[1] = checked_u32(
            static_cast<uint64_t>(n_row_rel) * eff_ldb,
            "agu_in_b.roi_base_offset[1]");
        r.agu_in[sb][slave].roi_base_offset[3] = oob_b;
      }
    }
  }

  // 10. Spatial sizes A & B (0xB224 .. 0xB228)
  // Note: when M-looping (eff_m_steps > 1), each M-step covers a full geo.tile_m
  // height and valid_elements[1] hardware-clamps the final partial tile cleanly.
  const uint32_t step_m = (eff_m_steps > 1u) ? geo.tile_m : single_m;
  if (!p.trans_a) {
    r.spatial_size_a =
        (geo.kind == MmeGeometry::G_1w4h)
            ? (div_ceil_u32(std::min(step_m, 256u), 4u) - 1u)
            : (div_ceil_u32(step_m, a_streams) - 1u);
  } else {
    // Dual of !trans_b operand B: the spatial loop walks the K rows of [K, M]
    // (1 row per step for BF16/F16, 2 interleaved rows per step for FP8).
    r.spatial_size_a = fp8_in ? ((k_len / 2u) - 1u) : (k_len - 1u);
  }
  if (p.trans_b) {
    r.spatial_size_b = 63u;
  } else if (fp8_in) {
    r.spatial_size_b = (k_len / 2u) - 1u;
  } else {
    r.spatial_size_b = k_len - 1u;
  }

  // 11. AGU_COUT ports (0xB22C .. 0xB278) and spatial_size_cout (0xB27C)
  auto set_cout = [&](uint32_t port, uint32_t slave, uint64_t col_off, uint64_t row_off) {
    r.agu_cout[port][slave].roi_base_offset[0] = checked_u32(
        static_cast<uint64_t>(plan.col_base) + col_off,
        "agu_cout.roi_base_offset[0]");
    r.agu_cout[port][slave].roi_base_offset[1] = checked_u32(
        row_off, "agu_cout.roi_base_offset[1]");
    r.agu_cout[port][slave].roi_base_offset[2] = 0u;
    r.agu_cout[port][slave].roi_base_offset[3] = oob_c;
    r.agu_cout[port][slave].roi_base_offset[4] = 0u;
  };
  switch (geo.kind) {
    case MmeGeometry::G_4w1h:
      // 4 FCD x 1 spatial: master writes cols 0..255, slave writes cols 256..511
      set_cout(0, 0,   0ull, 0ull);
      set_cout(1, 0, 128ull, 0ull);
      set_cout(0, 1, 256ull, 0ull);
      set_cout(1, 1, 384ull, 0ull);
      r.spatial_size_cout = step_m - 1u;
      break;
    case MmeGeometry::G_2w2h:
      if (!p.trans_a) {
        // 2 FCD x 2 spatial: master writes even rows, slave writes odd rows
        set_cout(0, 0,   0ull, 0ull);
        set_cout(0, 1,   0ull, static_cast<uint64_t>(eff_ldc));
        set_cout(1, 0, 128ull, 0ull);
        set_cout(1, 1, 128ull, static_cast<uint64_t>(eff_ldc));
        r.spatial_size_cout = div_ceil_u32(step_m, 2u) - 1u;
      } else {
        // trans_a (transA=0, shuffleA=0): master holds contiguous rows 0..127,
        // slave holds contiguous rows 128..255.
        set_cout(0, 0,   0ull, 0ull);
        set_cout(1, 0, 128ull, 0ull);
        set_cout(0, 1,   0ull, 128ull * eff_ldc);
        set_cout(1, 1, 128ull, 128ull * eff_ldc);
        r.spatial_size_cout = std::min(step_m, 128u) - 1u;
      }
      break;
    case MmeGeometry::G_1w4h:
      if (!p.trans_a) {
        // 1 FCD x 4 spatial (hx2=1): 4 interleaved rows across {port0,port1} x {master,slave}
        set_cout(0, 0, 0ull, 0ull);
        set_cout(0, 1, 0ull, 1ull * eff_ldc);
        set_cout(1, 0, 0ull, 2ull * eff_ldc);
        set_cout(1, 1, 0ull, 3ull * eff_ldc);
        r.spatial_size_cout = div_ceil_u32(step_m, 4u) - 1u;
      } else {
        // trans_a (transA=0, shuffleA=0, hx2=1): master holds rows 0..255 (2-row interleave),
        // slave holds rows 256..511 (2-row interleave).
        set_cout(0, 0, 0ull, 0ull);
        set_cout(1, 0, 0ull, 1ull * eff_ldc);
        set_cout(0, 1, 0ull, 256ull * eff_ldc);
        set_cout(1, 1, 0ull, 257ull * eff_ldc);
        r.spatial_size_cout = div_ceil_u32(std::min(step_m, 256u), 2u) - 1u;
      }
      break;
    default:
      r.spatial_size_cout = div_ceil_u32(step_m, geo.cout_spatial_stride_rows) - 1u;
      break;
  }

  // 12. CONV loops (0xB280 .. 0xB288)
  //   dim[0] = M tile loop (A dim1 for !trans_a / dim0 for trans_a, B unused, C dim1)
  //   dim[1] = N tile loop (A unused, B dim0/1, C dim0)
  r.conv.kernel_size_minus_1[0] = static_cast<uint8_t>((eff_m_steps - 1u) & 0xFFu);
  r.conv.kernel_size_minus_1[1] = static_cast<uint8_t>((eff_n_steps - 1u) & 0xFFu);
  r.conv.kernel_size_minus_1[2] = 0u;
  r.conv.kernel_size_minus_1[3] = 0u;
  r.conv.associated_dims[0] = make_assoc_dim(p.trans_a ? 0u : 1u, kMmeUnusedDim, 1u);
  r.conv.associated_dims[1] = make_assoc_dim(kMmeUnusedDim, p.trans_b ? 1u : 0u, 0u);
  r.conv.associated_dims[2] = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 2u);
  r.conv.associated_dims[3] = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 3u);

  // 13. OUTER_LOOP (0xB28C): native 3D Batched GEMM loop (up to 256 batches/act)
  if (eff_batches > 1u) {
    r.outer_loop.associated_dims = make_assoc_dim(
        plan.stride_a > 0u ? 2u : kMmeUnusedDim,
        plan.stride_b > 0u ? 2u : kMmeUnusedDim,
        2u);
    r.outer_loop.size_minus_1 = static_cast<uint8_t>((eff_batches - 1u) & 0xFFu);
  } else {
    r.outer_loop.associated_dims = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 4u);
    r.outer_loop.size_minus_1 = 0u;
  }

  // 14. SB_REPEAT (0xB294)
  if (do_reuse_a) {
    r.sb_repeat.repeat_a_minus_1 = static_cast<uint8_t>(eff_n_steps - 1u);
    r.sb_repeat.repeat_a_mask = kLoopNone;
  }
  if (do_reuse_b) {
    r.sb_repeat.repeat_b_minus_1 = static_cast<uint8_t>(eff_m_steps - 1u);
    r.sb_repeat.repeat_b_mask = kLoopNone;
  }

  // 15. FP8_BIAS (0xB298)
  if (fp8_in) {
    r.fp8_bias.a = (p.dtype_in == DType::F8_152) ? 15u : (p.fp8_bias_a & 0xFu);
    r.fp8_bias.b = (p.dtype_in == DType::F8_152) ? 15u : (p.fp8_bias_b & 0xFu);
  }
  if (is_fp8(p.dtype_out)) {
    r.fp8_bias.out = (p.dtype_out == DType::F8_152) ? 15u : (p.fp8_bias_out & 0x1Fu);
  }

  // 16. RATE_LIMITER (0xB29C)
  r.rate_limiter.agu_a = 4u;
  r.rate_limiter.agu_b = 4u;
  r.rate_limiter.agu_out = 4u;
  r.rate_limiter.eu = 0u;

  // 17. AXI_USER_DATA (0xB2A0): hardware AXI RMW reduction for C += A @ B
  if (plan.rmw_add && plan.store_en) {
    r.axi_user_data.first = make_reduction_cmd(
        MmeReductionOp::Add, MmeReductionRm::RoundNearestEven,
        to_hw_reduction_dtype(p.dtype_out));
    r.axi_user_data.steady = 0u;
    r.axi_user_data.mask = 0u;
  }

  BuiltDesc out{};
  static_assert(sizeof(MmeDescRegs) == sizeof(out.words),
                "MmeDescRegs must match 182 DWORD MmeDesc::words");
  std::memcpy(out.words.data(), &r, sizeof(r));
  out.off_a = plan.addr_a + a_row_byte_off;
  out.off_b = plan.addr_b + b_strip_byte_off;
  out.off_c0 = plan.addr_c + c_row_byte_off;
  out.off_c1 = 0ull;
  // Pitfall #12: every per-descriptor relative offset must preserve 128B alignment
  // of the effective operand address once added to a 128B-aligned caller base.
  if (((out.off_a | out.off_b | out.off_c0 | out.off_c1) & 127ull) != 0ull) {
    throw std::invalid_argument(
        "Gaudi2 MME synthesize: non-128B-aligned per-descriptor operand offset "
        "(off_a=" + std::to_string(out.off_a) + ", off_b=" + std::to_string(out.off_b) +
        ", off_c0=" + std::to_string(out.off_c0) + ")");
  }
  return out;
}

uint32_t choose_k_chunk(const GeometrySpec& geo, const GemmParams& p,
                        uint32_t tile_m_eff, ReuseMode reuse,
                        uint32_t k_align) {
  const uint32_t in_bytes = mme_dtype_bytes(p.dtype_in);
  const bool fp8_in = is_fp8(p.dtype_in);

  uint32_t max_k = p.K;
  if (reuse == ReuseMode::ReuseA) {
    const uint32_t cl_mult = is_a_cl_aligned(p, in_bytes) ? 1u : 2u;
    if (p.trans_a) {
      // Each 128B AGU fetch covers one K row (FP8: two interleaved rows).
      const uint32_t max_cls = kSbMaxCachelines / cl_mult;
      max_k = fp8_in ? (max_cls * 2u) : max_cls;
    } else {
      const uint32_t rows_per_stream =
          (geo.kind == MmeGeometry::G_1w4h)
              ? div_ceil_u32(std::min(tile_m_eff, 256u), 4u)
              : div_ceil_u32(tile_m_eff, 2u * geo.a_sb_count);
      const uint32_t max_cls_per_row = kSbMaxCachelines / std::max(1u, rows_per_stream * cl_mult);
      max_k = (max_cls_per_row * kCachelineBytes) / in_bytes;
    }
  } else if (reuse == ReuseMode::ReuseB) {
    const uint32_t cl_mult = is_b_cl_aligned(p, in_bytes) ? 1u : 2u;
    if (p.trans_b) {
      const uint32_t max_cls_per_row = kSbMaxCachelines / (64u * cl_mult);
      max_k = (max_cls_per_row * kCachelineBytes) / in_bytes;
    } else {
      const uint32_t max_steps = kSbMaxCachelines / cl_mult;
      max_k = fp8_in ? (max_steps * 2u) : max_steps;
    }
  }
  // Align down to 128B CL granularity (and k_align) for clean AXI bursts.
  const uint32_t burst_align = std::max(k_align, kCachelineBytes / in_bytes);
  max_k = (max_k / burst_align) * burst_align;
  if (max_k == 0u) max_k = burst_align;
  return std::min(p.K, max_k);
}

bool should_prefer_b_reuse(uint32_t m_tiles, uint32_t n_tiles,
                           double a_elems, double b_elems) {
  // Exact dual-MME HBM read comparison (accounting for cross-core A replication when n_tiles >= 2):
  //   ReuseB reads: n_tiles * A + B   (disjoint N-tiles across MME0/MME1, zero B replication)
  //   ReuseA reads: 2 * A + m_tiles * B
  // ReuseB reads strictly fewer bytes iff (m_tiles - 1) * B > (n_tiles - 2) * A.
  if (m_tiles <= 1u) return false;
  if (n_tiles <= 2u) return true;
  return static_cast<double>(m_tiles - 1u) * b_elems >
         static_cast<double>(n_tiles - 2u) * a_elems;
}

MmeGeometry select_geometry_impl(const GemmParams& p) {
  if (p.geometry != MmeGeometry::Auto) {
    return p.geometry;
  }
  if (p.M == 0u || p.N == 0u || p.K == 0u) {
    return MmeGeometry::G_2w2h;
  }
  validate_mme_input_dtype(p.dtype_in);

  const uint32_t in_bytes_u32 = mme_dtype_bytes(p.dtype_in);
  const double in_bytes = static_cast<double>(in_bytes_u32);
  const bool fp8_in = is_fp8(p.dtype_in);

  // Wave 1.5 R1-3 (silicon-calibrated on Gaudi2 HL-225 m0):
  //   1) Narrow matrices (256 < N <= 512, M <= 128: gate N=384, wkv/comp N=512):
  //      G_4w1h leaves MME1 100% idle (1 N-tile); G_2w2h wakes MME1 (2 N-tiles) -> +7..13% proven win.
  //   2) Wide matrices (N > 512, e.g. MoE W13 N=4608, sh.w13 N=1536/1152, MoE W2 N=5120):
  //      - M <= 128: G_4w1h keeps BOTH Master+Slave EUs active (width 512) and uses 4 B-SB ports/core;
  //        G_2w2h leaves Slave EU (rows 128..255) idle AND halves B-SB ports/core -> silicon-proven
  //        -10% slower on N=4608 for M=32/64/96/128 (25.7-26.3 us vs 23.0-24.1 us)!
  //      - 129 <= M <= 256 (K >= 1024): G_2w2h activates Slave EU and halves B-weight HBM rereads
  //        -> silicon-proven +36% (1.36x: 36.5 -> 27.0 us) on N=4608 M=256!
  if (p.batch == 1u && !p.single_engine0 && p.K >= 512u) {
    if (p.N > 256u && p.N <= 512u && p.M <= 128u) {
      return MmeGeometry::G_2w2h;
    }
    if (p.N > 512u) {
      if (p.M <= 128u) return MmeGeometry::G_4w1h;
      if (p.M <= 256u && p.K >= 1024u) return MmeGeometry::G_2w2h;
    }
  }

  const double a_elems = static_cast<double>(p.M) * static_cast<double>(p.K);
  const double b_elems = static_cast<double>(p.K) * static_cast<double>(p.N);
  const double a_bytes = a_elems * in_bytes;
  const double b_bytes = b_elems * in_bytes;

  // Gaudi2 dual-MME hardware Roofline constants:
  //   - Systolic compute peak: 432 TFLOPS (BF16/FP16) / 865 TFLOPS (FP8)
  //   - Aggregate HBM2E bandwidth: 2.45 TB/s
  //   - Per-SB-port bandwidth across 2 MME cores: ~0.75 TB/s per SB port pair
  //     (4 SB ports saturate full 2.45 TB/s; 2 SB ports ~1.50 TB/s; 1 SB port ~0.75 TB/s).
  constexpr double kHbmPeakBps = 2.45e12;
  constexpr double kSbPortPairBps = 0.75e12;
  constexpr double kStripOverheadS = 1.0e-6;  // ~1 us per distinct SB strip reload
  const double peak_flops = fp8_in ? 865.0e12 : 432.0e12;
  const double tile_flops = 2.0 * 2.0 * 65536.0 * static_cast<double>(p.K);

  MmeGeometry best = MmeGeometry::G_2w2h;
  double best_score = std::numeric_limits<double>::infinity();

  for (const auto& g : kGeoSpecs) {
    const uint32_t m_tiles = div_ceil_u32(p.M, g.tile_m);
    const uint32_t n_tiles = div_ceil_u32(p.N, g.tile_n);
    const uint64_t total_tiles = static_cast<uint64_t>(m_tiles) * n_tiles;
    double dual_slots = static_cast<double>(div_ceil_u64(total_tiles, 2ull));
    bool use_batch_split = false;
    if (p.batch >= 2u && (total_tiles % 2ull == 1ull)) {
      const uint64_t b0_cnt = (static_cast<uint64_t>(p.batch) + 1ull) / 2ull;
      const double bs_slots =
          static_cast<double>(total_tiles * b0_cnt) / static_cast<double>(p.batch);
      if (bs_slots < dual_slots) {
        dual_slots = bs_slots;
        use_batch_split = true;
      }
    }

    // Average fraction of the 2 MME cores active across this schedule:
    //   - Single tile with batch==1: 1/2 = 0.5 (MME1 idle -> only 1 core's SB ports active)
    //   - Single tile with batch>=2 (50/50 batch-split): 1.0 (both MME cores active)
    //   - Even total_tiles: 1.0; odd total_tiles (e.g. 3 tiles): 3/4 = 0.75.
    // On Gaudi2's shared HBW ring, aggregate HBM ceiling stays kHbmPeakBps while
    // per-operand SB port bandwidth scales linearly with active_core_frac.
    const double active_core_frac =
        std::min(1.0, static_cast<double>(total_tiles) / (2.0 * dual_slots));
    const double eff_hbm_bps = kHbmPeakBps;
    const double eff_sb_pair_bps = active_core_frac * kSbPortPairBps;

    // Evaluate the exact reuse schedule build_activations() will emit.
    const bool use_b_reuse = should_prefer_b_reuse(m_tiles, n_tiles, a_elems, b_elems);
    // When !fp8_in and 4w1h has N <= 256, the SLAVE half's B SBs (cols 256..511) are OOB.
    const double eff_b_sbs =
        (!fp8_in && g.kind == MmeGeometry::G_4w1h && p.N <= 256u)
            ? 2.0
            : static_cast<double>(g.b_sb_count);

    double mem_s = 0.0;
    uint32_t strips = 1u;
    if (use_b_reuse) {
      const bool b_fits_sb =
          b_sb_cachelines(g, p, fp8_in, p.K, in_bytes_u32) <= kSbMaxCachelines;
      const uint32_t max_m_per_act =
          (!b_fits_sb && p.batch == 1u) ? kEuAccumBanks : kSbMaxRepeatSteps;
      const uint32_t max_m_group =
          (n_tiles == 1u) ? (2u * max_m_per_act) : max_m_per_act;
      const uint32_t b_rereads = div_ceil_u32(m_tiles, max_m_group);
      const double a_read = static_cast<double>(n_tiles) * a_bytes;
      // When n_tiles == 1 and m_tiles >= 2 without batch-split, MME0 and MME1 run
      // distinct M-tiles with the same B-tile; each core independently reads B from HBM.
      const double b_core_mult =
          (n_tiles == 1u && m_tiles >= 2u && !use_batch_split) ? 2.0 : 1.0;
      const double b_read = b_core_mult * static_cast<double>(b_rereads) * b_bytes;
      mem_s = std::max({
          (a_read + b_read) / eff_hbm_bps,
          a_read / std::min(eff_hbm_bps, static_cast<double>(g.a_sb_count) * eff_sb_pair_bps),
          b_read / std::min(eff_hbm_bps, eff_b_sbs * eff_sb_pair_bps),
      });
      strips = (n_tiles == 1u) ? b_rereads : (div_ceil_u32(n_tiles, 2u) * b_rereads);
    } else {
      const bool a_fits_sb =
          a_sb_cachelines(g, p, std::min(g.tile_m, p.M), p.K, in_bytes_u32) <= kSbMaxCachelines;
      const uint32_t max_n_group =
          (!a_fits_sb && p.batch == 1u) ? (2u * kEuAccumBanks) : (2u * kSbMaxRepeatSteps);
      const uint32_t a_rereads = div_ceil_u32(n_tiles, max_n_group);
      // When n_tiles >= 2 without batch-split, MME0 and MME1 split N-tiles and each
      // core independently reads the shared A strip from HBM.
      const double a_core_mult = (n_tiles >= 2u && !use_batch_split) ? 2.0 : 1.0;
      const double a_read = a_core_mult * static_cast<double>(a_rereads) * a_bytes;
      const double b_read = static_cast<double>(m_tiles) * b_bytes;
      mem_s = std::max({
          (a_read + b_read) / eff_hbm_bps,
          a_read / std::min(eff_hbm_bps, static_cast<double>(g.a_sb_count) * eff_sb_pair_bps),
          b_read / std::min(eff_hbm_bps, eff_b_sbs * eff_sb_pair_bps),
      });
      strips = m_tiles * a_rereads;
    }

    // Account for slave-EU OOB zero-fill when M <= tile_m/2 on vertical-EU geometries (G_2w2h / G_1w4h).
    const double active_eu_frac =
        (g.kind == MmeGeometry::G_2w2h && p.M <= 128u) ? 0.5
        : ((g.kind == MmeGeometry::G_1w4h && p.M <= 256u) ? 0.5 : 1.0);
    const double compute_s = dual_slots * tile_flops / (peak_flops * active_eu_frac);
    const double base_s =
        std::max(compute_s, mem_s) + static_cast<double>(strips) * kStripOverheadS;

    // Total per-tile operand perimeter (512 for square 2w2h vs 640 for 4w1h/1w4h)
    // and hx2 double-height pipeline overhead cleanly break compute/port ties in
    // favor of symmetric 2w2h while preserving 4w1h for decode and 1w4h for tall-narrow.
    const double perim_penalty =
        (g.kind == MmeGeometry::G_2w2h) ? 0.0 : (g.hx2 ? 0.04 : 0.02);
    const double score = base_s * (1.0 + perim_penalty) +
                         0.02 * (compute_s + mem_s) +
                         1e-9 * static_cast<double>(total_tiles);
    if (score < best_score) {
      best_score = score;
      best = g.kind;
    }
  }
  return best;
}

ResolvedLayout resolve_layout(const GemmParams& p) {
  if (p.M == 0u || p.N == 0u || p.K == 0u) {
    throw std::invalid_argument("GEMM dimensions M, N, K must be > 0");
  }
  if (p.batch == 0u) {
    throw std::invalid_argument("GEMM batch size must be > 0");
  }
  validate_mme_input_dtype(p.dtype_in);
  validate_mme_output_dtype(p.dtype_out);
  if (p.accumulate) {
    (void)to_hw_reduction_dtype(p.dtype_out);  // BF16/F16/F32/F8_152 only
  }
  const uint32_t k_align = is_fp8(p.dtype_in) ? 16u : 8u;
  if (p.K % k_align != 0u) {
    throw std::invalid_argument("GEMM K must be aligned to hardware CD granularity");
  }

  const uint32_t a_rows = p.trans_a ? p.K : p.M;
  const uint32_t a_fcd  = p.trans_a ? p.M : p.K;
  const uint32_t b_rows = p.trans_b ? p.N : p.K;
  const uint32_t b_fcd  = p.trans_b ? p.K : p.N;

  ResolvedLayout lay{};
  lay.in_bytes = mme_dtype_bytes(p.dtype_in);
  lay.out_bytes = mme_dtype_bytes(p.dtype_out);
  lay.eff_lda = (p.lda == 0u) ? a_fcd : p.lda;
  lay.eff_ldb = (p.ldb == 0u) ? b_fcd : p.ldb;
  lay.eff_ldc = (p.ldc == 0u) ? p.N : p.ldc;

  if (lay.eff_lda < a_fcd) {
    throw std::invalid_argument(
        p.trans_a ? "GEMM lda (trans_a=true) must be 0 or >= M"
                  : "GEMM lda must be 0 or >= K");
  }
  if (lay.eff_ldb < b_fcd) {
    throw std::invalid_argument(
        p.trans_b ? "GEMM ldb (trans_b=true) must be 0 or >= K"
                  : "GEMM ldb (trans_b=false) must be 0 or >= N");
  }
  if (lay.eff_ldc < p.N) {
    throw std::invalid_argument("GEMM ldc must be 0 or >= N");
  }

  lay.a_mat_elems = matrix_span_elems(a_rows, a_fcd, lay.eff_lda, "A matrix span");
  lay.b_mat_elems = matrix_span_elems(b_rows, b_fcd, lay.eff_ldb, "B matrix span");
  lay.c_mat_elems = matrix_span_elems(p.M, p.N, lay.eff_ldc, "C matrix span");

  lay.stride_a = (p.stride_a < 0)
                     ? checked_mul_u64(a_rows, lay.eff_lda, "default stride_a")
                     : static_cast<uint64_t>(p.stride_a);
  lay.stride_b = (p.stride_b < 0)
                     ? checked_mul_u64(b_rows, lay.eff_ldb, "default stride_b")
                     : static_cast<uint64_t>(p.stride_b);
  lay.stride_c = (p.stride_c < 0)
                     ? checked_mul_u64(p.M, lay.eff_ldc, "default stride_c")
                     : static_cast<uint64_t>(p.stride_c);

  if (p.batch > 1u) {
    if (lay.stride_c == 0ull) {
      throw std::invalid_argument("Batched GEMM cannot broadcast output stride_c == 0");
    }
    const uint64_t bm1 = static_cast<uint64_t>(p.batch - 1u);
    const bool batch_major_ok = (lay.stride_c >= lay.c_mat_elems);
    bool row_interleaved_ok = false;
    if (lay.stride_c >= p.N) {
      const uint64_t headroom = static_cast<uint64_t>(lay.eff_ldc - p.N);
      row_interleaved_ok = (bm1 <= headroom / lay.stride_c);
    }
    if (!batch_major_ok && !row_interleaved_ok) {
      throw std::invalid_argument(
          "Batched GEMM output batches overlap: require stride_c >= (M - 1) * eff_ldc + N "
          "(batch-major) or stride_c >= N && (batch - 1) * stride_c + N <= eff_ldc "
          "(row-interleaved)");
    }
  }
  return lay;
}

// Native Gaudi2 packed BGEMM fast path (verified bit-exact against Synapse dumps):
//   - 4x BGEMM (bgemm=1, doubleAccums=0, hx2=1): M<=64, N<=64, batch>=4 (4 batches/core)
//   - 2x BGEMM (bgemm=0, doubleAccums=1, hx2=1): M<=128, N<=128, batch>=2 (2 batches/core)
// Uses independent EU halves (kEuCtrlBgemm = 0x000D801D) and conv.dim[2] batch loop
// so up to 256*8=2048 (4x) or 256*4=1024 (2x) batches execute in a single activation.
bool try_build_packed_bgemm(const GemmParams& p, const ResolvedLayout& lay,
                            std::vector<Activation>& out_acts) {
  if (p.geometry != MmeGeometry::Auto || is_fp8(p.dtype_in) || p.batch < 2u) {
    return false;
  }
  if (lay.stride_a == 0ull || lay.stride_b == 0ull || lay.stride_c < lay.c_mat_elems) {
    return false;
  }
  const bool use_4x = (p.M <= 64u && p.N <= 64u && p.batch >= 4u);
  const bool use_2x = !use_4x && (p.M <= 128u && p.N <= 128u && p.batch >= 2u);
  if (!use_4x && !use_2x) {
    return false;
  }

  const uint32_t lanes_per_core = use_4x ? 4u : 2u;
  const uint32_t num_cores = p.single_engine0 ? 1u : 2u;
  const uint32_t batches_per_iter = lanes_per_core * num_cores;

  uint64_t max_iters = kMaxConvLoopSteps;
  auto clamp_iters = [&](uint64_t stride, uint64_t mat_elems) -> bool {
    const uint64_t step_s = static_cast<uint64_t>(batches_per_iter) * stride;
    const uint64_t extra = (mat_elems > stride) ? (mat_elems - stride) : 0ull;
    if (step_s == 0ull || step_s > UINT32_MAX || extra > UINT32_MAX) return false;
    const uint64_t lim = (UINT32_MAX - extra) / step_s;
    if (lim == 0ull) return false;
    max_iters = std::min(max_iters, lim);
    return true;
  };
  if (!clamp_iters(lay.stride_a, lay.a_mat_elems) ||
      !clamp_iters(lay.stride_b, lay.b_mat_elems) ||
      !clamp_iters(lay.stride_c, lay.c_mat_elems)) {
    return false;
  }
  const uint32_t max_b_chunk = static_cast<uint32_t>(max_iters) * batches_per_iter;
  if (max_b_chunk < p.batch) {
    const uint64_t a_chk = static_cast<uint64_t>(max_b_chunk) * lay.stride_a * lay.in_bytes;
    const uint64_t b_chk = static_cast<uint64_t>(max_b_chunk) * lay.stride_b * lay.in_bytes;
    const uint64_t c_chk = static_cast<uint64_t>(max_b_chunk) * lay.stride_c * lay.out_bytes;
    if (((a_chk | b_chk | c_chk) & 127ull) != 0ull) {
      return false;
    }
  }

  const uint32_t sa = static_cast<uint32_t>(lay.stride_a);
  const uint32_t sb = static_cast<uint32_t>(lay.stride_b);
  const uint32_t sc = static_cast<uint32_t>(lay.stride_c);
  const uint32_t a_mat = static_cast<uint32_t>(lay.a_mat_elems);
  const uint32_t b_mat = static_cast<uint32_t>(lay.b_mat_elems);
  const uint32_t c_mat = static_cast<uint32_t>(lay.c_mat_elems);

  for (uint32_t b0 = 0u; b0 < p.batch; b0 += max_b_chunk) {
    const uint32_t b_chunk = std::min(max_b_chunk, p.batch - b0);
    const uint32_t iters = div_ceil_u32(b_chunk, batches_per_iter);
    const uint64_t base_a = static_cast<uint64_t>(b0) * lay.stride_a * lay.in_bytes;
    const uint64_t base_b = static_cast<uint64_t>(b0) * lay.stride_b * lay.in_bytes;
    const uint64_t base_c = static_cast<uint64_t>(b0) * lay.stride_c * lay.out_bytes;

    const uint32_t a_val2 = static_cast<uint32_t>(static_cast<uint64_t>(b_chunk - 1u) * sa + a_mat);
    const uint32_t b_val2 = static_cast<uint32_t>(static_cast<uint64_t>(b_chunk - 1u) * sb + b_mat);
    const uint32_t c_val2 = static_cast<uint32_t>(static_cast<uint64_t>(b_chunk - 1u) * sc + c_mat);
    const uint32_t a_roi2 = std::max(a_val2, iters * batches_per_iter * sa);
    const uint32_t b_roi2 = std::max(b_val2, iters * batches_per_iter * sb);
    const uint32_t c_roi2 = std::max(c_val2, iters * batches_per_iter * sc);

    auto build_bgemm_core = [&](uint32_t core) -> BuiltDesc {
      MmeDescRegs r{};
      r.base_addr.cout1 = 0ull;
      r.base_addr.cout0 = 0ull;
      r.base_addr.a     = 0ull;
      r.base_addr.b     = 0ull;

      auto make_brain = []() {
        MmeBrainUnit u{};
        u.loop_mask = kLoopNone;
        u.master_en = 1u;
        u.slave_en  = 1u;
        return u;
      };
      r.brains.agu_a    = make_brain();
      r.brains.agu_b    = make_brain();
      r.brains.agu_out0 = make_brain();
      r.brains.agu_out1 = make_brain();
      r.brains.eu       = make_brain();
      r.brains.ap       = make_brain();
      r.brains.shuffle_a     = use_4x ? 0u : (p.trans_a ? 0u : 1u);
      r.brains.bgemm         = use_4x ? 1u : 0u;
      r.brains.sb_a_cache_en = 1u;
      r.brains.sb_b_cache_en = 1u;
      r.brains.relu_en       = p.relu ? 1u : 0u;

      r.header.trans_a       = p.trans_a ? 0u : 1u;
      r.header.trans_b       = p.trans_b ? 1u : 0u;
      r.header.agu_reads_a   = 0x11u;
      r.header.agu_reads_b   = 0x0Cu;
      r.header.double_accums = use_4x ? 0u : 1u;
      r.header.store_en0     = 1u;
      r.header.store_en1     = 0u;
      r.header.data_type_in  = static_cast<uint32_t>(to_hw_dtype(p.dtype_in));
      r.header.data_type_out = static_cast<uint32_t>(to_hw_dtype(p.dtype_out));
      r.header.hx2           = 1u;
      r.header.partial_height_loop_a = kLoopConv1;
      r.header.partial_height_loop_b = kLoopConv0;

      r.ctrl.eus[0].raw = kEuCtrlBgemm;
      r.ctrl.eus[1].raw = kEuCtrlBgemm;

      r.tensor_a.valid_elements[0] = p.trans_a ? p.M : p.K;
      r.tensor_a.valid_elements[1] = a_mat;
      r.tensor_a.valid_elements[2] = a_val2;
      r.tensor_a.valid_elements[3] = a_val2;
      r.tensor_a.valid_elements[4] = a_val2;
      r.tensor_a.loop_stride[0] = 0u;
      r.tensor_a.loop_stride[1] = 0u;
      r.tensor_a.loop_stride[2] = batches_per_iter * sa;
      r.tensor_a.loop_stride[3] = a_val2;
      r.tensor_a.loop_stride[4] = a_val2;
      r.tensor_a.roi_size[0] = p.trans_a ? 64u : p.K;
      r.tensor_a.roi_size[1] = a_mat;
      r.tensor_a.roi_size[2] = a_roi2;
      r.tensor_a.roi_size[3] = a_val2;
      r.tensor_a.spatial_strides[0] = (!use_4x && !p.trans_a) ? (2u * lay.eff_lda) : lay.eff_lda;
      r.tensor_a.spatial_strides[1] = a_mat;
      r.tensor_a.spatial_strides[2] = a_val2;
      r.tensor_a.spatial_strides[3] = a_val2;

      r.tensor_b.valid_elements[0] = p.trans_b ? p.K : p.N;
      r.tensor_b.valid_elements[1] = b_mat;
      r.tensor_b.valid_elements[2] = b_val2;
      r.tensor_b.valid_elements[3] = b_val2;
      r.tensor_b.valid_elements[4] = b_val2;
      r.tensor_b.loop_stride[0] = 0u;
      r.tensor_b.loop_stride[1] = 0u;
      r.tensor_b.loop_stride[2] = batches_per_iter * sb;
      r.tensor_b.loop_stride[3] = b_val2;
      r.tensor_b.loop_stride[4] = b_val2;
      r.tensor_b.roi_size[0] = p.trans_b ? p.K : 64u;
      r.tensor_b.roi_size[1] = b_mat;
      r.tensor_b.roi_size[2] = b_roi2;
      r.tensor_b.roi_size[3] = b_val2;
      r.tensor_b.spatial_strides[0] = lay.eff_ldb;
      r.tensor_b.spatial_strides[1] = b_mat;
      r.tensor_b.spatial_strides[2] = b_val2;
      r.tensor_b.spatial_strides[3] = b_val2;

      r.tensor_cout.valid_elements[0] = p.N;
      r.tensor_cout.valid_elements[1] = c_mat;
      r.tensor_cout.valid_elements[2] = c_val2;
      r.tensor_cout.valid_elements[3] = c_val2;
      r.tensor_cout.valid_elements[4] = c_val2;
      r.tensor_cout.loop_stride[0] = 0u;
      r.tensor_cout.loop_stride[1] = 0u;
      r.tensor_cout.loop_stride[2] = batches_per_iter * sc;
      r.tensor_cout.loop_stride[3] = c_val2;
      r.tensor_cout.loop_stride[4] = c_val2;
      r.tensor_cout.roi_size[0] = use_4x ? p.N : 128u;
      r.tensor_cout.roi_size[1] = c_mat;
      r.tensor_cout.roi_size[2] = c_roi2;
      r.tensor_cout.roi_size[3] = c_val2;
      r.tensor_cout.spatial_strides[0] = use_4x ? lay.eff_ldc : (2u * lay.eff_ldc);
      r.tensor_cout.spatial_strides[1] = c_mat;
      r.tensor_cout.spatial_strides[2] = c_val2;
      r.tensor_cout.spatial_strides[3] = c_val2;

      r.sync_object.signal_mask0 = 0x3Fu;
      r.sync_object.signal_en0 = 1u;
      r.sync_object.signal_mask1 = 0x3Fu;
      r.sync_object.signal_en1 = 0u;
      r.sync_object.master_wait_for_slv = 1u;
      r.sync_object.slave_send_less2m = 1u;
      r.sync_object.slave_signal_en = 0u;
      r.sync_object.so0_addr = 0u;
      r.sync_object.so0_val.value = 1u;
      r.sync_object.so0_val.op = 1u;
      r.sync_object.so1_addr = 0u;
      r.sync_object.so1_val.value = 1u;
      r.sync_object.so1_val.op = 1u;

      if (use_4x) {
        const uint32_t b_base = core * 4u;
        r.agu_in[0][0].roi_base_offset[2] = (b_base + 0u) * sa;
        r.agu_in[4][0].roi_base_offset[2] = (b_base + 1u) * sa;
        r.agu_in[0][1].roi_base_offset[2] = (b_base + 2u) * sa;
        r.agu_in[4][1].roi_base_offset[2] = (b_base + 3u) * sa;

        r.agu_in[2][0].roi_base_offset[2] = (b_base + 0u) * sb;
        r.agu_in[3][0].roi_base_offset[2] = (b_base + 1u) * sb;
        r.agu_in[2][1].roi_base_offset[2] = (b_base + 2u) * sb;
        r.agu_in[3][1].roi_base_offset[2] = (b_base + 3u) * sb;

        r.agu_cout[0][0].roi_base_offset[2] = (b_base + 0u) * sc;
        r.agu_cout[1][0].roi_base_offset[2] = (b_base + 1u) * sc;
        r.agu_cout[0][1].roi_base_offset[2] = (b_base + 2u) * sc;
        r.agu_cout[1][1].roi_base_offset[2] = (b_base + 3u) * sc;

        r.spatial_size_a = p.trans_a ? (p.K - 1u) : (p.M - 1u);
        r.spatial_size_b = p.trans_b ? (p.N - 1u) : (p.K - 1u);
        r.spatial_size_cout = p.M - 1u;
      } else {
        const uint32_t b_base = core * 2u;
        for (uint32_t slave = 0u; slave < 2u; ++slave) {
          const uint32_t bi = b_base + slave;
          if (!p.trans_a) {
            r.agu_in[0][slave].roi_base_offset[2] = bi * sa;
            r.agu_in[4][slave].roi_base_offset[1] = lay.eff_lda;
            r.agu_in[4][slave].roi_base_offset[2] = bi * sa;
          } else {
            r.agu_in[0][slave].roi_base_offset[2] = bi * sa;
            r.agu_in[4][slave].roi_base_offset[0] = 64u;
            r.agu_in[4][slave].roi_base_offset[2] = bi * sa;
          }
          if (!p.trans_b) {
            r.agu_in[2][slave].roi_base_offset[2] = bi * sb;
            r.agu_in[3][slave].roi_base_offset[0] = 64u;
            r.agu_in[3][slave].roi_base_offset[2] = bi * sb;
          } else {
            r.agu_in[2][slave].roi_base_offset[2] = bi * sb;
            r.agu_in[3][slave].roi_base_offset[1] = 64u * lay.eff_ldb;
            r.agu_in[3][slave].roi_base_offset[2] = bi * sb;
          }
          r.agu_cout[0][slave].roi_base_offset[2] = bi * sc;
          r.agu_cout[1][slave].roi_base_offset[1] = lay.eff_ldc;
          r.agu_cout[1][slave].roi_base_offset[2] = bi * sc;
        }
        r.spatial_size_a = p.trans_a ? (p.K - 1u) : (div_ceil_u32(p.M, 2u) - 1u);
        r.spatial_size_b = p.trans_b ? (std::min(p.N, 64u) - 1u) : (p.K - 1u);
        r.spatial_size_cout = div_ceil_u32(p.M, 2u) - 1u;
      }

      r.conv.kernel_size_minus_1[0] = 0u;
      r.conv.kernel_size_minus_1[1] = 0u;
      r.conv.kernel_size_minus_1[2] = static_cast<uint8_t>((iters - 1u) & 0xFFu);
      r.conv.kernel_size_minus_1[3] = 0u;
      r.conv.associated_dims[0] = make_assoc_dim(kMmeUnusedDim, p.trans_b ? 1u : 0u, 0u);
      r.conv.associated_dims[1] = make_assoc_dim(p.trans_a ? 0u : 1u, kMmeUnusedDim, 1u);
      r.conv.associated_dims[2] = make_assoc_dim(2u, 2u, 2u);
      r.conv.associated_dims[3] = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 3u);

      r.outer_loop.associated_dims = make_assoc_dim(kMmeUnusedDim, kMmeUnusedDim, 4u);
      r.outer_loop.size_minus_1 = 0u;

      r.rate_limiter.agu_a = 4u;
      r.rate_limiter.agu_b = 4u;
      r.rate_limiter.agu_out = 4u;
      r.rate_limiter.eu = 0u;

      if (p.accumulate) {
        r.axi_user_data.first = make_reduction_cmd(
            MmeReductionOp::Add, MmeReductionRm::RoundNearestEven,
            to_hw_reduction_dtype(p.dtype_out));
        r.axi_user_data.steady = 0u;
        r.axi_user_data.mask = 0u;
      }

      BuiltDesc out{};
      std::memcpy(out.words.data(), &r, sizeof(r));
      out.off_a = base_a;
      out.off_b = base_b;
      out.off_c0 = base_c;
      out.off_c1 = 0ull;
      if (((out.off_a | out.off_b | out.off_c0 | out.off_c1) & 127ull) != 0ull) {
        throw std::invalid_argument(
            "Gaudi2 MME synthesize (BGEMM): non-128B-aligned per-descriptor operand offset");
      }
      return out;
    };

    Activation act{};
    act.mme[0] = build_bgemm_core(0u);
    if (!p.single_engine0) {
      act.mme[1] = build_bgemm_core(1u);
    }
    out_acts.push_back(std::move(act));
  }
  return true;
}

std::vector<Activation> build_activations(const GemmParams& p, const ResolvedLayout& lay) {
  std::vector<Activation> acts;
  if (try_build_packed_bgemm(p, lay, acts)) {
    return acts;
  }
  const uint32_t in_bytes = lay.in_bytes;
  const uint32_t out_bytes = lay.out_bytes;
  const uint32_t eff_lda = lay.eff_lda;
  const uint32_t eff_ldb = lay.eff_ldb;
  const uint32_t eff_ldc = lay.eff_ldc;
  // Pitfall #12: K chunks must keep k_chunk * in_bytes a multiple of 128B.
  const uint32_t k_chunk_align = is_fp8(p.dtype_in) ? 128u : 64u;

  const uint64_t sa64 = lay.stride_a;
  const uint64_t sb64 = lay.stride_b;
  const uint64_t sc64 = lay.stride_c;

  const MmeGeometry resolved = select_geometry_impl(p);
  const GeometrySpec& geo = get_geo_spec(resolved);

  const uint32_t total_m_tiles = div_ceil_u32(p.M, geo.tile_m);
  const uint32_t total_n_tiles = div_ceil_u32(p.N, geo.tile_n);

  // OOB-masked idle core plan (keeps hardware descriptors well-formed so the
  // idle engine still executes and signals its sync object exactly once).
  auto inactive_plan = [&]() {
    CoreTilePlan cp{};
    cp.active = false;
    cp.m_rows = 1u;
    cp.m_tile_step = geo.tile_m;
    cp.m_steps = 1u;
    cp.col_stride = geo.tile_n;
    cp.n_steps = 1u;
    return cp;
  };

  // Choose maximum safe hardware batch chunk per OUTER_LOOP activation so all
  // 32-bit MME tensor valid_elements / loop_stride fields stay strictly in range.
  uint32_t max_batch_chunk = std::min(p.batch, kMaxOuterLoopBatches);
  auto clamp_batch_for_tensor = [&](uint64_t stride, uint64_t mat_elems) {
    if (stride == 0ull || max_batch_chunk <= 1u) return;
    if (stride > UINT32_MAX || mat_elems > UINT32_MAX) {
      max_batch_chunk = 1u;
      return;
    }
    const uint64_t headroom = UINT32_MAX - mat_elems;
    const uint64_t max_steps = headroom / stride + 1ull;
    max_batch_chunk = static_cast<uint32_t>(
        std::min<uint64_t>(max_batch_chunk, std::max<uint64_t>(1ull, max_steps)));
  };
  clamp_batch_for_tensor(sa64, lay.a_mat_elems);
  clamp_batch_for_tensor(sb64, lay.b_mat_elems);
  clamp_batch_for_tensor(sc64, lay.c_mat_elems);

  // Pick reuse axis using the exact same policy helper modeled by select_geometry_impl().
  const double a_cost = static_cast<double>(p.M) * static_cast<double>(p.K);
  const double b_cost = static_cast<double>(p.K) * static_cast<double>(p.N);
  const bool prefer_b_reuse =
      should_prefer_b_reuse(total_m_tiles, total_n_tiles, a_cost, b_cost);

  for (uint32_t b0 = 0u; b0 < p.batch; b0 += max_batch_chunk) {
    const uint32_t b_chunk = std::min(max_batch_chunk, p.batch - b0);
    const uint64_t base_a = b0 * sa64 * in_bytes;
    const uint64_t base_b = b0 * sb64 * in_bytes;
    const uint64_t base_c = b0 * sc64 * out_bytes;
    const uint32_t sa = (b_chunk > 1u) ? static_cast<uint32_t>(sa64) : 0u;
    const uint32_t sb = (b_chunk > 1u) ? static_cast<uint32_t>(sb64) : 0u;
    const uint32_t sc = (b_chunk > 1u) ? static_cast<uint32_t>(sc64) : 0u;

    // Dual-core batch-split parameters: when b_chunk >= 2 and per-batch tiles are odd,
    // assigning even batches (0,2,...) to MME0 and odd batches (1,3,...) to MME1
    // eliminates Core 1 idle bubbles and avoids duplicate operand reads across cores.
    const uint32_t b0_cnt = (b_chunk + 1u) / 2u;
    const uint32_t b1_cnt = b_chunk / 2u;
    const bool can_split_batch =
        (b_chunk >= 2u) && !p.single_engine0 &&
        (b0_cnt <= 1u ||
         (sa64 <= UINT32_MAX / 2ull &&
          sb64 <= UINT32_MAX / 2ull &&
          sc64 <= UINT32_MAX / 2ull)) &&
        // Pitfall #12: the core-1 base shift must stay 128B-aligned.
        (sa64 % (kCachelineBytes / in_bytes) == 0ull) &&
        (sb64 % (kCachelineBytes / in_bytes) == 0ull) &&
        (sc64 % (kCachelineBytes / out_bytes) == 0ull);
    const uint32_t sa_ev = (b0_cnt > 1u) ? static_cast<uint32_t>(2ull * sa64) : 0u;
    const uint32_t sb_ev = (b0_cnt > 1u) ? static_cast<uint32_t>(2ull * sb64) : 0u;
    const uint32_t sc_ev = (b0_cnt > 1u) ? static_cast<uint32_t>(2ull * sc64) : 0u;
    const uint32_t sa_od = (b1_cnt > 1u) ? static_cast<uint32_t>(2ull * sa64) : 0u;
    const uint32_t sb_od = (b1_cnt > 1u) ? static_cast<uint32_t>(2ull * sb64) : 0u;
    const uint32_t sc_od = (b1_cnt > 1u) ? static_cast<uint32_t>(2ull * sc64) : 0u;

    // Emit a pair of core plans, optionally K-chunked with on-chip EU FP32
    // accumulation when K exceeds single-SB capacity and SB reuse is active.
    auto emit_pair = [&](CoreTilePlan p0, CoreTilePlan p1) {
      const bool has_reuse = (p0.reuse != ReuseMode::None);
      const uint32_t max_steps =
          std::max(p0.active ? std::max(p0.m_steps, p0.n_steps) : 1u,
                   p1.active ? std::max(p1.m_steps, p1.n_steps) : 1u);

      // Check if K fits in SB directly.
      const uint32_t single_m0 = std::min(geo.tile_m, p0.m_rows);
      const bool fits_sb =
          (p0.reuse == ReuseMode::ReuseA)
              ? (a_sb_cachelines(geo, p, single_m0, p.K, in_bytes) <= kSbMaxCachelines)
              : (p0.reuse == ReuseMode::ReuseB)
                    ? (b_sb_cachelines(geo, p, is_fp8(p.dtype_in), p.K, in_bytes) <=
                       kSbMaxCachelines)
                    : true;

      // On-chip K-chunking with EU accumulator ring (double_accums=1 => 4 banks):
      // engages when K > SB capacity, batch == 1, reuse active, steps <= 4, and
      // every per-chunk operand offset stays 128B-aligned (Pitfall #12).
      // Caller may also set force_k_chunk to match Synapse partial-K accumulation to 0-ULP.
      bool use_k_chunk = has_reuse && !fits_sb && (b_chunk == 1u) && (max_steps > 1u) &&
                         (max_steps <= kEuAccumBanks);
      uint32_t k_chunk = 0u;
      if (p.force_k_chunk > 0u && p.force_k_chunk < p.K && (b_chunk == 1u) &&
          (max_steps <= kEuAccumBanks) && ((p.force_k_chunk % k_chunk_align) == 0u)) {
        use_k_chunk = true;
        k_chunk = p.force_k_chunk;
      } else if (use_k_chunk) {
        k_chunk = choose_k_chunk(geo, p, single_m0, p0.reuse, k_chunk_align);
      }
      if (use_k_chunk) {
        if (k_chunk < p.K) {
          const uint64_t a_step =
              static_cast<uint64_t>(k_chunk) * (p.trans_a ? eff_lda : 1u) * in_bytes;
          const uint64_t b_step =
              static_cast<uint64_t>(k_chunk) * (p.trans_b ? 1u : eff_ldb) * in_bytes;
          if (((a_step & 127ull) != 0ull) || ((b_step & 127ull) != 0ull)) {
            use_k_chunk = false;
          }
        } else {
          use_k_chunk = false;
        }
      }

      // Push one activation. Dual-core: engine 0 = ca, engine 1 = cb.
      // single_engine0: every active plan becomes its own engine-0 activation.
      auto push_act = [&](const CoreTilePlan& ca, const CoreTilePlan& cb) {
        if (!p.single_engine0) {
          Activation act{};
          act.mme[0] = build_core_desc(p, geo, lay, ca);
          act.mme[1] = build_core_desc(p, geo, lay, cb);
          acts.push_back(std::move(act));
          return;
        }
        if (ca.active) {
          Activation act{};
          act.mme[0] = build_core_desc(p, geo, lay, ca);
          acts.push_back(std::move(act));
        }
        if (cb.active) {
          Activation act{};
          act.mme[0] = build_core_desc(p, geo, lay, cb);
          acts.push_back(std::move(act));
        }
      };

      if (!use_k_chunk) {
        p0.k_len = p.K;
        p1.k_len = p.K;
        p0.accum_en = false;
        p1.accum_en = false;
        p0.store_en = true;
        p1.store_en = true;
        p0.roll_accum = 0u;
        p1.roll_accum = 0u;
        p0.rmw_add = p.accumulate;
        p1.rmw_add = p.accumulate;
        p0.apply_relu = p.relu;
        p1.apply_relu = p.relu;
        push_act(p0, p1);
        return;
      }

      for (uint32_t k0 = 0u; k0 < p.K; k0 += k_chunk) {
        const uint32_t kl = std::min(k_chunk, p.K - k0);
        const bool is_first = (k0 == 0u);
        const bool is_last = (k0 + kl >= p.K);

        // A: K is contiguous for !trans_a, row-strided for trans_a.
        // B: K is contiguous for  trans_b, row-strided for !trans_b.
        const uint64_t a_k_off =
            static_cast<uint64_t>(k0) * (p.trans_a ? eff_lda : 1u) * in_bytes;
        const uint64_t b_k_off =
            static_cast<uint64_t>(k0) * (p.trans_b ? 1u : eff_ldb) * in_bytes;
        if (((a_k_off | b_k_off) & 127ull) != 0ull) {
          throw std::invalid_argument(
              "Gaudi2 MME synthesize: K-chunk operand offset is not 128B-aligned");
        }

        auto cfg_k = [&](CoreTilePlan cp) {
          cp.addr_a += a_k_off;
          cp.addr_b += b_k_off;
          cp.k_len = kl;
          cp.accum_en = !is_first;
          cp.store_en = is_last;
          const uint32_t steps = cp.active ? std::max(cp.m_steps, cp.n_steps) : 1u;
          // With header.double_accums = 1 (4 full-size accum banks = 8 half-banks),
          // hardware roll_accum counts in half-banks: 2 * (4 - steps) wraps cleanly
          // back to bank 0 for the next K-chunk.
          cp.roll_accum = is_last
                              ? 0u
                              : static_cast<uint8_t>((2u * (kEuAccumBanks - steps)) & 0x7u);
          cp.rmw_add = is_last && p.accumulate;
          cp.apply_relu = is_last && p.relu;
          return cp;
        };

        push_act(cfg_k(p0), cfg_k(p1));
      }
    };

    auto emit_single = [&](const CoreTilePlan& cp) { emit_pair(cp, inactive_plan()); };

    auto emit_batch_split = [&](CoreTilePlan c0) {
      c0.batch_count = b0_cnt;
      c0.stride_a = sa_ev;
      c0.stride_b = sb_ev;
      c0.stride_c = sc_ev;
      c0.active = true;

      CoreTilePlan c1 = c0;
      c1.addr_a += sa64 * in_bytes;
      c1.addr_b += sb64 * in_bytes;
      c1.addr_c += sc64 * out_bytes;
      c1.batch_count = b1_cnt;
      c1.stride_a = sa_od;
      c1.stride_b = sb_od;
      c1.stride_c = sc_od;
      c1.active = (b1_cnt > 0u);
      emit_pair(c0, c1);
    };

    if (prefer_b_reuse) {
      // =====================================================================
      // B-SB Reuse Schedule: outer loop over N-strips, inner loop over M-tiles
      // =====================================================================
      const bool b_fits_full =
          b_sb_cachelines(geo, p, is_fp8(p.dtype_in), p.K, in_bytes) <=
          kSbMaxCachelines;
      // When K > SB and batch == 1, cap M-steps per activation to 4 (EU accum banks)
      // so on-chip K-chunking keeps B resident in SB across all M-steps!
      uint32_t max_m_per_act =
          (!b_fits_full && b_chunk == 1u) ? kEuAccumBanks : kSbMaxRepeatSteps;
      const bool use_batch_split_m =
          (total_n_tiles == 1u) && can_split_batch && (total_m_tiles % 2u == 1u) &&
          (static_cast<uint64_t>(total_m_tiles) * b0_cnt <
           static_cast<uint64_t>((total_m_tiles + 1u) / 2u) * b_chunk);
      // Also cap M-steps per activation so tiled A/C valid_elements[1] stays within uint32_t.
      const uint64_t m_step_rows =
          (total_n_tiles == 1u && !use_batch_split_m && !p.single_engine0)
              ? (2ull * geo.tile_m)
              : static_cast<uint64_t>(geo.tile_m);
      const uint64_t max_row_elems = std::max<uint64_t>(eff_lda, eff_ldc);
      const uint64_t max_rows_u32 = UINT32_MAX / max_row_elems;
      if (max_rows_u32 >= geo.tile_m) {
        const uint64_t fit_steps = (max_rows_u32 - geo.tile_m) / m_step_rows + 1ull;
        max_m_per_act = static_cast<uint32_t>(
            std::min<uint64_t>(max_m_per_act, std::max<uint64_t>(1ull, fit_steps)));
      } else {
        max_m_per_act = 1u;
      }

      if (total_n_tiles == 1u && use_batch_split_m) {
        // Single N-tile + odd M-tiles + multi-batch: balance even/odd batches across MME0/MME1.
        for (uint32_t mt_base = 0u; mt_base < total_m_tiles; mt_base += max_m_per_act) {
          const uint32_t m_steps = std::min(max_m_per_act, total_m_tiles - mt_base);
          const uint32_t row0 = mt_base * geo.tile_m;
          const uint64_t span_rows = static_cast<uint64_t>(m_steps) * geo.tile_m;
          const uint32_t rows_avail = static_cast<uint32_t>(
              std::min<uint64_t>(p.M - row0, span_rows));

          CoreTilePlan c0{};
          c0.addr_a = base_a;
          c0.addr_b = base_b;
          c0.addr_c = base_c;
          c0.row_base = row0;
          c0.m_rows = rows_avail;
          c0.m_tile_step = geo.tile_m;
          c0.m_steps = m_steps;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.reuse = (m_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
          emit_batch_split(c0);
        }
      } else if (total_n_tiles == 1u && p.single_engine0) {
        // single_engine0: all M-tiles are swept consecutively on engine 0.
        for (uint32_t mt_base = 0u; mt_base < total_m_tiles; mt_base += max_m_per_act) {
          const uint32_t m_steps = std::min(max_m_per_act, total_m_tiles - mt_base);
          const uint32_t row0 = mt_base * geo.tile_m;
          const uint64_t span_rows = static_cast<uint64_t>(m_steps) * geo.tile_m;
          const uint32_t rows_avail = static_cast<uint32_t>(
              std::min<uint64_t>(p.M - row0, span_rows));

          CoreTilePlan c0{};
          c0.addr_a = base_a;
          c0.addr_b = base_b;
          c0.addr_c = base_c;
          c0.row_base = row0;
          c0.m_rows = rows_avail;
          c0.m_tile_step = geo.tile_m;
          c0.m_steps = m_steps;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.batch_count = b_chunk;
          c0.stride_a = sa;
          c0.stride_b = sb;
          c0.stride_c = sc;
          c0.reuse = (m_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
          c0.active = true;
          emit_single(c0);
        }
      } else if (total_n_tiles == 1u) {
        // Single N-tile: split M tiles evenly across MME0 and MME1 (interleaved by 2*tile_m).
        for (uint32_t mt_base = 0u; mt_base < total_m_tiles;
             mt_base += 2u * max_m_per_act) {
          const uint32_t rem = std::min(2u * max_m_per_act, total_m_tiles - mt_base);
          const uint32_t m0_steps = (rem + 1u) / 2u;
          const uint32_t m1_steps = rem / 2u;

          const uint32_t row0 = mt_base * geo.tile_m;
          const uint32_t row1 = (mt_base + 1u) * geo.tile_m;
          const uint64_t span0 =
              static_cast<uint64_t>(m0_steps - 1u) * (2ull * geo.tile_m) + geo.tile_m;

          CoreTilePlan c0{};
          c0.addr_a = base_a;
          c0.addr_b = base_b;
          c0.addr_c = base_c;
          c0.row_base = row0;
          c0.m_rows = static_cast<uint32_t>(
              std::min<uint64_t>(p.M - row0, span0));
          c0.m_tile_step = 2u * geo.tile_m;
          c0.m_steps = m0_steps;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.batch_count = b_chunk;
          c0.stride_a = sa;
          c0.stride_b = sb;
          c0.stride_c = sc;
          c0.reuse = (m0_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
          c0.active = true;

          CoreTilePlan c1 = c0;
          if (m1_steps > 0u && row1 < p.M) {
            const uint64_t span1 =
                static_cast<uint64_t>(m1_steps - 1u) * (2ull * geo.tile_m) + geo.tile_m;
            c1.row_base = row1;
            c1.m_rows = static_cast<uint32_t>(
                std::min<uint64_t>(p.M - row1, span1));
            c1.m_steps = m1_steps;
            c1.reuse = (m1_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
            c1.active = true;
          } else {
            c1.m_steps = 1u;
            c1.reuse = ReuseMode::None;
            c1.active = false;
          }
          emit_pair(c0, c1);
        }
      } else {
        // Multi N-tile with B-SB reuse: MME0 and MME1 take paired N-tiles
        // (col0, col1), each sweeping up to max_m_per_act consecutive M-tiles!
        const uint32_t nt_step = p.single_engine0 ? 1u : 2u;
        for (uint32_t nt = 0u; nt < total_n_tiles; nt += nt_step) {
          const uint32_t col0 = nt * geo.tile_n;
          const uint32_t col1 = (nt + 1u) * geo.tile_n;
          const bool has_c1 = !p.single_engine0 && (nt + 1u < total_n_tiles);

          for (uint32_t mt_base = 0u; mt_base < total_m_tiles; mt_base += max_m_per_act) {
            const uint32_t m_steps = std::min(max_m_per_act, total_m_tiles - mt_base);
            const uint32_t row0 = mt_base * geo.tile_m;
            const uint64_t span_rows = static_cast<uint64_t>(m_steps) * geo.tile_m;
            const uint32_t rows_avail = static_cast<uint32_t>(
                std::min<uint64_t>(p.M - row0, span_rows));

            CoreTilePlan c0{};
            c0.addr_a = base_a;
            c0.addr_b = base_b;
            c0.addr_c = base_c;
            c0.row_base = row0;
            c0.m_rows = rows_avail;
            c0.m_tile_step = geo.tile_m;
            c0.m_steps = m_steps;
            c0.col_base = col0;
            c0.col_stride = geo.tile_n;
            c0.n_steps = 1u;
            c0.batch_count = b_chunk;
            c0.stride_a = sa;
            c0.stride_b = sb;
            c0.stride_c = sc;
            c0.reuse = (m_steps > 1u) ? ReuseMode::ReuseB : ReuseMode::None;
            c0.active = true;

            if (!has_c1 && can_split_batch) {
              emit_batch_split(c0);
            } else {
              CoreTilePlan c1 = c0;
              if (has_c1) {
                c1.col_base = col1;
                c1.active = true;
              } else {
                c1.m_steps = 1u;
                c1.reuse = ReuseMode::None;
                c1.active = false;
              }
              emit_pair(c0, c1);
            }
          }
        }
      }
    } else {
      // =====================================================================
      // A-SB Reuse Schedule: outer loop over M-strips, inner loop over N-tiles
      // =====================================================================
      if (total_n_tiles == 1u) {
        // Single N-tile (and total_m_tiles == 1): MME0 computes tile, MME1 idle.
        const uint32_t m_step_loop = p.single_engine0 ? geo.tile_m : (2u * geo.tile_m);
        for (uint32_t m0 = 0u; m0 < p.M; m0 += m_step_loop) {
          const uint32_t tm0 = std::min(geo.tile_m, p.M - m0);
          CoreTilePlan c0{};
          c0.addr_a = base_a;
          c0.addr_b = base_b;
          c0.addr_c = base_c;
          c0.row_base = m0;
          c0.m_rows = tm0;
          c0.m_tile_step = geo.tile_m;
          c0.m_steps = 1u;
          c0.col_base = 0u;
          c0.col_stride = geo.tile_n;
          c0.n_steps = 1u;
          c0.batch_count = b_chunk;
          c0.stride_a = sa;
          c0.stride_b = sb;
          c0.stride_c = sc;
          c0.reuse = ReuseMode::None;
          c0.active = true;

          const uint32_t m1 = m0 + geo.tile_m;
          if (!p.single_engine0 && m1 < p.M) {
            CoreTilePlan c1 = c0;
            const uint32_t tm1 = std::min(geo.tile_m, p.M - m1);
            c1.row_base = m1;
            c1.m_rows = tm1;
            c1.active = true;
            emit_pair(c0, c1);
          } else if (can_split_batch) {
            emit_batch_split(c0);
          } else {
            emit_pair(c0, inactive_plan());
          }
        }
      } else {
        // Multi N-tile: when total_n_tiles is odd and batch-splitting reduces worst-core
        // tile count, assign even batches to MME0 and odd batches to MME1 so each core
        // sweeps all consecutive N-tiles with A-SB reuse (100% dual-core balance on N=1536!).
        const bool use_batch_split_n =
            can_split_batch && (total_n_tiles % 2u == 1u) &&
            (static_cast<uint64_t>(total_n_tiles) * b0_cnt <
             static_cast<uint64_t>((total_n_tiles + 1u) / 2u) * b_chunk);

        for (uint32_t m0 = 0u; m0 < p.M; m0 += geo.tile_m) {
          const uint32_t tm = std::min(geo.tile_m, p.M - m0);

          const bool a_fits_full =
              a_sb_cachelines(geo, p, tm, p.K, in_bytes) <= kSbMaxCachelines;
          uint32_t max_n_per_core =
              (!a_fits_full && b_chunk == 1u) ? kEuAccumBanks
                                              : std::min(kSbMaxRepeatSteps, kMaxConvLoopSteps);
          if (p.trans_b) {
            // Ensure tiled B strip fits in uint32_t.
            const uint64_t max_b_rows_u32 = UINT32_MAX / eff_ldb;
            const uint64_t n_stride_tiles =
                use_batch_split_n ? static_cast<uint64_t>(geo.tile_n)
                                  : (2ull * geo.tile_n);
            if (max_b_rows_u32 >= geo.tile_n) {
              const uint64_t fit_steps =
                  (max_b_rows_u32 - geo.tile_n) / n_stride_tiles + 1ull;
              max_n_per_core = static_cast<uint32_t>(
                  std::min<uint64_t>(max_n_per_core, std::max<uint64_t>(1ull, fit_steps)));
            } else {
              max_n_per_core = 1u;
            }
          }

          if (use_batch_split_n) {
            for (uint32_t nt_base = 0u; nt_base < total_n_tiles;
                 nt_base += max_n_per_core) {
              const uint32_t rem =
                  std::min(max_n_per_core, total_n_tiles - nt_base);
              CoreTilePlan c0{};
              c0.addr_a = base_a;
              c0.addr_b = base_b;
              c0.addr_c = base_c;
              c0.row_base = m0;
              c0.m_rows = tm;
              c0.m_tile_step = geo.tile_m;
              c0.m_steps = 1u;
              c0.col_base = nt_base * geo.tile_n;
              c0.col_stride = geo.tile_n;
              c0.n_steps = rem;
              c0.reuse = (rem > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              emit_batch_split(c0);
            }
          } else if (p.single_engine0) {
            // single_engine0: sweep consecutive N-tiles on engine 0 with A-SB reuse.
            for (uint32_t nt_base = 0u; nt_base < total_n_tiles;
                 nt_base += max_n_per_core) {
              const uint32_t n_steps =
                  std::min(max_n_per_core, total_n_tiles - nt_base);
              CoreTilePlan c0{};
              c0.addr_a = base_a;
              c0.addr_b = base_b;
              c0.addr_c = base_c;
              c0.row_base = m0;
              c0.m_rows = tm;
              c0.m_tile_step = geo.tile_m;
              c0.m_steps = 1u;
              c0.col_base = nt_base * geo.tile_n;
              c0.col_stride = geo.tile_n;
              c0.n_steps = n_steps;
              c0.batch_count = b_chunk;
              c0.stride_a = sa;
              c0.stride_b = sb;
              c0.stride_c = sc;
              c0.reuse = (n_steps > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              c0.active = true;
              emit_single(c0);
            }
          } else {
            for (uint32_t nt_base = 0u; nt_base < total_n_tiles;
                 nt_base += 2u * max_n_per_core) {
              const uint32_t rem =
                  std::min(2u * max_n_per_core, total_n_tiles - nt_base);
              const uint32_t n0 = (rem + 1u) / 2u;
              const uint32_t n1 = rem / 2u;
              const uint32_t col0 = nt_base * geo.tile_n;
              const uint32_t col1 = (nt_base + 1u) * geo.tile_n;

              CoreTilePlan c0{};
              c0.addr_a = base_a;
              c0.addr_b = base_b;
              c0.addr_c = base_c;
              c0.row_base = m0;
              c0.m_rows = tm;
              c0.m_tile_step = geo.tile_m;
              c0.m_steps = 1u;
              c0.col_base = col0;
              c0.col_stride = 2u * geo.tile_n;
              c0.n_steps = std::max(1u, n0);
              c0.batch_count = b_chunk;
              c0.stride_a = sa;
              c0.stride_b = sb;
              c0.stride_c = sc;
              c0.reuse = (n0 > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              c0.active = (n0 > 0u);

              CoreTilePlan c1 = c0;
              c1.col_base = col1;
              c1.n_steps = std::max(1u, n1);
              c1.reuse = (n1 > 1u) ? ReuseMode::ReuseA : ReuseMode::None;
              c1.active = (n1 > 0u);

              emit_pair(c0, c1);
            }
          }
        }
      }
    }
  }
  return acts;
}

}  // namespace

const char* mme_geometry_name(MmeGeometry g) noexcept {
  switch (g) {
    case MmeGeometry::Auto:   return "Auto";
    case MmeGeometry::G_4w1h: return "4w1h";
    case MmeGeometry::G_2w2h: return "2w2h";
    case MmeGeometry::G_1w4h: return "1w4h";
  }
  return "Unknown";
}

MmeGeometry MmeTemplate::select_geometry(const GemmParams& params) {
  return select_geometry_impl(params);
}

size_t MmeTemplate::count_activations(const GemmParams& params) {
  const ResolvedLayout lay = resolve_layout(params);
  return build_activations(params, lay).size();
}

MmeTemplate MmeTemplate::synthesize(const GemmParams& params) {
  const ResolvedLayout lay = resolve_layout(params);
  const std::vector<Activation> acts = build_activations(params, lay);
  if (acts.empty()) {
    throw std::invalid_argument("Gaudi2 MME synthesize: produced zero activations");
  }
  MmeTemplate t;
  t.name = params.name;
  t.descs.reserve(acts.size() * 2u);
  uint32_t act_idx = 0u;
  auto append_desc = [&](const BuiltDesc& bd, uint32_t act, uint32_t eng) {
    MmeDesc md;
    md.act = act;
    md.engine = eng;
    md.words = bd.words;
    md.off_a = bd.off_a;
    md.off_b = bd.off_b;
    md.off_c0 = bd.off_c0;
    md.off_c1 = bd.off_c1;
    if (md.signals()) ++t.signal_count;
    t.engine_mask |= (1u << eng);
    t.descs.push_back(md);
  };
  for (const auto& a : acts) {
    if (params.single_engine0) {
      append_desc(a.mme[0], act_idx, 0u);
    } else {
      append_desc(a.mme[0], act_idx, 0u);
      append_desc(a.mme[1], act_idx, 1u);
    }
    ++act_idx;
  }
  return t;
}

MmeTemplate MmeTemplate::synthesize_split_k2(const GemmParams& params, uint32_t c_slot_rows) {
  if (params.batch != 1u || params.single_engine0) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: requires batch==1 and dual-engine mode");
  }
  if (params.accumulate || params.relu) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: forbids AXI RMW accumulate and pre-reduction relu");
  }
  if (params.trans_a) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: requires trans_a==false");
  }
  if (params.dtype_out != DType::F32) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: requires F32 partial output slots");
  }
  if (params.M == 0u || params.M > 128u || params.N == 0u || params.N > 512u) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: requires 1<=M<=128 and 1<=N<=512");
  }
  const ResolvedLayout lay = resolve_layout(params);
  const uint32_t k_align = is_fp8(params.dtype_in) ? 16u : 8u;
  if ((params.K % (2u * k_align)) != 0u) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: K must be divisible by 2 * k_align");
  }
  const uint32_t k_half = params.K / 2u;
  const uint64_t off_a1 = static_cast<uint64_t>(k_half) * lay.in_bytes;
  const uint64_t off_b1 = params.trans_b
                              ? (static_cast<uint64_t>(k_half) * lay.in_bytes)
                              : (static_cast<uint64_t>(k_half) * lay.eff_ldb * lay.in_bytes);
  if (((off_a1 | off_b1) & 127ull) != 0ull) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: half-K operand offset not 128B-aligned");
  }
  const uint32_t slot_rows = (c_slot_rows > 0u) ? c_slot_rows : params.M;
  if (slot_rows < params.M) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: c_slot_rows < M");
  }
  const uint64_t off_c1 = static_cast<uint64_t>(slot_rows) * lay.eff_ldc * lay.out_bytes;
  if ((off_c1 & 127ull) != 0ull) {
    throw std::invalid_argument("Gaudi2 MME synthesize_split_k2: output slot1 offset not 128B-aligned");
  }

  GemmParams half_p = params;
  half_p.K = k_half;
  half_p.lda = lay.eff_lda;
  half_p.ldb = lay.eff_ldb;
  half_p.ldc = lay.eff_ldc;
  half_p.geometry = MmeGeometry::G_4w1h;
  half_p.single_engine0 = true;

  const MmeTemplate h = MmeTemplate::synthesize(half_p);
  MmeTemplate t;
  t.name = params.name.empty() ? "split_k2" : params.name;
  t.descs.reserve(h.descs.size() * 2u);
  t.engine_mask = 0x3u;
  t.signal_count = 0u;
  for (const auto& d : h.descs) {
    MmeDesc d0 = d;
    d0.engine = 0u;
    if (d0.signals()) ++t.signal_count;
    t.descs.push_back(d0);

    MmeDesc d1 = d;
    d1.engine = 1u;
    d1.off_a += off_a1;
    d1.off_b += off_b1;
    d1.off_c0 += off_c1;
    if (d1.signals()) ++t.signal_count;
    t.descs.push_back(d1);
  }
  return t;
}

}  // namespace g2m
