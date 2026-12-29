// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "g2m/dtype.hpp"
#include "g2m/expected.hpp"
#include "g2m/hazard_engine.hpp"

namespace g2m::ops {

enum class Access : uint8_t {
  Read = 0,
  Write = 1,
  ReadWrite = 2,
};

inline size_t dtype_size(DType dt) {
  return static_cast<size_t>(dtype_bytes(dt));
}

// Pure-host TPC-C Fusion Codegen for Gaudi2 24xTPC (zero Device / SCAL deps).
// Supports two composable vector templates in FP32 VRF (128-wide bfloat128 / 2x float64):
//   1. PointwiseBuilder: arbitrary N-in / M-out elementwise DAG with Full2D,
//      RowVec [rows], ColVec [cols], and SplitHalf [rows, 2*cols] broadcast.
//   2. RowReduceBuilder: 1- or 2-stage row reduction (Sum, SumSq, Max, AbsMax)
//      fused with arbitrary pointwise epilogues and 2D + per-row scalar outputs.

enum class Broadcast : uint8_t {
  Full2D = 0,      // TPC TensorDesc {cols, rows} (row-major [rows, cols])
  RowVec = 1,      // TPC TensorDesc {1, rows} (row-major [rows, 1]) broadcast across cols
  ColVec = 2,      // TPC TensorDesc {cols} (row-major [cols]) broadcast across rows
  SplitHalf0 = 3,  // TPC TensorDesc {2*cols, rows} reading first half [0 .. cols)
  SplitHalf1 = 4,  // TPC TensorDesc {2*cols, rows} reading second half [cols .. 2*cols)
};

enum class CodegenKind : uint8_t {
  Pointwise = 0,
  RowReduce = 1,
};

// Owner-tagged SSA value handle bound to a specific Builder instance.
// Default-constructed Val{} has builder_id == 0 and is rejected by every Builder.
struct Val {
  uint64_t builder_id = 0;
  uint32_t id = 0;
  constexpr bool valid() const { return builder_id != 0; }
};

// Physical input tensor ABI exported by PointwiseBuilder / RowReduceBuilder.
// Unlike IR-level Broadcast (where SplitHalf0/SplitHalf1 share one physical tensor),
// each CodegenInputParam maps 1:1 to a physical kernel tensor `in0 .. in{N-1}`.
enum class CodegenInputKind : uint8_t {
  Full2D = 0,    // Contiguous 2D tensor: FCD-first {cols, rows} (row-major [rows, cols])
  RowVec = 1,    // Per-row broadcast:    FCD-first {1, rows}    (row-major [rows, 1])
  ColVec = 2,    // Per-col broadcast:    FCD-first {cols}       (row-major [cols])
  SplitPair = 3, // Split-half 2D tensor: FCD-first {2*cols, rows} (input_split_pair())
};

struct CodegenInputParam {
  DType dtype = DType::BF16;
  CodegenInputKind kind = CodegenInputKind::Full2D;
};

struct CodegenOutputParam {
  DType dtype = DType::BF16;
  bool is_row_scalar = false;  // false: {cols, rows}; true: {1, rows}
};

// Pure-host resolved FCD-first tensor binding derived from CodegenKernelSpec + addresses.
struct CodegenTensorBinding {
  AddrRef addr{};
  DType dtype = DType::BF16;
  Access access = Access::Read;
  uint32_t ndims = 1;
  std::array<uint32_t, 5> dims{1, 1, 1, 1, 1};
};

struct CodegenBoundTensors {
  std::vector<CodegenTensorBinding> inputs;
  std::vector<CodegenTensorBinding> outputs;
};

struct CodegenKernelSpec;

namespace detail {

enum class IrOp : uint8_t {
  Input = 0,
  ScalarSrf,
  ConstF32,
  ColsF32,
  InvColsF32,
  Add,
  Sub,
  Mul,
  Div,
  Neg,
  Abs,
  Min,
  Max,
  Clamp,
  Exp,
  Log,
  Rcp,
  Rsqrt,
  Sqrt,
  Sigmoid,
  Tanh,
  Silu,
  GeluTanh,
  GeluErf,
  Relu,
  Softplus,
  CmpEq,
  CmpNe,
  CmpLt,
  CmpLe,
  CmpGt,
  CmpGe,
  Where,
  CastBf16,
  CastFp16,
  CastFp8E4m3,
  ReduceSum,
  ReduceSumSq,
  ReduceMax,
  ReduceMin,
  ReduceAbsMax,
  Sin,
  Cos,
};

struct IrInput {
  DType dtype = DType::BF16;
  Broadcast bcast = Broadcast::Full2D;
  uint32_t tensor_idx = 0;  // Shared between SplitHalf0 and SplitHalf1
};

struct IrOutput {
  uint32_t val_id = 0;
  DType dtype = DType::BF16;
  bool is_row_scalar = false;
};

struct IrNode {
  IrOp op = IrOp::ConstF32;
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t c = 0;
  float imm = 0.0f;
  uint8_t stage = 0;   // 0 = pre-reduce, 1 = post-stage1, 2 = post-stage2
  bool is_vec = false; // true = varies across cols; false = uniform across row
};

struct CodegenIr {
  std::vector<IrInput> inputs;
  std::vector<IrNode> nodes;
  std::vector<IrOutput> outputs;
};

}  // namespace detail

// Pure-host compiled specification returned by PointwiseBuilder::build() or
// RowReduceBuilder::build(). Pass directly to KernelCache::compile_or_get_codegen()
// (direct in-memory VLIW emission, zero tpc-clang subprocess) or compile_or_get().
struct CodegenKernelSpec {
  std::string name;
  CodegenKind kind = CodegenKind::Pointwise;
  std::string canonical_hash;  // SHA-256 of canonical IR + template version
  std::string source;          // Self-contained TPC-C source code (reference / fallback)
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  uint32_t num_srfs = 0;
  std::vector<CodegenInputParam> input_params;    // length == num_inputs
  std::vector<CodegenOutputParam> output_params;  // length == num_outputs
  detail::CodegenIr ir;                           // Canonical SSA IR for direct VLIW emitter
};

// Pure-host direct VLIW machine-code compiler for CodegenKernelSpec.
// Emits raw 32-byte-aligned TPC .text machine code in memory with zero subprocesses.
[[nodiscard]] Expected<std::vector<uint8_t>, Error> try_compile_codegen_vliw(
    const CodegenKernelSpec& spec);
[[nodiscard]] std::vector<uint8_t> compile_codegen_vliw(const CodegenKernelSpec& spec);

// Resolve FCD-first shapes and safe Access flags from CodegenKernelSpec metadata +
// device addresses. Allows in-place Access::ReadWrite ONLY when a 2D output aliases
// a same-element-size Full2D input with identical byte span; fails fast on broadcast,
// split-pair, row-scalar, mismatched-element-size, partial-overlap, or output-output aliasing.
CodegenBoundTensors resolve_codegen_tensors(
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols);

// (detail::IrOp / IrInput / IrOutput / IrNode / CodegenIr declared above.)

class PointwiseBuilder {
 public:
  explicit PointwiseBuilder(std::string name);
  PointwiseBuilder(const PointwiseBuilder&) = delete;
  PointwiseBuilder& operator=(const PointwiseBuilder&) = delete;
  PointwiseBuilder(PointwiseBuilder&&) = delete;
  PointwiseBuilder& operator=(PointwiseBuilder&&) = delete;

  Val input(DType dtype, Broadcast bcast = Broadcast::Full2D);
  // Declare a [rows, 2*cols] split-half input tensor; returns {half0, half1}.
  std::pair<Val, Val> input_split_pair(DType dtype);

  // Declare a float32 SRF scalar argument (fixed or PatchSlot hot-patchable).
  Val scalar_f32();
  Val constant(float v);

  Val add(Val a, Val b);
  Val sub(Val a, Val b);
  Val mul(Val a, Val b);
  // Approximate division `a * rcp(b)`: `rcp` is full-range 0-LUT <= 1 ULP
  // (including subnormals & IEEE +/-0/Inf/NaN), while the product is subject to
  // Gaudi2 VPU DAZ/FTZ on subnormal operands.
  Val div(Val a, Val b);
  Val neg(Val a);
  Val abs(Val a);
  Val min(Val a, Val b);
  Val max(Val a, Val b);
  Val clamp(Val x, Val lo, Val hi);
  Val exp(Val a);
  Val log(Val a);
  Val rcp(Val a);
  Val rsqrt(Val a);
  Val sqrt(Val a);
  Val sigmoid(Val a);
  Val tanh(Val a);
  Val silu(Val a);
  Val gelu_tanh(Val a);
  Val gelu_erf(Val a);
  Val relu(Val a);
  Val softplus(Val a);
  Val sin(Val a);
  Val cos(Val a);
  // Comparisons returning 1.0f (true) or 0.0f (false), and ternary select (`cond != 0 ? x : y`).
  Val cmp_eq(Val a, Val b);
  Val cmp_ne(Val a, Val b);
  Val cmp_lt(Val a, Val b);
  Val cmp_le(Val a, Val b);
  Val cmp_gt(Val a, Val b);
  Val cmp_ge(Val a, Val b);
  Val where(Val cond, Val x_true, Val y_false);

  // Explicit precision boundary cast (rounds to BF16/FP16/FP8_143 grid in FP32 VRF; FP32 is no-op).
  Val cast(Val a, DType target_dtype);

  void output(Val v, DType dtype);

  CodegenKernelSpec build() const;

 private:
  Val push_node(detail::IrNode n);
  void check_val(Val v) const;

  uint64_t builder_id_ = 0;
  std::string name_;
  uint32_t num_input_tensors_ = 0;
  uint32_t num_srfs_ = 0;
  std::vector<detail::IrInput> inputs_;
  std::vector<detail::IrNode> nodes_;
  std::vector<detail::IrOutput> outputs_;
};

class RowReduceBuilder {
 public:
  explicit RowReduceBuilder(std::string name);
  RowReduceBuilder(const RowReduceBuilder&) = delete;
  RowReduceBuilder& operator=(const RowReduceBuilder&) = delete;
  RowReduceBuilder(RowReduceBuilder&&) = delete;
  RowReduceBuilder& operator=(RowReduceBuilder&&) = delete;

  Val input(DType dtype, Broadcast bcast = Broadcast::Full2D);
  std::pair<Val, Val> input_split_pair(DType dtype);

  Val scalar_f32();
  Val constant(float v);
  Val cols_f32();
  Val inv_cols();

  Val add(Val a, Val b);
  Val sub(Val a, Val b);
  Val mul(Val a, Val b);
  // Approximate division `a * rcp(b)`: `rcp` is full-range 0-LUT <= 1 ULP
  // (including subnormals & IEEE +/-0/Inf/NaN), while the product is subject to
  // Gaudi2 VPU DAZ/FTZ on subnormal operands.
  Val div(Val a, Val b);
  Val neg(Val a);
  Val abs(Val a);
  Val min(Val a, Val b);
  Val max(Val a, Val b);
  Val clamp(Val x, Val lo, Val hi);
  Val exp(Val a);
  Val log(Val a);
  Val rcp(Val a);
  Val rsqrt(Val a);
  Val sqrt(Val a);
  Val sigmoid(Val a);
  Val tanh(Val a);
  Val silu(Val a);
  Val gelu_tanh(Val a);
  Val gelu_erf(Val a);
  Val relu(Val a);
  Val softplus(Val a);
  Val sin(Val a);
  Val cos(Val a);
  Val cmp_eq(Val a, Val b);
  Val cmp_ne(Val a, Val b);
  Val cmp_lt(Val a, Val b);
  Val cmp_le(Val a, Val b);
  Val cmp_gt(Val a, Val b);
  Val cmp_ge(Val a, Val b);
  Val where(Val cond, Val x_true, Val y_false);

  // Explicit precision boundary cast (e.g. bf16(x + residual) before RMSNorm).
  Val cast(Val a, DType target_dtype);

  // Row reductions across [0 .. cols) with exact tail masking (up to 2 dependent stages).
  Val reduce_sum(Val v);
  Val reduce_sum_sq(Val v);
  Val reduce_max(Val v);
  Val reduce_min(Val v);
  Val reduce_absmax(Val v);

  void output_2d(Val v, DType dtype);
  // Per-row FP32 scalar output tensor {1, rows} (row-major [rows, 1]).
  void output_row_scalar(Val v, DType dtype = DType::F32);

  CodegenKernelSpec build() const;

 private:
  Val push_node(detail::IrNode n);
  Val push_reduce(detail::IrOp op, Val v);
  void check_val(Val v) const;

  uint64_t builder_id_ = 0;
  std::string name_;
  uint32_t num_input_tensors_ = 0;
  uint32_t num_srfs_ = 0;
  std::vector<detail::IrInput> inputs_;
  std::vector<detail::IrNode> nodes_;
  std::vector<detail::IrOutput> outputs_;
};

}  // namespace g2m::ops
