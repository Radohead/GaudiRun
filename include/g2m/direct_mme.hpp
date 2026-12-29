// Direct Gaudi2 MME + TPC + SRAM execution via Synapse's SCAL instance,
// extended with Tier-2 SM2 <-> SM3 LongSO hardware synchronization for libhcl.so collectives.
// Requires SCAL_CFG_FILE_PATH / SCAL_CONFIG_FILE_PATH pointing to tools/scal-g2m.json BEFORE Device construction.
#pragma once

#include "g2m/direct_plan_cache.hpp"
#include "g2m/pmmu_guards.hpp"
#include "g2m/sram_code_pool.hpp"
#ifdef G2M_CPU_ONLY
#include "g2m/dtype.hpp"
#else
#include "g2m/runtime.hpp"
#endif
#include "g2m/sync_audit.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m {

// Zero-cost strongly typed device virtual address (prevents HostVA/DevVA/offset confusion).
struct DevVA {
    uint64_t raw = 0;
    constexpr explicit operator bool() const noexcept { return raw != 0; }
    constexpr bool operator==(const DevVA&) const noexcept = default;
};

// Zero-cost move-only token for asynchronous host_sob credits (debug-asserts consumption).
class [[nodiscard]] PendingCredits {
public:
    constexpr PendingCredits() noexcept = default;
    constexpr explicit PendingCredits(uint32_t count) noexcept : count_(count) {}
    PendingCredits(const PendingCredits&) = delete;
    PendingCredits& operator=(const PendingCredits&) = delete;
    constexpr PendingCredits(PendingCredits&& o) noexcept : count_(std::exchange(o.count_, 0u)) {}
    PendingCredits& operator=(PendingCredits&& o) noexcept {
        if (this != &o) {
            assert(count_ == 0u && "PendingCredits overwritten before consume()");
            count_ = std::exchange(o.count_, 0u);
        }
        return *this;
    }
    ~PendingCredits() noexcept {
        assert(count_ == 0u && "PendingCredits dropped before consume()");
    }

    [[nodiscard]] constexpr uint32_t consume() noexcept { return std::exchange(count_, 0u); }
    [[nodiscard]] constexpr uint32_t peek() const noexcept { return count_; }
    constexpr explicit operator bool() const noexcept { return count_ != 0u; }

private:
    uint32_t count_ = 0u;
};

// Gaudi2 MME native systolic array geometries (per MME core; 2 MME cores per card).
enum class MmeGeometry : uint8_t {
    Auto = 0,    // Optimal analytical selection from (M, N, K, batch, dtype)
    G_4w1h = 1,  // 128 x 512 per core (128 x 1024 dual-MME) — LLM decode / small M
    G_2w2h = 2,  // 256 x 256 per core (256 x 512 / 512 x 256 dual-MME) — balanced
    G_1w4h = 3,  // 512 x 128 per core (1024 x 128 dual-MME) — tall M / narrow N
};
const char* mme_geometry_name(MmeGeometry g) noexcept;

// ICD-V2-1 native MME descriptor synthesis parameters (zero SynapseAI dependency;
// synthesized descriptors use base_addr = 0 and per-descriptor relative byte offsets).
//
//   trans_a == false: C[b, M, N] = A[b, M, K]  @ B[b, ...]      (A row-major [batch, M, K])
//   trans_a == true : C[b, M, N] = A[b, K, M]^T @ B[b, ...]     (A row-major [batch, K, M])
//   trans_b == false: B is row-major [batch, K, N]
//   trans_b == true : B is row-major [batch, N, K] (C = A @ B^T)
// When accumulate == true the hardware performs AXI RMW C += A @ B (BF16/F16/F32/F8_152 output only).
struct GemmParams {
    uint32_t M = 0, N = 0, K = 0;
    DType dtype_in = DType::BF16;   // BF16, F16, F8 (E4M3 / FP8_143), F8_152 (E5M2)
    DType dtype_out = DType::BF16;  // BF16, F16, F32, F8, F8_152
    bool trans_a = false;
    bool trans_b = false;
    bool relu = false;
    bool accumulate = false;
    uint32_t batch = 1;
    int64_t stride_a = -1, stride_b = -1, stride_c = -1;  // elements; <0 contiguous, 0 broadcast (A/B only)
    uint32_t lda = 0, ldb = 0, ldc = 0;                   // elements; 0 = contiguous
    MmeGeometry geometry = MmeGeometry::Auto;
    uint8_t fp8_bias_a = 7, fp8_bias_b = 7, fp8_bias_out = 7;
    // Emit only engine-0 descriptors (engine_mask = 1u), all work scheduled on
    // engine 0 — required for DirectPlan::add_mme_pair (odd/even batch pairs).
    bool single_engine0 = false;
    // Optional explicit K-chunk size (elements; 0 = automatic SB-capacity heuristic).
    // When non-zero, forces on-chip EU FP32 accumulation K-chunking (if valid & 128B-aligned)
    // to reproduce Synapse partial-K accumulation order to 0-ULP bit-exactness.
    uint32_t force_k_chunk = 0;
    std::string name;
};

struct MmeDesc {
    uint32_t act = 0;
    uint32_t engine = 0;  // 0: DCORE0_MME_0, 1: DCORE2_MME_0
    std::array<uint32_t, 182> words{};
    // Per-descriptor relative byte offsets from the caller-supplied base addresses.
    // Synthesized templates build every descriptor with base_addr = 0 and record the
    // batch/K/tile strip deltas here; dump-loaded / hand-built templates keep these 0.
    uint64_t off_a = 0, off_b = 0, off_c0 = 0, off_c1 = 0;
    bool signals() const { return ((words[(0x148 - 8) / 4] >> 6) & 1u) != 0; }
};

struct MmeTemplate {
    std::vector<MmeDesc> descs;
    uint32_t signal_count = 0;
    uint32_t engine_mask = 0;  // bit 0: engine 0, bit 1: engine 1
    std::string name;          // diagnostic label (template dir basename / synthetic tag)

    static MmeTemplate load_dir(const std::string& dir);
    // Construct a single-engine BF16->BF16 4w1h GEMM descriptor for Attention PV (M<=128, K>=1, N=512, trans_b=false).
    // Derived from GaudiRT/src/mme_desc.cpp (Apache-2.0) for Odd/Even add_mme_pair OUTER_LOOP batching.
    static MmeTemplate make_attn_pv_4w1h_single(uint32_t M, uint32_t K, uint32_t N);
    // Phase 8 W3 (Apache-2.0, derived from tracycam/GaudiRT src/mme_desc.cpp):
    // Dual-MME zero-BaseOffset FP8_143 (bias=7) -> BF16 4w1h descriptors for Full TP8/TP4 MoE:
    //   - make_fp8_balanced_w13_tb: MME0 = A[M,K] @ W1[N_half,K]^T -> C[0,M,N_half],
    //                               MME1 = A[M,K] @ W3[N_half,K]^T -> C[1,M,N_half] (N_half <= 512, K%128==0).
    //   - make_fp8_w2_4w1h:         A[M,K] @ B[K,N] -> C[M,N] (trans_b=false, K%2==0, N%1024==0 or N<=1024*10).
    static MmeTemplate make_fp8_balanced_w13_tb(uint32_t M, uint32_t K, uint32_t N_half);
    static MmeTemplate make_fp8_w2_4w1h(uint32_t M, uint32_t K, uint32_t N);
    // ICD-V2-1 native MME descriptor synthesizer (Apache-2.0, derived from GaudiRT src/mme_desc.cpp):
    // Pure-host Gaudi2 GEMM / 3D Batched GEMM descriptor synthesis supporting trans_a/trans_b,
    // BF16/F16/FP8_143/FP8_152 inputs, BF16/F16/F32/FP8 outputs, AXI RMW accumulate, strided
    // output (ldc), analytic geometry selection (4w1h/2w2h/1w4h), and per-descriptor relative
    // byte offsets (off_a/off_b/off_c0/off_c1) with 128B alignment invariants.
    static MmeTemplate synthesize(const GemmParams& params);
    // Wave 1.5 R1-3: Deterministic 2-slot FP32 Split-K synthesis across MME0 [0, K/2) and MME1 [K/2, K).
    // Writes two disjoint FP32 outputs (slot 0 at C+0, slot 1 at C+c_slot_rows*eff_ldc*4B) with ZERO AXI RMW
    // so the following TPC consumer (hc_pre_norm_s64 / route_gate) fuses deterministic ordered addition (<=1 ULP).
    static MmeTemplate synthesize_split_k2(const GemmParams& params, uint32_t c_slot_rows = 0u);
    // Analytic geometry selector (resolves MmeGeometry::Auto; explicit choices pass through).
    static MmeGeometry select_geometry(const GemmParams& params);
    // Exact number of hardware MME activations emitted by synthesize(params).
    static size_t count_activations(const GemmParams& params);
    MmeTemplate with_cout_row_stride_mult(uint32_t mult) const;
    // Returns true iff this template has an engine-1 descriptor OOB-masked as idle (e.g., Synapse N=256 QK).
    bool has_idle_engine1() const;
    // Returns true iff every descriptor is single-activation with unused CONV/OUTER_LOOP/SB_REPEAT/num_iter.
    bool can_outer_loop() const;
    // Transform a single-activation template into a hardware OUTER_LOOP batched GEMM (1..256 batches).
    // Strides are in elements (not bytes). If engine0_only=true, retains only engine 0 (for Odd/Even add_mme_pair).
    MmeTemplate with_outer_loop(uint32_t batch_count, uint32_t stride_a_el, uint32_t stride_b_el,
                                uint32_t stride_c_el, bool engine0_only = false) const;
};

// Pitfall #12 L0 guard: Gaudi2 MME operand base addresses must be 128-byte aligned.
inline void validate_mme_addr_128b(uint64_t addr, const char* role, const char* site) {
    if ((addr & 127ull) != 0ull) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "direct_mme: Pitfall #12 violation in %s: MME operand %s addr=0x%llx is not 128B-aligned (rem=%llu)",
                      site ? site : "unknown", role ? role : "?",
                      static_cast<unsigned long long>(addr),
                      static_cast<unsigned long long>(addr & 127ull));
        throw std::invalid_argument(buf);
    }
}

struct DirectTpcTensor {
    uint64_t addr = 0;
    DType dtype = DType::BF16;
    uint32_t dims = 2;  // 1..5
    uint32_t sizes[5] = {1, 1, 1, 1, 1};
    uint32_t strides[5] = {0, 0, 0, 0, 0};  // 0 => compact row-major from sizes[]
    uint32_t padding = 0;
};

class DirectPlan;

struct DirectMmeJob {
    const MmeTemplate* tmpl = nullptr;
    uint64_t a = 0;
    uint64_t b = 0;
    uint64_t c0 = 0;
    uint64_t c1 = 0;
};

struct DevMmeStageInfo {
    uint64_t code_dev = 0;     // 256B-aligned RW HBM base for this stage
    uint32_t off0_u32 = 0;     // i32 offset of MME0 slot array from code_dev (mult of 64)
    uint32_t off1_u32 = 0;     // i32 offset of MME2 slot array from code_dev (mult of 64)
    uint32_t total_u32 = 0;    // total i32 words for this stage (mult of 64)
    uint32_t total_bytes = 0;  // total_u32 * 4 (mult of 256)
};

#ifndef G2M_CPU_ONLY
class DirectDynMmeSet {
public:
    DirectDynMmeSet(class DirectRuntime& rt, uint32_t num_stages, uint32_t max_ecbs = 48,
                    size_t max_code_bytes = 384u << 10);
    ~DirectDynMmeSet();
    DirectDynMmeSet(const DirectDynMmeSet&) = delete;
    DirectDynMmeSet& operator=(const DirectDynMmeSet&) = delete;

    void reset();
    void reset_diff_state();
    uint32_t set_stage(uint32_t stage_idx, std::span<const DirectMmeJob> jobs,
                       bool has_wait, uint32_t wait_target, uint32_t fence_id, uint32_t sig_sob_abs,
                       bool continue_diff = false);
    // Phase 7 W2.1: Initialize a Zero-Bounce Device-Chain MME stage in normal RW HBM (0 B code_pool!).
    // Static prologue/epilogue (PACKET_MSG_LONG -> fixed +2 SOB credits even for n_act=0) uploaded once;
    // TPC kernel patches k_cap 64B slots directly in RW HBM before FENCE63!
    DevMmeStageInfo init_device_stage(uint32_t stage_idx, const MmeTemplate& tmpl,
                                      uint64_t rw_code_dev, uint32_t k_cap,
                                      bool has_wait, uint32_t wait_target, uint32_t fence_id,
                                      uint32_t sig_sob_abs);
    void upload();
    // Return zero-copy PCIe DevVA transfer descriptor for staged dyn MME code (false if code_used == 0).
    bool get_upload_xfer(uint64_t& src_dev_va, uint64_t& dst_dev_va, uint32_t& bytes) const;

    uint32_t stage_credits(uint32_t stage_idx) const;
    size_t last_code_bytes() const;
    uint32_t last_ecb_count() const;
    uint64_t code_dev_addr() const;
    void set_prof_tag(const std::string& tag);

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// Phase 8 W0.1: Clean-room zero-fence 50 MHz hardware timestamp event (PACKET_MSG_LONG op=1).
struct DirectTickEvent {
    std::string plan_tag;
    std::string op_name;
    bool is_mme = false;
    bool is_dyn = false;
    uint32_t stage_idx = 0;
    uint32_t active_engines = 0;
    uint32_t slot_index = 0;
    uint32_t t_start_min = 0;
    uint32_t t_start_max = 0;
    uint32_t t_end_min = 0;
    uint32_t t_end_max = 0;
    bool has_end = false;
    bool valid = false;
    uint64_t sum_core_ticks = 0;
    uint32_t valid_core_count = 0;
};

class DirectRuntime {
public:
    // Ensure SCAL_CONFIG_FILE_PATH / SCAL_CFG_FILE_PATH points to tools/scal-g2m.json BEFORE Device construction.
    static bool ensure_scal_config(const std::string& explicit_path = "");

    struct Options {
        bool spin_wait = true;
        bool mme_diff = true;
        bool pdma_patches = true;
    };

    explicit DirectRuntime(const Device& dev, uint64_t sram_code_pool_bytes = 0ull);
    ~DirectRuntime();
    void set_options(const Options& o);
    const Options& options() const;
    DirectRuntime(const DirectRuntime&) = delete;
    DirectRuntime& operator=(const DirectRuntime&) = delete;

    uint64_t sram_base() const;
    uint64_t sram_size() const;
    uint64_t sram_usable() const;
    uint32_t sob_base() const;
    uint32_t sob_count() const;
    uint32_t monitor_base() const;
    uint32_t monitor_count() const;
    uint32_t host_sob() const;
    uint32_t gather_sob() const;
    uint32_t chain_sob() const;
    const void* pdma_rx_data() const;
    bool chain_enabled() const;
    uint64_t code_pool_used_bytes() const;
    std::shared_ptr<DirectCodePoolAllocator> code_pool_allocator() const;
    CodePoolStats code_pool_stats() const;
    uint64_t code_pool_evictions() const;
    void set_code_pool_watermarks(CodePoolWatermarks wm);

    // Tier-2 SM2 <-> SM3 LongSO hardware bridge to collectives (requires scal-g2m.json SM3 pools).
    // Supports 2 independent hardware lanes: Lane 0 (Fence 62, default) & Lane 1 (Fence 59, Wave 3B TBO).
    bool hcl_bridge_enabled() const;
    uint32_t hcl_bridge_lanes() const;
    uint32_t hcl_out_long_so(uint32_t comm_lane = 0u) const;
    uint64_t hcl_out_seq(uint32_t comm_lane = 0u) const;
    uint32_t hcl_wait_fence_id(uint32_t comm_lane = 0u) const;

    // Dedicated async TPC-reduce lane (`mme_attention1`, recipe_base=5, SM3 LongSO +8): allows native
    // comm BF16/FP32 TPC reductions to overlap `mme_attention0` MME plans (e.g. shared_dn || RS)
    // without blocking or touching `mme_attention0` fences/SOBs.
    bool comm_tpc_lane_enabled() const;
    uint32_t comm_tpc_long_so() const;
    uint64_t comm_tpc_seq() const;
    uint64_t submit_comm_tpc_after_hcl(uint32_t comm_long_so_idx, uint64_t comm_target, DirectPlan& plan);

    // Load .text from a tpc-clang ELF .o file into SCAL hbm_binary or optional SRAM code pool (cached).
    uint64_t load_tpc_elf(const std::string& obj_path, bool pin_in_sram = false);
    // Upload raw Gaudi2 TPC .text machine code bytes into SCAL hbm_binary or SRAM code pool (cached, thread-safe).
    uint64_t load_tpc_binary(const std::string& cache_key, std::span<const uint8_t> text_bytes,
                             const std::string& debug_name = "", bool pin_in_sram = false);
    SramCodePoolStats sram_code_pool_stats() const noexcept;

    void copy_sync(uint64_t src, uint64_t dst, uint64_t bytes) const;
    void download_sync(uint64_t src_dev_addr, void* dst_host, size_t bytes);

    struct PdmaH2D { const void* src; uint64_t dst; uint32_t bytes; };
    struct PdmaD2H { uint64_t src; void* dst; uint32_t bytes; };
    struct PdmaDevVaXfer { uint64_t src_va; uint64_t dst_va; uint32_t bytes; };
    void pdma_d2h_sync(uint64_t src_dev_addr, void* dst_host, size_t bytes);
    void pdma_h2d_sync(const void* src_host, uint64_t dst_dev_addr, size_t bytes);
    void pdma_h2d_scatter_sync(std::span<const PdmaH2D> xfers);
    void pdma_d2h_scatter_sync(std::span<const PdmaD2H> xfers);
    // Phase 4A W1.2: Zero-copy PDMA scatter directly using hlthunk_host_memory_map PCIe VAs (zero bounce copy).
    void pdma_h2d_devva_scatter_sync(std::span<const PdmaDevVaXfer> xfers);
    void pdma_d2h_devva_scatter_sync(std::span<const PdmaDevVaXfer> xfers);
    // Non-blocking D2H zero-copy PDMA scatter (<=512 xfers); caller collects with wait_host_credits(credits).
    [[nodiscard]] uint32_t submit_pdma_d2h_devva_scatter(std::span<const PdmaDevVaXfer> xfers);
    // Non-blocking H2D zero-copy PDMA scatter (<=512 xfers); caller collects with wait_host_credits(credits).
    [[nodiscard]] uint32_t submit_pdma_h2d_devva_scatter(std::span<const PdmaDevVaXfer> xfers);
    // Single-roundtrip combined PDMA TX: copies host_xfers + any dirty ECB shadows from dirty_plans
    // into pdma_host, appends zero-copy devva_xfers (split <=4 MiB), submits ONE batch, waits once.
    void pdma_h2d_scatter_with_devva_sync(std::span<const PdmaH2D> host_xfers,
                                          std::span<const PdmaDevVaXfer> devva_xfers,
                                          std::span<DirectPlan* const> dirty_plans = {});

    // Phase P9-1 Zero-Bounce Hardware Chaining primitives (PDMA_H2D -> fence63, async commit -> fence63, chain -> PDMA_RX):
    void submit_pdma_h2d_scatter_fence63(std::span<const PdmaH2D> xfers);
    // Phase 4A W4.8 (E5-P0): zero-copy PDMA_H2D scatter from PCIe DevVA -> HBM, fenced on chain fence63.
    void submit_pdma_h2d_devva_scatter_fence63(std::span<const PdmaDevVaXfer> xfers);
    void submit_pdma_h2d_then_plan_fence63(std::span<const PdmaH2D> xfers, DirectPlan& plan);
    void drain_fence63_sync();
    void run_chain_then_pdma_rx_sync(std::span<DirectPlan* const> plans, uint64_t rx_src_addr,
                                     void* dst_host, uint32_t rx_bytes, uint64_t prior_host_credits = 0);

    void flush_patches(std::span<DirectPlan* const> plans);
    void flush_patches_fence63(std::span<DirectPlan* const> plans,
                               uint64_t extra_dst = 0, const void* extra_src = nullptr, size_t extra_bytes = 0);
    void flush_patches_and_upload(std::span<DirectPlan* const> plans, uint64_t dst_addr, const void* src, size_t bytes);
    void flush_patches_and_upload_async(std::span<DirectPlan* const> plans, uint64_t dst_addr, const void* src, size_t bytes);
    void wait_patches();

    double run_chain(std::span<DirectPlan* const> plans);
    uint32_t submit_chain(std::span<DirectPlan* const> plans, bool also_fence63 = false,
                          std::span<DirectPlan* const> next_flush = {});
    void wait_chain(uint32_t in_flight);
    double run_waves(std::span<const struct DirectWave> steps);

    // ---- Tier-2 Async Hardware Direct <-> HCL Primitives (zero host sync between stages) ----
    // Submit `plan` on mme_attention0. On completion, SM2 monitor increments SM3 hcl_out_long_so[comm_lane] (+1).
    // If `also_fence63` is true, also updates scheduler fence 63 and emits FENCE_WAIT(63,1) so a subsequent
    // overlapped DirectPlan starts right after `plan` finishes while comm runs concurrently on NIC+EDMA.
    // Returns the new monotonic hcl_out_long_so[comm_lane] target value for EpCommunicator::wait_long_so().
    // comm_lane: 0 = Lane 0 (Fence 62, default), 1 = Lane 1 (Fence 59); >= 2 throws std::invalid_argument.
    uint64_t submit_plan_signal_hcl(DirectPlan& plan, bool also_fence63 = false, bool also_host = false,
                                    uint32_t comm_lane = 0u);
    uint64_t submit_chain_signal_hcl(std::span<DirectPlan* const> plans, bool also_fence63 = false,
                                     bool also_host = false, uint32_t comm_lane = 0u);
    // Unified dual-lane chained submission signaling SM3 hcl_out_long_so[comm_lane]++.
    uint64_t submit_chained(std::span<DirectPlan* const> plans, uint32_t comm_lane = 0u,
                            bool also_fence63 = false, bool also_host = false);

    // Emit SM3 LongMonitor wait on `comm_lane` (Lane 0 -> Fence 62, Lane 1 -> Fence 59) for
    // (hcl_long_so_idx >= hcl_target) + FENCE_WAIT(fence(comm_lane), 1), with optional host signal.
    void wait_hcl_lane(uint32_t comm_lane, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                       bool signal_host = false);

    // Emit SM3 LongMonitor wait (with Gaudi2 SW-67146 WA) on (hcl_long_so_idx >= hcl_target) ->
    // FENCE_WAIT(fence(wait_lane), 1), then run `plan`. Completion behavior:
    //   - if out_hcl_seq != nullptr: signals SM3 hcl_out_long_so[out_lane]++ (and fence63 if also_fence63, or host if signal_host)
    //   - else if signal_host: signals host_sob++ (caller collects with wait_host_credits)
    //   - else: signals fence63 + FENCE_WAIT(63,1) for chaining into next Direct command
    void submit_plan_after_hcl(uint32_t hcl_long_so_idx, uint64_t hcl_target, DirectPlan& plan,
                               bool signal_host = true, uint64_t* out_hcl_seq = nullptr,
                               bool also_fence63 = false,
                               std::span<DirectPlan* const> next_flush = {},
                               uint32_t wait_lane = 0u, uint32_t out_lane = 0u);

    // Run `overlap_plan` immediately on MME/TPC CONCURRENTLY with an in-flight collective,
    // wait for BOTH `overlap_plan` (fence 63) AND collective (SM3 LongMonitor[wait_lane] -> fence 62/59),
    // then run `post_plan` (optionally signaling SM3 hcl_out_long_so[out_lane]++).
    // Prerequisite: the prior plan that fed comm was submitted with `also_fence63 = true`.
    void submit_overlap_then_join_hcl(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                      DirectPlan& post_plan, bool signal_host = true,
                                      uint64_t* out_hcl_seq = nullptr, bool also_fence63 = false,
                                      std::span<DirectPlan* const> next_flush = {},
                                      uint32_t wait_lane = 0u, uint32_t out_lane = 0u);

    // Optional overlap_plan || comm -> join SM3 LongMonitor[wait_lane] -> run arbitrary chain of post_plans
    // (with chunk budgeting) and optionally signal SM3 hcl_out_long_so[out_lane]++ / fence63 / host on the final plan.
    void submit_overlap_chain_after_hcl(DirectPlan* overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                        std::span<DirectPlan* const> post_plans, bool signal_host = true,
                                        uint64_t* out_hcl_seq = nullptr, bool also_fence63 = false,
                                        uint32_t wait_lane = 0u, uint32_t out_lane = 0u);

    // Optional overlap_plan || comm -> join SM3 LongMonitor[wait_lane] -> optional host signal (no post plan).
    void submit_overlap_then_join_hcl_only(DirectPlan* overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                           bool signal_host = false, uint32_t wait_lane = 0u);

    // Zero-bubble DynMME pipeline:
    //   1) overlap_plan || comm -> route_plan (fence63) -> PDMA_RX(rx_src->pdma_rx, sig host_sob) || gather_plan(sig gather_sob)
    //   2) Host reads pdma_rx_data() + builds DirectDynMmeSet in parallel with gather_plan on TPCs
    //   3) PDMA_TX(dyn_set) || join(gather_sob >= gather_credits) -> fence63 -> exec_plan -> signal comm!
    void submit_overlap_then_route_rx_gather(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                             DirectPlan& route_plan, uint64_t rx_src_addr, uint32_t rx_bytes,
                                             DirectPlan& gather_plan, uint32_t wait_lane = 0u);
    void submit_overlap_then_route_rx(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                      DirectPlan& route_plan, uint64_t rx_src_addr, uint32_t rx_bytes,
                                      uint32_t wait_lane = 0u);
    void submit_wait_hcl_then_route_rx_gather_sh(uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                                 DirectPlan& route_plan, uint64_t rx_src_addr, uint32_t rx_bytes,
                                                 DirectPlan& gather_plan, DirectPlan& sh_gather_plan,
                                                 uint32_t wait_lane = 0u);
    void submit_overlap_then_route_rx_gather_sh(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                                DirectPlan& route_plan, uint64_t rx_src_addr, uint32_t rx_bytes,
                                                DirectPlan& gather_plan, DirectPlan& sh_gather_plan,
                                                uint32_t wait_lane = 0u);
    void submit_chain_route_rx_gather_sh(std::span<DirectPlan* const> pre_and_route,
                                         uint64_t rx_src_addr, uint32_t rx_bytes,
                                         DirectPlan& gather_plan, DirectPlan& sh_gather_plan);
    uint64_t submit_dyn_upload_join_gather_signal_hcl(DirectDynMmeSet* dyn_set, uint32_t gather_credits,
                                                      DirectPlan& exec_plan, bool also_fence63 = false,
                                                      bool also_host = false, uint32_t comm_lane = 0u);
    uint64_t submit_join_gather_chain_signal_hcl(uint32_t gather_credits, std::span<DirectPlan* const> plans,
                                                 bool also_fence63 = false, bool also_host = false,
                                                 uint32_t comm_lane = 0u);
    void submit_join_gather_chain_sync(uint32_t gather_credits, std::span<DirectPlan* const> plans);
    uint64_t submit_dyn_upload_join_gather_chain_signal_hcl(DirectDynMmeSet* dyn_set,
                                                            const void* meta_src, uint64_t meta_dst, uint32_t meta_bytes,
                                                            uint32_t gather_credits, std::span<DirectPlan* const> plans,
                                                            bool also_fence63 = false, bool also_host = false,
                                                            uint32_t comm_lane = 0u);
    void submit_dyn_upload_join_gather_chain_sync(DirectDynMmeSet* dyn_set,
                                                  const void* meta_src, uint64_t meta_dst, uint32_t meta_bytes,
                                                  uint32_t gather_credits, std::span<DirectPlan* const> plans);

    // Wait for `credits` increments on host_sob (using spin_wait when enabled).
    void wait_host_credits(uint64_t credits, uint64_t timeout_us = 10000000);

    // Map/unmap a page-aligned host buffer into this device's PCIe DMA VA space via hlthunk.
    [[nodiscard]] uint64_t map_host_pcie(void* host_ptr, size_t bytes);
    void unmap_host_pcie(uint64_t dev_va);
    HostPcieMapStats host_pcie_map_stats() const noexcept;

    static std::vector<float> interleave_f32_scales(std::span<const float> src);

    // Phase 8 W0.1: Opt-in zero-fence 50 MHz hardware timestamping (0 alloc & 0 overhead when disabled).
    void enable_device_tick_profiler(uint32_t max_slots = 16384u);
    bool device_tick_enabled() const;
    double device_tick_mhz() const;
    void set_device_tick_mhz(double mhz);
    void reset_device_tick_buffer();
    uint32_t device_tick_dropped() const;
    std::vector<DirectTickEvent> collect_device_ticks();

    // Opt-in host timing stats for pdma_h2d_scatter_with_devva_sync (0 overhead when disabled).
    struct PdmaScatterStats {
        bool enabled = false;
        uint64_t calls = 0;
        uint64_t memcpy_us = 0;
        uint64_t submit_wait_us = 0;
        uint64_t host_bytes = 0;
        uint64_t devva_bytes = 0;
        uint64_t dirty_bytes = 0;
        uint64_t max_xfers = 0;
        int last_cpu = -1;
    };
    void set_pdma_scatter_stats_enabled(bool enable) noexcept;
    void reset_pdma_scatter_stats() noexcept;
    PdmaScatterStats pdma_scatter_stats() const noexcept;

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// Zero-overhead move-only RAII lease for DirectRuntime::map_host_pcie / unmap_host_pcie.
class [[nodiscard]] HostPcieMapLease {
public:
    HostPcieMapLease() noexcept = default;
    HostPcieMapLease(DirectRuntime* rt, DevVA va) noexcept
        : rt_(va ? rt : nullptr), va_(va) {}
    HostPcieMapLease(const HostPcieMapLease&) = delete;
    HostPcieMapLease& operator=(const HostPcieMapLease&) = delete;
    HostPcieMapLease(HostPcieMapLease&& o) noexcept
        : rt_(std::exchange(o.rt_, nullptr)), va_(std::exchange(o.va_, DevVA{})) {}
    HostPcieMapLease& operator=(HostPcieMapLease&& o) noexcept {
        if (this != &o) {
            reset();
            rt_ = std::exchange(o.rt_, nullptr);
            va_ = std::exchange(o.va_, DevVA{});
        }
        return *this;
    }
    ~HostPcieMapLease() noexcept { reset(); }

    [[nodiscard]] static HostPcieMapLease map(DirectRuntime& rt, void* host_ptr, size_t bytes) {
        return HostPcieMapLease(&rt, DevVA{rt.map_host_pcie(host_ptr, bytes)});
    }

    void reset() noexcept {
        if (rt_ && va_) {
            rt_->unmap_host_pcie(va_.raw);
        }
        rt_ = nullptr;
        va_ = DevVA{};
    }

    [[nodiscard]] DevVA release() noexcept {
        rt_ = nullptr;
        return std::exchange(va_, DevVA{});
    }

    [[nodiscard]] DevVA va() const noexcept { return va_; }
    [[nodiscard]] uint64_t raw() const noexcept { return va_.raw; }
    explicit operator bool() const noexcept { return static_cast<bool>(va_); }

private:
    DirectRuntime* rt_ = nullptr;
    DevVA va_{};
};

class DirectPlan {
public:
    explicit DirectPlan(DirectRuntime& rt, uint32_t init_mon = 0);
    ~DirectPlan();
    DirectPlan(const DirectPlan&) = delete;
    DirectPlan& operator=(const DirectPlan&) = delete;

    void add_mme(const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0, uint64_t c1 = 0,
                 int wait_sob = -1, uint32_t wait_target = 0, int sig_sob = -1,
                 std::array<int, 4> patch_tags = {-1, -1, -1, -1}, int override_fence = -1);

    void add_mme_pair(const MmeTemplate& tmpl,
                      uint64_t a0, uint64_t b0, uint64_t c0,
                      uint64_t a1, uint64_t b1, uint64_t c1,
                      int wait_sob = -1, uint32_t wait_target = 0, int sig_sob = -1,
                      std::array<int, 4> patch0 = {-1, -1, -1, -1},
                      std::array<int, 4> patch1 = {-1, -1, -1, -1},
                      int override_fence = -1);

    void add_tpc_grid(uint64_t isa, std::span<const DirectTpcTensor> tensors, std::span<const uint32_t> srfs,
                      std::array<uint32_t, 5> grid_sizes, uint32_t split_dim, uint32_t tpcs = 24,
                      int wait_sob = -1, uint32_t wait_target = 0, int sig_sob = -1, uint32_t tpc_cmd = 0xa,
                      std::span<const int> tensor_patch_tags = {}, uint32_t split_base = 0,
                      std::span<const int> srf_patch_tags = {}, int override_fence = -1,
                      uint32_t tpc_start = 0);

    void add_tpc(uint64_t isa, std::span<const DirectTpcTensor> tensors, std::span<const uint32_t> srfs,
                 uint32_t rows, uint32_t tpcs = 24, int wait_sob = -1, uint32_t wait_target = 0,
                 int sig_sob = -1, uint32_t tpc_cmd = 0xa, std::span<const int> tensor_patch_tags = {},
                 std::span<const int> srf_patch_tags = {});

    void set_lane(uint32_t lane);
    void use_comm_tpc_lane();
    size_t stage_count() const;
    void set_mme_chunk_limit(uint32_t n);
    void end_mme_stage();
    void set_tpc_merge(bool enable);
    void set_tpc_lean(bool enable);
    void set_mme_merge(bool enable);
    void set_opt_id(int id);
    void set_opt_mask(uint64_t mask);
    void add_dyn_mme(const DirectDynMmeSet* dyn_set, uint32_t dyn_stage_idx, int wait_sob = -1, int sig_sob = -1,
                     int override_fence = -1);
    void set_next_dyn_wait(int slot);
    void set_dyn_wait(int slot, uint32_t target);
    void set_dyn_host_credits(uint32_t credits);
    void set_prof_tag(const std::string& tag);
    void rebind_tick_slots(const std::string& new_plan_tag);

    void prepare();
    g2m::SyncAuditReport audit_sync_manager(uint64_t opt_mask = ~uint64_t(0)) const;
    uint64_t code_bytes() const noexcept;
    void pin_inflight() noexcept;
    void unpin_inflight() noexcept;
    bool is_inflight() const noexcept;
    void patch_addr(int tag, uint64_t addr);
    void patch_addr_delta(int tag, int64_t delta);
    void patch_srf(int tag, uint32_t val);
    double run();

    struct Impl;
    Impl& impl() { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

struct DirectWave {
    DirectPlan* a = nullptr;
    DirectPlan* b = nullptr;
    std::vector<uint16_t> order;
};

#endif  // !G2M_CPU_ONLY

// Relocatable TPC object directory resolver (works identically from source build/,
// Docker /opt/gaudirun/bin -> /opt/gaudirun/tpc, and extracted release tarballs).
std::string resolve_tpc_obj_dir(const std::string& explicit_dir, const char* probe_obj_name = nullptr);

}  // namespace g2m
