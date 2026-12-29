// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic parameterized 32L/3x3/Exact-GELU Vision Tower Runner (Direct-SCAL).
// Supports Resident HBM weights and zero-HBM Stream mode (2 MiB THP host slab + double-buffered
// PDMA Host->HBM per-layer streaming + borrowed ephemeral scratch validated against in_llm_step_).
// ZERO Compute EDMA access to 0xfff0 Host PMMU addresses (G2-BUG-06).
#include "g2m/vision_encoder.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/ops/kernel_cache.hpp"
#include "g2m/ops/standard_specs.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/pmmu_guards.hpp"
#include "g2m/runtime.hpp"

#include <nlohmann/json.hpp>

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {
namespace {

constexpr uint64_t al256(uint64_t x) noexcept { return (x + 255ull) & ~255ull; }
constexpr uint64_t bump256(uint64_t& cur, uint64_t bytes) noexcept {
    const uint64_t off = cur;
    cur += al256(bytes);
    return off;
}
constexpr size_t al2m(size_t x) noexcept {
    return (x + kGaudi2HugePageBytes - 1u) & ~(kGaudi2HugePageBytes - 1u);
}

constexpr uint32_t kHeadBlk = 8u;
constexpr uint32_t kNumBuckets = 7u;
constexpr uint32_t kAttnBuckets[kNumBuckets] = {128u, 256u, 512u, 1024u, 2048u, 4096u, 8960u};
constexpr uint32_t kMaxOvPlans = 12u;
constexpr uint32_t kMaxOvPre = 12u;
constexpr uint32_t kMaxOvAttn = 12u;
constexpr uint32_t kMaxOvPost = 4u;
constexpr uint64_t kMinResidentFreeBytes = 3584ull << 20;

struct TowerKernels {
    uint64_t rmsnorm = 0;
    uint64_t silu_mul = 0;
    uint64_t bf16_add = 0;
    uint64_t vis_qkv_bias_rope = 0;
    uint64_t vis_softmax = 0;
    uint64_t vis_attn_out_bias = 0;
    uint64_t vis_patch_unfold_3x3 = 0;
    uint64_t vis_bias_gelu_exact = 0;
    uint64_t vis_bias_add = 0;
};

struct LayerOffs {
    uint64_t n1 = 0;
    uint64_t wqkv = 0;
    uint64_t wqkv_b = 0;
    uint64_t wo = 0;
    uint64_t wo_b = 0;
    uint64_t n2 = 0;
    uint64_t w1 = 0;
    uint64_t w2 = 0;
    uint64_t total = 0;
};

struct PatchPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_patches, h_patch_w, h_patch_b, h_h, h_x;
};

struct PreAttnPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x, h_n1, h_wqkv, h_wqkv_b, h_cos, h_sin;
    SrfPatchHandle h_tbase, h_valid_n;
};

struct TailZeroPlan {
    std::unique_ptr<DirectPlan> pl;
    SrfPatchHandle h_tbase, h_valid_n;
};

struct AttnPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_q, h_k, h_v, h_o;
    SrfPatchHandle h_valid_n;
};

struct PostAttnFfnPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x_in, h_wo, h_wo_b, h_n2, h_w1, h_w2, h_x_out;
    SrfPatchHandle h_tbase;
};

struct FinalNormPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x, h_norm_w, h_h;
};

struct UnfoldPlan {
    std::unique_ptr<DirectPlan> pl;
    SrfPatchHandle h_vh, h_vw, h_lh, h_lw, h_lpad;
};

struct AlignerPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_in, h_w1, h_b1, h_w2, h_b2, h_out;
};

struct HostSlab {
    void* raw_ptr = nullptr;
    size_t raw_bytes = 0;
    void* aligned_ptr = nullptr;
    size_t map_bytes = 0;
    uint64_t dev_va = 0;
    DirectRuntime* rt = nullptr;

    void allocate(DirectRuntime& runtime, size_t min_bytes) {
        release();
        rt = &runtime;
        map_bytes = al2m(min_bytes);
        raw_bytes = map_bytes + kGaudi2HugePageBytes;
        raw_ptr = ::mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw_ptr == MAP_FAILED) {
            raw_ptr = nullptr;
            throw std::runtime_error("vision_tower: mmap failed for host slab (" +
                                     std::to_string(raw_bytes) + " B)");
        }
        const uintptr_t u = reinterpret_cast<uintptr_t>(raw_ptr);
        aligned_ptr = reinterpret_cast<void*>(
            (u + kGaudi2HugePageBytes - 1u) & ~(kGaudi2HugePageBytes - 1u));
        (void)::madvise(aligned_ptr, map_bytes, MADV_HUGEPAGE);
        // Pre-fault pages in 4 KiB steps so THP collapses before hlthunk_host_memory_map.
        volatile uint8_t* p = static_cast<volatile uint8_t*>(aligned_ptr);
        for (size_t off = 0; off < map_bytes; off += 4096u) {
            p[off] = 0u;
        }
        dev_va = rt->map_host_pcie(aligned_ptr, map_bytes);
        if (dev_va == 0ull) {
            release();
            throw std::runtime_error("vision_tower: map_host_pcie failed for host slab");
        }
    }

    void release() noexcept {
        if (dev_va != 0ull && rt) {
            rt->unmap_host_pcie(dev_va);
            dev_va = 0ull;
        }
        if (raw_ptr) {
            ::munmap(raw_ptr, raw_bytes);
            raw_ptr = nullptr;
            aligned_ptr = nullptr;
            raw_bytes = 0;
            map_bytes = 0;
        }
        rt = nullptr;
    }

    ~HostSlab() { release(); }
};

void compute_file_sha256_prefix(const std::string& path, std::array<uint8_t, 16>& out_prefix) {
    out_prefix.fill(0u);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("vision_tower: cannot open bundle for sha256: " + path);
    // Stream-hash header + first/last 4 MiB + file size for fast deterministic bundle fingerprint.
    f.seekg(0, std::ios::end);
    const uint64_t fsz = uint64_t(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf;
    buf.reserve(8 + (4u << 20) * 2u);
    for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((fsz >> (i * 8)) & 0xffu));
    const size_t head_n = size_t(std::min<uint64_t>(fsz, 4ull << 20));
    const size_t cur = buf.size();
    buf.resize(cur + head_n);
    f.read(reinterpret_cast<char*>(buf.data() + cur), std::streamsize(head_n));
    if (fsz > (4ull << 20)) {
        const size_t tail_n = size_t(std::min<uint64_t>(fsz - head_n, 4ull << 20));
        f.seekg(std::streamoff(fsz - tail_n));
        const size_t cur2 = buf.size();
        buf.resize(cur2 + tail_n);
        f.read(reinterpret_cast<char*>(buf.data() + cur2), std::streamsize(tail_n));
    }
    uint8_t dig[32]{};
    vision_sha256(buf.data(), buf.size(), dig);
    std::memcpy(out_prefix.data(), dig, 16u);
}

void permute_aligner_w1_3x3(const uint16_t* src, uint16_t* dst,
                            uint32_t out_dim, uint32_t c_dim) {
    // Source F.unfold layout per output row: [C, kh=3, kw=3] -> Target kernel layout: [kh=3, kw=3, C].
    const uint32_t k_dim = c_dim * 9u;
    for (uint32_t r = 0; r < out_dim; ++r) {
        const uint16_t* sr = src + size_t(r) * k_dim;
        uint16_t* dr = dst + size_t(r) * k_dim;
        for (uint32_t kh = 0; kh < 3u; ++kh) {
            for (uint32_t kw = 0; kw < 3u; ++kw) {
                uint16_t* dslot = dr + size_t(kh * 3u + kw) * c_dim;
                const uint32_t kidx = kh * 3u + kw;
                for (uint32_t c = 0; c < c_dim; ++c) {
                    dslot[c] = sr[size_t(c) * 9u + kidx];
                }
            }
        }
    }
}

void synthesize_tower_mme(const VisionTowerSpec& sp,
                          std::unordered_map<std::string, MmeTemplate>& out) {
    auto emit = [&](const char* name, uint32_t batch, uint32_t M, uint32_t K, uint32_t N,
                    DType dt_in, DType dt_out, bool tb,
                    int64_t sa = -1, int64_t sb = -1, int64_t sc = -1) {
        GemmParams gp;
        gp.M = M; gp.N = N; gp.K = K;
        gp.dtype_in = dt_in; gp.dtype_out = dt_out;
        gp.trans_a = false; gp.trans_b = tb;
        gp.batch = batch;
        gp.geometry = MmeGeometry::Auto;
        gp.stride_a = sa; gp.stride_b = sb; gp.stride_c = sc;
        gp.name = name;
        out.emplace(std::string(name), MmeTemplate::synthesize(gp));
    };

    const uint32_t D = sp.dim;
    const uint32_t I = sp.inter_dim;
    const uint32_t L = sp.llm_dim;
    const uint32_t AH = sp.aligner_hidden_dim;
    const uint32_t UK = sp.downsample_ratio * sp.downsample_ratio * D;
    const uint32_t HD = sp.head_dim;
    const int64_t hp_stride = int64_t(sp.max_vit_tokens) * int64_t(HD);

    for (uint32_t M : {128u, 256u}) {
        const std::string ms = std::to_string(M);
        emit(("vt_patch_" + ms).c_str(), 1u, M, sp.patch_k_pad, D, DType::BF16, DType::BF16, true);
        emit(("vt_qkv_" + ms).c_str(), 1u, M, D, 3u * D, DType::BF16, DType::BF16, true);
        emit(("vt_wo_" + ms).c_str(), 1u, M, D, D, DType::BF16, DType::BF16, true);
        emit(("vt_w1_" + ms).c_str(), 1u, M, D, 2u * I, DType::BF16, DType::BF16, true);
        emit(("vt_w2_" + ms).c_str(), 1u, M, I, D, DType::BF16, DType::BF16, true);
    }
    for (uint32_t M : {64u, 256u}) {
        const std::string ms = std::to_string(M);
        emit(("vt_ali1_" + ms).c_str(), 1u, M, UK, AH, DType::BF16, DType::BF16, true);
        emit(("vt_ali2_" + ms).c_str(), 1u, M, AH, L, DType::BF16, DType::BF16, true);
    }
    for (uint32_t bi = 0; bi < kNumBuckets; ++bi) {
        const uint32_t S_b = kAttnBuckets[bi];
        if (S_b > sp.max_vit_tokens) break;
        const uint32_t M_q = (S_b == 128u) ? 128u : 256u;
        const int64_t sp_stride = int64_t(M_q) * int64_t(S_b);
        const std::string qkn = "vt_qk_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b);
        const std::string pvn = "vt_pv_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b);
        emit(qkn.c_str(), kHeadBlk, M_q, HD, S_b, DType::BF16, DType::F32, true,
             hp_stride, hp_stride, sp_stride);
        emit(pvn.c_str(), kHeadBlk, M_q, S_b, HD, DType::BF16, DType::BF16, false,
             sp_stride, hp_stride, hp_stride);
    }
}

void assemble_span_sha(const VisionTowerSpec& spec,
                       const VisionImageGridPlan& plan,
                       const std::vector<uint16_t>& aligned_bf16,
                       const std::vector<uint16_t>& delim_start,
                       const std::vector<uint16_t>& delim_newline,
                       const std::vector<uint16_t>& delim_end,
                       VisionEncodeOutput& out) {
    const uint32_t L = spec.llm_dim;
    const int nh = plan.n_llm_h;
    const int nw = plan.n_llm_w;
    out = VisionEncodeOutput{};
    out.plan = plan;
    out.span_bf16.resize(size_t(plan.n_tokens) * L);
    std::memcpy(out.span_bf16.data(), delim_start.data(), size_t(L) * 2u);
    for (int r = 0; r < nh; ++r) {
        uint16_t* dst = out.span_bf16.data() + size_t(1 + r * (nw + 1)) * L;
        std::memcpy(dst, aligned_bf16.data() + size_t(r * nw) * L, size_t(nw) * L * 2u);
        std::memcpy(dst + size_t(nw) * L, delim_newline.data(), size_t(L) * 2u);
    }
    std::memcpy(out.span_bf16.data() + size_t(plan.n_tokens - 1) * L, delim_end.data(), size_t(L) * 2u);

    const uint32_t meta[4] = {
        uint32_t(plan.n_llm_h), uint32_t(plan.n_llm_w),
        uint32_t(plan.best_height), uint32_t(plan.best_width),
    };
    std::vector<uint8_t> sha_in;
    sha_in.reserve(16u + out.span_bf16.size() * 2u);
    const uint8_t* mp = reinterpret_cast<const uint8_t*>(meta);
    sha_in.insert(sha_in.end(), mp, mp + 16u);
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(out.span_bf16.data());
    sha_in.insert(sha_in.end(), bp, bp + out.span_bf16.size() * 2u);
    vision_sha256(sha_in.data(), sha_in.size(), out.span_sha256);
    out.span_sha256_hex = vision_sha256_hex(out.span_sha256);
}

}  // namespace

struct VisionTowerRunner::Impl {
    const Device& dev_;
    const Stream& stream_;
    DirectRuntime& rt_;
    ops::VliwKernelCache vliw_cache_{rt_};
    VisionTowerSpec spec_;
    VisionHpuMode mode_ = VisionHpuMode::Stream;
    BorrowedScratchView borrowed_{};
    std::array<uint8_t, 16> bundle_sha_prefix_{};

    TowerKernels k_{};
    std::unordered_map<std::string, MmeTemplate> mme_;

    // Weight storage (Resident uses w_buf_; Stream uses host_slab_ + HBM ping-pong slots in arena).
    DeviceBuffer w_buf_;
    DeviceBuffer own_scratch_;
    HostSlab host_slab_;

    uint64_t patch_w_off_ = 0;
    uint64_t patch_b_off_ = 0;
    uint64_t final_norm_w_off_ = 0;
    uint64_t patch_slab_bytes_ = 0;

    uint64_t layers_base_off_ = 0;
    LayerOffs loffs_{};

    uint64_t ali_base_off_ = 0;
    uint64_t ali_w1_off_ = 0;
    uint64_t ali_b1_off_ = 0;
    uint64_t ali_w2_off_ = 0;
    uint64_t ali_b2_off_ = 0;
    uint64_t ali_slab_bytes_ = 0;

    std::vector<uint16_t> delim_start_;
    std::vector<uint16_t> delim_newline_;
    std::vector<uint16_t> delim_end_;

    // Arena base & derived addresses (256B-aligned, strictly non-aliasing)
    uint64_t arena_base_ = 0;
    uint64_t arena_need_bytes_ = 0;
    uint64_t sc_x_ = 0;
    uint64_t sc_patches_ = 0;
    uint64_t sc_cos_ = 0;
    uint64_t sc_sin_ = 0;
    uint64_t sc_h_ = 0;
    uint64_t sc_o_flat_ = 0;
    uint64_t sc_qkv_ = 0;
    uint64_t sc_q_all_ = 0;
    uint64_t sc_k_all_ = 0;
    uint64_t sc_v_all_ = 0;
    uint64_t sc_o_all_ = 0;
    uint64_t sc_scores_ = 0;
    uint64_t sc_probs_ = 0;
    uint64_t sc_gu_ = 0;
    uint64_t sc_sw_ = 0;
    uint64_t sc_slot_[2] = {0, 0};

    // Aligner stage overlays encoder scratch strictly after sc_x_!
    uint64_t sc_h_ali_ = 0;
    uint64_t sc_merged_in_ = 0;
    uint64_t sc_ad_h_ = 0;
    uint64_t sc_ad_g_ = 0;
    uint64_t sc_proj_out_ = 0;
    uint64_t sc_final_norm_ali_ = 0;
    uint64_t sc_ali_w_ = 0;

    // Reusable DirectPlan pools (slot 0 for sync tail, slots 0..kMaxOv* for overlapped submit_chain)
    PatchPlan patch_plan_[2]{};
    PreAttnPlan pre_plan_[2][kMaxOvPre]{};
    TailZeroPlan tail_zero_plan_[2]{};
    AttnPlan attn_plan_[kNumBuckets][kMaxOvAttn]{};
    PostAttnFfnPlan post_plan_[2][kMaxOvPost]{};
    FinalNormPlan final_norm_plan_[2]{};
    UnfoldPlan unfold_plan_{};
    AlignerPlan aligner_plan_[2]{};

    std::atomic<uint64_t> encode_count_{0};
    std::atomic<uint64_t> batch_calls_{0};
    std::atomic<uint64_t> stream_pdma_layers_{0};
    std::atomic<uint64_t> total_encode_us_{0};
    std::atomic<double> last_encode_ms_{0.0};
    std::atomic<double> last_stream_pdma_ms_{0.0};

    Impl(const Device& dev, const Stream& stream, DirectRuntime& rt,
         const VisionTowerSpec& spec,
         const std::string& bundle_path,
         VisionHpuMode requested_mode,
         BorrowedScratchView borrowed_scratch,
         const std::string& tpc_obj_dir)
        : dev_(dev), stream_(stream), rt_(rt), spec_(spec), borrowed_(borrowed_scratch) {
        std::string err;
        if (!validate_vision_tower_spec(spec_, err)) {
            throw std::invalid_argument("vision_tower: " + err);
        }
        if (spec_.dim != 1024u || spec_.num_heads != 16u || spec_.head_dim != 64u ||
            spec_.rope_dim != 32u || spec_.downsample_ratio != 3u ||
            spec_.merge_kind != VisionMergeKind::Unfold3x3 ||
            spec_.gelu_kind != VisionGeluKind::ExactErf ||
            !spec_.has_patch_bias || !spec_.has_qkv_bias || !spec_.has_wo_bias || !spec_.has_aligner_bias) {
            throw std::invalid_argument(
                "vision_tower: current TPC kernel suite requires dim=1024, heads=16, head_dim=64, "
                "rope_dim=32, 3x3 unfold, exact GELU, and biases");
        }
        if (spec_.max_vit_tokens > 8960u || (spec_.max_vit_tokens % 256u) != 0u) {
            throw std::invalid_argument("vision_tower: max_vit_tokens must be multiple of 256 and <= 8960");
        }

        const auto mi = dev_.info();
        mode_ = resolve_vision_hpu_mode(requested_mode, mi.free_bytes, kMinResidentFreeBytes);

        load_tpc_and_mme(tpc_obj_dir);
        compute_file_sha256_prefix(bundle_path, bundle_sha_prefix_);
        plan_weight_offsets();
        compute_arena_layout();

        if (mode_ == VisionHpuMode::Stream) {
            if (!validate_borrowed_scratch_view(borrowed_, arena_need_bytes_, err)) {
                throw std::runtime_error("vision_tower (Stream): " + err +
                                         " (need=" + std::to_string(arena_need_bytes_) +
                                         " B, union=" + std::to_string(borrowed_.union_len) + " B)");
            }
            arena_base_ = borrowed_.base_addr;
            bind_arena_addrs();
            load_weights_bundle(bundle_path, /*to_host_slab=*/true);
        } else {
            own_scratch_ = DeviceBuffer(dev_, arena_need_bytes_);
            stream_.zero(own_scratch_, 0u, arena_need_bytes_);
            stream_.synchronize();
            arena_base_ = own_scratch_.address();
            bind_arena_addrs();
            load_weights_bundle(bundle_path, /*to_host_slab=*/false);
        }

        std::fprintf(stderr,
                     "[vision_tower] initialized %uL 3x3 exact-GELU mode=%s "
                     "hbm_w=%.2f MiB hbm_sc=%.2f MiB borrowed=%.2f MiB "
                     "host_slab=%.2f MiB huge2m=%d max_vit=%u\n",
                     spec_.num_layers,
                     mode_ == VisionHpuMode::Stream ? "stream" : "resident",
                     double(w_buf_.size()) / double(1ull << 20),
                     double(own_scratch_.size()) / double(1ull << 20),
                     mode_ == VisionHpuMode::Stream ? double(arena_need_bytes_) / double(1ull << 20) : 0.0,
                     double(host_slab_.map_bytes) / double(1ull << 20),
                     host_slab_.dev_va ? int(is_hugepage_mapped(host_slab_.dev_va)) : 0,
                     spec_.max_vit_tokens);
    }

    const MmeTemplate& req_mme(const std::string& name) const {
        auto it = mme_.find(name);
        if (it == mme_.end()) throw std::runtime_error("vision_tower: missing MME template " + name);
        return it->second;
    }

    void load_tpc_and_mme(const std::string& tpc_obj_dir) {
        const std::string tdir = resolve_tpc_obj_dir(tpc_obj_dir, "vis_qkv_bias_rope_hd64_gaudi2.o");
        auto ld = [&](const char* name) -> uint64_t {
            return rt_.load_tpc_elf(tdir + "/" + name + ".o");
        };
        k_.rmsnorm = vliw_cache_.compile_or_get(ops::make_bf16_rmsnorm_spec());
        k_.silu_mul = vliw_cache_.compile_or_get(ops::make_bf16_silu_mul_spec());
        k_.bf16_add = ld("m5_bf16_add_gaudi2");
        k_.vis_qkv_bias_rope = ld("vis_qkv_bias_rope_hd64_gaudi2");
        k_.vis_softmax = ld("m5_vis_softmax_gaudi2");
        k_.vis_attn_out_bias = ld("vis_attn_out_bias_hd64_gaudi2");
        k_.vis_patch_unfold_3x3 = ld("vis_patch_unfold_3x3_gaudi2");
        k_.vis_bias_gelu_exact = ld("vis_bias_gelu_exact_gaudi2");
        k_.vis_bias_add = ld("vis_bias_add_gaudi2");
        synthesize_tower_mme(spec_, mme_);
    }

    void plan_weight_offsets() {
        const uint64_t D = spec_.dim;
        const uint64_t I = spec_.inter_dim;
        const uint64_t AH = spec_.aligner_hidden_dim;
        const uint64_t L = spec_.llm_dim;
        const uint64_t UK = uint64_t(spec_.downsample_ratio) * spec_.downsample_ratio * D;

        uint64_t off = 0;
        patch_w_off_ = bump256(off, D * spec_.patch_k_pad * 2ull);
        patch_b_off_ = bump256(off, D * 2ull);
        final_norm_w_off_ = bump256(off, D * 2ull);
        patch_slab_bytes_ = off;

        layers_base_off_ = off;
        uint64_t lc = 0;
        loffs_.n1 = bump256(lc, D * 2ull);
        loffs_.wqkv = bump256(lc, 3ull * D * D * 2ull);
        loffs_.wqkv_b = bump256(lc, 3ull * D * 2ull);
        loffs_.wo = bump256(lc, D * D * 2ull);
        loffs_.wo_b = bump256(lc, D * 2ull);
        loffs_.n2 = bump256(lc, D * 2ull);
        loffs_.w1 = bump256(lc, 2ull * I * D * 2ull);
        loffs_.w2 = bump256(lc, D * I * 2ull);
        loffs_.total = al256(lc);
        off += loffs_.total * uint64_t(spec_.num_layers);

        ali_base_off_ = off;
        uint64_t ac = 0;
        ali_w1_off_ = bump256(ac, AH * UK * 2ull);
        ali_b1_off_ = bump256(ac, AH * 2ull);
        ali_w2_off_ = bump256(ac, L * AH * 2ull);
        ali_b2_off_ = bump256(ac, L * 2ull);
        ali_slab_bytes_ = al256(ac);
        off += ali_slab_bytes_;
        total_weight_slab_bytes_ = off;
    }

    uint64_t total_weight_slab_bytes_ = 0;

    // Offsets inside arena_base_
    uint64_t o_x_ = 0, o_patches_ = 0, o_cos_ = 0, o_sin_ = 0, o_h_ = 0, o_oflat_ = 0;
    uint64_t o_qkv_ = 0, o_q_ = 0, o_k_ = 0, o_v_ = 0, o_o_ = 0, o_sc_ = 0, o_pr_ = 0;
    uint64_t o_gu_ = 0, o_sw_ = 0, o_slot_[2] = {0, 0};
    uint64_t o_h_ali_ = 0, o_min_ = 0, o_adh_ = 0, o_adg_ = 0, o_pout_ = 0;
    uint64_t o_fnw_ali_ = 0, o_ali_w_ = 0;

    void compute_arena_layout() {
        const uint64_t mv = spec_.max_vit_tokens;
        const uint64_t ml = spec_.max_llm_tokens;
        const uint64_t D = spec_.dim;
        const uint64_t H = spec_.num_heads;
        const uint64_t HD = spec_.head_dim;
        const uint64_t R = spec_.rope_dim;
        const uint64_t I = spec_.inter_dim;
        const uint64_t AH = spec_.aligner_hidden_dim;
        const uint64_t L = spec_.llm_dim;
        const uint64_t UK = uint64_t(spec_.downsample_ratio) * spec_.downsample_ratio * D;
        constexpr uint64_t kMt = 256ull;

        uint64_t cur = 0;
        o_x_ = bump256(cur, mv * D * 2ull);  // persists across patch_embed -> 32L -> final_norm
        const uint64_t post_x = cur;

        uint64_t enc = post_x;
        o_patches_ = bump256(enc, mv * spec_.patch_k_pad * 2ull);
        o_cos_ = bump256(enc, mv * R * 4ull);
        o_sin_ = bump256(enc, mv * R * 4ull);
        o_h_ = bump256(enc, mv * D * 2ull);
        o_oflat_ = bump256(enc, mv * D * 2ull);
        o_qkv_ = bump256(enc, kMt * 3ull * D * 2ull);
        o_q_ = bump256(enc, H * mv * HD * 2ull);
        o_k_ = bump256(enc, H * mv * HD * 2ull);
        o_v_ = bump256(enc, H * mv * HD * 2ull);
        o_o_ = bump256(enc, H * mv * HD * 2ull);
        o_sc_ = bump256(enc, uint64_t(kHeadBlk) * kMt * mv * 4ull);
        o_pr_ = bump256(enc, uint64_t(kHeadBlk) * kMt * mv * 2ull);
        o_gu_ = bump256(enc, kMt * 2ull * I * 2ull);
        o_sw_ = bump256(enc, kMt * I * 2ull);
        if (mode_ == VisionHpuMode::Stream) {
            o_slot_[0] = bump256(enc, loffs_.total);
            o_slot_[1] = bump256(enc, loffs_.total);
        }

        uint64_t ali = post_x;
        o_h_ali_ = bump256(ali, mv * D * 2ull);
        o_min_ = bump256(ali, ml * UK * 2ull);
        o_adh_ = bump256(ali, kMt * std::max(AH, L) * 2ull);
        o_adg_ = bump256(ali, kMt * AH * 2ull);
        o_pout_ = bump256(ali, ml * L * 2ull);
        if (mode_ == VisionHpuMode::Stream) {
            o_fnw_ali_ = bump256(ali, D * 2ull);
            o_ali_w_ = bump256(ali, ali_slab_bytes_);
        }
        arena_need_bytes_ = al256(std::max(enc, ali));
    }

    void bind_arena_addrs() noexcept {
        const uint64_t b = arena_base_;
        sc_x_ = b + o_x_;
        sc_patches_ = b + o_patches_;
        sc_cos_ = b + o_cos_;
        sc_sin_ = b + o_sin_;
        sc_h_ = b + o_h_;
        sc_o_flat_ = b + o_oflat_;
        sc_qkv_ = b + o_qkv_;
        sc_q_all_ = b + o_q_;
        sc_k_all_ = b + o_k_;
        sc_v_all_ = b + o_v_;
        sc_o_all_ = b + o_o_;
        sc_scores_ = b + o_sc_;
        sc_probs_ = b + o_pr_;
        sc_gu_ = b + o_gu_;
        sc_sw_ = b + o_sw_;
        sc_slot_[0] = (mode_ == VisionHpuMode::Stream) ? (b + o_slot_[0]) : 0ull;
        sc_slot_[1] = (mode_ == VisionHpuMode::Stream) ? (b + o_slot_[1]) : 0ull;
        sc_h_ali_ = b + o_h_ali_;
        sc_merged_in_ = b + o_min_;
        sc_ad_h_ = b + o_adh_;
        sc_ad_g_ = b + o_adg_;
        sc_proj_out_ = b + o_pout_;
        sc_final_norm_ali_ = (mode_ == VisionHpuMode::Stream) ? (b + o_fnw_ali_) : 0ull;
        sc_ali_w_ = (mode_ == VisionHpuMode::Stream) ? (b + o_ali_w_) : 0ull;
    }

    void load_weights_bundle(const std::string& bundle_path, bool to_host_slab) {
        std::ifstream f(bundle_path, std::ios::binary);
        if (!f) throw std::runtime_error("vision_tower: cannot open bundle: " + bundle_path);
        f.seekg(0, std::ios::end);
        const std::streamoff fsz_off = f.tellg();
        if (fsz_off < 16) throw std::runtime_error("vision_tower: truncated bundle");
        const uint64_t file_size = uint64_t(fsz_off);
        f.seekg(0, std::ios::beg);
        char magic[8]{};
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "G2MV0001", 8) != 0) {
            throw std::runtime_error("vision_tower: bad G2MV0001 magic in " + bundle_path);
        }
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20) || hlen > file_size - 16ull) {
            throw std::runtime_error("vision_tower: invalid header length");
        }
        std::string hjson(hlen, '\0');
        f.read(hjson.data(), std::streamsize(hlen));
        const auto hdr = nlohmann::json::parse(hjson);
        const auto& tmap = hdr.at("tensors");
        const uint64_t data_base = 16ull + hlen;

        auto read_tensor = [&](const std::string& name, size_t expected_elems, std::vector<uint16_t>& dst) {
            if (!tmap.contains(name)) throw std::runtime_error("vision_tower: missing tensor " + name);
            const auto& info = tmap.at(name);
            if (info.at("dtype").get<std::string>() != "BF16") {
                throw std::runtime_error("vision_tower: tensor " + name + " must be BF16");
            }
            const uint64_t lo = info.at("data_offsets")[0].get<uint64_t>();
            const uint64_t hi = info.at("data_offsets")[1].get<uint64_t>();
            const uint64_t nb = hi - lo;
            if (hi < lo || hi > file_size - data_base || nb != uint64_t(expected_elems) * 2ull) {
                throw std::runtime_error("vision_tower: size/bounds mismatch for " + name);
            }
            dst.resize(expected_elems);
            f.seekg(std::streamoff(data_base + lo));
            f.read(reinterpret_cast<char*>(dst.data()), std::streamsize(nb));
            if (!f) throw std::runtime_error("vision_tower: failed reading " + name);
        };

        std::unique_ptr<HostBuffer> stage;
        uint8_t* slab_ptr = nullptr;
        if (to_host_slab) {
            host_slab_.allocate(rt_, size_t(total_weight_slab_bytes_));
            slab_ptr = static_cast<uint8_t*>(host_slab_.aligned_ptr);
        } else {
            w_buf_ = DeviceBuffer(dev_, total_weight_slab_bytes_);
            stage = std::make_unique<HostBuffer>(dev_, 32ull << 20);
        }

        auto put_bytes = [&](uint64_t off, const void* src, size_t nbytes) {
            if (to_host_slab) {
                std::memcpy(slab_ptr + off, src, nbytes);
                return;
            }
            const uint8_t* p = static_cast<const uint8_t*>(src);
            size_t done = 0;
            while (done < nbytes) {
                const size_t n = std::min<size_t>(32ull << 20, nbytes - done);
                std::memcpy(stage->data(), p + done, n);
                stream_.upload(*stage, 0, w_buf_, off + done, n);
                stream_.synchronize();
                done += n;
            }
        };

        const uint32_t D = spec_.dim;
        const uint32_t I = spec_.inter_dim;
        const uint32_t AH = spec_.aligner_hidden_dim;
        const uint32_t L = spec_.llm_dim;
        const uint32_t UK = spec_.downsample_ratio * spec_.downsample_ratio * D;

        std::vector<uint16_t> tmp, perm;
        read_tensor("vision.patch_embed.proj.weight", size_t(D) * spec_.patch_k_raw, tmp);
        perm.assign(size_t(D) * spec_.patch_k_pad, 0u);
        for (uint32_t r = 0; r < D; ++r) {
            std::memcpy(perm.data() + size_t(r) * spec_.patch_k_pad,
                        tmp.data() + size_t(r) * spec_.patch_k_raw,
                        size_t(spec_.patch_k_raw) * 2u);
        }
        put_bytes(patch_w_off_, perm.data(), perm.size() * 2u);
        read_tensor("vision.patch_embed.proj.bias", D, tmp);
        put_bytes(patch_b_off_, tmp.data(), tmp.size() * 2u);
        read_tensor("vision.norm.weight", D, tmp);
        put_bytes(final_norm_w_off_, tmp.data(), tmp.size() * 2u);

        for (uint32_t li = 0; li < spec_.num_layers; ++li) {
            const uint64_t lbase = layers_base_off_ + uint64_t(li) * loffs_.total;
            const std::string p = "vision.blocks." + std::to_string(li);
            read_tensor(p + ".norm1.weight", D, tmp);
            put_bytes(lbase + loffs_.n1, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".attn.wqkv.weight", size_t(3u * D) * D, tmp);
            put_bytes(lbase + loffs_.wqkv, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".attn.wqkv.bias", 3u * D, tmp);
            put_bytes(lbase + loffs_.wqkv_b, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".attn.wo.weight", size_t(D) * D, tmp);
            put_bytes(lbase + loffs_.wo, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".attn.wo.bias", D, tmp);
            put_bytes(lbase + loffs_.wo_b, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".norm2.weight", D, tmp);
            put_bytes(lbase + loffs_.n2, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".mlp.w1.weight", size_t(2u * I) * D, tmp);
            put_bytes(lbase + loffs_.w1, tmp.data(), tmp.size() * 2u);
            read_tensor(p + ".mlp.w2.weight", size_t(D) * I, tmp);
            put_bytes(lbase + loffs_.w2, tmp.data(), tmp.size() * 2u);
        }

        read_tensor("aligner.w1.weight", size_t(AH) * UK, tmp);
        perm.resize(tmp.size());
        permute_aligner_w1_3x3(tmp.data(), perm.data(), AH, D);
        put_bytes(ali_base_off_ + ali_w1_off_, perm.data(), perm.size() * 2u);
        read_tensor("aligner.w1.bias", AH, tmp);
        put_bytes(ali_base_off_ + ali_b1_off_, tmp.data(), tmp.size() * 2u);
        read_tensor("aligner.w2.weight", size_t(L) * AH, tmp);
        put_bytes(ali_base_off_ + ali_w2_off_, tmp.data(), tmp.size() * 2u);
        read_tensor("aligner.w2.bias", L, tmp);
        put_bytes(ali_base_off_ + ali_b2_off_, tmp.data(), tmp.size() * 2u);

        read_tensor("image_start", L, delim_start_);
        read_tensor("image_newline", L, delim_newline_);
        read_tensor("image_end", L, delim_end_);
    }

    uint64_t patch_w_addr() const noexcept {
        return (mode_ == VisionHpuMode::Stream) ? (sc_slot_[0] + patch_w_off_) : (w_buf_.address() + patch_w_off_);
    }
    uint64_t patch_b_addr() const noexcept {
        return (mode_ == VisionHpuMode::Stream) ? (sc_slot_[0] + patch_b_off_) : (w_buf_.address() + patch_b_off_);
    }
    uint64_t final_norm_addr() const noexcept {
        return (mode_ == VisionHpuMode::Stream) ? sc_final_norm_ali_ : (w_buf_.address() + final_norm_w_off_);
    }
    uint64_t layer_base_addr(uint32_t li) const noexcept {
        return (mode_ == VisionHpuMode::Stream)
                   ? sc_slot_[li & 1u]
                   : (w_buf_.address() + layers_base_off_ + uint64_t(li) * loffs_.total);
    }
    uint64_t ali_base_addr() const noexcept {
        return (mode_ == VisionHpuMode::Stream) ? sc_ali_w_ : (w_buf_.address() + ali_base_off_);
    }

    PatchPlan& ensure_patch_plan(int mi) {
        auto& s = patch_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const uint32_t D = spec_.dim;
        const auto& tmpl = req_mme(mi == 0 ? "vt_patch_128" : "vt_patch_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "vt_patch_128" : "vt_patch_256");
        PlanBuilder pb(*s.pl);
        s.h_patches = pb.alloc_addr_patch();
        s.h_patch_w = pb.alloc_addr_patch();
        s.h_patch_b = pb.alloc_addr_patch();
        s.h_h = pb.alloc_addr_patch();
        s.h_x = pb.alloc_addr_patch();
        const SobHandle s0 = pb.alloc_sob();
        const uint64_t pw = patch_w_addr();
        const uint64_t pbi = patch_b_addr();
        pb.mme(tmpl, sc_patches_, pw, sc_h_, SobHandle{}, s0, {s.h_patches, s.h_patch_w, s.h_h, {}});
        const DirectTpcTensor bt[3] = {
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
            tpc_tensor_1d(pbi, DType::BF16, D),
            tpc_tensor_2d(sc_x_, DType::BF16, D, M),
        };
        const AddrPatchHandle bth[3] = {s.h_h, s.h_patch_b, s.h_x};
        pb.tpc(k_.vis_bias_add, bt, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, s0, SobHandle{}, 0xa, bth);
        s.pl->prepare();
        return s;
    }

    PreAttnPlan& ensure_pre_plan(int mi, uint32_t slot_idx) {
        auto& s = pre_plan_[mi][slot_idx];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const uint32_t D = spec_.dim;
        const auto& tmpl = req_mme(mi == 0 ? "vt_qkv_128" : "vt_qkv_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "vt_pre_128" : "vt_pre_256");
        PlanBuilder pb(*s.pl);
        s.h_x = pb.alloc_addr_patch();
        s.h_n1 = pb.alloc_addr_patch();
        s.h_wqkv = pb.alloc_addr_patch();
        s.h_wqkv_b = pb.alloc_addr_patch();
        s.h_cos = pb.alloc_addr_patch();
        s.h_sin = pb.alloc_addr_patch();
        s.h_tbase = pb.alloc_srf_patch();
        s.h_valid_n = pb.alloc_srf_patch();
        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &spec_.rms_eps, 4);
        const uint64_t l0 = layer_base_addr(0u);
        const DirectTpcTensor nt[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, D, M),
            tpc_tensor_1d(l0 + loffs_.n1, DType::BF16, D),
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
        };
        const AddrPatchHandle nth[3] = {s.h_x, s.h_n1, {}};
        pb.tpc(k_.rmsnorm, nt, std::span<const uint32_t>(&eps_u, 1), {M, 1u, 1u, 1u, 1u}, 0u, 24u, SobHandle{}, s0, 0xa, nth);
        pb.mme(tmpl, sc_h_, l0 + loffs_.wqkv, sc_qkv_, s0, s1, {AddrPatchHandle{}, s.h_wqkv, AddrPatchHandle{}, AddrPatchHandle{}});
        const DirectTpcTensor rt_ts[7] = {
            tpc_tensor_2d(sc_qkv_, DType::BF16, 3u * D, M),
            tpc_tensor_1d(l0 + loffs_.wqkv_b, DType::BF16, 3u * D),
            tpc_tensor_2d(sc_cos_, DType::F32, spec_.rope_dim, M),
            tpc_tensor_2d(sc_sin_, DType::F32, spec_.rope_dim, M),
            tpc_tensor_3d(sc_q_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
            tpc_tensor_3d(sc_k_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
            tpc_tensor_3d(sc_v_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
        };
        const uint32_t rsrfs[2] = {0u, M};
        const AddrPatchHandle rth[7] = {{}, s.h_wqkv_b, s.h_cos, s.h_sin, {}, {}, {}};
        const SrfPatchHandle rsh[2] = {s.h_tbase, s.h_valid_n};
        pb.tpc(k_.vis_qkv_bias_rope, rt_ts, rsrfs, {spec_.num_heads / 2u, M, 1u, 1u, 1u}, 1u, 24u,
               s1, SobHandle{}, 0xa, rth, rsh);
        s.pl->prepare();
        return s;
    }

    TailZeroPlan& ensure_tail_zero_plan(int mi) {
        auto& s = tail_zero_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const uint32_t D = spec_.dim;
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "vt_tailz_128" : "vt_tailz_256");
        PlanBuilder pb(*s.pl);
        s.h_tbase = pb.alloc_srf_patch();
        s.h_valid_n = pb.alloc_srf_patch();
        const uint64_t dummy_b = (mode_ == VisionHpuMode::Stream) ? sc_slot_[0] : w_buf_.address();
        const DirectTpcTensor ts[7] = {
            tpc_tensor_2d(sc_qkv_, DType::BF16, 3u * D, M),
            tpc_tensor_1d(dummy_b, DType::BF16, 3u * D),
            tpc_tensor_2d(sc_cos_, DType::F32, spec_.rope_dim, M),
            tpc_tensor_2d(sc_sin_, DType::F32, spec_.rope_dim, M),
            tpc_tensor_3d(sc_q_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
            tpc_tensor_3d(sc_k_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
            tpc_tensor_3d(sc_v_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
        };
        const uint32_t srfs[2] = {0u, 0u};
        const SrfPatchHandle sh[2] = {s.h_tbase, s.h_valid_n};
        pb.tpc(k_.vis_qkv_bias_rope, ts, srfs, {spec_.num_heads / 2u, M, 1u, 1u, 1u}, 1u, 24u,
               SobHandle{}, SobHandle{}, 0xa, {}, sh);
        s.pl->prepare();
        return s;
    }

    AttnPlan& ensure_attn_plan(int bi, uint32_t slot_idx) {
        auto& s = attn_plan_[bi][slot_idx];
        if (s.pl) return s;
        const uint32_t S_b = kAttnBuckets[bi];
        const uint32_t M_q = (S_b == 128u) ? 128u : 256u;
        const auto& t_qk = req_mme("vt_qk_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b));
        const auto& t_pv = req_mme("vt_pv_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b));
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag("vt_attn_" + std::to_string(S_b));
        PlanBuilder pb(*s.pl);
        uint32_t scale_u = 0;
        std::memcpy(&scale_u, &spec_.attn_scale, 4);
        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        s.h_q = pb.alloc_addr_patch();
        s.h_k = pb.alloc_addr_patch();
        pb.mme(t_qk, sc_q_all_, sc_k_all_, sc_scores_, SobHandle{}, s0, {s.h_q, s.h_k, {}, {}});
        const DirectTpcTensor sm_ts[2] = {
            tpc_tensor_3d(sc_scores_, DType::F32, S_b, M_q, kHeadBlk),
            tpc_tensor_3d(sc_probs_, DType::BF16, S_b, M_q, kHeadBlk),
        };
        const uint32_t sm_srfs[2] = {scale_u, S_b};
        s.h_valid_n = pb.alloc_srf_patch();
        const SrfPatchHandle sm_sh[2] = {{}, s.h_valid_n};
        pb.tpc(k_.vis_softmax, sm_ts, sm_srfs, {M_q, kHeadBlk, 1u, 1u, 1u}, 0u, 24u, s0, s1, 0xa, {}, sm_sh);
        s.h_v = pb.alloc_addr_patch();
        s.h_o = pb.alloc_addr_patch();
        pb.mme(t_pv, sc_probs_, sc_v_all_, sc_o_all_, s1, SobHandle{}, {AddrPatchHandle{}, s.h_v, s.h_o, AddrPatchHandle{}});
        s.pl->prepare();
        return s;
    }

    PostAttnFfnPlan& ensure_post_plan(int mi, uint32_t slot_idx) {
        auto& s = post_plan_[mi][slot_idx];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const uint32_t D = spec_.dim;
        const uint32_t I = spec_.inter_dim;
        const auto& t_wo = req_mme(mi == 0 ? "vt_wo_128" : "vt_wo_256");
        const auto& t_w1 = req_mme(mi == 0 ? "vt_w1_128" : "vt_w1_256");
        const auto& t_w2 = req_mme(mi == 0 ? "vt_w2_128" : "vt_w2_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "vt_post_128" : "vt_post_256");
        PlanBuilder pb(*s.pl);
        s.h_x_in = pb.alloc_addr_patch();
        s.h_wo = pb.alloc_addr_patch();
        s.h_wo_b = pb.alloc_addr_patch();
        s.h_n2 = pb.alloc_addr_patch();
        s.h_w1 = pb.alloc_addr_patch();
        s.h_w2 = pb.alloc_addr_patch();
        s.h_x_out = pb.alloc_addr_patch();
        s.h_tbase = pb.alloc_srf_patch();

        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        const SobHandle s2 = pb.alloc_sob();
        const SobHandle s3 = pb.alloc_sob();
        const SobHandle s4 = pb.alloc_sob();
        const SobHandle s5 = pb.alloc_sob();
        const SobHandle s6 = pb.alloc_sob();
        const SobHandle s7 = pb.alloc_sob();
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &spec_.rms_eps, 4);
        const uint64_t l0 = layer_base_addr(0u);

        // Flatten heads [64, N_max, 16] -> o_flat [1024, M] (apply_bias=0)
        const DirectTpcTensor ao_ts[3] = {
            tpc_tensor_3d(sc_o_all_, DType::BF16, spec_.head_dim, spec_.max_vit_tokens, spec_.num_heads),
            tpc_tensor_1d(l0 + loffs_.wo_b, DType::BF16, D),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, D, M),
        };
        const uint32_t ao_srfs[2] = {0u, 0u};
        const SrfPatchHandle ao_sh[2] = {s.h_tbase, {}};
        pb.tpc(k_.vis_attn_out_bias, ao_ts, ao_srfs, {spec_.num_heads / 2u, M, 1u, 1u, 1u}, 1u, 24u,
               SobHandle{}, s0, 0xa, {}, ao_sh);
        pb.mme(t_wo, sc_o_flat_, l0 + loffs_.wo, sc_h_, s0, s1, {AddrPatchHandle{}, s.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});
        // h + wo_b -> o_flat
        const DirectTpcTensor wb_ts[3] = {
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
            tpc_tensor_1d(l0 + loffs_.wo_b, DType::BF16, D),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, D, M),
        };
        const AddrPatchHandle wb_th[3] = {{}, s.h_wo_b, {}};
        pb.tpc(k_.vis_bias_add, wb_ts, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, s1, s2, 0xa, wb_th);
        // x + o_flat -> h
        const DirectTpcTensor a1_ts[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, D, M),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, D, M),
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
        };
        const AddrPatchHandle a1_th[3] = {s.h_x_in, {}, {}};
        pb.tpc(k_.bf16_add, a1_ts, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, s2, s3, 0xa, a1_th);
        // rmsnorm(h, n2) -> o_flat
        const DirectTpcTensor n2_ts[3] = {
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
            tpc_tensor_1d(l0 + loffs_.n2, DType::BF16, D),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, D, M),
        };
        const AddrPatchHandle n2_th[3] = {{}, s.h_n2, {}};
        pb.tpc(k_.rmsnorm, n2_ts, std::span<const uint32_t>(&eps_u, 1), {M, 1u, 1u, 1u, 1u}, 0u, 24u, s3, s4, 0xa, n2_th);
        pb.mme(t_w1, sc_o_flat_, l0 + loffs_.w1, sc_gu_, s4, s5, {AddrPatchHandle{}, s.h_w1, AddrPatchHandle{}, AddrPatchHandle{}});
        const DirectTpcTensor sw_ts[2] = {
            tpc_tensor_2d(sc_gu_, DType::BF16, 2u * I, M),
            tpc_tensor_2d(sc_sw_, DType::BF16, I, M),
        };
        pb.tpc(k_.silu_mul, sw_ts, {}, {I / 128u, M, 1u, 1u, 1u}, 0u, 24u, s5, s6);
        pb.mme(t_w2, sc_sw_, l0 + loffs_.w2, sc_o_flat_, s6, s7, {AddrPatchHandle{}, s.h_w2, AddrPatchHandle{}, AddrPatchHandle{}});
        // h + o_flat -> x_out
        const DirectTpcTensor a2_ts[3] = {
            tpc_tensor_2d(sc_h_, DType::BF16, D, M),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, D, M),
            tpc_tensor_2d(sc_x_, DType::BF16, D, M),
        };
        const AddrPatchHandle a2_th[3] = {{}, {}, s.h_x_out};
        pb.tpc(k_.bf16_add, a2_ts, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, s7, SobHandle{}, 0xa, a2_th);
        s.pl->prepare();
        return s;
    }

    FinalNormPlan& ensure_final_norm_plan(int mi) {
        auto& s = final_norm_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const uint32_t D = spec_.dim;
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &spec_.rms_eps, 4);
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "vt_fnorm_128" : "vt_fnorm_256");
        PlanBuilder pb(*s.pl);
        s.h_x = pb.alloc_addr_patch();
        s.h_norm_w = pb.alloc_addr_patch();
        s.h_h = pb.alloc_addr_patch();
        const DirectTpcTensor ts[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, D, M),
            tpc_tensor_1d(final_norm_addr(), DType::BF16, D),
            tpc_tensor_2d(sc_h_ali_, DType::BF16, D, M),
        };
        const AddrPatchHandle th[3] = {s.h_x, s.h_norm_w, s.h_h};
        pb.tpc(k_.rmsnorm, ts, std::span<const uint32_t>(&eps_u, 1), {M, 1u, 1u, 1u, 1u}, 0u, 24u,
               SobHandle{}, SobHandle{}, 0xa, th);
        s.pl->prepare();
        return s;
    }

    UnfoldPlan& ensure_unfold_plan() {
        auto& s = unfold_plan_;
        if (s.pl) return s;
        const uint32_t D = spec_.dim;
        const uint32_t UK = 9u * D;
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag("vt_unfold_3x3");
        PlanBuilder pb(*s.pl);
        s.h_vh = pb.alloc_srf_patch();
        s.h_vw = pb.alloc_srf_patch();
        s.h_lh = pb.alloc_srf_patch();
        s.h_lw = pb.alloc_srf_patch();
        s.h_lpad = pb.alloc_srf_patch();
        const DirectTpcTensor ts[2] = {
            tpc_tensor_2d(sc_h_ali_, DType::BF16, D, spec_.max_vit_tokens),
            tpc_tensor_2d(sc_merged_in_, DType::BF16, UK, spec_.max_llm_tokens),
        };
        const uint32_t srfs[5] = {3u, 3u, 1u, 1u, 64u};
        const SrfPatchHandle sh[5] = {s.h_vh, s.h_vw, s.h_lh, s.h_lw, s.h_lpad};
        pb.tpc(k_.vis_patch_unfold_3x3, ts, srfs, {spec_.max_llm_tokens, 1u, 1u, 1u, 1u}, 0u, 24u,
               SobHandle{}, SobHandle{}, 0xa, {}, sh);
        s.pl->prepare();
        return s;
    }

    AlignerPlan& ensure_aligner_plan(int ai) {
        auto& s = aligner_plan_[ai];
        if (s.pl) return s;
        const uint32_t M = (ai == 0) ? 64u : 256u;
        const uint32_t AH = spec_.aligner_hidden_dim;
        const uint32_t L = spec_.llm_dim;
        const auto& t1 = req_mme(ai == 0 ? "vt_ali1_64" : "vt_ali1_256");
        const auto& t2 = req_mme(ai == 0 ? "vt_ali2_64" : "vt_ali2_256");
        const uint64_t ab = ali_base_addr();
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(ai == 0 ? "vt_align_64" : "vt_align_256");
        PlanBuilder pb(*s.pl);
        s.h_in = pb.alloc_addr_patch();
        s.h_w1 = pb.alloc_addr_patch();
        s.h_b1 = pb.alloc_addr_patch();
        s.h_w2 = pb.alloc_addr_patch();
        s.h_b2 = pb.alloc_addr_patch();
        s.h_out = pb.alloc_addr_patch();
        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        const SobHandle s2 = pb.alloc_sob();
        pb.mme(t1, sc_merged_in_, ab + ali_w1_off_, sc_ad_h_, SobHandle{}, s0, {s.h_in, s.h_w1, {}, {}});
        const DirectTpcTensor gt[3] = {
            tpc_tensor_2d(sc_ad_h_, DType::BF16, AH, M),
            tpc_tensor_1d(ab + ali_b1_off_, DType::BF16, AH),
            tpc_tensor_2d(sc_ad_g_, DType::BF16, AH, M),
        };
        const AddrPatchHandle gth[3] = {{}, s.h_b1, {}};
        pb.tpc(k_.vis_bias_gelu_exact, gt, {}, {AH / 128u, M, 1u, 1u, 1u}, 1u, 24u, s0, s1, 0xa, gth);
        pb.mme(t2, sc_ad_g_, ab + ali_w2_off_, sc_ad_h_, s1, s2, {AddrPatchHandle{}, s.h_w2, AddrPatchHandle{}, AddrPatchHandle{}});
        const DirectTpcTensor bt[3] = {
            tpc_tensor_2d(sc_ad_h_, DType::BF16, L, M),
            tpc_tensor_1d(ab + ali_b2_off_, DType::BF16, L),
            tpc_tensor_2d(sc_proj_out_, DType::BF16, L, M),
        };
        const AddrPatchHandle bth[3] = {{}, s.h_b2, s.h_out};
        pb.tpc(k_.vis_bias_add, bt, {}, {L / 128u, M, 1u, 1u, 1u}, 1u, 24u, s2, SobHandle{}, 0xa, bth);
        s.pl->prepare();
        return s;
    }

    void run_one(DirectPlan& pl) {
        DirectPlan* arr[1] = {&pl};
        rt_.flush_patches(arr);
        rt_.run_chain(arr);
    }

    void pdma_stream_sync(uint64_t host_off, uint64_t dst_hbm, uint64_t bytes) {
        if (bytes == 0ull) return;
        constexpr uint64_t kMaxXferBytes = 1ull << 30;  // <= UINT32_MAX; scatter_sync splits <= 4 MiB descriptors
        std::vector<DirectRuntime::PdmaDevVaXfer> xfers;
        xfers.reserve(size_t((bytes + kMaxXferBytes - 1ull) / kMaxXferBytes));
        uint64_t src = host_slab_.dev_va + host_off;
        uint64_t dst = dst_hbm;
        uint64_t rem = bytes;
        while (rem > 0ull) {
            const uint32_t take = uint32_t(std::min<uint64_t>(rem, kMaxXferBytes));
            xfers.push_back({src, dst, take});
            src += take;
            dst += take;
            rem -= take;
        }
        // Uses wait_fence_own() internally so any caller-owned pending host_sob credits
        // (e.g., LLM deferred D2H) on the shared DirectRuntime are preserved intact.
        rt_.pdma_h2d_devva_scatter_sync(xfers);
    }

    uint32_t pdma_stream_layer_async(uint32_t next_li) {
        const uint64_t h_va = host_slab_.dev_va + layers_base_off_ + uint64_t(next_li) * loffs_.total;
        const uint64_t dst_hbm = sc_slot_[next_li & 1u];
        const DirectRuntime::PdmaDevVaXfer xfer{h_va, dst_hbm, uint32_t(loffs_.total)};
        return rt_.submit_pdma_h2d_devva_scatter(
            std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
    }

    void encode_chunk_hpu(const std::vector<const VisionPreprocessedImage*>& chunk,
                          std::vector<VisionEncodeOutput*>& chunk_outs) {
        const auto t0 = std::chrono::steady_clock::now();
        if (mode_ == VisionHpuMode::Stream) {
            std::string err;
            if (!validate_borrowed_scratch_view(borrowed_, arena_need_bytes_, err)) {
                throw std::runtime_error("vision_tower (Stream): " + err);
            }
        }
        // Quiesce any prior asynchronous fence63 work (e.g., LLM deferred commit_plan) before
        // touching borrowed_scratch or SRAM. drain_fence63_sync() uses wait_fence_own(1), so
        // any caller-owned pending host_sob credits on the shared DirectRuntime remain intact.
        if (rt_.chain_enabled()) {
            rt_.drain_fence63_sync();
        }
        const uint32_t D = spec_.dim;
        const uint32_t R = spec_.rope_dim;
        const uint32_t HD = spec_.head_dim;
        const uint32_t L = spec_.llm_dim;
        const uint32_t UK = 9u * D;
        const uint64_t kHeadPlaneBytes = uint64_t(spec_.max_vit_tokens) * HD * 2ull;

        struct FrameSpan {
            const VisionPreprocessedImage* prep = nullptr;
            uint32_t tok_off = 0;
            uint32_t n_vit = 0;
            uint32_t n_pad = 0;
            uint32_t M_t = 256u;
            int mi = 1;
            uint32_t n_tiles = 0;
            int bi = 0;
            uint32_t S_b = 128u;
        };
        std::vector<FrameSpan> frames;
        frames.reserve(chunk.size());
        uint32_t total_pad = 0u;
        for (const auto* p : chunk) {
            if (!p) throw std::runtime_error("vision_tower: null preprocessed image");
            FrameSpan fs;
            fs.prep = p;
            fs.tok_off = total_pad;
            fs.n_vit = uint32_t(std::max(0, p->n_vit));
            fs.n_pad = uint32_t(std::max(0, p->n_pad));
            std::string berr;
            if (!validate_vision_tower_frame_bounds(
                    fs.n_vit, fs.n_pad,
                    uint32_t(std::max(0, p->plan.n_llm_h)),
                    uint32_t(std::max(0, p->plan.n_llm_w)),
                    spec_.max_vit_tokens, spec_.max_llm_tokens, berr)) {
                throw std::runtime_error("vision_tower: " + berr);
            }
            if (uint64_t(total_pad) + uint64_t(fs.n_pad) > uint64_t(spec_.max_vit_tokens)) {
                throw std::runtime_error("vision_tower: packed chunk total_pad exceeds spec_.max_vit_tokens");
            }
            if (p->rope_dim != int(R)) {
                throw std::invalid_argument("vision_tower: preprocessed rope_dim mismatch");
            }
            fs.mi = (fs.n_pad == 128u) ? 0 : 1;
            fs.M_t = (fs.mi == 0) ? 128u : 256u;
            fs.n_tiles = fs.n_pad / fs.M_t;
            fs.bi = int(kNumBuckets - 1u);
            for (uint32_t i = 0; i < kNumBuckets; ++i) {
                if (fs.n_pad <= kAttnBuckets[i]) { fs.bi = int(i); break; }
            }
            fs.S_b = kAttnBuckets[fs.bi];
            frames.push_back(fs);
            total_pad += fs.n_pad;
        }

        double pdma_ms_acc = 0.0;
        // 1. Upload inputs (patches, cos, sin) contiguously into sc_patches_/sc_cos_/sc_sin_.
        for (const auto& fs : frames) {
            rt_.pdma_h2d_sync(fs.prep->patches_bf16.data(),
                              sc_patches_ + uint64_t(fs.tok_off) * spec_.patch_k_pad * 2ull,
                              size_t(fs.n_pad) * spec_.patch_k_pad * 2u);
            rt_.pdma_h2d_sync(fs.prep->cos_f32.data(),
                              sc_cos_ + uint64_t(fs.tok_off) * R * 4ull,
                              size_t(fs.n_pad) * R * 4u);
            rt_.pdma_h2d_sync(fs.prep->sin_f32.data(),
                              sc_sin_ + uint64_t(fs.tok_off) * R * 4ull,
                              size_t(fs.n_pad) * R * 4u);
        }

        // 2. Patch embed + bias (in Stream mode, stage patch_slab into slot[0] first).
        if (mode_ == VisionHpuMode::Stream) {
            const auto tp0 = std::chrono::steady_clock::now();
            pdma_stream_sync(0ull, sc_slot_[0], patch_slab_bytes_);
            pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        const uint64_t pw_a = patch_w_addr();
        const uint64_t pb_a = patch_b_addr();
        for (const auto& fs : frames) {
            auto& pp = ensure_patch_plan(fs.mi);
            patch_addr(*pp.pl, pp.h_patch_w, pw_a);
            patch_addr(*pp.pl, pp.h_patch_b, pb_a);
            for (uint32_t ti = 0; ti < fs.n_tiles; ++ti) {
                const uint32_t gt = fs.tok_off + ti * fs.M_t;
                patch_addr(*pp.pl, pp.h_patches, sc_patches_ + uint64_t(gt) * spec_.patch_k_pad * 2ull);
                patch_addr(*pp.pl, pp.h_h, sc_h_ + uint64_t(gt) * D * 2ull);
                patch_addr(*pp.pl, pp.h_x, sc_x_ + uint64_t(gt) * D * 2ull);
                run_one(*pp.pl);
            }
        }

        // Helper: zero tail rows [n_pad..S_b) of q/k/v_all via vis_qkv_bias_rope_hd64 (no NaN poisoning!).
        auto zero_tail_for_frame = [&](const FrameSpan& fs) {
            if (!needs_v_tail_zero(fs.n_pad, fs.S_b)) return;
            uint32_t cur_t = fs.n_pad;
            while (cur_t < fs.S_b) {
                const uint32_t rem = fs.S_b - cur_t;
                const int tz_mi = (rem >= 256u) ? 1 : 0;
                const uint32_t tz_m = (tz_mi == 0) ? 128u : 256u;
                auto& tz = ensure_tail_zero_plan(tz_mi);
                patch_srf(*tz.pl, tz.h_tbase, cur_t);
                patch_srf(*tz.pl, tz.h_valid_n, fs.n_vit);
                run_one(*tz.pl);
                cur_t += tz_m;
            }
        };

        // Pre-zero tail once for single-frame case so Layer 0..31 never touch stale bytes.
        if (frames.size() == 1u) {
            zero_tail_for_frame(frames[0]);
        }

        // 3. Stream Layer 0 into slot[0] synchronously before entering 32L loop.
        if (mode_ == VisionHpuMode::Stream) {
            const auto tp0 = std::chrono::steady_clock::now();
            pdma_stream_sync(layers_base_off_, sc_slot_[0], loffs_.total);
            pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            stream_pdma_layers_.fetch_add(1u, std::memory_order_relaxed);
        }

        // Flatten Layer op schedule: all pre -> (optional tailz) -> all attn -> all post per frame.
        enum class OpKind : uint8_t { Pre = 0, TailZ = 1, Attn = 2, Post = 3 };
        struct OpTask {
            OpKind kind;
            uint32_t fidx;
            uint32_t ti;
            uint32_t hg;
        };
        std::vector<OpTask> sched;
        sched.reserve(frames.size() * 32u);
        for (uint32_t fi = 0; fi < uint32_t(frames.size()); ++fi) {
            const auto& fs = frames[fi];
            for (uint32_t ti = 0; ti < fs.n_tiles; ++ti) sched.push_back({OpKind::Pre, fi, ti, 0u});
            if (frames.size() > 1u && needs_v_tail_zero(fs.n_pad, fs.S_b)) {
                sched.push_back({OpKind::TailZ, fi, 0u, 0u});
            }
            for (uint32_t ti = 0; ti < fs.n_tiles; ++ti) {
                sched.push_back({OpKind::Attn, fi, ti, 0u});
                sched.push_back({OpKind::Attn, fi, ti, 1u});
            }
            for (uint32_t ti = 0; ti < fs.n_tiles; ++ti) sched.push_back({OpKind::Post, fi, ti, 0u});
        }

        auto patch_task = [&](const OpTask& tk, uint64_t lbase, uint32_t s_pre, uint32_t s_att, uint32_t s_post) -> DirectPlan* {
            const auto& fs = frames[tk.fidx];
            if (tk.kind == OpKind::Pre) {
                auto& pr = ensure_pre_plan(fs.mi, s_pre);
                const uint32_t t_base = tk.ti * fs.M_t;
                const uint32_t gt = fs.tok_off + t_base;
                patch_addr(*pr.pl, pr.h_x, sc_x_ + uint64_t(gt) * D * 2ull);
                patch_addr(*pr.pl, pr.h_n1, lbase + loffs_.n1);
                patch_addr(*pr.pl, pr.h_wqkv, lbase + loffs_.wqkv);
                patch_addr(*pr.pl, pr.h_wqkv_b, lbase + loffs_.wqkv_b);
                patch_addr(*pr.pl, pr.h_cos, sc_cos_ + uint64_t(gt) * R * 4ull);
                patch_addr(*pr.pl, pr.h_sin, sc_sin_ + uint64_t(gt) * R * 4ull);
                patch_srf(*pr.pl, pr.h_tbase, t_base);
                patch_srf(*pr.pl, pr.h_valid_n, fs.n_vit);
                return pr.pl.get();
            }
            if (tk.kind == OpKind::Attn) {
                auto& at = ensure_attn_plan(fs.bi, s_att);
                const uint32_t t_base = tk.ti * fs.M_t;
                const uint64_t hp_off = uint64_t(tk.hg * kHeadBlk) * kHeadPlaneBytes;
                patch_srf(*at.pl, at.h_valid_n, fs.n_vit);
                patch_addr(*at.pl, at.h_q, sc_q_all_ + hp_off + uint64_t(t_base) * HD * 2ull);
                patch_addr(*at.pl, at.h_k, sc_k_all_ + hp_off);
                patch_addr(*at.pl, at.h_v, sc_v_all_ + hp_off);
                patch_addr(*at.pl, at.h_o, sc_o_all_ + hp_off + uint64_t(t_base) * HD * 2ull);
                return at.pl.get();
            }
            if (tk.kind == OpKind::Post) {
                auto& po = ensure_post_plan(fs.mi, s_post);
                const uint32_t t_base = tk.ti * fs.M_t;
                const uint32_t gt = fs.tok_off + t_base;
                const uint64_t x_off = uint64_t(gt) * D * 2ull;
                patch_addr(*po.pl, po.h_x_in, sc_x_ + x_off);
                patch_addr(*po.pl, po.h_wo, lbase + loffs_.wo);
                patch_addr(*po.pl, po.h_wo_b, lbase + loffs_.wo_b);
                patch_addr(*po.pl, po.h_n2, lbase + loffs_.n2);
                patch_addr(*po.pl, po.h_w1, lbase + loffs_.w1);
                patch_addr(*po.pl, po.h_w2, lbase + loffs_.w2);
                patch_addr(*po.pl, po.h_x_out, sc_x_ + x_off);
                patch_srf(*po.pl, po.h_tbase, t_base);
                return po.pl.get();
            }
            return nullptr;
        };

        for (uint32_t li = 0; li < spec_.num_layers; ++li) {
            const uint64_t lbase = layer_base_addr(li);
            const bool do_overlap = (mode_ == VisionHpuMode::Stream) && (li + 1u < spec_.num_layers) && rt_.chain_enabled();

            size_t si = 0;
            if (do_overlap) {
                // Collect initial prefix of non-TailZ ops (<= kMaxOvPlans) to run overlapped with PDMA(li+1).
                std::vector<DirectPlan*> ov_plans;
                ov_plans.reserve(kMaxOvPlans);
                uint32_t c_pre[2]{0, 0}, c_att[kNumBuckets]{}, c_post[2]{0, 0};
                while (si < sched.size() && ov_plans.size() < kMaxOvPlans) {
                    const auto& tk = sched[si];
                    if (tk.kind == OpKind::TailZ) break;
                    const auto& fs = frames[tk.fidx];
                    if (tk.kind == OpKind::Pre && c_pre[fs.mi] >= kMaxOvPre) break;
                    if (tk.kind == OpKind::Attn && c_att[fs.bi] >= kMaxOvAttn) break;
                    if (tk.kind == OpKind::Post && c_post[fs.mi] >= kMaxOvPost) break;
                    const uint32_t sp = (tk.kind == OpKind::Pre) ? c_pre[fs.mi]++ : 0u;
                    const uint32_t sa = (tk.kind == OpKind::Attn) ? c_att[fs.bi]++ : 0u;
                    const uint32_t so = (tk.kind == OpKind::Post) ? c_post[fs.mi]++ : 0u;
                    ov_plans.push_back(patch_task(tk, lbase, sp, sa, so));
                    ++si;
                }
                if (!ov_plans.empty()) {
                    // Flush all dirty ECB patches FIRST while pdma_tx is completely idle.
                    rt_.flush_patches(ov_plans);
                    const auto tp0 = std::chrono::steady_clock::now();
                    const uint32_t c_next = pdma_stream_layer_async(li + 1u);
                    // Credit-ownership-safe overlap on shared DirectRuntime:
                    // run_chain() overlaps ov_plans(li) with PDMA_TX(li + 1) while waiting
                    // non-destructively past ext_pending = P_external + c_next via
                    // wait_fence_with_ext_pending() (or wait_fence_own() for 1-plan chains),
                    // then consumes only ov_plans' own credits. Retiring exactly c_next
                    // afterwards leaves any external LLM deferred host_sob credits intact
                    // and guarantees Layer li + PDMA_TX(li + 1) both finished on silicon
                    // before Layer li + 1 enters SM2.
                    rt_.run_chain(ov_plans);
                    if (c_next > 0u) rt_.wait_host_credits(uint64_t(c_next));
                    pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                    stream_pdma_layers_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    const auto tp0 = std::chrono::steady_clock::now();
                    pdma_stream_sync(layers_base_off_ + uint64_t(li + 1u) * loffs_.total,
                                     sc_slot_[(li + 1u) & 1u], loffs_.total);
                    pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                    stream_pdma_layers_.fetch_add(1u, std::memory_order_relaxed);
                }
            } else if (mode_ == VisionHpuMode::Stream && li + 1u < spec_.num_layers) {
                const auto tp0 = std::chrono::steady_clock::now();
                pdma_stream_sync(layers_base_off_ + uint64_t(li + 1u) * loffs_.total,
                                 sc_slot_[(li + 1u) & 1u], loffs_.total);
                pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                stream_pdma_layers_.fetch_add(1u, std::memory_order_relaxed);
            }

            // Finish remaining ops for Layer li using slot 0 plans.
            for (; si < sched.size(); ++si) {
                const auto& tk = sched[si];
                if (tk.kind == OpKind::TailZ) {
                    zero_tail_for_frame(frames[tk.fidx]);
                    continue;
                }
                DirectPlan* pl = patch_task(tk, lbase, 0u, 0u, 0u);
                if (pl) run_one(*pl);
            }
        }

        // 4. Aligner stage: stream final_norm_w + aligner weights in Stream mode (reuses post-x arena!).
        if (mode_ == VisionHpuMode::Stream) {
            const auto tp0 = std::chrono::steady_clock::now();
            pdma_stream_sync(final_norm_w_off_, sc_final_norm_ali_, uint64_t(D) * 2ull);
            pdma_stream_sync(ali_base_off_, sc_ali_w_, ali_slab_bytes_);
            pdma_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }
        const uint64_t fnw_a = final_norm_addr();
        const uint64_t ab = ali_base_addr();
        std::vector<uint16_t> proj_bf16;
        for (size_t fi = 0; fi < frames.size(); ++fi) {
            const auto& fs = frames[fi];
            auto& fn = ensure_final_norm_plan(fs.mi);
            patch_addr(*fn.pl, fn.h_norm_w, fnw_a);
            for (uint32_t ti = 0; ti < fs.n_tiles; ++ti) {
                const uint32_t gt = fs.tok_off + ti * fs.M_t;
                patch_addr(*fn.pl, fn.h_x, sc_x_ + uint64_t(gt) * D * 2ull);
                patch_addr(*fn.pl, fn.h_h, sc_h_ali_ + uint64_t(ti * fs.M_t) * D * 2ull);
                run_one(*fn.pl);
            }

            const uint32_t n_llm = uint32_t(fs.prep->plan.n_llm_h * fs.prep->plan.n_llm_w);
            const int ai = (n_llm <= 64u) ? 0 : 1;
            const uint32_t M_llm = (ai == 0) ? 64u : 256u;
            const uint32_t n_llm_pad = compute_vision_llm_pad(n_llm);
            if (n_llm_pad > spec_.max_llm_tokens || fs.n_vit > spec_.max_vit_tokens) {
                throw std::runtime_error(
                    "vision_tower: aligner HBM arena guard tripped (n_llm_pad=" +
                    std::to_string(n_llm_pad) + ", max_llm_tokens=" +
                    std::to_string(spec_.max_llm_tokens) + ", n_vit=" +
                    std::to_string(fs.n_vit) + ", max_vit_tokens=" +
                    std::to_string(spec_.max_vit_tokens) + ")");
            }
            auto& uf = ensure_unfold_plan();
            patch_srf(*uf.pl, uf.h_vh, uint32_t(fs.prep->plan.n_vit_h));
            patch_srf(*uf.pl, uf.h_vw, uint32_t(fs.prep->plan.n_vit_w));
            patch_srf(*uf.pl, uf.h_lh, uint32_t(fs.prep->plan.n_llm_h));
            patch_srf(*uf.pl, uf.h_lw, uint32_t(fs.prep->plan.n_llm_w));
            patch_srf(*uf.pl, uf.h_lpad, n_llm_pad);
            run_one(*uf.pl);

            auto& al = ensure_aligner_plan(ai);
            patch_addr(*al.pl, al.h_w1, ab + ali_w1_off_);
            patch_addr(*al.pl, al.h_b1, ab + ali_b1_off_);
            patch_addr(*al.pl, al.h_w2, ab + ali_w2_off_);
            patch_addr(*al.pl, al.h_b2, ab + ali_b2_off_);
            for (uint32_t base = 0; base < n_llm_pad; base += M_llm) {
                patch_addr(*al.pl, al.h_in, sc_merged_in_ + uint64_t(base) * UK * 2ull);
                patch_addr(*al.pl, al.h_out, sc_proj_out_ + uint64_t(base) * L * 2ull);
                run_one(*al.pl);
            }

            proj_bf16.resize(size_t(n_llm) * L);
            rt_.pdma_d2h_sync(sc_proj_out_, proj_bf16.data(), proj_bf16.size() * 2u);
            assemble_span_sha(spec_, fs.prep->plan, proj_bf16,
                              delim_start_, delim_newline_, delim_end_, *chunk_outs[fi]);
        }

        const auto dt = std::chrono::steady_clock::now() - t0;
        const double total_ms = std::chrono::duration<double, std::milli>(dt).count();
        const uint64_t total_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(dt).count());
        const double per_frame_ms = total_ms / double(std::max<size_t>(1u, frames.size()));
        for (size_t fi = 0; fi < frames.size(); ++fi) {
            chunk_outs[fi]->hpu_ms = per_frame_ms;
            chunk_outs[fi]->cache_hit = false;
        }
        last_encode_ms_.store(total_ms, std::memory_order_relaxed);
        last_stream_pdma_ms_.store(pdma_ms_acc, std::memory_order_relaxed);
        total_encode_us_.fetch_add(total_us, std::memory_order_relaxed);
        encode_count_.fetch_add(uint64_t(frames.size()), std::memory_order_relaxed);
    }

    void encode_batch(const std::vector<VisionPreprocessedImage>& preps,
                      std::vector<VisionEncodeOutput>& outs) {
        outs.resize(preps.size());
        if (preps.empty()) return;
        batch_calls_.fetch_add(1u, std::memory_order_relaxed);
        size_t i = 0;
        while (i < preps.size()) {
            std::vector<const VisionPreprocessedImage*> ch;
            std::vector<VisionEncodeOutput*> ch_out;
            uint32_t sum_pad = 0u;
            while (i < preps.size()) {
                const uint32_t np = uint32_t(preps[i].n_pad);
                if (!ch.empty() && sum_pad + np > spec_.max_vit_tokens) break;
                ch.push_back(&preps[i]);
                ch_out.push_back(&outs[i]);
                sum_pad += np;
                ++i;
            }
            encode_chunk_hpu(ch, ch_out);
        }
    }
};

VisionTowerRunner::VisionTowerRunner(const Device& dev, const Stream& stream, DirectRuntime& rt,
                                     const VisionTowerSpec& spec,
                                     const std::string& bundle_path,
                                     VisionHpuMode requested_mode,
                                     BorrowedScratchView borrowed_scratch,
                                     const std::string& tpc_obj_dir)
    : impl_(std::make_unique<Impl>(dev, stream, rt, spec, bundle_path,
                                   requested_mode, borrowed_scratch, tpc_obj_dir)) {}

VisionTowerRunner::~VisionTowerRunner() = default;

void VisionTowerRunner::encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out) {
    std::vector<const VisionPreprocessedImage*> ch{&prep};
    std::vector<VisionEncodeOutput*> ch_out{&out};
    impl_->encode_chunk_hpu(ch, ch_out);
}

void VisionTowerRunner::encode_batch_preprocessed_hpu(const std::vector<VisionPreprocessedImage>& preps,
                                                      std::vector<VisionEncodeOutput>& outs) {
    impl_->encode_batch(preps, outs);
}

bool VisionTowerRunner::encode_image_bytes(const uint8_t* data, size_t len, int max_n_token,
                                           VisionEncodeOutput& out, std::string& err, int& out_http_status) {
    uint8_t sha[32]{};
    vision_sha256(data, len, sha);
    VisionDecodedImage dec;
    if (!decode_image_bytes(data, len, dec, err, out_http_status)) return false;
    VisionPreprocessedImage prep;
    const int eff_max = clamp_vision_max_tokens(max_n_token, impl_->spec_.max_llm_tokens);
    if (!preprocess_norm_centered_rgb(dec, sha, eff_max, prep, err, out_http_status,
                                      int(impl_->spec_.min_pixels), int(impl_->spec_.max_vit_tokens))) {
        return false;
    }
    encode_preprocessed_hpu(prep, out);
    return true;
}

VisionHpuMode VisionTowerRunner::active_mode() const noexcept { return impl_->mode_; }
const VisionTowerSpec& VisionTowerRunner::spec() const noexcept { return impl_->spec_; }
const std::array<uint8_t, 16>& VisionTowerRunner::bundle_sha256_prefix() const noexcept { return impl_->bundle_sha_prefix_; }
uint64_t VisionTowerRunner::weights_bytes() const noexcept { return impl_->w_buf_.size(); }
uint64_t VisionTowerRunner::scratch_bytes() const noexcept { return impl_->own_scratch_.size(); }
uint64_t VisionTowerRunner::borrowed_scratch_bytes() const noexcept {
    return (impl_->mode_ == VisionHpuMode::Stream) ? impl_->arena_need_bytes_ : 0ull;
}
uint64_t VisionTowerRunner::host_slab_bytes() const noexcept { return impl_->host_slab_.map_bytes; }
bool VisionTowerRunner::host_slab_is_hugepage() const noexcept {
    return impl_->host_slab_.dev_va != 0ull && is_hugepage_mapped(impl_->host_slab_.dev_va);
}
uint64_t VisionTowerRunner::encode_count() const noexcept { return impl_->encode_count_.load(std::memory_order_relaxed); }
uint64_t VisionTowerRunner::batch_calls() const noexcept { return impl_->batch_calls_.load(std::memory_order_relaxed); }
uint64_t VisionTowerRunner::stream_pdma_layers() const noexcept { return impl_->stream_pdma_layers_.load(std::memory_order_relaxed); }
double VisionTowerRunner::last_encode_ms() const noexcept { return impl_->last_encode_ms_.load(std::memory_order_relaxed); }
double VisionTowerRunner::last_stream_pdma_ms() const noexcept { return impl_->last_stream_pdma_ms_.load(std::memory_order_relaxed); }
uint64_t VisionTowerRunner::total_encode_us() const noexcept { return impl_->total_encode_us_.load(std::memory_order_relaxed); }

}  // namespace g2m
