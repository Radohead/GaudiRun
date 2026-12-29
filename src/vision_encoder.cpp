// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic Pixtral 30L Pure Direct-SCAL Vision Encoder (zero Synapse at runtime).
#include "g2m/vision_encoder.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/ops/kernel_cache.hpp"
#include "g2m/ops/standard_specs.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/runtime.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {
namespace {

constexpr uint64_t al256(uint64_t x) noexcept { return (x + 255ull) & ~255ull; }
constexpr uint64_t bump(uint64_t& cur, uint64_t bytes) noexcept {
    const uint64_t off = cur;
    cur += al256(bytes);
    return off;
}

constexpr uint32_t kMaxVit = HpuVisionEncoder::kMaxVitTokens;    // 4096
constexpr uint32_t kMaxLlm = HpuVisionEncoder::kMaxLlmTokens;    // 1024
constexpr uint32_t kDim = HpuVisionEncoder::kDim;                // 2048
constexpr uint32_t kHeads = HpuVisionEncoder::kHeads;            // 16
constexpr uint32_t kHeadDim = HpuVisionEncoder::kHeadDim;        // 128
constexpr uint32_t kInter = HpuVisionEncoder::kInterDim;         // 6144
constexpr uint32_t kLlmDim = HpuVisionEncoder::kLlmDim;          // 3072
constexpr uint32_t kPatchKRaw = 588u;
constexpr uint32_t kPatchKPad = 640u;
constexpr uint32_t kHeadBlk = 8u;                                 // 8 heads per attn plan
constexpr float kRmsEps = 1e-5f;
constexpr float kAttnScale = 0.08838834764831845f;                // 1 / sqrt(128)
constexpr uint32_t kAttnBuckets[6] = {128u, 256u, 512u, 1024u, 2048u, 4096u};

struct VisKernels {
    uint64_t rmsnorm = 0;
    uint64_t bf16_add = 0;
    uint64_t vis_qkv_rope = 0;
    uint64_t vis_softmax = 0;
    uint64_t vis_attn_out = 0;
    uint64_t vis_swiglu = 0;
    uint64_t vis_patch_merge = 0;
    uint64_t vis_gelu_tanh = 0;
};

struct VisLayerWeights {
    uint64_t n1 = 0;
    uint64_t wqkv = 0;  // [6144, 2048] (native interleaved wq, wk, wv)
    uint64_t wo = 0;    // [2048, 2048]
    uint64_t n2 = 0;
    uint64_t w13 = 0;   // [12288, 2048]
    uint64_t w2 = 0;    // [2048, 6144]
};

struct VisPatchPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_patches, h_x;
};

struct VisPreAttnPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x, h_n1, h_wqkv, h_cos, h_sin;
    SrfPatchHandle h_tbase;
};

struct VisAttnPlan {
    std::unique_ptr<DirectPlan> pl;
    // Wave V2.1b: one 3D batched (B = kHeadBlk = 8 heads) handle each for Q/K/V/O.
    AddrPatchHandle h_q{}, h_k{}, h_v{}, h_o{};
    SrfPatchHandle h_valid_n[kHeadBlk];
};

struct VisPostAttnFfnPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x_in, h_wo, h_n2, h_w13, h_w2, h_x_out;
    SrfPatchHandle h_tbase;
};

struct VisPreProjNormPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_x, h_h;
};

struct VisPatchMergePlan {
    std::unique_ptr<DirectPlan> pl;
    SrfPatchHandle h_llh, h_llw, h_llpad;
};

struct VisAdapterPlan {
    std::unique_ptr<DirectPlan> pl;
    AddrPatchHandle h_min, h_pout;
};

struct VisCacheKey {
    std::array<uint8_t, 32> sha{};
    int max_n_token = 1024;
    bool operator==(const VisCacheKey& o) const noexcept {
        return max_n_token == o.max_n_token && sha == o.sha;
    }
};

struct VisCacheKeyHash {
    size_t operator()(const VisCacheKey& k) const noexcept {
        uint64_t h = 0;
        std::memcpy(&h, k.sha.data(), sizeof(h));
        return size_t(h ^ (uint64_t(uint32_t(k.max_n_token)) * 0x9e3779b97f4a7c15ull));
    }
};


struct VisMmeSpec {
    const char* name;
    uint32_t batch, M, K, N;
    DType dtype_in, dtype_out;
    bool trans_a, trans_b;
    uint8_t fp8_bias_a, fp8_bias_b;
    int64_t stride_a = 0, stride_b = 0, stride_c = 0;
};

constexpr VisMmeSpec kVisMmeBase[28] = {
    {"m5_vis_patch_128", 1, 128, 640, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_patch_256", 1, 256, 640, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_qkv_128", 1, 128, 2048, 6144, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_qkv_256", 1, 256, 2048, 6144, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_wo_128", 1, 128, 2048, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_wo_256", 1, 256, 2048, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_w13_128", 1, 128, 2048, 12288, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_w13_256", 1, 256, 2048, 12288, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_w2_128", 1, 128, 6144, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_w2_256", 1, 256, 6144, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_merge_64", 1, 64, 8192, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_merge_256", 1, 256, 8192, 2048, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_adin_64", 1, 64, 2048, 3072, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_adin_256", 1, 256, 2048, 3072, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_adout_64", 1, 64, 3072, 3072, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_adout_256", 1, 256, 3072, 3072, DType::BF16, DType::BF16, false, true, 7, 7},
    {"m5_vis_qk_128_128", 1, 128, 128, 128, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_128_128", 1, 128, 128, 128, DType::BF16, DType::BF16, false, false, 7, 7},
    {"m5_vis_qk_256_256", 1, 256, 128, 256, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_256_256", 1, 256, 256, 128, DType::BF16, DType::BF16, false, false, 7, 7},
    {"m5_vis_qk_256_512", 1, 256, 128, 512, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_256_512", 1, 256, 512, 128, DType::BF16, DType::BF16, false, false, 7, 7},
    {"m5_vis_qk_256_1024", 1, 256, 128, 1024, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_256_1024", 1, 256, 1024, 128, DType::BF16, DType::BF16, false, false, 7, 7},
    {"m5_vis_qk_256_2048", 1, 256, 128, 2048, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_256_2048", 1, 256, 2048, 128, DType::BF16, DType::BF16, false, false, 7, 7},
    {"m5_vis_qk_256_4096", 1, 256, 128, 4096, DType::BF16, DType::F32, false, true, 7, 7},
    {"m5_vis_pv_256_4096", 1, 256, 4096, 128, DType::BF16, DType::BF16, false, false, 7, 7},
};

constexpr VisMmeSpec kVisMmeBatched[12] = {
    {"m5_vis_qk_b8_128_128", 8, 128, 128, 128, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 16384},
    {"m5_vis_pv_b8_128_128", 8, 128, 128, 128, DType::BF16, DType::BF16, false, false, 7, 7, 16384, 524288, 524288},
    {"m5_vis_qk_b8_256_256", 8, 256, 128, 256, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 65536},
    {"m5_vis_pv_b8_256_256", 8, 256, 256, 128, DType::BF16, DType::BF16, false, false, 7, 7, 65536, 524288, 524288},
    {"m5_vis_qk_b8_256_512", 8, 256, 128, 512, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 131072},
    {"m5_vis_pv_b8_256_512", 8, 256, 512, 128, DType::BF16, DType::BF16, false, false, 7, 7, 131072, 524288, 524288},
    {"m5_vis_qk_b8_256_1024", 8, 256, 128, 1024, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 262144},
    {"m5_vis_pv_b8_256_1024", 8, 256, 1024, 128, DType::BF16, DType::BF16, false, false, 7, 7, 262144, 524288, 524288},
    {"m5_vis_qk_b8_256_2048", 8, 256, 128, 2048, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 524288},
    {"m5_vis_pv_b8_256_2048", 8, 256, 2048, 128, DType::BF16, DType::BF16, false, false, 7, 7, 524288, 524288, 524288},
    {"m5_vis_qk_b8_256_4096", 8, 256, 128, 4096, DType::BF16, DType::F32, false, true, 7, 7, 524288, 524288, 1048576},
    {"m5_vis_pv_b8_256_4096", 8, 256, 4096, 128, DType::BF16, DType::BF16, false, false, 7, 7, 1048576, 524288, 524288},
};

void synthesize_vision_mme_templates(std::unordered_map<std::string, MmeTemplate>& out) {
    auto emit = [&](const VisMmeSpec& s) {
        GemmParams gp;
        gp.M = s.M; gp.N = s.N; gp.K = s.K;
        gp.dtype_in = s.dtype_in; gp.dtype_out = s.dtype_out;
        gp.trans_a = s.trans_a; gp.trans_b = s.trans_b;
        gp.batch = s.batch;
        gp.fp8_bias_a = s.fp8_bias_a; gp.fp8_bias_b = s.fp8_bias_b; gp.fp8_bias_out = 7;
        gp.geometry = MmeGeometry::Auto;
        gp.name = s.name;
        gp.stride_a = s.stride_a; gp.stride_b = s.stride_b; gp.stride_c = s.stride_c;
        out.emplace(std::string(s.name), MmeTemplate::synthesize(gp));
    };
    for (const auto& s : kVisMmeBase) emit(s);
    for (const auto& s : kVisMmeBatched) emit(s);
}

}  // namespace

struct HpuVisionEncoder::Impl {
    Device& dev_;
    Stream& stream_;
    DirectRuntime& rt_;
    ops::VliwKernelCache vliw_cache_{rt_};
    size_t lru_cap_bytes_ = 256ull << 20;

    VisKernels k_{};
    std::unordered_map<std::string, MmeTemplate> mme_;

    DeviceBuffer w_buf_;
    DeviceBuffer scratch_buf_;
    uint64_t patch_conv_w_ = 0;
    uint64_t ln_pre_w_ = 0;
    VisLayerWeights layers_[kNumLayers]{};
    uint64_t pre_proj_norm_w_ = 0;
    uint64_t merging_w_ = 0;
    uint64_t adapter_w_in_ = 0;
    uint64_t adapter_w_out_ = 0;
    std::vector<uint16_t> embed_break_bf16_;
    std::vector<uint16_t> embed_end_bf16_;

    // Scratch addresses (256B-aligned, strictly non-aliasing)
    uint64_t sc_patches_ = 0;     // [4096, 640] BF16
    uint64_t sc_cos_ = 0;         // [4096, 64] F32
    uint64_t sc_sin_ = 0;         // [4096, 64] F32
    uint64_t sc_x_ = 0;           // [4096, 2048] BF16
    uint64_t sc_h_ = 0;           // [4096, 2048] BF16
    uint64_t sc_o_flat_ = 0;      // [4096, 2048] BF16
    uint64_t sc_qkv_ = 0;         // [256, 6144] BF16
    uint64_t sc_q_all_ = 0;       // [16, 4096, 128] BF16
    uint64_t sc_k_all_ = 0;       // [16, 4096, 128] BF16
    uint64_t sc_v_all_ = 0;       // [16, 4096, 128] BF16
    uint64_t sc_v_off_ = 0;       // offset of sc_v_all_ inside scratch_buf_
    uint64_t sc_v_bytes_ = 0;     // byte size of sc_v_all_ ([16, 4096, 128] BF16)
    uint64_t sc_o_all_ = 0;       // [16, 4096, 128] BF16
    uint64_t sc_scores_f32_ = 0;  // [8, 256, 4096] F32
    uint64_t sc_probs_bf16_ = 0;  // [8, 256, 4096] BF16
    uint64_t sc_gu_ = 0;          // [256, 12288] BF16
    uint64_t sc_sw_ = 0;          // [256, 6144] BF16
    uint64_t sc_merged_in_ = 0;   // [1024, 8192] BF16
    uint64_t sc_merged_out_ = 0;  // [256, 2048] BF16
    uint64_t sc_ad_in_ = 0;       // [256, 3072] BF16
    uint64_t sc_ad_gelu_ = 0;     // [256, 3072] BF16
    uint64_t sc_proj_out_ = 0;    // [1024, 3072] BF16

    // Lazy shared DirectPlan sets (1 reusable plan per op/bucket across all 30 layers)
    VisPatchPlan patch_plan_[2]{};
    VisPreAttnPlan pre_attn_plan_[2]{};
    VisAttnPlan attn_plan_[6]{};
    VisPostAttnFfnPlan post_attn_ffn_plan_[2]{};
    VisPreProjNormPlan pre_proj_norm_plan_[2]{};
    VisPatchMergePlan patch_merge_plan_{};
    VisAdapterPlan adapter_plan_[2]{};

    std::atomic<uint64_t> encode_count_{0};
    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> cache_misses_{0};
    std::atomic<double> last_encode_ms_{0.0};

    // Thread-safe host SHA-256 LRU cache
    std::mutex cache_mu_;
    size_t cache_bytes_ = 0;
    std::list<std::pair<VisCacheKey, VisionEncodeOutput>> cache_lru_;
    std::unordered_map<VisCacheKey, std::list<std::pair<VisCacheKey, VisionEncodeOutput>>::iterator, VisCacheKeyHash> cache_map_;

    Impl(Device& dev, Stream& stream, DirectRuntime& rt,
         const std::string& bundle_path,
         const std::string& mme_desc_dir,
         const std::string& tpc_obj_dir,
         size_t lru_cache_bytes)
        : dev_(dev), stream_(stream), rt_(rt), lru_cap_bytes_(lru_cache_bytes) {
        load_tpc_and_mme(tpc_obj_dir, mme_desc_dir);
        load_weights_g2mv(bundle_path);
        alloc_scratch();
    }

    const MmeTemplate& req_mme(const std::string& name) const {
        auto it = mme_.find(name);
        if (it == mme_.end()) {
            throw std::runtime_error("g2m_vision: missing MME template '" + name + "'");
        }
        return it->second;
    }

    void load_tpc_and_mme(const std::string& tpc_obj_dir, const std::string& mme_desc_dir) {
        const std::string tdir = g2m::resolve_tpc_obj_dir(tpc_obj_dir, "m5_vis_qkv_rope_gaudi2.o");
        auto ld = [&](const char* name) -> uint64_t {
            return rt_.load_tpc_elf(tdir + "/" + name + ".o");
        };
        k_.rmsnorm = vliw_cache_.compile_or_get(ops::make_bf16_rmsnorm_spec());
        k_.bf16_add = ld("m5_bf16_add_gaudi2");
        k_.vis_qkv_rope = ld("m5_vis_qkv_rope_gaudi2");
        k_.vis_softmax = ld("m5_vis_softmax_gaudi2");
        k_.vis_attn_out = ld("m5_vis_attn_out_gaudi2");
        k_.vis_swiglu = ld("m5_vis_swiglu_gaudi2");
        k_.vis_patch_merge = ld("m5_vis_patch_merge_gaudi2");
        k_.vis_gelu_tanh = ld("m5_vis_gelu_tanh_gaudi2");

        // Wave V2.1: synthesize all 28 manifest Pixtral-30L vision MME templates natively
        // (ICD-V2-1). Wave V2.1b adds 12 batched (B=8 heads) attention QK/PV templates = 40.
        // mme_desc_dir is retained only for API compatibility and is no longer read.
        (void)mme_desc_dir;
        synthesize_vision_mme_templates(mme_);
    }

    void load_weights_g2mv(const std::string& bundle_path) {
        std::ifstream f(bundle_path, std::ios::binary);
        if (!f) throw std::runtime_error("g2m_vision: cannot open bundle '" + bundle_path + "'");
        f.seekg(0, std::ios::end);
        const std::streamoff fsz_off = f.tellg();
        if (fsz_off < 16) {
            throw std::runtime_error("g2m_vision: truncated bundle '" + bundle_path + "'");
        }
        const uint64_t file_size = uint64_t(fsz_off);
        f.seekg(0, std::ios::beg);
        char magic[8]{};
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "G2MV0001", 8) != 0) {
            throw std::runtime_error("g2m_vision: invalid G2MV0001 magic in '" + bundle_path + "'");
        }
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20) || hlen > file_size - 16ull) {
            throw std::runtime_error("g2m_vision: invalid header length");
        }
        std::string hjson(hlen, '\0');
        f.read(hjson.data(), std::streamsize(hlen));
        if (!f) throw std::runtime_error("g2m_vision: truncated header JSON");
        const auto hdr = nlohmann::json::parse(hjson);
        if (!hdr.is_object() || !hdr.contains("tensors") || !hdr["tensors"].is_object()) {
            throw std::runtime_error("g2m_vision: missing 'tensors' object in header");
        }
        const auto& tmap = hdr.at("tensors");
        const uint64_t data_base = 16ull + hlen;

        auto read_tensor = [&](const std::string& name, size_t expected_elems, std::vector<uint16_t>& dst) {
            if (!tmap.contains(name) || !tmap[name].is_object()) {
                throw std::runtime_error("g2m_vision: missing tensor '" + name + "'");
            }
            const auto& info = tmap.at(name);
            if (!info.contains("dtype") || !info["dtype"].is_string() ||
                info["dtype"].get<std::string>() != "BF16") {
                throw std::runtime_error("g2m_vision: tensor '" + name + "' must have dtype BF16");
            }
            if (!info.contains("data_offsets") || !info["data_offsets"].is_array() ||
                info["data_offsets"].size() != 2u ||
                !info["data_offsets"][0].is_number_unsigned() ||
                !info["data_offsets"][1].is_number_unsigned()) {
                throw std::runtime_error("g2m_vision: invalid data_offsets for '" + name + "'");
            }
            const uint64_t lo = info["data_offsets"][0].get<uint64_t>();
            const uint64_t hi = info["data_offsets"][1].get<uint64_t>();
            if (hi < lo || lo > file_size - data_base || hi > file_size - data_base) {
                throw std::runtime_error("g2m_vision: out-of-bounds data_offsets for '" + name + "'");
            }
            const uint64_t nb = hi - lo;
            const uint64_t expected_bytes = uint64_t(expected_elems) * 2ull;
            if ((nb & 1ull) != 0 || nb != expected_bytes) {
                throw std::runtime_error("g2m_vision: unexpected byte size for '" + name + "' (got " +
                                         std::to_string(nb) + ", expected " + std::to_string(expected_bytes) + ")");
            }
            dst.resize(expected_elems);
            f.seekg(std::streamoff(data_base + lo));
            f.read(reinterpret_cast<char*>(dst.data()), std::streamsize(nb));
            if (!f) throw std::runtime_error("g2m_vision: failed reading tensor " + name);
        };

        // Plan single 256B-aligned weight buffer layout.
        uint64_t off = 0;
        const uint64_t o_patch = bump(off, uint64_t(kDim) * kPatchKPad * 2ull);
        const uint64_t o_lnpre = bump(off, uint64_t(kDim) * 2ull);
        uint64_t o_l_n1[kNumLayers], o_l_wqkv[kNumLayers], o_l_wo[kNumLayers];
        uint64_t o_l_n2[kNumLayers], o_l_w13[kNumLayers], o_l_w2[kNumLayers];
        for (uint32_t i = 0; i < kNumLayers; ++i) {
            o_l_n1[i] = bump(off, uint64_t(kDim) * 2ull);
            o_l_wqkv[i] = bump(off, uint64_t(3u * kDim) * kDim * 2ull);
            o_l_wo[i] = bump(off, uint64_t(kDim) * kDim * 2ull);
            o_l_n2[i] = bump(off, uint64_t(kDim) * 2ull);
            o_l_w13[i] = bump(off, uint64_t(2u * kInter) * kDim * 2ull);
            o_l_w2[i] = bump(off, uint64_t(kDim) * kInter * 2ull);
        }
        const uint64_t o_preproj = bump(off, uint64_t(kDim) * 2ull);
        const uint64_t o_merge = bump(off, uint64_t(kDim) * (4u * kDim) * 2ull);
        const uint64_t o_adin = bump(off, uint64_t(kLlmDim) * kDim * 2ull);
        const uint64_t o_adout = bump(off, uint64_t(kLlmDim) * kLlmDim * 2ull);

        const auto t0 = std::chrono::steady_clock::now();
        w_buf_ = DeviceBuffer(dev_, off);
        constexpr size_t kChunkBytes = 32ull << 20;
        HostBuffer stage(dev_, kChunkBytes);

        auto upload_bytes = [&](uint64_t dev_off, const void* src, size_t nbytes) {
            const uint8_t* p = static_cast<const uint8_t*>(src);
            size_t done = 0;
            while (done < nbytes) {
                const size_t n = std::min(kChunkBytes, nbytes - done);
                std::memcpy(stage.data(), p + done, n);
                stream_.upload(stage, 0, w_buf_, dev_off + done, n);
                stream_.synchronize();
                done += n;
            }
        };

        std::vector<uint16_t> tmp, tmp2, tmp3, fused;
        // patch_conv.weight [2048, 3, 14, 14] -> zero-pad K=588 to K=640
        read_tensor("vision_encoder.patch_conv.weight", size_t(kDim) * kPatchKRaw, tmp);
        fused.assign(size_t(kDim) * kPatchKPad, 0u);
        for (uint32_t r = 0; r < kDim; ++r) {
            std::memcpy(fused.data() + size_t(r) * kPatchKPad,
                        tmp.data() + size_t(r) * kPatchKRaw,
                        kPatchKRaw * sizeof(uint16_t));
        }
        upload_bytes(o_patch, fused.data(), fused.size() * sizeof(uint16_t));

        read_tensor("vision_encoder.ln_pre.weight", size_t(kDim), tmp);
        upload_bytes(o_lnpre, tmp.data(), tmp.size() * sizeof(uint16_t));

        for (uint32_t i = 0; i < kNumLayers; ++i) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(i);
            read_tensor(p + ".attention_norm.weight", size_t(kDim), tmp);
            upload_bytes(o_l_n1[i], tmp.data(), tmp.size() * sizeof(uint16_t));

            // Fuse [wq, wk, wv] WITHOUT RoPE permutation (matches m5_vis_qkv_rope_gaudi2!).
            read_tensor(p + ".attention.wq.weight", size_t(kDim) * kDim, tmp);
            read_tensor(p + ".attention.wk.weight", size_t(kDim) * kDim, tmp2);
            read_tensor(p + ".attention.wv.weight", size_t(kDim) * kDim, tmp3);
            fused.resize(tmp.size() + tmp2.size() + tmp3.size());
            std::memcpy(fused.data(), tmp.data(), tmp.size() * 2);
            std::memcpy(fused.data() + tmp.size(), tmp2.data(), tmp2.size() * 2);
            std::memcpy(fused.data() + tmp.size() + tmp2.size(), tmp3.data(), tmp3.size() * 2);
            upload_bytes(o_l_wqkv[i], fused.data(), fused.size() * 2);

            read_tensor(p + ".attention.wo.weight", size_t(kDim) * kDim, tmp);
            upload_bytes(o_l_wo[i], tmp.data(), tmp.size() * 2);

            read_tensor(p + ".ffn_norm.weight", size_t(kDim), tmp);
            upload_bytes(o_l_n2[i], tmp.data(), tmp.size() * 2);

            read_tensor(p + ".feed_forward.w1.weight", size_t(kInter) * kDim, tmp);
            read_tensor(p + ".feed_forward.w3.weight", size_t(kInter) * kDim, tmp2);
            fused.resize(tmp.size() + tmp2.size());
            std::memcpy(fused.data(), tmp.data(), tmp.size() * 2);
            std::memcpy(fused.data() + tmp.size(), tmp2.data(), tmp2.size() * 2);
            upload_bytes(o_l_w13[i], fused.data(), fused.size() * 2);

            read_tensor(p + ".feed_forward.w2.weight", size_t(kDim) * kInter, tmp);
            upload_bytes(o_l_w2[i], tmp.data(), tmp.size() * 2);
        }

        read_tensor("pre_mm_projector_norm.weight", size_t(kDim), tmp);
        upload_bytes(o_preproj, tmp.data(), tmp.size() * 2);

        // Permute merging_layer.weight columns ONCE from [C=2048, kh=2, kw=2] -> [4, C=2048].
        read_tensor("patch_merger.merging_layer.weight", size_t(kDim) * (4u * kDim), tmp);
        fused.resize(tmp.size());
        for (uint32_t r = 0; r < kDim; ++r) {
            const uint16_t* srow = tmp.data() + size_t(r) * (4u * kDim);
            uint16_t* drow = fused.data() + size_t(r) * (4u * kDim);
            for (uint32_t c = 0; c < kDim; ++c) {
                drow[0u * kDim + c] = srow[c * 4u + 0u];
                drow[1u * kDim + c] = srow[c * 4u + 1u];
                drow[2u * kDim + c] = srow[c * 4u + 2u];
                drow[3u * kDim + c] = srow[c * 4u + 3u];
            }
        }
        upload_bytes(o_merge, fused.data(), fused.size() * 2);

        read_tensor("vision_language_adapter.w_in.weight", size_t(kLlmDim) * kDim, tmp);
        upload_bytes(o_adin, tmp.data(), tmp.size() * 2);

        read_tensor("vision_language_adapter.w_out.weight", size_t(kLlmDim) * kLlmDim, tmp);
        upload_bytes(o_adout, tmp.data(), tmp.size() * 2);

        // Delimiters stay on CPU in exact BF16.
        read_tensor("embed_image_break", size_t(kLlmDim), embed_break_bf16_);
        read_tensor("embed_image_end", size_t(kLlmDim), embed_end_bf16_);

        const uint64_t base = w_buf_.address();
        patch_conv_w_ = base + o_patch;
        ln_pre_w_ = base + o_lnpre;
        for (uint32_t i = 0; i < kNumLayers; ++i) {
            layers_[i].n1 = base + o_l_n1[i];
            layers_[i].wqkv = base + o_l_wqkv[i];
            layers_[i].wo = base + o_l_wo[i];
            layers_[i].n2 = base + o_l_n2[i];
            layers_[i].w13 = base + o_l_w13[i];
            layers_[i].w2 = base + o_l_w2[i];
        }
        pre_proj_norm_w_ = base + o_preproj;
        merging_w_ = base + o_merge;
        adapter_w_in_ = base + o_adin;
        adapter_w_out_ = base + o_adout;

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[g2m_vision] loaded G2MV0001 (30L Pixtral, Option A Direct-SCAL): %.2f MiB in %.2fs\n",
                     double(w_buf_.size()) / double(1ull << 20), sec);
    }

    void alloc_scratch() {
        uint64_t cur = 0;
        const uint64_t o_patches = bump(cur, uint64_t(kMaxVit) * kPatchKPad * 2ull);
        const uint64_t o_cos = bump(cur, uint64_t(kMaxVit) * 64u * 4ull);
        const uint64_t o_sin = bump(cur, uint64_t(kMaxVit) * 64u * 4ull);
        const uint64_t o_x = bump(cur, uint64_t(kMaxVit) * kDim * 2ull);
        const uint64_t o_h = bump(cur, uint64_t(kMaxVit) * kDim * 2ull);
        const uint64_t o_oflat = bump(cur, uint64_t(kMaxVit) * kDim * 2ull);
        const uint64_t o_qkv = bump(cur, 256ull * (3u * kDim) * 2ull);
        const uint64_t o_q = bump(cur, uint64_t(kHeads) * kMaxVit * kHeadDim * 2ull);
        const uint64_t o_k = bump(cur, uint64_t(kHeads) * kMaxVit * kHeadDim * 2ull);
        const uint64_t o_v = bump(cur, uint64_t(kHeads) * kMaxVit * kHeadDim * 2ull);
        const uint64_t o_o = bump(cur, uint64_t(kHeads) * kMaxVit * kHeadDim * 2ull);
        const uint64_t o_sc = bump(cur, uint64_t(kHeadBlk) * 256ull * kMaxVit * 4ull);
        const uint64_t o_pr = bump(cur, uint64_t(kHeadBlk) * 256ull * kMaxVit * 2ull);
        const uint64_t o_gu = bump(cur, 256ull * (2u * kInter) * 2ull);
        const uint64_t o_sw = bump(cur, 256ull * kInter * 2ull);
        const uint64_t o_min = bump(cur, uint64_t(kMaxLlm) * (4u * kDim) * 2ull);
        const uint64_t o_mout = bump(cur, 256ull * kDim * 2ull);
        const uint64_t o_adin = bump(cur, 256ull * kLlmDim * 2ull);
        const uint64_t o_adg = bump(cur, 256ull * kLlmDim * 2ull);
        const uint64_t o_pout = bump(cur, uint64_t(kMaxLlm) * kLlmDim * 2ull);

        scratch_buf_ = DeviceBuffer(dev_, cur);
        // Zero-initialize entire vision scratch buffer upfront so uninitialized HBM NaNs
        // in [n_pad..S_b-1] of sc_v_all_ can never poison MME PV (0.0 * NaN = NaN).
        stream_.zero(scratch_buf_, 0u, cur);
        stream_.synchronize();
        const uint64_t b = scratch_buf_.address();
        sc_patches_ = b + o_patches;
        sc_cos_ = b + o_cos;
        sc_sin_ = b + o_sin;
        sc_x_ = b + o_x;
        sc_h_ = b + o_h;
        sc_o_flat_ = b + o_oflat;
        sc_qkv_ = b + o_qkv;
        sc_q_all_ = b + o_q;
        sc_k_all_ = b + o_k;
        sc_v_all_ = b + o_v;
        sc_v_off_ = o_v;
        sc_v_bytes_ = uint64_t(kHeads) * kMaxVit * kHeadDim * 2ull;
        sc_o_all_ = b + o_o;
        sc_scores_f32_ = b + o_sc;
        sc_probs_bf16_ = b + o_pr;
        sc_gu_ = b + o_gu;
        sc_sw_ = b + o_sw;
        sc_merged_in_ = b + o_min;
        sc_merged_out_ = b + o_mout;
        sc_ad_in_ = b + o_adin;
        sc_ad_gelu_ = b + o_adg;
        sc_proj_out_ = b + o_pout;
    }

    VisPatchPlan& ensure_patch_plan(int mi) {
        auto& s = patch_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const auto& tmpl = req_mme(mi == 0 ? "m5_vis_patch_128" : "m5_vis_patch_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "m5_vis_patch_128" : "m5_vis_patch_256");
        PlanBuilder pb(*s.pl);
        s.h_patches = pb.alloc_addr_patch();
        s.h_x = pb.alloc_addr_patch();
        const SobHandle s0 = pb.alloc_sob();
        pb.mme(tmpl, sc_patches_, patch_conv_w_, sc_h_, SobHandle{}, s0, {s.h_patches, {}, {}, {}});
        const DirectTpcTensor nt[3] = {
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
            tpc_tensor_1d(ln_pre_w_, DType::BF16, kDim),
            tpc_tensor_2d(sc_x_, DType::BF16, kDim, M),
        };
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &kRmsEps, 4);
        const uint32_t srfs[1] = {eps_u};
        const AddrPatchHandle th[3] = {AddrPatchHandle{}, AddrPatchHandle{}, s.h_x};
        pb.tpc(k_.rmsnorm, nt, srfs, {M, 1, 1, 1, 1}, 0u, 24u, s0, SobHandle{}, 0xa, th);
        s.pl->prepare();
        return s;
    }

    VisPreAttnPlan& ensure_pre_attn_plan(int mi) {
        auto& s = pre_attn_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const auto& tmpl = req_mme(mi == 0 ? "m5_vis_qkv_128" : "m5_vis_qkv_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "m5_vis_pre_128" : "m5_vis_pre_256");
        PlanBuilder pb(*s.pl);
        s.h_x = pb.alloc_addr_patch();
        s.h_n1 = pb.alloc_addr_patch();
        s.h_wqkv = pb.alloc_addr_patch();
        s.h_cos = pb.alloc_addr_patch();
        s.h_sin = pb.alloc_addr_patch();
        s.h_tbase = pb.alloc_srf_patch();
        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &kRmsEps, 4);
        const DirectTpcTensor nt[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, kDim, M),
            tpc_tensor_1d(layers_[0].n1, DType::BF16, kDim),
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
        };
        const uint32_t nsrfs[1] = {eps_u};
        const AddrPatchHandle nth[3] = {s.h_x, s.h_n1, AddrPatchHandle{}};
        pb.tpc(k_.rmsnorm, nt, nsrfs, {M, 1, 1, 1, 1}, 0u, 24u, SobHandle{}, s0, 0xa, nth);
        pb.mme(tmpl, sc_h_, layers_[0].wqkv, sc_qkv_, s0, s1, {AddrPatchHandle{}, s.h_wqkv, AddrPatchHandle{}, AddrPatchHandle{}});
        const DirectTpcTensor rt_ts[6] = {
            tpc_tensor_2d(sc_qkv_, DType::BF16, 3u * kDim, M),
            tpc_tensor_2d(sc_cos_, DType::F32, 64u, M),
            tpc_tensor_2d(sc_sin_, DType::F32, 64u, M),
            tpc_tensor_3d(sc_q_all_, DType::BF16, kHeadDim, kMaxVit, kHeads),
            tpc_tensor_3d(sc_k_all_, DType::BF16, kHeadDim, kMaxVit, kHeads),
            tpc_tensor_3d(sc_v_all_, DType::BF16, kHeadDim, kMaxVit, kHeads),
        };
        const uint32_t rsrfs[1] = {0u};
        const AddrPatchHandle rth[6] = {AddrPatchHandle{}, s.h_cos, s.h_sin, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        const SrfPatchHandle rsh[1] = {s.h_tbase};
        pb.tpc(k_.vis_qkv_rope, rt_ts, rsrfs, {kHeads, M, 1, 1, 1}, 1u, 24u, s1, SobHandle{}, 0xa, rth, rsh);
        s.pl->prepare();
        return s;
    }

    VisAttnPlan& ensure_attn_plan(int bi) {
        auto& s = attn_plan_[bi];
        if (s.pl) return s;
        const uint32_t S_b = kAttnBuckets[bi];
        const uint32_t M_q = (S_b == 128u) ? 128u : 256u;
        const std::string qk_name = "m5_vis_qk_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b);
        const std::string pv_name = "m5_vis_pv_b8_" + std::to_string(M_q) + "_" + std::to_string(S_b);
        const auto& t_qk = req_mme(qk_name);
        const auto& t_pv = req_mme(pv_name);
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag("m5_vis_attn_" + std::to_string(S_b));
        PlanBuilder pb(*s.pl);
        uint32_t scale_u = 0;
        std::memcpy(&scale_u, &kAttnScale, 4);

        // Wave V2.1b: one 3D batched QK (B = kHeadBlk heads) replaces the 8 per-head MMEs.
        const SobHandle s_qk_done = pb.alloc_sob();
        s.h_q = pb.alloc_addr_patch();
        s.h_k = pb.alloc_addr_patch();
        pb.mme(t_qk, sc_q_all_, sc_k_all_, sc_scores_f32_, SobHandle{}, s_qk_done, {s.h_q, s.h_k, {}, {}});
        const SobHandle s_sm_done = pb.alloc_sob();
        const DirectTpcTensor sm_ts[2] = {
            tpc_tensor_3d(sc_scores_f32_, DType::F32, S_b, M_q, kHeadBlk),
            tpc_tensor_3d(sc_probs_bf16_, DType::BF16, S_b, M_q, kHeadBlk),
        };
        const uint32_t sm_srfs[2] = {scale_u, S_b};
        s.h_valid_n[0] = pb.alloc_srf_patch();
        const SrfPatchHandle sm_sh[2] = {SrfPatchHandle{}, s.h_valid_n[0]};
        pb.tpc(k_.vis_softmax, sm_ts, sm_srfs, {M_q, kHeadBlk, 1, 1, 1}, 0u, 24u,
               s_qk_done, s_sm_done, 0xa, {}, sm_sh);
        // Wave V2.1b: one 3D batched PV (B = kHeadBlk heads) replaces the 8 per-head MMEs.
        s.h_v = pb.alloc_addr_patch();
        s.h_o = pb.alloc_addr_patch();
        pb.mme(t_pv, sc_probs_bf16_, sc_v_all_, sc_o_all_, s_sm_done, SobHandle{},
               {AddrPatchHandle{}, s.h_v, s.h_o, AddrPatchHandle{}});
        s.pl->prepare();
        return s;
    }

    VisPostAttnFfnPlan& ensure_post_attn_ffn_plan(int mi) {
        auto& s = post_attn_ffn_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        const auto& t_wo = req_mme(mi == 0 ? "m5_vis_wo_128" : "m5_vis_wo_256");
        const auto& t_w13 = req_mme(mi == 0 ? "m5_vis_w13_128" : "m5_vis_w13_256");
        const auto& t_w2 = req_mme(mi == 0 ? "m5_vis_w2_128" : "m5_vis_w2_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "m5_vis_post_128" : "m5_vis_post_256");
        PlanBuilder pb(*s.pl);
        s.h_x_in = pb.alloc_addr_patch();
        s.h_wo = pb.alloc_addr_patch();
        s.h_n2 = pb.alloc_addr_patch();
        s.h_w13 = pb.alloc_addr_patch();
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
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &kRmsEps, 4);

        const DirectTpcTensor ao_ts[2] = {
            tpc_tensor_3d(sc_o_all_, DType::BF16, kHeadDim, kMaxVit, kHeads),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, kDim, M),
        };
        const uint32_t ao_srfs[1] = {0u};
        const SrfPatchHandle ao_sh[1] = {s.h_tbase};
        pb.tpc(k_.vis_attn_out, ao_ts, ao_srfs, {kHeads, M, 1, 1, 1}, 1u, 24u, SobHandle{}, s0, 0xa, {}, ao_sh);
        pb.mme(t_wo, sc_o_flat_, layers_[0].wo, sc_h_, s0, s1, {AddrPatchHandle{}, s.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});

        // Disjoint: x + h -> o_flat
        const DirectTpcTensor a1_ts[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, kDim, M),
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
            tpc_tensor_2d(sc_o_flat_, DType::BF16, kDim, M),
        };
        const AddrPatchHandle a1_th[3] = {s.h_x_in, {}, {}};
        pb.tpc(k_.bf16_add, a1_ts, {}, {kDim / 128u, M, 1, 1, 1}, 1u, 24u, s1, s2, 0xa, a1_th);

        // Disjoint: rmsnorm(o_flat, n2) -> h
        const DirectTpcTensor n2_ts[3] = {
            tpc_tensor_2d(sc_o_flat_, DType::BF16, kDim, M),
            tpc_tensor_1d(layers_[0].n2, DType::BF16, kDim),
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
        };
        const uint32_t n2_srfs[1] = {eps_u};
        const AddrPatchHandle n2_th[3] = {AddrPatchHandle{}, s.h_n2, AddrPatchHandle{}};
        pb.tpc(k_.rmsnorm, n2_ts, n2_srfs, {M, 1, 1, 1, 1}, 0u, 24u, s2, s3, 0xa, n2_th);

        pb.mme(t_w13, sc_h_, layers_[0].w13, sc_gu_, s3, s4, {AddrPatchHandle{}, s.h_w13, AddrPatchHandle{}, AddrPatchHandle{}});
        const DirectTpcTensor sw_ts[2] = {
            tpc_tensor_2d(sc_gu_, DType::BF16, 2u * kInter, M),
            tpc_tensor_2d(sc_sw_, DType::BF16, kInter, M),
        };
        pb.tpc(k_.vis_swiglu, sw_ts, {}, {kInter / 128u, M, 1, 1, 1}, 1u, 24u, s4, s5);
        pb.mme(t_w2, sc_sw_, layers_[0].w2, sc_h_, s5, s6, {AddrPatchHandle{}, s.h_w2, AddrPatchHandle{}, AddrPatchHandle{}});

        // Disjoint: o_flat + h -> x
        const DirectTpcTensor a2_ts[3] = {
            tpc_tensor_2d(sc_o_flat_, DType::BF16, kDim, M),
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
            tpc_tensor_2d(sc_x_, DType::BF16, kDim, M),
        };
        const AddrPatchHandle a2_th[3] = {{}, {}, s.h_x_out};
        pb.tpc(k_.bf16_add, a2_ts, {}, {kDim / 128u, M, 1, 1, 1}, 1u, 24u, s6, SobHandle{}, 0xa, a2_th);
        s.pl->prepare();
        return s;
    }

    VisPreProjNormPlan& ensure_pre_proj_norm_plan(int mi) {
        auto& s = pre_proj_norm_plan_[mi];
        if (s.pl) return s;
        const uint32_t M = (mi == 0) ? 128u : 256u;
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(mi == 0 ? "m5_vis_ppn_128" : "m5_vis_ppn_256");
        PlanBuilder pb(*s.pl);
        s.h_x = pb.alloc_addr_patch();
        s.h_h = pb.alloc_addr_patch();
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &kRmsEps, 4);
        const DirectTpcTensor ts[3] = {
            tpc_tensor_2d(sc_x_, DType::BF16, kDim, M),
            tpc_tensor_1d(pre_proj_norm_w_, DType::BF16, kDim),
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, M),
        };
        const uint32_t srfs[1] = {eps_u};
        const AddrPatchHandle th[3] = {s.h_x, {}, s.h_h};
        pb.tpc(k_.rmsnorm, ts, srfs, {M, 1, 1, 1, 1}, 0u, 24u, SobHandle{}, SobHandle{}, 0xa, th);
        s.pl->prepare();
        return s;
    }

    VisPatchMergePlan& ensure_patch_merge_plan() {
        auto& s = patch_merge_plan_;
        if (s.pl) return s;
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag("m5_vis_merge_cat");
        PlanBuilder pb(*s.pl);
        s.h_llh = pb.alloc_srf_patch();
        s.h_llw = pb.alloc_srf_patch();
        s.h_llpad = pb.alloc_srf_patch();
        const DirectTpcTensor ts[2] = {
            tpc_tensor_2d(sc_h_, DType::BF16, kDim, kMaxVit),
            tpc_tensor_2d(sc_merged_in_, DType::BF16, 4u * kDim, kMaxLlm),
        };
        const uint32_t srfs[3] = {1u, 1u, 64u};
        const SrfPatchHandle sh[3] = {s.h_llh, s.h_llw, s.h_llpad};
        pb.tpc(k_.vis_patch_merge, ts, srfs, {kMaxLlm, 1, 1, 1, 1}, 0u, 24u, SobHandle{}, SobHandle{}, 0xa, {}, sh);
        s.pl->prepare();
        return s;
    }

    VisAdapterPlan& ensure_adapter_plan(int ai) {
        auto& s = adapter_plan_[ai];
        if (s.pl) return s;
        const uint32_t M = (ai == 0) ? 64u : 256u;
        const auto& t_mg = req_mme(ai == 0 ? "m5_vis_merge_64" : "m5_vis_merge_256");
        const auto& t_in = req_mme(ai == 0 ? "m5_vis_adin_64" : "m5_vis_adin_256");
        const auto& t_out = req_mme(ai == 0 ? "m5_vis_adout_64" : "m5_vis_adout_256");
        s.pl = std::make_unique<DirectPlan>(rt_);
        s.pl->set_prof_tag(ai == 0 ? "m5_vis_ad_64" : "m5_vis_ad_256");
        PlanBuilder pb(*s.pl);
        s.h_min = pb.alloc_addr_patch();
        s.h_pout = pb.alloc_addr_patch();
        const SobHandle s0 = pb.alloc_sob();
        const SobHandle s1 = pb.alloc_sob();
        const SobHandle s2 = pb.alloc_sob();
        pb.mme(t_mg, sc_merged_in_, merging_w_, sc_merged_out_, SobHandle{}, s0, {s.h_min, {}, {}, {}});
        pb.mme(t_in, sc_merged_out_, adapter_w_in_, sc_ad_in_, s0, s1);
        const DirectTpcTensor gt[2] = {
            tpc_tensor_2d(sc_ad_in_, DType::BF16, kLlmDim, M),
            tpc_tensor_2d(sc_ad_gelu_, DType::BF16, kLlmDim, M),
        };
        pb.tpc(k_.vis_gelu_tanh, gt, {}, {kLlmDim / 128u, M, 1, 1, 1}, 1u, 24u, s1, s2);
        pb.mme(t_out, sc_ad_gelu_, adapter_w_out_, sc_proj_out_, s2, SobHandle{}, {AddrPatchHandle{}, AddrPatchHandle{}, s.h_pout, AddrPatchHandle{}});
        s.pl->prepare();
        return s;
    }

    void run_one(DirectPlan& pl) {
        DirectPlan* arr[1] = {&pl};
        rt_.flush_patches(arr);
        rt_.run_chain(arr);
    }

    void encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t n_vit = uint32_t(prep.n_vit);
        const uint32_t n_pad = uint32_t(prep.n_pad);
        if (n_vit == 0 || n_pad > kMaxVit || (n_pad != 128u && (n_pad % 256u) != 0u)) {
            throw std::invalid_argument("g2m_vision: invalid n_vit/n_pad");
        }
        const int mi = (n_pad == 128u) ? 0 : 1;
        const uint32_t M_t = (mi == 0) ? 128u : 256u;
        const uint32_t n_tiles = n_pad / M_t;

        int bi = 0;
        for (int i = 0; i < 6; ++i) {
            if (n_pad <= kAttnBuckets[i]) { bi = i; break; }
        }
        const uint32_t S_b = kAttnBuckets[bi];

        // Clear sc_v_all_ whenever n_pad < S_b so stale/uninitialized tail rows [n_pad..S_b-1]
        // are guaranteed finite zero before MME PV multiplies probs[n_pad..S_b-1]==0 by V.
        if (n_pad < S_b && sc_v_bytes_ > 0ull) {
            stream_.zero(scratch_buf_, sc_v_off_, sc_v_bytes_);
            stream_.synchronize();
        }

        // 1. Upload patches, cos, sin via PDMA H2D.
        rt_.pdma_h2d_sync(prep.patches_bf16.data(), sc_patches_, size_t(n_pad) * kPatchKPad * 2u);
        rt_.pdma_h2d_sync(prep.cos_f32.data(), sc_cos_, size_t(n_pad) * 64u * 4u);
        rt_.pdma_h2d_sync(prep.sin_f32.data(), sc_sin_, size_t(n_pad) * 64u * 4u);

        // 2. Patch conv + ln_pre
        auto& pp = ensure_patch_plan(mi);
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            const uint32_t t_base = ti * M_t;
            patch_addr(*pp.pl, pp.h_patches, sc_patches_ + uint64_t(t_base) * kPatchKPad * 2ull);
            patch_addr(*pp.pl, pp.h_x, sc_x_ + uint64_t(t_base) * kDim * 2ull);
            run_one(*pp.pl);
        }

        // 3. 30 ViT layers (reusing 1 plan per op/bucket via AddrPatchHandle)
        auto& pre = ensure_pre_attn_plan(mi);
        auto& att = ensure_attn_plan(bi);
        auto& post = ensure_post_attn_ffn_plan(mi);

        constexpr uint64_t kHeadPlaneBytes = uint64_t(kMaxVit) * kHeadDim * 2ull;
        for (uint32_t li = 0; li < kNumLayers; ++li) {
            const auto& lw = layers_[li];
            // 3a. Pre-attention norm + QKV + native interleaved 2D RoPE
            patch_addr(*pre.pl, pre.h_n1, lw.n1);
            patch_addr(*pre.pl, pre.h_wqkv, lw.wqkv);
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t t_base = ti * M_t;
                patch_addr(*pre.pl, pre.h_x, sc_x_ + uint64_t(t_base) * kDim * 2ull);
                patch_addr(*pre.pl, pre.h_cos, sc_cos_ + uint64_t(t_base) * 64u * 4ull);
                patch_addr(*pre.pl, pre.h_sin, sc_sin_ + uint64_t(t_base) * 64u * 4ull);
                patch_srf(*pre.pl, pre.h_tbase, t_base);
                run_one(*pre.pl);
            }
            // 3b. Bidirectional masked attention (2 head groups of 8 heads per tile)
            patch_srf(*att.pl, att.h_valid_n[0], n_vit);
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t t_base = ti * M_t;
                for (uint32_t hg = 0; hg < 2u; ++hg) {
                    // Wave V2.1b: the batched (B = kHeadBlk) templates step over 8 head planes
                    // internally, so only the group base plane + tile offset is patched.
                    const uint64_t hp_off = uint64_t(hg * kHeadBlk) * kHeadPlaneBytes;
                    patch_addr(*att.pl, att.h_q, sc_q_all_ + hp_off + uint64_t(t_base) * kHeadDim * 2ull);
                    patch_addr(*att.pl, att.h_k, sc_k_all_ + hp_off);
                    patch_addr(*att.pl, att.h_v, sc_v_all_ + hp_off);
                    patch_addr(*att.pl, att.h_o, sc_o_all_ + hp_off + uint64_t(t_base) * kHeadDim * 2ull);
                    run_one(*att.pl);
                }
            }
            // 3c. Flatten + wo + add + ffn_norm + w13 + swiglu + w2 + add (disjoint buffers)
            patch_addr(*post.pl, post.h_wo, lw.wo);
            patch_addr(*post.pl, post.h_n2, lw.n2);
            patch_addr(*post.pl, post.h_w13, lw.w13);
            patch_addr(*post.pl, post.h_w2, lw.w2);
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t t_base = ti * M_t;
                const uint64_t x_off = uint64_t(t_base) * kDim * 2ull;
                patch_addr(*post.pl, post.h_x_in, sc_x_ + x_off);
                patch_addr(*post.pl, post.h_x_out, sc_x_ + x_off);
                patch_srf(*post.pl, post.h_tbase, t_base);
                run_one(*post.pl);
            }
        }
        (void)S_b;

        // 4. pre_mm_projector_norm (x -> h, disjoint)
        auto& ppn = ensure_pre_proj_norm_plan(mi);
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            const uint32_t t_base = ti * M_t;
            const uint64_t x_off = uint64_t(t_base) * kDim * 2ull;
            patch_addr(*ppn.pl, ppn.h_x, sc_x_ + x_off);
            patch_addr(*ppn.pl, ppn.h_h, sc_h_ + x_off);
            run_one(*ppn.pl);
        }

        // 5. 2x2 PatchMerger zero-shuffle concat (h -> merged_in)
        const uint32_t n_llm = uint32_t(prep.plan.n_llm_h * prep.plan.n_llm_w);
        const int ai = (n_llm <= 64u) ? 0 : 1;
        const uint32_t M_llm = (ai == 0) ? 64u : 256u;
        const uint32_t n_llm_pad = ((n_llm + M_llm - 1u) / M_llm) * M_llm;
        auto& pm = ensure_patch_merge_plan();
        patch_srf(*pm.pl, pm.h_llh, uint32_t(prep.plan.n_llm_h));
        patch_srf(*pm.pl, pm.h_llw, uint32_t(prep.plan.n_llm_w));
        patch_srf(*pm.pl, pm.h_llpad, n_llm_pad);
        run_one(*pm.pl);

        // 6. Merging + Adapter (Linear -> tanh-GELU -> Linear)
        auto& ad = ensure_adapter_plan(ai);
        for (uint32_t base = 0; base < n_llm_pad; base += M_llm) {
            patch_addr(*ad.pl, ad.h_min, sc_merged_in_ + uint64_t(base) * (4u * kDim) * 2ull);
            patch_addr(*ad.pl, ad.h_pout, sc_proj_out_ + uint64_t(base) * kLlmDim * 2ull);
            run_one(*ad.pl);
        }

        // 7. Download projected BF16 rows & assemble [n_llm_h, n_llm_w + 1, 3072] with delimiters.
        std::vector<uint16_t> proj_bf16(size_t(n_llm) * kLlmDim);
        rt_.pdma_d2h_sync(sc_proj_out_, proj_bf16.data(), proj_bf16.size() * 2u);

        out = VisionEncodeOutput{};
        out.plan = prep.plan;
        out.span_bf16.resize(size_t(prep.plan.n_tokens) * kLlmDim);
        const int nh = prep.plan.n_llm_h;
        const int nw = prep.plan.n_llm_w;
        for (int r = 0; r < nh; ++r) {
            uint16_t* drow = out.span_bf16.data() + size_t(r * (nw + 1)) * kLlmDim;
            std::memcpy(drow, proj_bf16.data() + size_t(r * nw) * kLlmDim, size_t(nw) * kLlmDim * 2u);
            const uint16_t* delim = (r + 1 < nh) ? embed_break_bf16_.data() : embed_end_bf16_.data();
            std::memcpy(drow + size_t(nw) * kLlmDim, delim, size_t(kLlmDim) * 2u);
        }

        // Exact span SHA-256 matching pixtral_model.py: struct.pack("<4I", n_llm_h, n_llm_w, best_h, best_w) || span_bytes
        const uint32_t meta[4] = {
            uint32_t(prep.plan.n_llm_h), uint32_t(prep.plan.n_llm_w),
            uint32_t(prep.plan.best_height), uint32_t(prep.plan.best_width),
        };
        std::vector<uint8_t> sha_in;
        sha_in.reserve(16 + out.span_bf16.size() * 2);
        const uint8_t* mp = reinterpret_cast<const uint8_t*>(meta);
        sha_in.insert(sha_in.end(), mp, mp + 16);
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(out.span_bf16.data());
        sha_in.insert(sha_in.end(), sp, sp + out.span_bf16.size() * 2);
        vision_sha256(sha_in.data(), sha_in.size(), out.span_sha256);
        out.span_sha256_hex = vision_sha256_hex(out.span_sha256);

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out.hpu_ms = ms;
        out.cache_hit = false;
        last_encode_ms_.store(ms, std::memory_order_relaxed);
        encode_count_.fetch_add(1, std::memory_order_relaxed);
    }
};

HpuVisionEncoder::HpuVisionEncoder(Device& dev, Stream& stream, DirectRuntime& rt,
                                     const std::string& bundle_path,
                                     const std::string& mme_desc_dir,
                                     const std::string& tpc_obj_dir,
                                     size_t lru_cache_bytes)
    : impl_(std::make_unique<Impl>(dev, stream, rt, bundle_path, mme_desc_dir, tpc_obj_dir, lru_cache_bytes)) {}

HpuVisionEncoder::~HpuVisionEncoder() = default;

bool HpuVisionEncoder::lookup_cache(const uint8_t input_sha256[32], int max_n_token, VisionEncodeOutput& out) {
    if (impl_->lru_cap_bytes_ == 0) {
        impl_->cache_misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    VisCacheKey key;
    std::memcpy(key.sha.data(), input_sha256, 32u);
    key.max_n_token = max_n_token;
    std::lock_guard<std::mutex> lk(impl_->cache_mu_);
    auto it = impl_->cache_map_.find(key);
    if (it == impl_->cache_map_.end()) {
        impl_->cache_misses_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    impl_->cache_lru_.splice(impl_->cache_lru_.begin(), impl_->cache_lru_, it->second);
    out = it->second->second;
    out.cache_hit = true;
    out.hpu_ms = 0.0;
    impl_->cache_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void HpuVisionEncoder::insert_cache(const uint8_t input_sha256[32], int max_n_token, const VisionEncodeOutput& val) {
    const size_t sz = val.span_bf16.size() * 2u;
    if (impl_->lru_cap_bytes_ == 0 || sz == 0 || sz > impl_->lru_cap_bytes_) return;
    VisCacheKey key;
    std::memcpy(key.sha.data(), input_sha256, 32u);
    key.max_n_token = max_n_token;
    std::lock_guard<std::mutex> lk(impl_->cache_mu_);
    auto it = impl_->cache_map_.find(key);
    if (it != impl_->cache_map_.end()) {
        impl_->cache_bytes_ -= it->second->second.span_bf16.size() * 2u;
        impl_->cache_lru_.erase(it->second);
        impl_->cache_map_.erase(it);
    }
    while (!impl_->cache_lru_.empty() && impl_->cache_bytes_ + sz > impl_->lru_cap_bytes_) {
        const auto& bk = impl_->cache_lru_.back();
        impl_->cache_bytes_ -= bk.second.span_bf16.size() * 2u;
        impl_->cache_map_.erase(bk.first);
        impl_->cache_lru_.pop_back();
    }
    VisionEncodeOutput copy = val;
    copy.cache_hit = false;
    impl_->cache_lru_.emplace_front(key, std::move(copy));
    impl_->cache_map_[key] = impl_->cache_lru_.begin();
    impl_->cache_bytes_ += sz;
}

void HpuVisionEncoder::encode_preprocessed_hpu(const VisionPreprocessedImage& prep, VisionEncodeOutput& out) {
    impl_->encode_preprocessed_hpu(prep, out);
}

bool HpuVisionEncoder::encode_image_bytes(const uint8_t* data, size_t len, int max_n_token,
                                           VisionEncodeOutput& out, std::string& err, int& out_http_status) {
    uint8_t sha[32]{};
    vision_sha256(data, len, sha);
    const int eff_max = clamp_vision_max_tokens(max_n_token, HpuVisionEncoder::kMaxLlmTokens);
    if (lookup_cache(sha, eff_max, out)) return true;
    VisionDecodedImage dec;
    if (!decode_image_bytes(data, len, dec, err, out_http_status)) return false;
    VisionPreprocessedImage prep;
    if (!preprocess_pixtral_rgb(dec, sha, eff_max, prep, err, out_http_status)) return false;
    encode_preprocessed_hpu(prep, out);
    insert_cache(sha, eff_max, out);
    return true;
}

uint64_t HpuVisionEncoder::weights_bytes() const noexcept { return impl_->w_buf_.size(); }
uint64_t HpuVisionEncoder::scratch_bytes() const noexcept { return impl_->scratch_buf_.size(); }
uint64_t HpuVisionEncoder::encode_count() const noexcept { return impl_->encode_count_.load(std::memory_order_relaxed); }
uint64_t HpuVisionEncoder::cache_hits() const noexcept { return impl_->cache_hits_.load(std::memory_order_relaxed); }
uint64_t HpuVisionEncoder::cache_misses() const noexcept { return impl_->cache_misses_.load(std::memory_order_relaxed); }
double HpuVisionEncoder::last_encode_ms() const noexcept { return impl_->last_encode_ms_.load(std::memory_order_relaxed); }

}  // namespace g2m
