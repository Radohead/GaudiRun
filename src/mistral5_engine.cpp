// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Pure Direct-SCAL Engine init & weight prep.
#include "g2m/mistral5_engine.hpp"
#include "g2m/ops/kernel_cache.hpp"
#include "g2m/ops/standard_specs.hpp"
#include "mistral5_internal.hpp"
#include "mistral5_mme_synth.hpp"

#include "g2m/graph.hpp"
#include "g2m/numeric.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>

namespace g2m {
namespace {

uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }

// Wave M5-P0.2: on-device top-K sampling scratch geometry ([256/64, P_cap, T_cap]).
constexpr uint32_t kM5TopkPartCap = 6u;
constexpr uint32_t kM5TopkTCap = Mistral5Engine::kMaxVerifyTokens;

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

uint64_t bump(uint64_t& cur, uint64_t bytes) {
    const uint64_t off = cur;
    cur += al256(bytes);
    return off;
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE RNE float32 -> E4M3FN (bias=7, max=240.0f, subnormals preserved, never emits 0x80 or e=15).
uint8_t f32_to_f8_143_rne(float x) {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 240.0f) ax = 240.0f;
    int mag = 0;
    if (ax < 0.015625f) {  // < 2^-6: subnormal step 2^-9
        mag = int(std::nearbyintf(ax * 512.0f));
        if (mag < 0) mag = 0;
        if (mag > 7) mag = 8;
    } else {
        uint32_t abi = 0;
        std::memcpy(&abi, &ax, 4);
        const uint32_t r = abi + 0x0007ffffu + ((abi >> 20) & 1u);
        mag = int(r >> 20) - 960;
        if (mag < 0) mag = 0;
        if (mag > 126) mag = 126;  // cap at 240.0f (0x7e), never e=15
    }
    return (mag == 0) ? 0u : uint8_t(sign | uint8_t(mag));
}

// Multi-threaded BF16 [N, K] -> FP8_143 [N, K] + BF16 per-row scales [N].
// If precomp_sc != nullptr, uses precomp_sc[n] (computed across global K before TP column-slicing).
// Writes dst_sc_bf16[n] = bf16(scale_mul * sc_n) while dividing weights by sc_n.
void quantize_bf16_to_f8_143_pc(const uint16_t* src, uint64_t N, uint64_t K,
                                uint8_t* dst_f8, uint16_t* dst_sc_bf16,
                                float scale_mul, const float* precomp_sc = nullptr) {
    const uint32_t n_thr = uint32_t(std::min<uint64_t>(8ull, std::max<uint64_t>(1ull, N)));
    std::vector<std::thread> thrs;
    thrs.reserve(n_thr);
    for (uint32_t ti = 0; ti < n_thr; ++ti) {
        const uint64_t n0 = (N * ti) / n_thr;
        const uint64_t n1 = (N * (ti + 1u)) / n_thr;
        thrs.emplace_back([=]() {
            for (uint64_t n = n0; n < n1; ++n) {
                const uint16_t* row_s = src + n * K;
                uint8_t* row_d = dst_f8 + n * K;
                float sc = 1.0f;
                if (precomp_sc) {
                    sc = precomp_sc[n];
                } else {
                    float amax = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) {
                        const float v = std::fabs(bf16_bits_to_f32(row_s[k]));
                        if (v > amax) amax = v;
                    }
                    sc = (amax > 1.0e-30f) ? (amax / 240.0f) : 1.0f;
                }
                const uint16_t sc_bf = f32_to_bf16_rne(sc * scale_mul);
                dst_sc_bf16[n] = sc_bf;
                const float sc_q = (sc > 1.0e-30f) ? bf16_bits_to_f32(f32_to_bf16_rne(sc)) : 1.0f;
                const float inv_sc = (sc_q > 1.0e-30f) ? (1.0f / sc_q) : 0.0f;
                for (uint64_t k = 0; k < K; ++k) {
                    row_d[k] = f32_to_f8_143_rne(bf16_bits_to_f32(row_s[k]) * inv_sc);
                }
            }
        });
    }
    for (auto& th : thrs) th.join();
}

// Wave M5-P0.2: multi-threaded BF16 [N, K] -> FP8_143 [N, K] + linear F32 per-row scales [N].
// The stored scale sc_n = amax / 240.0f is the EXACT F32 factor the topk kernel multiplies back
// (lv * (wv * row_xsc)), so dequantization is self-consistent without any BF16 scale rounding.
void quantize_bf16_to_f8_143_linear(const uint16_t* src, uint64_t N, uint64_t K,
                                    uint8_t* dst_f8, float* dst_sc_f32) {
    const uint32_t n_thr = uint32_t(std::min<uint64_t>(8ull, std::max<uint64_t>(1ull, N)));
    std::vector<std::thread> thrs;
    thrs.reserve(n_thr);
    for (uint32_t ti = 0; ti < n_thr; ++ti) {
        const uint64_t n0 = (N * ti) / n_thr;
        const uint64_t n1 = (N * (ti + 1u)) / n_thr;
        thrs.emplace_back([=]() {
            for (uint64_t n = n0; n < n1; ++n) {
                const uint16_t* row_s = src + n * K;
                uint8_t* row_d = dst_f8 + n * K;
                float amax = 0.0f;
                for (uint64_t k = 0; k < K; ++k) {
                    const float v = std::fabs(bf16_bits_to_f32(row_s[k]));
                    if (v > amax) amax = v;
                }
                const float sc = (amax > 1.0e-30f) ? (amax / 240.0f) : 1.0f;
                dst_sc_f32[n] = sc;
                const float inv_sc = 1.0f / sc;
                for (uint64_t k = 0; k < K; ++k) {
                    row_d[k] = f32_to_f8_143_rne(bf16_bits_to_f32(row_s[k]) * inv_sc);
                }
            }
        });
    }
    for (auto& th : thrs) th.join();
}

}  // namespace

Mistral5Config Mistral5Config::from_header_json(const std::string& header_json) {
    const auto root = nlohmann::json::parse(header_json);
    const auto& c = root.at("config");
    Mistral5Config cfg;
    cfg.blocks = c.value("blocks", 40u);
    cfg.hidden = c.value("hidden_size", 3072u);
    cfg.vocab = c.value("vocab_size", 262144u);
    cfg.num_residuals = c.value("num_residuals", 3u);
    cfg.max_forget = c.value("wide_residual_max_forget", 0.1f);
    cfg.rms_norm_eps = c.value("rms_norm_eps", 1e-5f);
    cfg.max_position_embeddings = c.value("max_position_embeddings", 1048576u);

    cfg.heads = c.value("num_attention_heads", 16u);
    cfg.kv_heads = c.value("num_key_value_heads", 1u);
    cfg.head_dim = c.value("head_dim", 256u);
    cfg.index_topk = c.value("index_topk", 2048u);
    cfg.index_heads = c.value("index_n_heads", 4u);
    cfg.index_head_dim = c.value("index_head_dim", 128u);
    cfg.indexer_norm_eps = c.value("indexer_norm_eps", 1e-6f);

    cfg.gdp_heads = c.value("gdp_heads", 24u);
    cfg.gdp_k_dim = c.value("gdp_k_dim", 128u);
    cfg.gdp_v_dim = c.value("gdp_v_dim", 64u);
    cfg.gdp_conv_kernel = c.value("gdp_conv_kernel", 4u);
    cfg.gdp_householder = c.value("gdp_num_householder", 3u);

    cfg.dense_inter = c.value("dense_inter", 12288u);
    cfg.clamp_scale = c.value("clamped_relu2_scale", 16.0f);
    cfg.experts = c.value("num_local_experts", c.value("num_experts", 512u));
    cfg.topk = c.value("num_experts_per_tok", 10u);
    cfg.moe_inter = c.value("moe_inter", 4096u);
    cfg.moe_latent = c.value("moe_latent", 768u);
    cfg.shared_inter = c.value("shared_inter", 4096u);
    cfg.routed_scale = c.value("routed_scale", 3.16f);
    cfg.has_mtp = c.value("has_mtp", false);
    cfg.mtp_depth = c.value("mtp_depth", cfg.has_mtp ? 3u : 0u);

    const auto& lts = c.at("layer_types");
    const auto& fts = c.at("ffn_types");
    cfg.mixer_types.resize(cfg.blocks);
    cfg.ffn_types.resize(cfg.blocks);
    for (uint32_t b = 0; b < cfg.blocks; ++b) {
        const std::string mk = lts.at(b).get<std::string>();
        const std::string fk = fts.at(b).get<std::string>();
        cfg.mixer_types[b] = (mk == "gdp") ? M5MixerKind::GDP : M5MixerKind::SparseMQA;
        if (fk == "dense") cfg.ffn_types[b] = M5FfnKind::Dense;
        else if (fk == "moe") cfg.ffn_types[b] = M5FfnKind::MoE;
        else cfg.ffn_types[b] = M5FfnKind::None;
    }
    return cfg;
}

Mistral5Engine::Mistral5Engine(const std::string& g2w_path,
                               const std::string& mme_desc_dir,
                               int module_id,
                               uint32_t max_slots,
                               uint32_t kv_cap,
                               const std::string& tpc_obj_dir,
                               int tp_rank,
                               int tp_world,
                               ShmCoord* coord,
                               CommOptions comm_opts,
                               uint32_t draft_vocab_limit)
    : tp_rank_(tp_rank),
      tp_world_(tp_world),
      coord_(coord),
      comm_opts_(comm_opts),
      max_slots_(std::clamp(max_slots, 1u, kMaxBatch)),
      kv_cap_(std::max(kv_cap, 2048u)),
      draft_vocab_limit_(draft_vocab_limit) {
    if (tp_world_ != 1 && tp_world_ != 2 && tp_world_ != 4) {
        throw std::invalid_argument("mistral5: tp_world must be 1, 2, or 4");
    }
    if (tp_rank_ < 0 || tp_rank_ >= tp_world_) {
        throw std::invalid_argument("mistral5: tp_rank out of range");
    }
    if (tp_world_ > 1 && coord_ == nullptr) {
        throw std::invalid_argument("mistral5: coord is required for tp_world > 1");
    }
    DirectRuntime::ensure_scal_config();
    const bool init_hccl = (tp_world_ <= 1) || (comm_opts_.backend != CommBackendKind::Native);
    dev_ = std::make_unique<Device>(module_id, init_hccl);
    stream_ = std::make_unique<Stream>(*dev_);
    run_direct_anchor(*dev_, *stream_);
    rt_ = std::make_unique<DirectRuntime>(*dev_);
    code_pool_reclaimer_ = rt_->code_pool_allocator()->register_reclaimer_guard(
        "mistral5_plan_caches",
        [this](uint64_t bytes_needed, bool hard, uint64_t* out_evicted) {
            return reclaim_cached_plans(bytes_needed, hard, out_evicted);
        });
    if (tp_world_ > 1) {
        comm_ = std::make_unique<EpCommunicator>(*dev_, *coord_, tp_rank_, tp_world_,
                                                 /*requested_tier=*/2, /*group_id=*/-1, comm_opts_);
        coord_->barrier();
    }

    pack_ = std::make_unique<WeightPack>(g2w_path);
    cfg_ = Mistral5Config::from_header_json(pack_->header_json());
    has_mtp_ = pack_->has("MTP.linear");
    if (has_mtp_ && cfg_.mtp_depth == 0u) cfg_.mtp_depth = 3u;
    if (!has_mtp_) cfg_.mtp_depth = 0u;
    if (draft_vocab_limit_ == 0u || draft_vocab_limit_ >= cfg_.vocab) {
        draft_vocab_ = cfg_.vocab;
    } else {
        if (draft_vocab_limit_ < 4096u || (draft_vocab_limit_ % 1024u) != 0u) {
            throw std::invalid_argument("mistral5: --m5-draft-vocab-limit must be 0 or a multiple of 1024 in [4096, vocab]");
        }
        draft_vocab_ = draft_vocab_limit_;
    }

    gdp_idx_.assign(cfg_.blocks, -1);
    mqa_idx_.assign(cfg_.blocks, -1);
    moe_blocks_.clear();
    moe_layer_idx_.assign(cfg_.blocks, -1);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) gdp_idx_[b] = int(n_gdp_++);
        else mqa_idx_[b] = int(n_mqa_++);
        if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
            moe_layer_idx_[b] = int(moe_blocks_.size());
            moe_blocks_.push_back(b);
        }
    }

    if (tp_world_ > 1) {
        const uint64_t R = uint64_t(tp_rank_);
        pack_->set_tensor_slice("lm_head.weight", TensorSliceSpec{0, R * vocab_loc(), vocab_loc(), 1});
        for (uint32_t b = 0; b < cfg_.blocks; ++b) {
            const std::string p = "B" + std::to_string(b);
            if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
                pack_->set_tensor_slice(p + ".gdp.wo", TensorSliceSpec{1, R * gdp_out_dim_loc(), gdp_out_dim_loc(), 1});
                pack_->set_tensor_slice(p + ".gdp.o_norm", TensorSliceSpec{0, R * gdp_out_dim_loc(), gdp_out_dim_loc(), 1});
                pack_->set_tensor_slice(p + ".gdp.a_log", TensorSliceSpec{0, R * gdp_heads_loc(), gdp_heads_loc(), 1});
                pack_->set_tensor_slice(p + ".gdp.dt_bias", TensorSliceSpec{0, R * gdp_heads_loc(), gdp_heads_loc(), 1});
            } else {
                pack_->set_tensor_slice(p + ".mqa.wo", TensorSliceSpec{1, R * mqa_q_loc(), mqa_q_loc(), 1});
            }
            if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
                // Wave P5.3b R2: ffn.w1 read full & quantized in init_derived_weights(); ffn.w2 stays lossless BF16.
                pack_->set_tensor_slice(p + ".ffn.w2", TensorSliceSpec{1, R * dense_inter_loc(), dense_inter_loc(), 1});
            } else if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                // Wave P5.3b R2: sh.w1 read full & quantized in init_derived_weights(); sh.w2 stays lossless BF16.
                pack_->set_tensor_slice(p + ".sh.w2", TensorSliceSpec{1, R * shared_inter_loc(), shared_inter_loc(), 1});
                pack_->set_tensor_slice(p + ".moe.w1.wq", TensorSliceSpec{-1, R * moe_inter_loc(), moe_inter_loc(), 1});
                pack_->set_tensor_slice(p + ".moe.w1.bs", TensorSliceSpec{-1, R * moe_inter_loc(), moe_inter_loc(), 1});
                pack_->set_tensor_slice(p + ".moe.w2.wq", TensorSliceSpec{1, R * (moe_inter_loc() / 2u), moe_inter_loc() / 2u, 1});
                pack_->set_tensor_slice(p + ".moe.w2.bs", TensorSliceSpec{1, R * (moe_inter_loc() / 32u), moe_inter_loc() / 32u, 1});
            }
        }
        if (has_mtp_) {
            const std::string mp = "MTP.L0";
            pack_->set_tensor_slice(mp + ".mqa.wo", TensorSliceSpec{1, R * mqa_q_loc(), mqa_q_loc(), 1});
            pack_->set_tensor_slice(mp + ".sh.w1", TensorSliceSpec{0, R * shared_inter_loc(), shared_inter_loc(), 1});
            pack_->set_tensor_slice(mp + ".sh.w2", TensorSliceSpec{1, R * shared_inter_loc(), shared_inter_loc(), 1});
            pack_->set_tensor_slice(mp + ".moe.w1.wq", TensorSliceSpec{-1, R * moe_inter_loc(), moe_inter_loc(), 1});
            pack_->set_tensor_slice(mp + ".moe.w1.bs", TensorSliceSpec{-1, R * moe_inter_loc(), moe_inter_loc(), 1});
            pack_->set_tensor_slice(mp + ".moe.w2.wq", TensorSliceSpec{1, R * (moe_inter_loc() / 2u), moe_inter_loc() / 2u, 1});
            pack_->set_tensor_slice(mp + ".moe.w2.bs", TensorSliceSpec{1, R * (moe_inter_loc() / 32u), moe_inter_loc() / 32u, 1});
        }
    }

    auto ends_with = [](const std::string& s, const char* suf) {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    const int tw = tp_world_;
    const bool load_mtp = has_mtp_;
    const auto moe_sort_key = [&](const std::string& name) -> std::pair<int, int> {
        return m5_trunk_moe_sort_key(name, moe_layer_idx_);
    };
    const auto up = pack_->upload_filtered(
        *dev_, *stream_,
        [&](const std::string& name) {
            if (!load_mtp && name.rfind("MTP.", 0) == 0) return false;
            // Commit 1 (Y3): moe.down is packed contiguously right after moe.gate in init_derived_weights().
            if (ends_with(name, ".gdp.wdb") || ends_with(name, ".moe.gate") ||
                ends_with(name, ".moe.down")) {
                return false;
            }
            // Wave P5.3b R2: quantize 3 dynamic-scaled trunk projections (wqkvg, sh.w1, ffn.w1) to FP8_143 online.
            if (name.rfind("MTP.", 0) != 0 &&
                (ends_with(name, ".gdp.wqkvg") || ends_with(name, ".sh.w1") || ends_with(name, ".ffn.w1"))) {
                return false;
            }
            if (tw > 1) {
                if (ends_with(name, ".gdp.conv") || ends_with(name, ".mqa.wqkv")) {
                    return false;
                }
            }
            return true;
        },
        256ull << 20,
        /*group_expert_layers=*/false,
        moe_sort_key);
    std::fprintf(stderr, "[mistral5] tp=%d/%d uploaded weights (mtp=%d draft_vocab=%u): %.2f GiB in %.2fs (%.2f GiB/s), blocks=%u (gdp=%u mqa=%u)\n",
                 tp_rank_, tp_world_, has_mtp_ ? 1 : 0, draft_vocab_, up.gib, up.seconds, up.gib_per_s(), cfg_.blocks, n_gdp_, n_mqa_);

    embed_w_ = pack_->addr("embed.weight");
    readout_logit_ = pack_->addr("wide_readout.read_logit");
    final_norm_w_ = pack_->addr("norm.weight");
    lm_head_w_ = pack_->addr("lm_head.weight");

    bw_.resize(cfg_.blocks);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const std::string p = "B" + std::to_string(b);
        auto& w = bw_[b];
        w.attn_read_logit = pack_->addr(p + ".attn.read_logit");
        w.attn_write_logit = pack_->addr(p + ".attn.write_logit");
        w.attn_ret_logit = pack_->addr(p + ".attn.ret_logit");
        w.attn_norm = pack_->addr(p + ".attn_norm.weight");
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            if (tp_world_ == 1) {
                w.gdp_conv = pack_->addr(p + ".gdp.conv");
            }
            w.gdp_a_log = pack_->addr(p + ".gdp.a_log");
            w.gdp_dt_bias = pack_->addr(p + ".gdp.dt_bias");
            w.gdp_o_norm = pack_->addr(p + ".gdp.o_norm");
            w.gdp_wo = pack_->addr(p + ".gdp.wo");
        } else {
            if (tp_world_ == 1) {
                w.mqa_wqkv = pack_->addr(p + ".mqa.wqkv");
            }
            w.mqa_wo = pack_->addr(p + ".mqa.wo");
            w.idx_q_norm_w = pack_->addr(p + ".idx.q_norm_w");
            w.idx_q_norm_b = pack_->addr(p + ".idx.q_norm_b");
            w.idx_wq = pack_->addr(p + ".idx.wq");
            w.idx_wkw = pack_->addr(p + ".idx.wkw");
            w.idx_k_norm_w = pack_->addr(p + ".idx.k_norm_w");
            w.idx_k_norm_b = pack_->addr(p + ".idx.k_norm_b");
        }
        if (cfg_.ffn_types[b] != M5FfnKind::None) {
            w.ffn_read_logit = pack_->addr(p + ".ffn.read_logit");
            w.ffn_write_logit = pack_->addr(p + ".ffn.write_logit");
            w.ffn_ret_logit = pack_->addr(p + ".ffn.ret_logit");
            w.ffn_norm = pack_->addr(p + ".ffn_norm.weight");
            if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
                // Wave P5.3b R2: ffn.w1 quantized to FP8_143 in init_derived_weights(); ffn.w2 stays BF16.
                w.ffn_w2 = pack_->addr(p + ".ffn.w2");
            } else {
                w.sc_read_logit = pack_->addr(p + ".sc.read_logit");
                w.sc_norm = pack_->addr(p + ".sc_norm.weight");
                w.moe_bias = pack_->addr(p + ".moe.bias");
                // Commit 1 (Y3): w.moe_down is set in init_derived_weights() (packed after moe.gate).
                w.moe_norm = pack_->addr(p + ".moe.norm");
                w.moe_up = pack_->addr(p + ".moe.up");
                w.moe_w1_wq = pack_->addr(p + ".moe.w1.wq");
                w.moe_w1_bs = pack_->addr(p + ".moe.w1.bs");
                w.moe_w2_wq = pack_->addr(p + ".moe.w2.wq");
                w.moe_w2_bs = pack_->addr(p + ".moe.w2.bs");
                // Wave P5.3b R2: sh.w1 quantized to FP8_143 in init_derived_weights(); sh.w2 stays BF16.
                w.sh_w2 = pack_->addr(p + ".sh.w2");
            }
        }
    }

    if (has_mtp_) {
        mtp_.norm_e = pack_->addr("MTP.norm_e");
        mtp_.norm_h = pack_->addr("MTP.norm_h");
        mtp_.linear = pack_->addr("MTP.linear");
        mtp_.norm = pack_->addr("MTP.norm");
        const std::string mp = "MTP.L0";
        auto& w = mtp_.l0;
        w.attn_norm = pack_->addr(mp + ".attn_norm.weight");
        if (tp_world_ == 1) w.mqa_wqkv = pack_->addr(mp + ".mqa.wqkv");
        w.mqa_wo = pack_->addr(mp + ".mqa.wo");
        w.idx_q_norm_w = pack_->addr(mp + ".idx.q_norm_w");
        w.idx_q_norm_b = pack_->addr(mp + ".idx.q_norm_b");
        w.idx_wq = pack_->addr(mp + ".idx.wq");
        w.idx_wkw = pack_->addr(mp + ".idx.wkw");
        w.idx_k_norm_w = pack_->addr(mp + ".idx.k_norm_w");
        w.idx_k_norm_b = pack_->addr(mp + ".idx.k_norm_b");
        w.ffn_norm = pack_->addr(mp + ".ffn_norm.weight");
        w.sc_norm = pack_->addr(mp + ".sc_norm.weight");
        w.moe_bias = pack_->addr(mp + ".moe.bias");
        // Commit 1 (Y3): w.moe_down is set in init_derived_weights() (packed after moe.gate).
        w.moe_norm = pack_->addr(mp + ".moe.norm");
        w.moe_up = pack_->addr(mp + ".moe.up");
        w.moe_w1_wq = pack_->addr(mp + ".moe.w1.wq");
        w.moe_w1_bs = pack_->addr(mp + ".moe.w1.bs");
        w.moe_w2_wq = pack_->addr(mp + ".moe.w2.wq");
        w.moe_w2_bs = pack_->addr(mp + ".moe.w2.bs");
        w.sh_w1 = pack_->addr(mp + ".sh.w1");
        w.sh_w2 = pack_->addr(mp + ".sh.w2");
    }

    // Fail-Closed startup assertion: all trunk MoE layers must be packed contiguously at exact
    // layer_stride with Gaudi2 32-bit st2 <= UINT32_MAX, and MTP.L0 strictly separate.
    if (!moe_blocks_.empty()) {
        std::vector<uint64_t> w1_wq_a, w1_bs_a, w2_wq_a, w2_bs_a;
        std::vector<uint64_t> w1_wq_b, w1_bs_b, w2_wq_b, w2_bs_b;
        w1_wq_a.reserve(moe_blocks_.size());
        w1_bs_a.reserve(moe_blocks_.size());
        w2_wq_a.reserve(moe_blocks_.size());
        w2_bs_a.reserve(moe_blocks_.size());
        w1_wq_b.reserve(moe_blocks_.size());
        w1_bs_b.reserve(moe_blocks_.size());
        w2_wq_b.reserve(moe_blocks_.size());
        w2_bs_b.reserve(moe_blocks_.size());
        for (uint32_t b : moe_blocks_) {
            const std::string p = "B" + std::to_string(b);
            w1_wq_a.push_back(bw_[b].moe_w1_wq);
            w1_bs_a.push_back(bw_[b].moe_w1_bs);
            w2_wq_a.push_back(bw_[b].moe_w2_wq);
            w2_bs_a.push_back(bw_[b].moe_w2_bs);
            w1_wq_b.push_back(pack_->at(p + ".moe.w1.wq").bytes);
            w1_bs_b.push_back(pack_->at(p + ".moe.w1.bs").bytes);
            w2_wq_b.push_back(pack_->at(p + ".moe.w2.wq").bytes);
            w2_bs_b.push_back(pack_->at(p + ".moe.w2.bs").bytes);
        }
        moe_3d_layout_ = validate_m5_packed_moe_3d(
            uint32_t(moe_blocks_.size()), cfg_.experts, moe_inter_loc(), cfg_.moe_latent,
            w1_wq_a, w1_bs_a, w2_wq_a, w2_bs_a,
            has_mtp_ ? mtp_.l0.moe_w1_wq : 0ull,
            has_mtp_ ? mtp_.l0.moe_w1_bs : 0ull,
            has_mtp_ ? mtp_.l0.moe_w2_wq : 0ull,
            has_mtp_ ? mtp_.l0.moe_w2_bs : 0ull,
            w1_wq_b, w1_bs_b, w2_wq_b, w2_bs_b);
        if (tp_rank_ == 0) {
            std::fprintf(stderr,
                         "[mistral5] verified 3D packed trunk MoE: layers=%u experts=%u total_e=%u "
                         "w1_st2=%u w2_st2=%u w1_stride=%.1fMiB w2_stride=%.1fMiB mtp_isolated=%d\n",
                         moe_3d_layout_.num_moe_layers, moe_3d_layout_.experts, moe_3d_layout_.total_experts,
                         moe_3d_layout_.w1_wq_st2, moe_3d_layout_.w2_wq_st2,
                         double(moe_3d_layout_.w1_wq_layer_stride) / (1024.0 * 1024.0),
                         double(moe_3d_layout_.w2_wq_layer_stride) / (1024.0 * 1024.0),
                         has_mtp_ ? 1 : 0);
        }
    }

    init_derived_weights();
    load_tpc_and_mme(tpc_obj_dir, mme_desc_dir);
    alloc_scratch_and_slots();

    const auto di = dev_->info();
    hbm_.rank = tp_rank_;
    hbm_.synapse_total_bytes = di.total_bytes;
    hbm_.synapse_free_bytes = di.free_bytes;
    hbm_.weights_bytes = pack_->arena_bytes() + derived_w_buf_.size();
    hbm_.scratch_bytes = scratch_buf_.size();
    hbm_.kv_pool_bytes = kv_pool_buf_.size();
    hbm_.kv_pages_used = kv_pool_.used_blocks();
    hbm_.kv_pages_total = kv_pool_.total_blocks();
    hbm_.kv_fix_bytes = gdp_conv_pool_.size() + gdp_ssm_pool_.size() +
                        dummy_k_buf_.size() + dummy_v_buf_.size() + dummy_ik_buf_.size() +
                        kv_pool_buf_.size();
    hbm_.code_pool_used_bytes = rt_->code_pool_used_bytes();

    std::fprintf(stderr, "[mistral5] READY tp=%d/%d on module=%u: weights=%.2f GiB kv/state=%.2f GiB "
                 "(pool=%u blks x 256tok = %.2f GiB) scratch=%.1f MiB free=%.2f/%.2f GiB "
                 "(slots=%u kv_cap=%u, tier=%d, comm=%s)\n",
                 tp_rank_, tp_world_, di.module_id,
                 double(hbm_.weights_bytes) / (1024.0 * 1024.0 * 1024.0),
                 double(hbm_.kv_fix_bytes) / (1024.0 * 1024.0 * 1024.0),
                 kv_pool_.total_blocks(),
                 double(kv_pool_buf_.size()) / (1024.0 * 1024.0 * 1024.0),
                 double(hbm_.scratch_bytes) / (1024.0 * 1024.0),
                 double(di.free_bytes) / (1024.0 * 1024.0 * 1024.0),
                 double(di.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                 max_slots_, kv_cap_, comm_ ? comm_->tier() : 0,
                 comm_opts_.backend == CommBackendKind::Native ? "native" : "hcl");
    if (coord_) coord_->barrier();
}

Mistral5Engine::~Mistral5Engine() {
    if (comm_) {
        try { comm_->attach_direct_runtime(nullptr); } catch (...) {}
    }
    comm_.reset();
    for (auto& e : mtp_kvsync_plans_) e.reset();
    for (auto& e : commit_h_plans_) e.reset();
    code_pool_reclaimer_.reset();
}

namespace {
bool any_plan_inflight(const std::unique_ptr<DirectPlan>& p) noexcept {
    return p && p->is_inflight();
}
bool any_plan_vec_inflight(const std::vector<std::unique_ptr<DirectPlan>>& v) noexcept {
    for (const auto& p : v) {
        if (any_plan_inflight(p)) return true;
    }
    return false;
}
bool decode_chain_inflight(const M5CachedDecodeChain* cc) noexcept {
    if (!cc) return false;
    return any_plan_inflight(cc->embed) ||
           any_plan_vec_inflight(cc->pre_plans) ||
           any_plan_vec_inflight(cc->post_mix_plans) ||
           any_plan_vec_inflight(cc->gdp_verify_post_plans) ||
           any_plan_vec_inflight(cc->gdp_verify_k2_post_plans) ||
           any_plan_vec_inflight(cc->post_mix_ar_plans) ||
           any_plan_vec_inflight(cc->ffn_plans) ||
           any_plan_vec_inflight(cc->ffn_post_ar_plans) ||
           any_plan_vec_inflight(cc->lmhead_plans);
}
bool mtp_chain_inflight(const M5CachedMtpChain* mc) noexcept {
    if (!mc) return false;
    return any_plan_inflight(mc->pre_plan) ||
           any_plan_inflight(mc->mqa_wo_plan) ||
           any_plan_inflight(mc->mqa_post_ar_plan) ||
           any_plan_inflight(mc->moe_plan) ||
           any_plan_inflight(mc->moe_post_ar_plan) ||
           any_plan_inflight(mc->lmhead_plan);
}
bool prefill_chain_inflight(const M5CachedPrefillChain* pc) noexcept {
    if (!pc) return false;
    auto chk = [](const auto& x) { return any_plan_inflight(x.plan); };
    if (any_plan_inflight(pc->embed)) return true;
    for (int m = 0; m < 2; ++m) {
        for (int s = 0; s < 2; ++s) {
            if (chk(pc->gdp_pre[m][s])) return true;
        }
        if (chk(pc->gdp_seq1[m]) || chk(pc->gdp_post[m]) || chk(pc->mqa_pre[m]) || chk(pc->mix_post_ar[m]) ||
            chk(pc->dense_ffn[m]) || chk(pc->dense_post_ar[m])) return true;
    }
    return chk(pc->mqa_commit) || chk(pc->mqa_idx_iq) || chk(pc->mqa_wo) ||
           chk(pc->moe_sram_pre) || chk(pc->moe_sram_post) || chk(pc->moe_post_ar) ||
           chk(pc->h_final_plan) || chk(pc->lmhead_last_plan);
}
}  // namespace

bool Mistral5Engine::plan_group_populated(uint32_t g) const noexcept {
    if (g >= kGrpDecode0 && g <= kGrpDecode3) return decode_chains_[g] != nullptr;
    if (g == kGrpVerifyLarge) return verify_large_chain_ != nullptr;
    if (g >= kGrpMtp0 && g <= kGrpMtp3) return mtp_chains_[g - kGrpMtp0] != nullptr;
    if (g >= kGrpPrefill0 && g <= kGrpPrefill3) return prefill_chains_[g - kGrpPrefill0] != nullptr;
    if (g == kGrpMqaTok) {
        for (const auto& e : mqa_tok_cache_) if (e) return true;
        for (const auto& e : mqa_tok_pair_cache_) if (e) return true;
        return false;
    }
    if (g == kGrpDsaTok) return dsa_tok_shared_ != nullptr && !dsa_tok_shared_->plans.empty();
    if (g == kGrpDsaVerify4) return dsa_verify4_shared_ != nullptr && !dsa_verify4_shared_->plans.empty();
    if (g == kGrpMqaDense32) {
        for (const auto& row : mqa_dense32_plans_) {
            for (const auto& e : row) if (e && e->plan) return true;
        }
        return false;
    }
    if (g == kGrpMqaDsa32) {
        for (const auto& e : mqa_dsa32_shared_) if (e) return true;
        return false;
    }
    if (g == kGrpGdpWy0 || g == kGrpGdpWy1) {
        const uint32_t ti = g - kGrpGdpWy0;
        for (const auto& e : gdp_wy_shared_[ti]) if (e) return true;
        return false;
    }
    if (g == kGrpMtpKvSync) {
        for (const auto& e : mtp_kvsync_plans_) if (e) return true;
        for (const auto& e : commit_h_plans_) if (e) return true;
        return false;
    }
    return false;
}

bool Mistral5Engine::plan_group_inflight(uint32_t g) const noexcept {
    if (g >= kGrpDecode0 && g <= kGrpDecode3) return decode_chain_inflight(decode_chains_[g].get());
    if (g == kGrpVerifyLarge) return decode_chain_inflight(verify_large_chain_.get());
    if (g >= kGrpMtp0 && g <= kGrpMtp3) return mtp_chain_inflight(mtp_chains_[g - kGrpMtp0].get());
    if (g >= kGrpPrefill0 && g <= kGrpPrefill3) return prefill_chain_inflight(prefill_chains_[g - kGrpPrefill0].get());
    if (g == kGrpMqaTok) {
        for (const auto& e : mqa_tok_cache_) {
            if (e && any_plan_inflight(e->plan)) return true;
        }
        for (const auto& e : mqa_tok_pair_cache_) {
            if (e && any_plan_inflight(e->plan)) return true;
        }
        return false;
    }
    if (g == kGrpDsaTok) {
        return dsa_tok_shared_ && any_plan_vec_inflight(dsa_tok_shared_->plans);
    }
    if (g == kGrpDsaVerify4) {
        return dsa_verify4_shared_ && any_plan_vec_inflight(dsa_verify4_shared_->plans);
    }
    if (g == kGrpMqaDense32) {
        for (const auto& row : mqa_dense32_plans_) {
            for (const auto& e : row) {
                if (e && any_plan_inflight(e->plan)) return true;
            }
        }
        return false;
    }
    if (g == kGrpMqaDsa32) {
        for (const auto& e : mqa_dsa32_shared_) {
            if (!e) continue;
            if (any_plan_vec_inflight(e->score_plans)) return true;
            for (const auto& gp : e->g_plans) {
                if (any_plan_inflight(gp)) return true;
            }
        }
        return false;
    }
    if (g == kGrpGdpWy0 || g == kGrpGdpWy1) {
        const uint32_t ti = g - kGrpGdpWy0;
        for (const auto& e : gdp_wy_shared_[ti]) {
            if (!e) continue;
            if (any_plan_inflight(e->s1_plan) || any_plan_vec_inflight(e->s2_plans) || any_plan_inflight(e->post_plan)) {
                return true;
            }
        }
        return false;
    }
    if (g == kGrpMtpKvSync) {
        for (const auto& e : mtp_kvsync_plans_) {
            if (e && any_plan_inflight(e->plan)) return true;
        }
        for (const auto& e : commit_h_plans_) {
            if (e && any_plan_inflight(e->plan)) return true;
        }
        return false;
    }
    return false;
}

void Mistral5Engine::evict_plan_group(uint32_t g) {
    if (g >= kGrpDecode0 && g <= kGrpDecode3) {
        decode_chains_[g].reset();
    } else if (g == kGrpVerifyLarge) {
        verify_large_chain_.reset();
    } else if (g >= kGrpMtp0 && g <= kGrpMtp3) {
        mtp_chains_[g - kGrpMtp0].reset();
    } else if (g >= kGrpPrefill0 && g <= kGrpPrefill3) {
        prefill_chains_[g - kGrpPrefill0].reset();
    } else if (g == kGrpMqaTok) {
        for (auto& e : mqa_tok_cache_) e.reset();
        for (auto& e : mqa_tok_pair_cache_) e.reset();
    } else if (g == kGrpDsaTok) {
        dsa_tok_shared_.reset();
    } else if (g == kGrpDsaVerify4) {
        dsa_verify4_shared_.reset();
    } else if (g == kGrpMqaDense32) {
        for (auto& row : mqa_dense32_plans_) {
            for (auto& e : row) e.reset();
        }
    } else if (g == kGrpMqaDsa32) {
        for (auto& e : mqa_dsa32_shared_) e.reset();
    } else if (g == kGrpGdpWy0 || g == kGrpGdpWy1) {
        const uint32_t ti = g - kGrpGdpWy0;
        for (auto& e : gdp_wy_shared_[ti]) e.reset();
    } else if (g == kGrpMtpKvSync) {
        for (auto& e : mtp_kvsync_plans_) e.reset();
        for (auto& e : commit_h_plans_) e.reset();
    }
}

uint64_t Mistral5Engine::reclaim_cached_plans(uint64_t bytes_needed, bool /*hard*/, uint64_t* out_evicted) {
    std::vector<std::pair<uint64_t, uint32_t>> cands;
    cands.reserve(kGrpCount);
    for (uint32_t g = 0u; g < kGrpCount; ++g) {
        if (active_plan_pin_mask_ & (1u << g)) continue;
        if (!plan_group_populated(g)) continue;
        if (plan_group_inflight(g)) continue;
        cands.emplace_back(plan_group_lru_[g], g);
    }
    std::sort(cands.begin(), cands.end());

    uint64_t total_freed = 0ull;
    uint64_t evicted_groups = 0ull;
    for (const auto& kv : cands) {
        if (total_freed >= bytes_needed) break;
        const uint64_t before = rt_->code_pool_used_bytes();
        evict_plan_group(kv.second);
        const uint64_t after = rt_->code_pool_used_bytes();
        const uint64_t freed = (before > after) ? (before - after) : 0ull;
        if (freed > 0ull) {
            total_freed += freed;
            ++evicted_groups;
            if (tp_rank_ == 0) {
                std::fprintf(stderr, "[mistral5][code_pool] evicted grp=%u freed=%.2f MiB (used=%.2f MiB)\n",
                             kv.second, double(freed) / double(1ull << 20), double(after) / double(1ull << 20));
            }
        }
    }
    if (out_evicted) *out_evicted += evicted_groups;
    return total_freed;
}

void Mistral5Engine::init_derived_weights() {
    const uint64_t H = cfg_.hidden;
    const uint64_t R = uint64_t(tp_rank_);
    const uint64_t wdb_pad_bytes = al256(128ull * H * 2ull);
    // Commit 1 (Y3): moe.gate (BF16 [experts, H]) and moe.down (BF16 [moe_latent, H]) are packed
    // contiguously per MoE block. gate_bf16_bytes = 512*3072*2 = 3145728 B is an exact 4096 B
    // multiple (768 x 4096), so moe.down immediately follows row 511 of moe.gate with zero gap.
    const uint64_t gate_bf16_bytes = al256(uint64_t(cfg_.experts) * H * 2ull);
    const uint64_t down_bf16_bytes = al256(uint64_t(cfg_.moe_latent) * H * 2ull);
    const uint64_t gate_down_bytes = gate_bf16_bytes + down_bf16_bytes;
    const uint64_t gqkvg_l = gdp_qkvg_loc();
    const uint64_t si_l = shared_inter_loc();
    const uint64_t di_l = dense_inter_loc();
    const uint64_t wqkvg_f8_bytes = al256(gqkvg_l * H);
    const uint64_t wqkvg_sc_bytes = al256(gqkvg_l * 2ull);
    const uint64_t sh_w1_f8_bytes = al256(si_l * H);
    const uint64_t sh_w1_sc_bytes = al256(si_l * 2ull);
    const uint64_t ffn_w1_f8_bytes = al256(di_l * H);
    const uint64_t ffn_w1_sc_bytes = al256(di_l * 2ull);
    const uint64_t conv_loc_bytes = al256(uint64_t(cfg_.gdp_conv_kernel) * uint64_t(gdp_conv_dim_loc()) * 2ull);
    const uint64_t mqa_wqkv_loc_bytes = al256(uint64_t(mqa_qkv_loc()) * H * 2ull);

    uint64_t cur = 0;
    std::vector<uint64_t> wdb_offs(cfg_.blocks, 0), gate_offs(cfg_.blocks, 0);
    std::vector<uint64_t> wqkvg_offs(cfg_.blocks, 0), wqkvg_sc_offs(cfg_.blocks, 0);
    std::vector<uint64_t> conv_offs(cfg_.blocks, 0), mqa_qkv_offs(cfg_.blocks, 0);
    std::vector<uint64_t> sh_w1_offs(cfg_.blocks, 0), sh_w1_sc_offs(cfg_.blocks, 0);
    std::vector<uint64_t> ffn_w1_offs(cfg_.blocks, 0), ffn_w1_sc_offs(cfg_.blocks, 0);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            wdb_offs[b] = bump(cur, wdb_pad_bytes);
            wqkvg_offs[b] = bump(cur, wqkvg_f8_bytes);
            wqkvg_sc_offs[b] = bump(cur, wqkvg_sc_bytes);
            if (tp_world_ > 1) {
                conv_offs[b] = bump(cur, conv_loc_bytes);
            }
        } else if (tp_world_ > 1) {
            mqa_qkv_offs[b] = bump(cur, mqa_wqkv_loc_bytes);
        }
        if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            ffn_w1_offs[b] = bump(cur, ffn_w1_f8_bytes);
            ffn_w1_sc_offs[b] = bump(cur, ffn_w1_sc_bytes);
        } else if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
            gate_offs[b] = bump(cur, gate_down_bytes);
            sh_w1_offs[b] = bump(cur, sh_w1_f8_bytes);
            sh_w1_sc_offs[b] = bump(cur, sh_w1_sc_bytes);
        }
    }
    uint64_t mtp_mqa_qkv_off = 0, mtp_gate_off = 0;
    uint64_t lm_head_f8_w_off = 0, lm_head_f8_sc_off = 0;
    if (has_mtp_) {
        if (tp_world_ > 1) mtp_mqa_qkv_off = bump(cur, mqa_wqkv_loc_bytes);
        mtp_gate_off = bump(cur, gate_down_bytes);
        // Wave M5-P0.2 + Y1-a: FP8_143 lm_head MTP-draft shadow (this rank's draft_vocab_loc x H rows + linear F32 scales).
        const uint64_t vd_loc = uint64_t(draft_vocab_loc());
        lm_head_f8_w_off = bump(cur, al256(vd_loc * H));
        lm_head_f8_sc_off = bump(cur, al256(vd_loc * 4ull));
    }
    derived_w_buf_ = DeviceBuffer(*dev_, cur);
    const uint64_t base = derived_w_buf_.address();

    uint64_t hb_cap = std::max({wdb_pad_bytes, gate_bf16_bytes, gate_down_bytes, wqkvg_f8_bytes, wqkvg_sc_bytes,
                                sh_w1_f8_bytes, sh_w1_sc_bytes, ffn_w1_f8_bytes, ffn_w1_sc_bytes});
    if (tp_world_ > 1) {
        hb_cap = std::max(hb_cap, std::max(conv_loc_bytes, mqa_wqkv_loc_bytes));
    }
    std::vector<uint8_t> raw;
    HostBuffer hb(*dev_, hb_cap);

    const uint64_t gh_full = cfg_.gdp_heads;
    const uint64_t gh_loc = gdp_heads_loc();
    const uint64_t gq_full = cfg_.gdp_q_dim();
    const uint64_t gk_full = cfg_.gdp_k_dim_total();
    const uint64_t gv_full = cfg_.gdp_v_dim_total();
    const uint64_t go_full = cfg_.gdp_out_dim();
    const uint64_t gq_loc = gdp_q_dim_loc();
    const uint64_t gk_loc = gdp_k_dim_tot_loc();
    const uint64_t gv_loc = gdp_v_dim_tot_loc();
    const uint64_t go_loc = gdp_out_dim_loc();
    const uint64_t gconv_full = cfg_.gdp_conv_dim();
    const uint64_t gconv_loc = gdp_conv_dim_loc();
    const uint64_t mqa_q_full = cfg_.heads * cfg_.head_dim;
    const uint64_t mqa_kv_full = 2ull * cfg_.kv_heads * cfg_.head_dim;
    const uint64_t mqa_q_l = mqa_q_loc();

    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const std::string p = "B" + std::to_string(b);
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            raw = pack_->read(p + ".gdp.wdb");
            std::memset(hb.data(), 0, wdb_pad_bytes);
            if (tp_world_ == 1) {
                std::memcpy(hb.data(), raw.data(), 96ull * H * 2ull);
            } else {
                const uint64_t row_b = H * 2ull;
                uint8_t* dst = static_cast<uint8_t*>(hb.data());
                std::memcpy(dst, raw.data() + R * gh_loc * row_b, gh_loc * row_b);
                std::memcpy(dst + gh_loc * row_b,
                            raw.data() + (gh_full + R * 3ull * gh_loc) * row_b,
                            3ull * gh_loc * row_b);
            }
            stream_->upload(hb, 0, derived_w_buf_, wdb_offs[b], wdb_pad_bytes);
            stream_->synchronize();
            bw_[b].gdp_wdb_pad = base + wdb_offs[b];

            // Wave P5.3b: quantize gdp.wqkvg [q,k,v,g] x H -> FP8_143 + BF16 per-channel scales (all tp_world).
            {
                raw = pack_->read(p + ".gdp.wqkvg");
                const uint64_t row_b = H * 2ull;
                if (raw.size() != (gq_full + gk_full + gv_full + go_full) * row_b) {
                    throw std::runtime_error("mistral5: unexpected gdp.wqkvg size for " + p);
                }
                std::vector<uint16_t> slice_bf16(size_t(gqkvg_l) * size_t(H));
                if (tp_world_ == 1) {
                    std::memcpy(slice_bf16.data(), raw.data(), raw.size());
                } else {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(slice_bf16.data());
                    uint64_t off_d = 0;
                    std::memcpy(dst + off_d, raw.data() + R * gq_loc * row_b, gq_loc * row_b); off_d += gq_loc * row_b;
                    std::memcpy(dst + off_d, raw.data() + (gq_full + R * gk_loc) * row_b, gk_loc * row_b); off_d += gk_loc * row_b;
                    std::memcpy(dst + off_d, raw.data() + (gq_full + gk_full + R * gv_loc) * row_b, gv_loc * row_b); off_d += gv_loc * row_b;
                    std::memcpy(dst + off_d, raw.data() + (gq_full + gk_full + gv_full + R * go_loc) * row_b, go_loc * row_b);
                }
                std::vector<uint16_t> sc_h(static_cast<size_t>(gqkvg_l));
                quantize_bf16_to_f8_143_pc(slice_bf16.data(), gqkvg_l, H,
                                           static_cast<uint8_t*>(hb.data()), sc_h.data(), 1.0f);
                stream_->upload(hb, 0, derived_w_buf_, wqkvg_offs[b], gqkvg_l * H);
                stream_->synchronize();
                std::memcpy(hb.data(), sc_h.data(), size_t(gqkvg_l) * 2u);
                stream_->upload(hb, 0, derived_w_buf_, wqkvg_sc_offs[b], wqkvg_sc_bytes);
                stream_->synchronize();
                bw_[b].gdp_wqkvg = base + wqkvg_offs[b];
                bw_[b].gdp_wqkvg_sc = base + wqkvg_sc_offs[b];
            }
            if (tp_world_ > 1) {
                // conv: [4, 16896] BF16 (16896 contiguous per tap)
                raw = pack_->read(p + ".gdp.conv");
                const uint64_t taps = cfg_.gdp_conv_kernel;
                if (raw.size() != taps * gconv_full * 2ull) {
                    throw std::runtime_error("mistral5: unexpected gdp.conv size for " + p);
                }
                uint8_t* cdst = static_cast<uint8_t*>(hb.data());
                for (uint64_t k = 0; k < taps; ++k) {
                    const uint8_t* srow = raw.data() + k * gconv_full * 2ull;
                    uint8_t* drow = cdst + k * gconv_loc * 2ull;
                    uint64_t o = 0;
                    std::memcpy(drow + o, srow + R * gq_loc * 2ull, gq_loc * 2ull); o += gq_loc * 2ull;
                    std::memcpy(drow + o, srow + (gq_full + R * gk_loc) * 2ull, gk_loc * 2ull); o += gk_loc * 2ull;
                    std::memcpy(drow + o, srow + (gq_full + gk_full + R * gv_loc) * 2ull, gv_loc * 2ull);
                }
                stream_->upload(hb, 0, derived_w_buf_, conv_offs[b], taps * gconv_loc * 2ull);
                stream_->synchronize();
                bw_[b].gdp_conv = base + conv_offs[b];
            }
        } else if (tp_world_ > 1) {
            // mqa.wqkv: [q(4096), k(256), v(256)] x H (BF16) -> slice Q, replicate K+V
            raw = pack_->read(p + ".mqa.wqkv");
            const uint64_t row_b = H * 2ull;
            if (raw.size() != (mqa_q_full + mqa_kv_full) * row_b) {
                throw std::runtime_error("mistral5: unexpected mqa.wqkv size for " + p);
            }
            uint8_t* dst = static_cast<uint8_t*>(hb.data());
            std::memcpy(dst, raw.data() + R * mqa_q_l * row_b, mqa_q_l * row_b);
            std::memcpy(dst + mqa_q_l * row_b, raw.data() + mqa_q_full * row_b, mqa_kv_full * row_b);
            stream_->upload(hb, 0, derived_w_buf_, mqa_qkv_offs[b], (mqa_q_l + mqa_kv_full) * row_b);
            stream_->synchronize();
            bw_[b].mqa_wqkv = base + mqa_qkv_offs[b];
        }
        auto upload_row_f8 = [&](const std::string& tname, uint64_t n_full, uint64_t n_loc,
                                 uint64_t dst_w_off, uint64_t dst_sc_off, uint64_t& w_addr, uint64_t& sc_addr) {
            raw = pack_->read(tname);
            if (raw.size() != n_full * H * 2ull) {
                throw std::runtime_error("mistral5: unexpected size for " + tname);
            }
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(raw.data()) + R * n_loc * H;
            std::vector<uint16_t> sc_h(static_cast<size_t>(n_loc));
            quantize_bf16_to_f8_143_pc(sp, n_loc, H, static_cast<uint8_t*>(hb.data()), sc_h.data(), 1.0f);
            stream_->upload(hb, 0, derived_w_buf_, dst_w_off, n_loc * H);
            stream_->synchronize();
            std::memcpy(hb.data(), sc_h.data(), size_t(n_loc) * 2u);
            stream_->upload(hb, 0, derived_w_buf_, dst_sc_off, al256(n_loc * 2ull));
            stream_->synchronize();
            w_addr = base + dst_w_off;
            sc_addr = base + dst_sc_off;
        };
        if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            upload_row_f8(p + ".ffn.w1", cfg_.dense_inter, di_l,
                          ffn_w1_offs[b], ffn_w1_sc_offs[b], bw_[b].ffn_w1, bw_[b].ffn_w1_sc);
        } else if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
            raw = pack_->read(p + ".moe.gate");
            const float* fp = reinterpret_cast<const float*>(raw.data());
            const size_t n_el = size_t(cfg_.experts) * size_t(H);
            uint16_t* dst = hb.as<uint16_t>();
            for (size_t i = 0; i < n_el; ++i) dst[i] = f32_to_bf16_rne(fp[i]);
            uint8_t* hb_bytes = static_cast<uint8_t*>(hb.data());
            raw = pack_->read(p + ".moe.down");
            if (raw.size() != uint64_t(cfg_.moe_latent) * H * 2ull) {
                throw std::runtime_error("mistral5: unexpected moe.down size for " + p);
            }
            std::memcpy(hb_bytes + gate_bf16_bytes, raw.data(), raw.size());
            stream_->upload(hb, 0, derived_w_buf_, gate_offs[b], gate_down_bytes);
            stream_->synchronize();
            bw_[b].moe_gate_bf16 = base + gate_offs[b];
            bw_[b].moe_down = base + gate_offs[b] + gate_bf16_bytes;
            upload_row_f8(p + ".sh.w1", cfg_.shared_inter, si_l,
                          sh_w1_offs[b], sh_w1_sc_offs[b], bw_[b].sh_w1, bw_[b].sh_w1_sc);
        }
    }
    if (has_mtp_) {
        if (tp_world_ > 1) {
            raw = pack_->read("MTP.L0.mqa.wqkv");
            const uint64_t row_b = H * 2ull;
            if (raw.size() != (mqa_q_full + mqa_kv_full) * row_b) {
                throw std::runtime_error("mistral5: unexpected MTP.L0.mqa.wqkv size");
            }
            uint8_t* dst = static_cast<uint8_t*>(hb.data());
            std::memcpy(dst, raw.data() + R * mqa_q_l * row_b, mqa_q_l * row_b);
            std::memcpy(dst + mqa_q_l * row_b, raw.data() + mqa_q_full * row_b, mqa_kv_full * row_b);
            stream_->upload(hb, 0, derived_w_buf_, mtp_mqa_qkv_off, (mqa_q_l + mqa_kv_full) * row_b);
            stream_->synchronize();
            mtp_.l0.mqa_wqkv = base + mtp_mqa_qkv_off;
        }
        raw = pack_->read("MTP.L0.moe.gate");
        const float* fp = reinterpret_cast<const float*>(raw.data());
        const size_t n_el = size_t(cfg_.experts) * size_t(H);
        uint16_t* dst = hb.as<uint16_t>();
        for (size_t i = 0; i < n_el; ++i) dst[i] = f32_to_bf16_rne(fp[i]);
        uint8_t* hb_bytes = static_cast<uint8_t*>(hb.data());
        raw = pack_->read("MTP.L0.moe.down");
        if (raw.size() != uint64_t(cfg_.moe_latent) * H * 2ull) {
            throw std::runtime_error("mistral5: unexpected MTP.L0.moe.down size");
        }
        std::memcpy(hb_bytes + gate_bf16_bytes, raw.data(), raw.size());
        stream_->upload(hb, 0, derived_w_buf_, mtp_gate_off, gate_down_bytes);
        stream_->synchronize();
        mtp_.l0.moe_gate_bf16 = base + mtp_gate_off;
        mtp_.l0.moe_down = base + mtp_gate_off + gate_bf16_bytes;

        // Wave M5-P0.2 + Y1-a: quantize rank-balanced draft_vocab_loc rows of lm_head.weight [0..draft_vocab_)
        // BF16 -> FP8_143 + linear F32 row scales for MTP draft sampling. Target Verify & Prefill BF16 lm_head_w_
        // stays 100% full-vocab untouched. Quantized in <= 16384-row chunks through a <= 48 MiB HostBuffer.
        {
            const uint64_t Vd_loc = uint64_t(draft_vocab_loc());
            raw.resize(size_t(Vd_loc * H * 2ull));
            pack_->read_raw_rows("lm_head.weight", R * Vd_loc, Vd_loc, raw.data());
            const uint64_t chunk_rows = std::min<uint64_t>(Vd_loc, 16384ull);
            HostBuffer hb_lm(*dev_, std::max<uint64_t>(al256(chunk_rows * H), al256(Vd_loc * 4ull)));
            lm_head_f8_sc_host_.assign(size_t(Vd_loc), 1.0f);
            const uint16_t* src_lm = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t n0 = 0; n0 < Vd_loc; n0 += chunk_rows) {
                const uint64_t nr = std::min<uint64_t>(chunk_rows, Vd_loc - n0);
                quantize_bf16_to_f8_143_linear(src_lm + n0 * H, nr, H,
                                               static_cast<uint8_t*>(hb_lm.data()),
                                               lm_head_f8_sc_host_.data() + size_t(n0));
                stream_->upload(hb_lm, 0, derived_w_buf_, lm_head_f8_w_off + n0 * H, nr * H);
                stream_->synchronize();
            }
            std::memcpy(hb_lm.data(), lm_head_f8_sc_host_.data(), size_t(Vd_loc) * 4u);
            stream_->upload(hb_lm, 0, derived_w_buf_, lm_head_f8_sc_off, al256(Vd_loc * 4ull));
            stream_->synchronize();
            lm_head_f8_w_ = base + lm_head_f8_w_off;
            lm_head_f8_sc_ = base + lm_head_f8_sc_off;
            raw.clear();
            raw.shrink_to_fit();
        }
    }
}

void Mistral5Engine::load_tpc_and_mme(const std::string& tpc_obj_dir, const std::string& mme_desc_dir) {
    const std::string td = resolve_tpc_obj_dir(tpc_obj_dir, "m5_embed_wide_gaudi2.o");
    auto ld = [&](const char* name) -> uint64_t {
        const std::string path = td + "/" + name + ".o";
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("mistral5: missing TPC kernel object: " + path);
        }
        return rt_->load_tpc_elf(path);
    };

    if (!vliw_cache_) vliw_cache_ = std::make_unique<ops::VliwKernelCache>(*rt_);
    k_.embed_wide = ld("m5_embed_wide_gaudi2");
    k_.embed_wide_vl = ld("m5_embed_wide_vl_gaudi2");
    k_.wide_read_norm = ld("m5_wide_read_norm_gaudi2");
    k_.wide_read_norm_f8 = ld("m5_wide_read_norm_f8_gaudi2");
    k_.wide_write = ld("m5_wide_write_gaudi2");
    k_.clamped_relu2 = ld("m5_clamped_relu2_gaudi2");
    k_.pf_clamped_relu2 = ld("m5_pf_clamped_relu2_gaudi2");
    k_.clamped_relu2_f8s = ld("m5_clamped_relu2_f8s_gaudi2");
    k_.gdp_conv_silu_f8s = ld("m5_gdp_conv_silu_f8s_gaudi2");
    k_.gdp_recur_f32 = ld("m5_gdp_recur_f32_gaudi2");
    k_.gdp_conv_batch_f8s = ld("m5_gdp_conv_batch_f8s_gaudi2");
    k_.gdp_recur_multi = ld("m5_gdp_recur_multi_f32_gaudi2");
    k_.gdp_prep_qkv = ld("m5_gdp_prep_qkv_gaudi2");
    k_.gdp_recur_pf_f32 = ld("m5_gdp_recur_pf_f32_gaudi2");
    k_.pf_gdp_seq1 = ld("m5_pf_gdp_seq1_gaudi2");
    k_.gdp_y_transpose = ld("m5_gdp_y_transpose_gaudi2");
    k_.gdp_wy_db_prep = ld("m5_gdp_wy_db_prep_gaudi2");
    k_.gdp_wy_prep = ld("m5_gdp_wy_prep_gaudi2");
    k_.gdp_wy_solve_init = ld("m5_gdp_wy_solve_init_gaudi2");
    k_.gdp_wy_dbl_step = ld("m5_gdp_wy_dbl_step_gaudi2");
    k_.gdp_wy_s2_u = ld("m5_gdp_wy_s2_u_gaudi2");
    k_.gdp_wy_s2_upd = ld("m5_gdp_wy_s2_upd_gaudi2");
    k_.gdp_wy_y_out = ld("m5_gdp_wy_y_out_gaudi2");
    k_.gdp_onorm_f8s = ld("m5_gdp_onorm_f8s_gaudi2");
    k_.mqa_qkv_commit = ld("m5_mqa_qkv_commit_gaudi2");
    k_.layernorm = ld("m5_layernorm_gaudi2");
    k_.idx_score = ld("m5_idx_score_gaudi2");
    k_.idx_topk2048_pf1 = ld("m5_idx_topk2048_pf1_gaudi2");
    k_.idx_topk2048_pf2 = ld("m5_idx_topk2048_pf2_gaudi2");
    k_.idx_topk2048_pf_sqz = ld("m5_idx_topk2048_pf_sqz_gaudi2");
    k_.idx_topk2048_dec_vpu_radix = ld("m5_idx_topk2048_dec_vpu_radix_gaudi2");
    k_.idx_topk2048_dec_vpu_bm = ld("m5_idx_topk2048_dec_vpu_bm_gaudi2");
    k_.idx_topk2048_dec_vpu_emit = ld("m5_idx_topk2048_dec_vpu_emit_gaudi2");
    k_.mqa_gather_kv = ld("m5_mqa_gather_kv_gaudi2");
    k_.mqa_softmax = ld("m5_mqa_softmax_gaudi2");
    k_.route512 = ld("m5_route512_gaudi2");
    k_.f32_to_bf16 = ld("m5_f32_to_bf16_gaudi2");
    k_.moe_up_mxfp4 = ld("m5_moe_up_mxfp4_gaudi2");
    k_.moe_dn_mxfp4 = ld("m5_moe_dn_mxfp4_gaudi2");
    k_.moe_combine_norm = ld("m5_moe_combine_norm_gaudi2");
    k_.moe_pack_ar = ld("m5_moe_pack_ar_gaudi2");
    k_.moe_unpack_norm = ld("m5_moe_unpack_norm_gaudi2");
    k_.moe_plan = ld("m5_moe_plan_gaudi2");
    k_.moe_vup_mxfp4 = ld("m5_moe_vup_mxfp4_gaudi2");
    k_.moe_vdn_mxfp4 = ld("m5_moe_vdn_mxfp4_gaudi2");
    k_.moe_deq_sram = ld("m5_moe_deq_sram_gaudi2");
    k_.moe_pf_gather = ld("m5_moe_pf_gather_gaudi2");
    k_.moe_pf_scatter = ld("m5_moe_pf_scatter_gaudi2");
    k_.tp_ag_reduce = ld("m5_tp_ag_reduce_gaudi2");
    k_.tp_ag_wide_write = ld("m5_tp_ag_wide_write_gaudi2");
    k_.mtp_prep = ld("m5_mtp_prep_gaudi2");
    k_.rmsnorm = vliw_cache_->compile_or_get(ops::make_bf16_rmsnorm_spec());
    k_.bf16_add = ld("m5_bf16_add_gaudi2");
    k_.argmax_f32 = ld("m5_argmax_f32_gaudi2");
    // Wave M5-P0.2: on-device sampling primitives.
    k_.logits_topk_f32 = ld("m5_logits_topk_f32_gaudi2");
    k_.rmsnorm_f8 = ld("m5_rmsnorm_f8_gaudi2");
    k_.bf16_copy = ld("m5_bf16_copy_gaudi2");

    // Wave V2.1 / M5-P0.1: synthesize all 555 text MME templates natively (ICD-V2-1, zero Synapse).
    // mme_desc_dir is retained only for CLI/API compatibility and is no longer read.
    (void)mme_desc_dir;
    m5_detail::synthesize_m5_text_mme_templates(mme_);
    if (has_mtp_ && draft_vocab_ < cfg_.vocab) {
        const uint32_t N_draft = (tp_world_ == 1) ? (draft_vocab_ / 2u) : draft_vocab_loc();
        constexpr uint32_t kDraftMs[] = {1u, 2u, 4u, 8u};
        for (uint32_t m : kDraftMs) {
            GemmParams gp;
            gp.M = m;
            gp.N = N_draft;
            gp.K = cfg_.hidden;
            gp.dtype_in = DType::F8;
            gp.dtype_out = DType::F32;
            gp.trans_a = false;
            gp.trans_b = true;
            gp.batch = 1u;
            gp.fp8_bias_a = 7;
            gp.fp8_bias_b = 7;
            gp.fp8_bias_out = 7;
            gp.geometry = MmeGeometry::Auto;
            gp.name = "m5_draft_t" + std::to_string(m) + "_lmhead_f8";
            mme_.emplace(gp.name, MmeTemplate::synthesize(gp));
        }
    }
    const auto vstats = vliw_cache_->stats();
    std::fprintf(stderr,
                 "[mistral5] loaded 54 TPC ELF + %zu VLIW codegen (%zu B) + %zu native synthesized MME templates (zero-Synapse)\n",
                 vstats.compiled, vstats.total_isa_bytes, mme_.size());
}

void Mistral5Engine::alloc_scratch_and_slots() {
    const uint64_t H = cfg_.hidden;          // 3072
    const uint64_t S3 = cfg_.streams_width();// 9216
    const uint64_t T = kMaxPrefillChunk;     // 4096
    const uint64_t T_vl = kMaxVlPrefillChunk;// 128
    const uint64_t T_mtp = kMaxMtpPrefillChunk; // 512
    const uint64_t T_wy = 512ull;            // max sub-chunk for GDP WY recurrence scratch
    const uint64_t T_grp = 128ull;           // max T for grouped TPC MoE buffers (T>=128 uses Rolling-SRAM)
    const uint64_t J = cfg_.topk;            // 10
    const uint64_t V = cfg_.vocab;           // 262144
    const uint64_t VH = V / 2;               // 131072
    const uint64_t B = kMaxBatch;            // 8
    const uint64_t TV = kMaxVerifyTokens;    // 20 (5 * 4)
    const uint64_t gh_l = uint64_t(gdp_heads_loc());
    const uint64_t gconv_l = uint64_t(gdp_conv_dim_loc());
    const uint64_t gqkvg_l = uint64_t(gdp_qkvg_loc());
    const uint64_t gout_l = uint64_t(gdp_out_dim_loc());
    const uint64_t mq_l = uint64_t(mqa_q_loc());
    const uint64_t mqkv_l = uint64_t(mqa_qkv_loc());
    const uint64_t di_l = uint64_t(dense_inter_loc());
    const uint64_t mi_l = uint64_t(moe_inter_loc());
    const uint64_t si_l = uint64_t(shared_inter_loc());
    const uint64_t t_pad64_wy = (T_wy + 63ull) & ~63ull;
    const uint64_t m_pad_max = uint64_t(kMoeSramMPadMax);

    uint64_t cur = 0;
    auto alloc = [&](uint64_t& dst, uint64_t bytes) { dst = bump(cur, bytes); };

    // Persistent non-overlapping buffers (live across mixer / FFN / decode / MTP / logits).
    alloc(sc_.tok_ids, T * 4ull);
    alloc(sc_.vl_emb, H * T_vl * 2ull);
    alloc(sc_.vl_idx, T_vl * 4ull);
    alloc(sc_.pos0, T * 256ull);             // 256B slot per token up to kMaxPrefillChunk (128B-aligned)
    alloc(sc_.streams_a, S3 * T * 2ull);
    alloc(sc_.streams_b, S3 * T * 2ull);
    alloc(sc_.x_attn, H * T * 2ull);
    alloc(sc_.x_attn_f8, H * T);
    alloc(sc_.x_attn_sc, T * 4ull);
    alloc(sc_.x_sc, H * T * 2ull);
    alloc(sc_.x_ffn, H * T * 2ull);
    alloc(sc_.x_ffn_f8, H * T);
    alloc(sc_.x_ffn_sc, T * 4ull);
    alloc(sc_.upd_a, H * T * 2ull);
    alloc(sc_.upd_b, H * T * 2ull);
    alloc(sc_.gdp_in_sb, 20ull * 4ull);
    alloc(sc_.gdp_out_sb, 20ull * 4ull);
    alloc(sc_.h_final, H * T * 2ull);
    alloc(sc_.logits_lo, VH * TV * 4ull);
    alloc(sc_.logits_hi, VH * TV * 4ull);
    alloc(sc_.logits_full, V * 4ull);
    if (tp_world_ > 1) {
        alloc(sc_.logits_gather, V * TV * 4ull);
    }
    alloc(sc_.ar_send, (cfg_.moe_latent + H) * T * 2ull);
    alloc(sc_.ar_recv, (cfg_.moe_latent + H) * T * 2ull);
    if (tp_world_ > 1) {
        alloc(sc_.ag_buf, uint64_t(tp_world_) * (cfg_.moe_latent + H) * TV * 2ull);
        alloc(sc_.ag_buf_alt, uint64_t(tp_world_) * (cfg_.moe_latent + H) * TV * 2ull);
    }
    if (has_mtp_) {
        alloc(sc_.mtp_tok_ids, T_mtp * 4ull);
        alloc(sc_.mtp_pos0, T_mtp * 256ull);
        alloc(sc_.mtp_eh, 2ull * H * T_mtp * 2ull);
        alloc(sc_.mtp_x_m, H * T_mtp * 2ull);
        alloc(sc_.mtp_x_mid, H * T_mtp * 2ull);
        alloc(sc_.mtp_x_out, H * T_mtp * 2ull);
        alloc(sc_.mtp_h_final, H * T_mtp * 2ull);
        alloc(sc_.mtp_h_in, H * T_mtp * 2ull);
        alloc(sc_.mtp_draft_h, B * H * 2ull);
        alloc(sc_.mtp_trunk_h, B * H * 2ull);
    }
    alloc(sc_.arg_pv, 24ull * 4ull);
    alloc(sc_.arg_pi, 24ull * 4ull);
    alloc(sc_.arg_out, TV * 16ull);
    // Wave M5-P0.2: on-device top-K sampling scratch ([256/64, 6, kMaxVerifyTokens]) + FP8 lm_head act.
    const uint64_t T_tk = uint64_t(kM5TopkTCap);
    alloc(sc_.topk_part_val, 256ull * uint64_t(kM5TopkPartCap) * T_tk * 4ull);
    alloc(sc_.topk_part_idx, 256ull * uint64_t(kM5TopkPartCap) * T_tk * 4ull);
    alloc(sc_.topk_part_meta, 64ull * uint64_t(kM5TopkPartCap) * T_tk * 4ull);
    alloc(sc_.mtp_h_final_f8, H * T_tk);
    alloc(sc_.mtp_h_final_sc, T_tk * 4ull);
    // Wave M5-P2: MoE routing/schedule tables moved out of Branch-4 overlay into persist so that
    // hoisted route512 (in gdp_pre[1] / mqa_pre[1]) and Rolling-SRAM gather/scatter stay live across
    // later Branch-1/2/3 overlay reuse. (sc_.rlogits_f32 + sc_.moe_lat remain in Branch-4 overlay.)
    alloc(sc_.top_idx_i32, J * T * 4ull);
    alloc(sc_.top_rw_f32, J * T * 4ull);
    alloc(sc_.moe_exp_ids, 528ull * 4ull);
    alloc(sc_.moe_cur_layer, 4ull);
    alloc(sc_.moe_gather_tok, m_pad_max * 4ull);
    alloc(sc_.moe_scatter_pos, J * T * 4ull);

    // Wave M5-P0.1: 4-way phase-disjoint HBM scratch overlay
    // (GDP mixer | MQA+DSA mixer | Dense FFN | MoE FFN never overlap in time).
    const uint64_t ov_base = cur;
    uint64_t ov_end = ov_base;
    auto start_branch = [&]() { cur = ov_base; };
    auto end_branch = [&]() { if (cur > ov_end) ov_end = cur; };

    // Branch 1: GDP mixer
    start_branch();
    alloc(sc_.qkvg, gqkvg_l * T * 2ull);
    alloc(sc_.qkv_c, gconv_l * T * 2ull);
    alloc(sc_.db, 128ull * T * 2ull);
    alloc(sc_.y_gdp, 64ull * gh_l * T * 4ull);
    alloc(sc_.gdp_prep_qk, 512ull * gh_l * T_wy * 4ull);
    alloc(sc_.gdp_prep_db, 256ull * gh_l * T_wy * 4ull);
    alloc(sc_.gdp_y_t, t_pad64_wy * 64ull * gh_l * 4ull);
    alloc(sc_.gdp_ssm_tmp[0], 128ull * 64ull * gh_l * 4ull);
    alloc(sc_.gdp_ssm_tmp[1], 128ull * 64ull * gh_l * 4ull);
    alloc(sc_.og_gdp, gout_l * T * 2ull);
    end_branch();
    const uint64_t ov_gdp = cur - ov_base;

    // Branch 2: MQA + DSA mixer
    start_branch();
    alloc(sc_.mqa_qkv, mqkv_l * T * 2ull);
    alloc(sc_.mqa_q, mq_l * T * 2ull);
    alloc(sc_.mqa_o, mq_l * T * 2ull);
    const uint64_t idx_s_cap = (uint64_t(kv_cap_) + 65535ull) & ~65535ull;
    const uint64_t tnz_s = uint64_t(m5_detail::idx_tnz_stride(uint32_t(idx_s_cap)));
    alloc(sc_.mqa_scores_f32, 2048ull * uint64_t(mqa_heads_loc()) * 32ull * 4ull);
    alloc(sc_.mqa_probs_bf16, 2048ull * uint64_t(mqa_heads_loc()) * 32ull * 2ull);
    alloc(sc_.mqa_k_sel, 2ull * 256ull * 2048ull * 8ull * 2ull);
    alloc(sc_.mqa_v_sel, 2ull * 256ull * 2048ull * 8ull * 2ull);
    alloc(sc_.idx_q_in, H * 32ull * 2ull);
    alloc(sc_.idx_iq, 512ull * 32ull * 2ull);
    alloc(sc_.idx_ikw, 132ull * T * 2ull);
    alloc(sc_.idx_raw_f32, std::max<uint64_t>(65536ull * 4ull, 16384ull * 4ull * 32ull) * 4ull);
    alloc(sc_.idx_sc_u16, idx_s_cap * 32ull * 2ull);
    alloc(sc_.idx_tile_max_u16, (idx_s_cap / 128ull) * 32ull * 2ull);
    alloc(sc_.idx_bm, (idx_s_cap / 16ull) * 32ull * 4ull);
    alloc(sc_.idx_tnz, tnz_s * 32ull * 4ull);
    alloc(sc_.idx_pf_meta, 64ull * 32ull * 4ull);
    alloc(sc_.idx_topk_hist, 256ull * 24ull * 4ull);
    alloc(sc_.idx_topk_lo, 256ull * 24ull * 4ull);
    alloc(sc_.idx_topk_tmp, 2048ull * 24ull * 4ull);
    alloc(sc_.idx_topk_cnt, 64ull * 24ull * 4ull);
    alloc(sc_.idx_sel_i32, 2048ull * 32ull * 4ull);
    end_branch();
    const uint64_t ov_mqa = cur - ov_base;

    // Branch 3: Dense FFN
    start_branch();
    alloc(sc_.dense_h1, di_l * T * 2ull);
    alloc(sc_.dense_a1, di_l * T * 2ull);
    end_branch();
    const uint64_t ov_dense = cur - ov_base;

    // Branch 4: MoE FFN (moe_a_sorted aliases moe_h_sorted for in-place clamped_relu2)
    start_branch();
    alloc(sc_.rlogits_f32, cfg_.experts * T * 4ull);
    alloc(sc_.moe_grp_i32, 1024ull * 4ull * 4ull);
    alloc(sc_.moe_meta_i32, 64ull * 4ull);
    alloc(sc_.moe_lat, cfg_.moe_latent * T * 2ull);
    alloc(sc_.moe_act, mi_l * J * T_grp * 2ull);
    alloc(sc_.moe_ys, cfg_.moe_latent * J * 4ull * T_grp * 2ull);
    alloc(sc_.moe_comb, cfg_.moe_latent * T * 2ull);
    alloc(sc_.moe_x_sorted, cfg_.moe_latent * m_pad_max * 2ull);
    alloc(sc_.moe_h_sorted, mi_l * m_pad_max * 2ull);
    alloc(sc_.moe_y_sorted, cfg_.moe_latent * m_pad_max * 2ull);
    alloc(sc_.sh_h1, si_l * T * 2ull);
    alloc(sc_.sh_a1, si_l * T * 2ull);
    end_branch();
    const uint64_t ov_moe = cur - ov_base;

    // Commit 1 (Y3): decode-only MoE scratch. Placed in the overlay tail after
    // max(ov_gdp, ov_mqa) so it NEVER overlaps the GDP or MQA mixers; the ~5.4 MiB tail is far
    // below ov_moe, so ov_end (and therefore +0 B HBM) is unaffected.
    {
        const uint64_t T_dec = 32ull;
        cur = ov_base + std::max(ov_gdp, ov_mqa);
        alloc(sc_.dec_moe_gd_f32, (cfg_.experts + cfg_.moe_latent) * T_dec * 4ull);
        alloc(sc_.dec_moe_lat, cfg_.moe_latent * T_dec * 2ull);
        alloc(sc_.dec_moe_grp_i32, 512ull * 4ull * 4ull);
        alloc(sc_.dec_moe_meta_i32, 64ull * 4ull);
        alloc(sc_.dec_moe_act, mi_l * J * T_dec * 2ull);
        alloc(sc_.dec_moe_ys, cfg_.moe_latent * J * 4ull * T_dec * 2ull);
        alloc(sc_.dec_moe_comb, cfg_.moe_latent * T_dec * 2ull);
        alloc(sc_.dec_sh_h1, si_l * T_dec * 2ull);
        alloc(sc_.dec_sh_a1, si_l * T_dec * 2ull);
        end_branch();
    }

    cur = ov_end;
    std::fprintf(stderr,
                 "[mistral5] scratch arena tp=%d T=%llu: persist=%.1f MiB + overlay=%.1f MiB "
                 "(gdp=%.1f mqa=%.1f dense=%.1f moe=%.1f) = %.1f MiB\n",
                 tp_world_, static_cast<unsigned long long>(T),
                 double(ov_base) / (1024.0 * 1024.0),
                 double(ov_end - ov_base) / (1024.0 * 1024.0),
                 double(ov_gdp) / (1024.0 * 1024.0),
                 double(ov_mqa) / (1024.0 * 1024.0),
                 double(ov_dense) / (1024.0 * 1024.0),
                 double(ov_moe) / (1024.0 * 1024.0),
                 double(cur) / (1024.0 * 1024.0));

    scratch_buf_ = DeviceBuffer(*dev_, cur);
    const uint64_t base = scratch_buf_.address();
    auto fix = [&](uint64_t& a) { a += base; };
    fix(sc_.tok_ids); fix(sc_.vl_emb); fix(sc_.vl_idx); fix(sc_.pos0); fix(sc_.streams_a); fix(sc_.streams_b);
    fix(sc_.x_attn); fix(sc_.x_attn_f8); fix(sc_.x_attn_sc);
    fix(sc_.x_sc);
    fix(sc_.x_ffn); fix(sc_.x_ffn_f8); fix(sc_.x_ffn_sc); fix(sc_.upd_a); fix(sc_.upd_b);
    fix(sc_.qkvg); fix(sc_.qkv_c); fix(sc_.db); fix(sc_.y_gdp);
    fix(sc_.gdp_prep_qk); fix(sc_.gdp_prep_db); fix(sc_.gdp_y_t);
    fix(sc_.gdp_ssm_tmp[0]); fix(sc_.gdp_ssm_tmp[1]); fix(sc_.og_gdp);
    fix(sc_.mqa_qkv); fix(sc_.mqa_q); fix(sc_.mqa_o);
    fix(sc_.mqa_scores_f32); fix(sc_.mqa_probs_bf16); fix(sc_.mqa_k_sel); fix(sc_.mqa_v_sel);
    fix(sc_.idx_q_in); fix(sc_.idx_iq); fix(sc_.idx_ikw);
    fix(sc_.idx_raw_f32); fix(sc_.idx_sc_u16);
    fix(sc_.idx_tile_max_u16); fix(sc_.idx_bm); fix(sc_.idx_tnz); fix(sc_.idx_pf_meta);
    fix(sc_.idx_topk_hist); fix(sc_.idx_topk_lo); fix(sc_.idx_topk_tmp); fix(sc_.idx_topk_cnt);
    fix(sc_.idx_sel_i32);
    fix(sc_.dense_h1); fix(sc_.dense_a1);
    fix(sc_.rlogits_f32); fix(sc_.top_idx_i32); fix(sc_.top_rw_f32);
    fix(sc_.moe_grp_i32); fix(sc_.moe_meta_i32);
    fix(sc_.gdp_in_sb); fix(sc_.gdp_out_sb);
    fix(sc_.moe_lat); fix(sc_.moe_act); fix(sc_.moe_ys); fix(sc_.moe_comb);
    fix(sc_.moe_exp_ids); fix(sc_.moe_cur_layer); fix(sc_.moe_gather_tok); fix(sc_.moe_scatter_pos);
    fix(sc_.moe_x_sorted); fix(sc_.moe_h_sorted); fix(sc_.moe_y_sorted);
    sc_.moe_a_sorted = sc_.moe_h_sorted;  // in-place clamped_relu2 overlay
    fix(sc_.sh_h1); fix(sc_.sh_a1); fix(sc_.h_final);
    fix(sc_.dec_moe_gd_f32); fix(sc_.dec_moe_lat); fix(sc_.dec_moe_grp_i32);
    fix(sc_.dec_moe_meta_i32); fix(sc_.dec_moe_act); fix(sc_.dec_moe_ys);
    fix(sc_.dec_moe_comb); fix(sc_.dec_sh_h1); fix(sc_.dec_sh_a1);
    fix(sc_.logits_lo); fix(sc_.logits_hi); fix(sc_.logits_full);
    if (tp_world_ > 1) fix(sc_.logits_gather);
    fix(sc_.ar_send); fix(sc_.ar_recv);
    if (tp_world_ > 1) fix(sc_.ag_buf);
    if (tp_world_ > 1) fix(sc_.ag_buf_alt);
    if (has_mtp_) {
        fix(sc_.mtp_tok_ids); fix(sc_.mtp_pos0);
        fix(sc_.mtp_eh); fix(sc_.mtp_x_m); fix(sc_.mtp_x_mid); fix(sc_.mtp_x_out);
        fix(sc_.mtp_h_final); fix(sc_.mtp_h_in); fix(sc_.mtp_draft_h); fix(sc_.mtp_trunk_h);
    }
    fix(sc_.arg_pv); fix(sc_.arg_pi); fix(sc_.arg_out);
    fix(sc_.topk_part_val); fix(sc_.topk_part_idx); fix(sc_.topk_part_meta);
    fix(sc_.mtp_h_final_f8); fix(sc_.mtp_h_final_sc);

    // Unified layer-outermost GDP state pools (exact +0 B HBM vs per-slot buffers):
    //   conv: BF16 [n_gdp, num_sb, 3, gconv_loc]
    //   ssm : F32  [n_gdp, num_sb, gh_loc, 64, 128]
    const uint64_t conv_layer_b = uint64_t(cfg_.gdp_conv_kernel - 1) * uint64_t(gdp_conv_dim_loc()) * 2ull;
    const uint64_t ssm_layer_b = uint64_t(gdp_heads_loc()) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * 4ull;
    const uint64_t num_sb = uint64_t(num_state_banks());
    const uint64_t n_mqa_tot = uint64_t(n_mqa_total());

    gdp_conv_pool_ = DeviceBuffer(*dev_, uint64_t(n_gdp_) * num_sb * conv_layer_b);
    gdp_ssm_pool_ = DeviceBuffer(*dev_, uint64_t(n_gdp_) * num_sb * ssm_layer_b);

    dummy_slot_ = max_slots_;
    slots_.resize(max_slots_ + 1u);

    // 1. Dedicated 2048-row dummy sink buffers (22.5 MiB total with MTP).
    {
        const uint64_t dcap = 2048ull;
        const uint64_t kv_lb = dcap * uint64_t(cfg_.head_dim) * 2ull;
        const uint64_t ik_lb = dcap * uint64_t(cfg_.index_head_dim) * 2ull;
        dummy_k_buf_ = DeviceBuffer(*dev_, n_mqa_tot * kv_lb);
        dummy_v_buf_ = DeviceBuffer(*dev_, n_mqa_tot * kv_lb);
        dummy_ik_buf_ = DeviceBuffer(*dev_, n_mqa_tot * ik_lb);
        const uint64_t sb0 = uint64_t(sb_index(dummy_slot_, 0));
        const uint64_t span_c = uint64_t(M5SlotState::kStateBanks) * conv_layer_b;
        const uint64_t span_s = uint64_t(M5SlotState::kStateBanks) * ssm_layer_b;
        for (uint32_t gi = 0; gi < n_gdp_; ++gi) {
            stream_->zero(gdp_conv_pool_, (uint64_t(gi) * num_sb + sb0) * conv_layer_b, span_c);
            stream_->zero(gdp_ssm_pool_, (uint64_t(gi) * num_sb + sb0) * ssm_layer_b, span_s);
        }
        stream_->zero(dummy_k_buf_, 0, dummy_k_buf_.size());
        stream_->zero(dummy_v_buf_, 0, dummy_v_buf_.size());
        stream_->zero(dummy_ik_buf_, 0, dummy_ik_buf_.size());
        if (has_mtp_) {
            slots_[dummy_slot_].last_h_final = DeviceBuffer(*dev_, al256(H * 2ull));
            stream_->zero(slots_[dummy_slot_].last_h_final, 0, slots_[dummy_slot_].last_h_final.size());
        }
        slots_[dummy_slot_].kv_cap = 2048u;
        slots_[dummy_slot_].kv_base = dummy_k_buf_.address();
        stream_->synchronize();
    }

    // 2. Wave V2.3: Shared dynamic 256-token PagedKvBlockPool (TP-synchronized block count).
    {
        const PagedKvPoolConfig kv_cfg = PagedKvPoolConfig::block_256(
            uint32_t(n_mqa_tot), cfg_.head_dim, cfg_.index_head_dim, kv_cap_);
        const uint64_t static_blocks = uint64_t(max_slots_) * ((uint64_t(kv_cap_) + 255ull) / 256ull);
        const uint64_t free_b = dev_->info().free_bytes;
        const uint64_t safety_margin = 6ull << 30;  // 6 GiB headroom (HPU Pixtral 3.5 GiB + SCAL + code_pool)
        const uint64_t avail_b = (free_b > safety_margin) ? (free_b - safety_margin) : (free_b * 80ull / 100ull);
        uint64_t avail_blocks = avail_b / kv_cfg.frame_bytes;
        if (tp_world_ > 1 && coord_ != nullptr) {
            coord_->board().rank_checksums[tp_rank_] = avail_blocks;
            coord_->barrier();
            uint64_t min_avail = avail_blocks;
            for (int r = 0; r < tp_world_; ++r) {
                min_avail = std::min(min_avail, coord_->board().rank_checksums[r]);
            }
            coord_->barrier();
            avail_blocks = min_avail;
        }
        uint64_t pool_blocks64 = std::min<uint64_t>(static_blocks, avail_blocks);
        if (pool_blocks64 < static_blocks && pool_blocks64 >= 16ull) {
            pool_blocks64 = (pool_blocks64 / 16ull) * 16ull;
        }
        if (pool_blocks64 < 16ull) {
            throw std::runtime_error("mistral5: insufficient free HBM for dynamic KV pool (blocks=" +
                                     std::to_string(pool_blocks64) + ")");
        }
        const uint32_t pool_blocks = uint32_t(pool_blocks64);
        kv_pool_buf_ = DeviceBuffer(*dev_, uint64_t(pool_blocks) * kv_cfg.frame_bytes);
        kv_pool_.init(kv_cfg, max_slots_, pool_blocks, kv_pool_buf_.address());
    }

    for (uint32_t s = 0; s < max_slots_; ++s) {
        auto& sl = slots_[s];
        sl.kv_cap = 0u;
        sl.kv_base = 0ull;
        if (has_mtp_) {
            sl.last_h_final = DeviceBuffer(*dev_, al256(H * 2ull));
        }
        reset_slot(s);
    }

    // Register the collective scratch buffers with the comm backend (no-op on HCL).
    if (comm_) {
        comm_->attach_direct_runtime(rt_.get());
        const uint64_t ar_recv_bytes = (cfg_.moe_latent + H) * T * 2ull;
        if (sc_.ar_recv != 0 && ar_recv_bytes > 0) comm_->register_buffer(sc_.ar_recv, size_t(ar_recv_bytes));
        const uint64_t logits_full_bytes = V * 4ull;
        if (sc_.logits_full != 0 && logits_full_bytes > 0) {
            comm_->register_buffer(sc_.logits_full, size_t(logits_full_bytes));
        }
        const uint64_t ag_buf_bytes = uint64_t(tp_world_) * (cfg_.moe_latent + H) * TV * 2ull;
        if (sc_.ag_buf != 0 && ag_buf_bytes > 0) comm_->register_buffer(sc_.ag_buf, size_t(ag_buf_bytes));
        if (sc_.ag_buf_alt != 0 && ag_buf_bytes > 0) comm_->register_buffer(sc_.ag_buf_alt, size_t(ag_buf_bytes));
        const uint64_t logits_gather_bytes = V * TV * 4ull;
        if (sc_.logits_gather != 0 && logits_gather_bytes > 0) {
            comm_->register_buffer(sc_.logits_gather, size_t(logits_gather_bytes));
        }
    }
}

void Mistral5Engine::reset_slot(uint32_t slot) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: slot out of range");
    auto& sl = slots_[slot];
    sl.pos = 0;
    sl.state_bank = 0;
    sl.has_last_h = false;
    sl.last_h_host.clear();
    sl.history.clear();
    if (kv_pool_.initialized()) {
        kv_pool_.release_slot(slot);
    }
    sl.kv_cap = 0u;
    sl.kv_base = 0ull;
    const uint64_t conv_layer_b = uint64_t(cfg_.gdp_conv_kernel - 1) * uint64_t(gdp_conv_dim_loc()) * 2ull;
    const uint64_t ssm_layer_b = uint64_t(gdp_heads_loc()) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * 4ull;
    const uint64_t num_sb = uint64_t(num_state_banks());
    const uint64_t sb0 = uint64_t(sb_index(slot, 0));
    const uint64_t span_c = uint64_t(M5SlotState::kStateBanks) * conv_layer_b;
    const uint64_t span_s = uint64_t(M5SlotState::kStateBanks) * ssm_layer_b;
    for (uint32_t gi = 0; gi < n_gdp_; ++gi) {
        stream_->zero(gdp_conv_pool_, (uint64_t(gi) * num_sb + sb0) * conv_layer_b, span_c);
        stream_->zero(gdp_ssm_pool_, (uint64_t(gi) * num_sb + sb0) * ssm_layer_b, span_s);
    }
    if (has_mtp_) stream_->zero(sl.last_h_final, 0, sl.last_h_final.size());
    stream_->synchronize();
}

void Mistral5Engine::reset_slot_prompt_history(uint32_t slot, std::span<const int32_t> prompt_tokens) {
    if (slot >= max_slots_ || tp_rank_ != 0) return;
    slots_[slot].history.reset_with_prompt(prompt_tokens.data(), prompt_tokens.size());
}

namespace {

constexpr size_t kM5PdmaChunkBytes = 16u << 20;
constexpr size_t kM5PdmaChunkXfers = 256u;

void flush_pdma_d2h_chunked(DirectRuntime& rt,
                            std::vector<DirectRuntime::PdmaD2H>& batch,
                            size_t& batch_bytes,
                            uint64_t src, void* dst, uint32_t bytes,
                            bool force_flush = false) {
    if (bytes > 0u) {
        if (!batch.empty() &&
            (batch.size() >= kM5PdmaChunkXfers || batch_bytes + bytes > kM5PdmaChunkBytes)) {
            rt.pdma_d2h_scatter_sync(batch);
            batch.clear();
            batch_bytes = 0u;
        }
        batch.push_back(DirectRuntime::PdmaD2H{src, dst, bytes});
        batch_bytes += bytes;
    }
    if (force_flush && !batch.empty()) {
        rt.pdma_d2h_scatter_sync(batch);
        batch.clear();
        batch_bytes = 0u;
    }
}

void flush_pdma_h2d_chunked(DirectRuntime& rt,
                            std::vector<DirectRuntime::PdmaH2D>& batch,
                            size_t& batch_bytes,
                            const void* src, uint64_t dst, uint32_t bytes,
                            bool force_flush = false) {
    if (bytes > 0u) {
        if (!batch.empty() &&
            (batch.size() >= kM5PdmaChunkXfers || batch_bytes + bytes > kM5PdmaChunkBytes)) {
            rt.pdma_h2d_scatter_sync(batch);
            batch.clear();
            batch_bytes = 0u;
        }
        batch.push_back(DirectRuntime::PdmaH2D{src, dst, bytes});
        batch_bytes += bytes;
    }
    if (force_flush && !batch.empty()) {
        rt.pdma_h2d_scatter_sync(batch);
        batch.clear();
        batch_bytes = 0u;
    }
}

}  // namespace

M5PrefixLayout Mistral5Engine::prefix_layout() const noexcept {
    M5PrefixLayout l;
    l.n_mqa = n_mqa_;
    l.has_mtp = has_mtp_ ? 1u : 0u;
    l.n_gdp = n_gdp_;
    l.head_dim = cfg_.head_dim;
    l.index_head_dim = cfg_.index_head_dim;
    l.hidden = cfg_.hidden;
    l.gdp_conv_layer_bytes = uint32_t(uint64_t(cfg_.gdp_conv_kernel - 1u) * uint64_t(gdp_conv_dim_loc()) * 2ull);
    l.gdp_ssm_layer_bytes = uint32_t(uint64_t(gdp_heads_loc()) * uint64_t(cfg_.gdp_v_dim) * uint64_t(cfg_.gdp_k_dim) * 4ull);
    l.tp_rank = uint32_t(tp_rank_);
    l.tp_world = uint32_t(tp_world_);
    return l;
}

void Mistral5Engine::export_kv_blocks(uint32_t slot,
                                      const std::vector<uint32_t>& block_indices,
                                      const std::vector<uint8_t*>& dst_blocks,
                                      const std::vector<uint64_t>* dst_dev_vas) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: export_kv_blocks slot out of range");
    if (block_indices.size() != dst_blocks.size()) {
        throw std::invalid_argument("mistral5: export_kv_blocks size mismatch");
    }
    if (block_indices.empty()) return;
    const M5PrefixLayout lay = prefix_layout();
    const uint32_t B = M5PrefixLayout::kBlockTokens;
    const uint32_t kv_row_b = cfg_.head_dim * 2u;        // 512 B
    const uint32_t ik_row_b = cfg_.index_head_dim * 2u;  // 256 B
    const uint64_t k_blk_b = uint64_t(B) * kv_row_b;     // 131,072 B
    const uint64_t v_off_b = k_blk_b;
    const uint64_t ik_off_b = k_blk_b * 2ull;            // 262,144 B
    const uint64_t layer_b = lay.layer_block_bytes();    // 327,680 B
    const uint32_t pos = slots_[slot].pos;

    bool use_zc = (dst_dev_vas != nullptr && dst_dev_vas->size() == dst_blocks.size());
    if (use_zc) {
        for (uint64_t va : *dst_dev_vas) {
            if (va == 0ull) { use_zc = false; break; }
        }
    }
    if (use_zc) {
        std::vector<DirectRuntime::PdmaDevVaXfer> zc;
        zc.reserve(block_indices.size() * lay.n_mqa_tot() * 3u);
        for (size_t idx = 0u; idx < block_indices.size(); ++idx) {
            const uint32_t bi = block_indices[idx];
            if (!dst_blocks[idx]) throw std::invalid_argument("mistral5: export_kv_blocks null destination");
            if (uint64_t(bi + 1u) * B > uint64_t(pos)) {
                throw std::out_of_range("mistral5: export_kv_blocks block beyond slot pos");
            }
            const uint64_t blk_va = (*dst_dev_vas)[idx];
            const uint32_t dev_row_main = bi * B;
            for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
                const uint64_t lva = blk_va + uint64_t(mi) * layer_b;
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b, lva, B * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b, lva + v_off_b, B * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b, lva + ik_off_b, B * ik_row_b});
            }
            if (has_mtp_) {
                const uint32_t mi = n_mqa_;
                const uint32_t n_rows = (bi == 0u) ? (B - 1u) : B;
                const uint32_t dev_row_mtp = (bi == 0u) ? 0u : (bi * B - 1u);
                const uint64_t lva = blk_va + uint64_t(mi) * layer_b;
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b, lva, n_rows * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b, lva + v_off_b, n_rows * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b, lva + ik_off_b, n_rows * ik_row_b});
            }
        }
        rt_->pdma_d2h_devva_scatter_sync(zc);
        if (has_mtp_) {
            for (size_t idx = 0u; idx < block_indices.size(); ++idx) {
                if (block_indices[idx] == 0u) {
                    const uint32_t n_rows = B - 1u;
                    uint8_t* ld = dst_blocks[idx] + uint64_t(n_mqa_) * layer_b;
                    std::memset(ld + uint64_t(n_rows) * kv_row_b, 0, kv_row_b);
                    std::memset(ld + v_off_b + uint64_t(n_rows) * kv_row_b, 0, kv_row_b);
                    std::memset(ld + ik_off_b + uint64_t(n_rows) * ik_row_b, 0, ik_row_b);
                }
            }
        }
        return;
    }

    std::vector<DirectRuntime::PdmaD2H> xfers;
    xfers.reserve(std::min<size_t>(kM5PdmaChunkXfers, block_indices.size() * lay.n_mqa_tot() * 3u));
    size_t batch_bytes = 0u;
    for (size_t idx = 0u; idx < block_indices.size(); ++idx) {
        const uint32_t bi = block_indices[idx];
        uint8_t* blk_dst = dst_blocks[idx];
        if (!blk_dst) throw std::invalid_argument("mistral5: export_kv_blocks null destination");
        if (uint64_t(bi + 1u) * B > uint64_t(pos)) {
            throw std::out_of_range("mistral5: export_kv_blocks block beyond slot pos");
        }
        const uint32_t dev_row_main = bi * B;
        for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
            uint8_t* ld = blk_dst + uint64_t(mi) * layer_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   ld, B * kv_row_b);
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   ld + v_off_b, B * kv_row_b);
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b,
                                   ld + ik_off_b, B * ik_row_b);
        }
        if (has_mtp_) {
            const uint32_t mi = n_mqa_;
            const uint32_t n_rows = (bi == 0u) ? (B - 1u) : B;
            const uint32_t dev_row_mtp = (bi == 0u) ? 0u : (bi * B - 1u);
            uint8_t* ld = blk_dst + uint64_t(mi) * layer_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   ld, n_rows * kv_row_b);
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   ld + v_off_b, n_rows * kv_row_b);
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b,
                                   ld + ik_off_b, n_rows * ik_row_b);
            if (bi == 0u) {
                // Zero unused 256th row in block-0 MTP slice for deterministic CRC32.
                std::memset(ld + uint64_t(n_rows) * kv_row_b, 0, kv_row_b);
                std::memset(ld + v_off_b + uint64_t(n_rows) * kv_row_b, 0, kv_row_b);
                std::memset(ld + ik_off_b + uint64_t(n_rows) * ik_row_b, 0, ik_row_b);
            }
        }
    }
    flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes, 0ull, nullptr, 0u, /*force_flush=*/true);
}

void Mistral5Engine::import_kv_blocks(uint32_t slot,
                                      uint32_t start_block,
                                      const std::vector<const uint8_t*>& src_blocks,
                                      const std::vector<uint64_t>* src_dev_vas) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: import_kv_blocks slot out of range");
    if (src_blocks.empty()) return;
    const M5PrefixLayout lay = prefix_layout();
    const uint32_t B = M5PrefixLayout::kBlockTokens;
    const uint32_t kv_row_b = cfg_.head_dim * 2u;
    const uint32_t ik_row_b = cfg_.index_head_dim * 2u;
    const uint64_t k_blk_b = uint64_t(B) * kv_row_b;
    const uint64_t v_off_b = k_blk_b;
    const uint64_t ik_off_b = k_blk_b * 2ull;
    const uint64_t layer_b = lay.layer_block_bytes();
    const uint64_t req_tokens = uint64_t(start_block + src_blocks.size()) * B;
    if (req_tokens > uint64_t(kv_cap_)) {
        throw std::out_of_range("mistral5: import_kv_blocks exceeds kv_cap");
    }
    ensure_slot_kv_cap(slot, uint32_t(req_tokens));

    bool use_zc = (src_dev_vas != nullptr && src_dev_vas->size() == src_blocks.size());
    if (use_zc) {
        for (uint64_t va : *src_dev_vas) {
            if (va == 0ull) { use_zc = false; break; }
        }
    }
    if (use_zc) {
        std::vector<DirectRuntime::PdmaDevVaXfer> zc;
        zc.reserve(src_blocks.size() * lay.n_mqa_tot() * 3u);
        for (size_t idx = 0u; idx < src_blocks.size(); ++idx) {
            const uint32_t bi = start_block + uint32_t(idx);
            const uint64_t blk_va = (*src_dev_vas)[idx];
            const uint32_t dev_row_main = bi * B;
            for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
                const uint64_t lva = blk_va + uint64_t(mi) * layer_b;
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva, k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b, B * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva + v_off_b, v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b, B * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva + ik_off_b, ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b, B * ik_row_b});
            }
            if (has_mtp_) {
                const uint32_t mi = n_mqa_;
                const uint32_t n_rows = (bi == 0u) ? (B - 1u) : B;
                const uint32_t dev_row_mtp = (bi == 0u) ? 0u : (bi * B - 1u);
                const uint64_t lva = blk_va + uint64_t(mi) * layer_b;
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva, k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b, n_rows * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva + v_off_b, v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b, n_rows * kv_row_b});
                zc.push_back(DirectRuntime::PdmaDevVaXfer{
                    lva + ik_off_b, ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b, n_rows * ik_row_b});
            }
        }
        rt_->pdma_h2d_devva_scatter_sync(zc);
        return;
    }

    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(std::min<size_t>(kM5PdmaChunkXfers, src_blocks.size() * lay.n_mqa_tot() * 3u));
    size_t batch_bytes = 0u;
    for (size_t idx = 0u; idx < src_blocks.size(); ++idx) {
        const uint32_t bi = start_block + uint32_t(idx);
        const uint8_t* blk_src = src_blocks[idx];
        if (!blk_src) throw std::invalid_argument("mistral5: import_kv_blocks null source");
        const uint32_t dev_row_main = bi * B;
        for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
            const uint8_t* ls = blk_src + uint64_t(mi) * layer_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls, k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   B * kv_row_b);
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls + v_off_b, v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   B * kv_row_b);
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls + ik_off_b, ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b,
                                   B * ik_row_b);
        }
        if (has_mtp_) {
            const uint32_t mi = n_mqa_;
            const uint32_t n_rows = (bi == 0u) ? (B - 1u) : B;
            const uint32_t dev_row_mtp = (bi == 0u) ? 0u : (bi * B - 1u);
            const uint8_t* ls = blk_src + uint64_t(mi) * layer_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls, k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   n_rows * kv_row_b);
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls + v_off_b, v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   n_rows * kv_row_b);
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   ls + ik_off_b, ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b,
                                   n_rows * ik_row_b);
        }
    }
    flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes, nullptr, 0ull, 0u, /*force_flush=*/true);
}

void Mistral5Engine::export_boundary_state(uint32_t slot, M5BoundarySnapshot& out) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: export_boundary_state slot out of range");
    const auto& sl = slots_[slot];
    const M5PrefixLayout lay = prefix_layout();
    const uint32_t pos = sl.pos;
    const uint32_t B = M5PrefixLayout::kBlockTokens;
    const uint32_t nb = pos / B;
    const uint32_t tail = pos % B;
    const uint32_t kv_row_b = cfg_.head_dim * 2u;
    const uint32_t ik_row_b = cfg_.index_head_dim * 2u;

    out = M5BoundarySnapshot{};
    out.prefix_len = pos;
    out.tail_kv.resize(size_t(lay.tail_kv_bytes(pos)));
    out.gdp_conv.resize(size_t(lay.gdp_conv_bytes()));
    out.gdp_ssm.resize(size_t(lay.gdp_ssm_bytes()));

    std::vector<DirectRuntime::PdmaD2H> xfers;
    xfers.reserve(size_t(n_gdp_ * 2u + lay.n_mqa_tot() * 3u));
    size_t batch_bytes = 0u;

    if (tail > 0u) {
        size_t off = 0u;
        const uint32_t dev_row_main = nb * B;
        for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   out.tail_kv.data() + off, tail * kv_row_b);
            off += size_t(tail) * kv_row_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   out.tail_kv.data() + off, tail * kv_row_b);
            off += size_t(tail) * kv_row_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b,
                                   out.tail_kv.data() + off, tail * ik_row_b);
            off += size_t(tail) * ik_row_b;
        }
        const uint32_t n_mtp_tail = lay.tail_mtp_rows(pos);
        if (has_mtp_ && n_mtp_tail > 0u) {
            const uint32_t mi = n_mqa_;
            const uint32_t dev_row_mtp = (nb == 0u) ? 0u : (nb * B - 1u);
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   out.tail_kv.data() + off, n_mtp_tail * kv_row_b);
            off += size_t(n_mtp_tail) * kv_row_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   out.tail_kv.data() + off, n_mtp_tail * kv_row_b);
            off += size_t(n_mtp_tail) * kv_row_b;
            flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b,
                                   out.tail_kv.data() + off, n_mtp_tail * ik_row_b);
            off += size_t(n_mtp_tail) * ik_row_b;
        }
    }

    const int sb_in = sl.state_bank;
    const uint32_t conv_lb = lay.gdp_conv_layer_bytes;
    const uint32_t ssm_lb = lay.gdp_ssm_layer_bytes;
    for (uint32_t gi = 0u; gi < n_gdp_; ++gi) {
        flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                               conv_slice_addr(slot, sb_in, gi),
                               out.gdp_conv.data() + size_t(gi) * conv_lb, conv_lb);
        flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes,
                               ssm_slice_addr(slot, sb_in, gi),
                               out.gdp_ssm.data() + size_t(gi) * ssm_lb, ssm_lb);
    }
    flush_pdma_d2h_chunked(*rt_, xfers, batch_bytes, 0ull, nullptr, 0u, /*force_flush=*/true);

    if (has_mtp_) {
        out.last_h.resize(size_t(cfg_.hidden));
        if (sl.last_h_host.size() == size_t(cfg_.hidden)) {
            std::memcpy(out.last_h.data(), sl.last_h_host.data(), size_t(cfg_.hidden) * 2u);
        } else {
            rt_->download_sync(sl.last_h_final.address(), out.last_h.data(), size_t(cfg_.hidden) * 2u);
        }
    }
}

void Mistral5Engine::import_boundary_state(uint32_t slot, const M5BoundarySnapshot& snap) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: import_boundary_state slot out of range");
    const M5PrefixLayout lay = prefix_layout();
    const uint32_t pos = snap.prefix_len;
    if (pos > kv_cap_) {
        throw std::out_of_range("mistral5: import_boundary_state pos exceeds kv_cap");
    }
    ensure_slot_kv_cap(slot, std::max<uint32_t>(pos, 1u));
    if (snap.tail_kv.size() != size_t(lay.tail_kv_bytes(pos)) ||
        snap.gdp_conv.size() != size_t(lay.gdp_conv_bytes()) ||
        snap.gdp_ssm.size() != size_t(lay.gdp_ssm_bytes()) ||
        snap.last_h.size() * 2ull != lay.last_h_bytes()) {
        throw std::invalid_argument("mistral5: import_boundary_state size mismatch");
    }

    const uint32_t B = M5PrefixLayout::kBlockTokens;
    const uint32_t nb = pos / B;
    const uint32_t tail = pos % B;
    const uint32_t kv_row_b = cfg_.head_dim * 2u;
    const uint32_t ik_row_b = cfg_.index_head_dim * 2u;

    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(size_t(n_gdp_ * 2u + lay.n_mqa_tot() * 3u + 1u));
    size_t batch_bytes = 0u;

    if (tail > 0u) {
        size_t off = 0u;
        const uint32_t dev_row_main = nb * B;
        for (uint32_t mi = 0u; mi < n_mqa_; ++mi) {
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   tail * kv_row_b);
            off += size_t(tail) * kv_row_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_main) * kv_row_b,
                                   tail * kv_row_b);
            off += size_t(tail) * kv_row_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_main) * ik_row_b,
                                   tail * ik_row_b);
            off += size_t(tail) * ik_row_b;
        }
        const uint32_t n_mtp_tail = lay.tail_mtp_rows(pos);
        if (has_mtp_ && n_mtp_tail > 0u) {
            const uint32_t mi = n_mqa_;
            const uint32_t dev_row_mtp = (nb == 0u) ? 0u : (nb * B - 1u);
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   k_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   n_mtp_tail * kv_row_b);
            off += size_t(n_mtp_tail) * kv_row_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   v_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * kv_row_b,
                                   n_mtp_tail * kv_row_b);
            off += size_t(n_mtp_tail) * kv_row_b;
            flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                                   snap.tail_kv.data() + off,
                                   ik_slice_addr(slot, mi) + uint64_t(dev_row_mtp) * ik_row_b,
                                   n_mtp_tail * ik_row_b);
            off += size_t(n_mtp_tail) * ik_row_b;
        }
    }

    const uint32_t conv_lb = lay.gdp_conv_layer_bytes;
    const uint32_t ssm_lb = lay.gdp_ssm_layer_bytes;
    for (uint32_t gi = 0u; gi < n_gdp_; ++gi) {
        flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                               snap.gdp_conv.data() + size_t(gi) * conv_lb,
                               conv_slice_addr(slot, 0, gi), conv_lb);
        flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                               snap.gdp_ssm.data() + size_t(gi) * ssm_lb,
                               ssm_slice_addr(slot, 0, gi), ssm_lb);
    }

    auto& sl = slots_[slot];
    if (has_mtp_) {
        flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes,
                               snap.last_h.data(), sl.last_h_final.address(),
                               uint32_t(size_t(cfg_.hidden) * 2u));
        sl.last_h_host = snap.last_h;
        sl.has_last_h = (pos > 0u);
    } else {
        sl.last_h_host.clear();
        sl.has_last_h = false;
    }
    flush_pdma_h2d_chunked(*rt_, xfers, batch_bytes, nullptr, 0ull, 0u, /*force_flush=*/true);

    sl.pos = pos;
    sl.state_bank = 0;
}

uint32_t Mistral5Engine::slot_position(uint32_t slot) const {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: slot out of range");
    return slots_[slot].pos;
}

bool Mistral5Engine::slot_mtp_ready(uint32_t slot) const noexcept {
    return has_mtp_ && slot < max_slots_ && slots_[slot].has_last_h && slots_[slot].pos > 0u;
}

HbmBudgetSnapshot Mistral5Engine::hbm_budget() const {
    auto snap = hbm_;
    const auto st = rt_->code_pool_stats();
    snap.code_pool_used_bytes = st.used_bytes;
    snap.code_pool_cap_bytes = st.hard_bytes;
    snap.code_pool_evictions = st.total_evictions;
    snap.kv_pool_bytes = kv_pool_buf_.size();
    snap.kv_pages_used = kv_pool_.used_blocks();
    snap.kv_pages_total = kv_pool_.total_blocks();
    return snap;
}

void Mistral5Engine::enable_device_tick_profiler(uint32_t max_slots) {
    rt_->enable_device_tick_profiler(max_slots);
}

bool Mistral5Engine::device_tick_enabled() const {
    return rt_->device_tick_enabled();
}

double Mistral5Engine::device_tick_mhz() const {
    return rt_->device_tick_mhz();
}

void Mistral5Engine::set_device_tick_mhz(double mhz) {
    rt_->set_device_tick_mhz(mhz);
}

void Mistral5Engine::reset_device_tick_buffer() {
    rt_->reset_device_tick_buffer();
}

uint32_t Mistral5Engine::device_tick_dropped() const {
    return rt_->device_tick_dropped();
}

std::vector<DirectTickEvent> Mistral5Engine::collect_device_ticks() {
    return rt_->collect_device_ticks();
}

void Mistral5Engine::set_prefill_tick_capture(bool enable) {
    pf_tick_capture_armed_ = enable;
}

const std::vector<DirectTickEvent>& Mistral5Engine::last_pf_tick_events() const {
    return last_pf_tick_events_;
}

double Mistral5Engine::last_pf_tick_chunk_ms() const {
    return last_pf_tick_chunk_ms_;
}

uint32_t Mistral5Engine::last_pf_tick_chunk_T() const {
    return last_pf_tick_chunk_T_;
}

uint32_t Mistral5Engine::last_pf_tick_chunk_pos0() const {
    return last_pf_tick_chunk_pos0_;
}

const MmeTemplate& Mistral5Engine::require_mme(const std::string& name) const {
    const auto it = mme_.find(name);
    if (it == mme_.end()) {
        throw std::runtime_error("mistral5: missing required MME template: " + name);
    }
    return it->second;
}

uint32_t Mistral5Engine::mqa_kv_bucket(uint32_t avail) const noexcept {
    if (avail <= 256u) return 256u;
    if (avail <= 512u) return 512u;
    if (avail <= 1024u) return 1024u;
    return 2048u;
}

std::vector<uint32_t> Mistral5Engine::idx_chunks_for(uint32_t avail) const {
    std::vector<uint32_t> cs;
    uint32_t rem = avail;
    while (rem > 65536u) { cs.push_back(65536u); rem -= 65536u; }
    if (rem <= 4096u) cs.push_back(4096u);
    else if (rem <= 8192u) cs.push_back(8192u);
    else if (rem <= 16384u) cs.push_back(16384u);
    else if (rem <= 32768u) cs.push_back(32768u);
    else cs.push_back(65536u);
    return cs;
}

uint32_t Mistral5Engine::slot_kv_cap(uint32_t slot) const noexcept {
    return (slot == dummy_slot_) ? 2048u : slots_[slot].kv_cap;
}

uint32_t Mistral5Engine::padded_kv_target_tokens(uint32_t min_tokens) const noexcept {
    const auto chunks = idx_chunks_for(std::max<uint32_t>(min_tokens, 1u));
    uint32_t idx_padded = 0u;
    for (uint32_t c : chunks) idx_padded += c;
    return std::min<uint32_t>(kv_cap_, std::max<uint32_t>({min_tokens, idx_padded, 4096u}));
}

bool Mistral5Engine::can_admit_slot_tokens(uint32_t min_tokens) const noexcept {
    if (!kv_pool_.initialized()) return false;
    const uint32_t target = padded_kv_target_tokens(min_tokens);
    return kv_pool_.admission_free_blocks() >= kv_pool_.blocks_for_tokens(target);
}

void Mistral5Engine::ensure_slot_kv_cap(uint32_t slot, uint32_t min_tokens) {
    if (slot == dummy_slot_) return;
    if (slot >= max_slots_) throw std::out_of_range("mistral5: ensure_slot_kv_cap slot out of range");
    if (min_tokens > kv_cap_) {
        throw std::runtime_error("mistral5: requested KV tokens (" + std::to_string(min_tokens) +
                                 ") exceed kv_cap (" + std::to_string(kv_cap_) + ")");
    }
    auto& sl = slots_[slot];
    if (sl.kv_cap >= min_tokens && sl.kv_cap > 0u) return;

    uint32_t target_tokens = padded_kv_target_tokens(min_tokens);
    if (sl.kv_cap > 0u) {
        const uint32_t smooth = std::min<uint32_t>(
            kv_cap_, std::max<uint32_t>(target_tokens, sl.kv_cap + std::min<uint32_t>(sl.kv_cap, 65536u)));
        target_tokens = padded_kv_target_tokens(smooth);
    }

    PagedKvBlockPool::GrowPlan plan;
    if (!kv_pool_.plan_ensure_slot(slot, target_tokens, /*granularity_blocks=*/16u, plan)) {
        // Retry with tight non-smoothed target before failing closed.
        const uint32_t tight = padded_kv_target_tokens(min_tokens);
        if (tight >= target_tokens ||
            !kv_pool_.plan_ensure_slot(slot, tight, /*granularity_blocks=*/16u, plan)) {
            throw std::runtime_error("mistral5: paged KV pool exhausted (slot=" + std::to_string(slot) +
                                     ", need_tok=" + std::to_string(min_tokens) +
                                     ", used_blks=" + std::to_string(kv_pool_.used_blocks()) +
                                     ", total_blks=" + std::to_string(kv_pool_.total_blocks()) + ")");
        }
    }
    if (!plan.moved) return;

    const uint64_t pool_base = kv_pool_buf_.address();
    const uint64_t frame_b = kv_pool_.config().frame_bytes;
    auto copy_range_safe = [&](uint64_t src_off, uint64_t dst_off, uint64_t bytes) {
        if (src_off == dst_off || bytes == 0ull) return;
        if (dst_off < src_off) {
            const uint64_t gap = src_off - dst_off;
            uint64_t done = 0ull;
            while (done < bytes) {
                const uint64_t take = std::min(gap, bytes - done);
                stream_->copy(kv_pool_buf_, src_off + done, kv_pool_buf_, dst_off + done, take);
                stream_->synchronize();
                done += take;
            }
        } else {
            const uint64_t gap = dst_off - src_off;
            uint64_t rem = bytes;
            while (rem > 0ull) {
                const uint64_t take = std::min(gap, rem);
                rem -= take;
                stream_->copy(kv_pool_buf_, src_off + rem, kv_pool_buf_, dst_off + rem, take);
                stream_->synchronize();
            }
        }
    };

    // 1. Execute overlap-free compaction moves (guaranteed non-overlapping by PagedKvBlockPool).
    for (const auto& mv : plan.compact_moves) {
        const uint64_t src_off = uint64_t(mv.old_start_block) * frame_b;
        const uint64_t dst_off = uint64_t(mv.new_start_block) * frame_b;
        const uint64_t bytes = uint64_t(mv.num_blocks) * frame_b;
        copy_range_safe(src_off, dst_off, bytes);
        slots_[mv.slot].kv_base = pool_base + dst_off;
    }

    // 2. Relocate existing [0 .. copy_rows) rows inside the grown slot extent (cap changed!).
    const uint32_t old_cap = sl.kv_cap;
    const uint32_t new_cap = plan.new_blocks * kv_pool_.config().page_tokens;
    const uint32_t copy_rows = std::min(sl.pos, old_cap);
    const uint64_t old_base_off = uint64_t(plan.old_start) * frame_b;
    const uint64_t new_base_off = uint64_t(plan.new_start) * frame_b;
    const uint64_t n_mqa_tot = uint64_t(n_mqa_total());
    const uint64_t kv_row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t ik_row_b = uint64_t(cfg_.index_head_dim) * 2ull;

    if (copy_rows > 0u && old_cap > 0u) {
        if (!plan.in_place) {
            std::vector<uint64_t> srcs, dsts, sizes;
            srcs.reserve(size_t(3u * n_mqa_tot));
            dsts.reserve(size_t(3u * n_mqa_tot));
            sizes.reserve(size_t(3u * n_mqa_tot));
            for (uint64_t mi = 0; mi < n_mqa_tot; ++mi) {
                srcs.push_back(pool_base + old_base_off + mi * uint64_t(old_cap) * kv_row_b);
                dsts.push_back(pool_base + new_base_off + mi * uint64_t(new_cap) * kv_row_b);
                sizes.push_back(uint64_t(copy_rows) * kv_row_b);

                srcs.push_back(pool_base + old_base_off + (n_mqa_tot + mi) * uint64_t(old_cap) * kv_row_b);
                dsts.push_back(pool_base + new_base_off + (n_mqa_tot + mi) * uint64_t(new_cap) * kv_row_b);
                sizes.push_back(uint64_t(copy_rows) * kv_row_b);

                srcs.push_back(pool_base + old_base_off + 2ull * n_mqa_tot * uint64_t(old_cap) * kv_row_b +
                               mi * uint64_t(old_cap) * ik_row_b);
                dsts.push_back(pool_base + new_base_off + 2ull * n_mqa_tot * uint64_t(new_cap) * kv_row_b +
                               mi * uint64_t(new_cap) * ik_row_b);
                sizes.push_back(uint64_t(copy_rows) * ik_row_b);
            }
            stream_->copy_d2d_multi(srcs.data(), dsts.data(), sizes.data(), srcs.size());
        } else {
            // In-place right expansion: copy slices in strict reverse order (ik -> v -> k[1..]).
            for (int64_t mi = int64_t(n_mqa_tot) - 1; mi >= 0; --mi) {
                const uint64_t o_off = old_base_off + 2ull * n_mqa_tot * uint64_t(old_cap) * kv_row_b +
                                       uint64_t(mi) * uint64_t(old_cap) * ik_row_b;
                const uint64_t n_off = new_base_off + 2ull * n_mqa_tot * uint64_t(new_cap) * kv_row_b +
                                       uint64_t(mi) * uint64_t(new_cap) * ik_row_b;
                copy_range_safe(o_off, n_off, uint64_t(copy_rows) * ik_row_b);
            }
            for (int64_t mi = int64_t(n_mqa_tot) - 1; mi >= 0; --mi) {
                const uint64_t o_off = old_base_off + (n_mqa_tot + uint64_t(mi)) * uint64_t(old_cap) * kv_row_b;
                const uint64_t n_off = new_base_off + (n_mqa_tot + uint64_t(mi)) * uint64_t(new_cap) * kv_row_b;
                copy_range_safe(o_off, n_off, uint64_t(copy_rows) * kv_row_b);
            }
            for (int64_t mi = int64_t(n_mqa_tot) - 1; mi >= 1; --mi) {
                const uint64_t o_off = old_base_off + uint64_t(mi) * uint64_t(old_cap) * kv_row_b;
                const uint64_t n_off = new_base_off + uint64_t(mi) * uint64_t(new_cap) * kv_row_b;
                copy_range_safe(o_off, n_off, uint64_t(copy_rows) * kv_row_b);
            }
        }
    }

    kv_pool_.commit_grow(slot, plan);
    sl.kv_base = kv_pool_.slot_base_addr(slot);
    sl.kv_cap = kv_pool_.slot_capacity_tokens(slot);
}

uint64_t Mistral5Engine::conv_pool_layer_addr(uint32_t gdp_idx) const {
    const uint64_t lb = uint64_t(cfg_.gdp_conv_kernel - 1) * uint64_t(gdp_conv_dim_loc()) * 2ull;
    return gdp_conv_pool_.address() + uint64_t(gdp_idx) * uint64_t(num_state_banks()) * lb;
}

uint64_t Mistral5Engine::ssm_pool_layer_addr(uint32_t gdp_idx) const {
    const uint64_t lb = uint64_t(gdp_heads_loc()) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * 4ull;
    return gdp_ssm_pool_.address() + uint64_t(gdp_idx) * uint64_t(num_state_banks()) * lb;
}

uint64_t Mistral5Engine::conv_slice_addr(uint32_t slot, int side, uint32_t gdp_idx) const {
    const uint64_t lb = uint64_t(cfg_.gdp_conv_kernel - 1) * uint64_t(gdp_conv_dim_loc()) * 2ull;
    const uint64_t sb = uint64_t(sb_index(slot, side));
    return gdp_conv_pool_.address() + (uint64_t(gdp_idx) * uint64_t(num_state_banks()) + sb) * lb;
}

uint64_t Mistral5Engine::ssm_slice_addr(uint32_t slot, int side, uint32_t gdp_idx) const {
    const uint64_t lb = uint64_t(gdp_heads_loc()) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * 4ull;
    const uint64_t sb = uint64_t(sb_index(slot, side));
    return gdp_ssm_pool_.address() + (uint64_t(gdp_idx) * uint64_t(num_state_banks()) + sb) * lb;
}

uint64_t Mistral5Engine::k_slice_addr(uint32_t slot, uint32_t mqa_idx) const {
    const uint64_t kv_row_b = uint64_t(cfg_.head_dim) * 2ull;
    if (slot == dummy_slot_) {
        return dummy_k_buf_.address() + uint64_t(mqa_idx) * 2048ull * kv_row_b;
    }
    const auto& sl = slots_[slot];
    return sl.kv_base + uint64_t(mqa_idx) * uint64_t(sl.kv_cap) * kv_row_b;
}

uint64_t Mistral5Engine::v_slice_addr(uint32_t slot, uint32_t mqa_idx) const {
    const uint64_t kv_row_b = uint64_t(cfg_.head_dim) * 2ull;
    if (slot == dummy_slot_) {
        return dummy_v_buf_.address() + uint64_t(mqa_idx) * 2048ull * kv_row_b;
    }
    const auto& sl = slots_[slot];
    return sl.kv_base + (uint64_t(n_mqa_total()) + uint64_t(mqa_idx)) * uint64_t(sl.kv_cap) * kv_row_b;
}

uint64_t Mistral5Engine::ik_slice_addr(uint32_t slot, uint32_t mqa_idx) const {
    const uint64_t kv_row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t ik_row_b = uint64_t(cfg_.index_head_dim) * 2ull;
    if (slot == dummy_slot_) {
        return dummy_ik_buf_.address() + uint64_t(mqa_idx) * 2048ull * ik_row_b;
    }
    const auto& sl = slots_[slot];
    return sl.kv_base + 2ull * uint64_t(n_mqa_total()) * uint64_t(sl.kv_cap) * kv_row_b +
           uint64_t(mqa_idx) * uint64_t(sl.kv_cap) * ik_row_b;
}

const M5BlockWeights& Mistral5Engine::mqa_layer_weights(uint32_t mi) const noexcept {
    if (has_mtp_ && mi == n_mqa_) return mtp_.l0;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (mqa_idx_[b] == int(mi)) return bw_[b];
    }
    return bw_[0];
}

// Wave M5-P0.2: exact 1-pass streaming top-K / min-P certificate sampling helpers.
uint32_t Mistral5Engine::topk_part_count_for(uint32_t T) const noexcept {
    switch (tp_world_) {
        case 1: return (T <= 8u) ? 6u : 4u;
        case 2: return (T <= 8u) ? 3u : 2u;
        default: return (T <= 8u) ? 2u : 1u;
    }
}

void Mistral5Engine::emit_logits_topk_stages(PlanBuilder& pb, uint32_t T, bool use_wsc,
                                             uint64_t x_sc_addr, SobHandle wait_sob, SobHandle sig_sob,
                                             uint32_t vocab_override) {
    const uint32_t V = (vocab_override > 0u) ? vocab_override : cfg_.vocab;
    const uint32_t VH = V / 2u;
    const uint32_t V_loc = V / uint32_t(tp_world_);
    const uint32_t P_tot = topk_part_count_for(T);
    const uint32_t u_wsc = use_wsc ? 1u : 0u;
    const uint64_t x_sc = use_wsc ? x_sc_addr : sc_.mtp_h_final_sc;

    if (tp_world_ > 1) {
        // TP > 1: single launch over this rank's vocab slice sc_.logits_lo [V_loc, T].
        const uint32_t voc_off = uint32_t(tp_rank_) * V_loc;
        const uint32_t rows = P_tot * T;
        const uint32_t srf[4] = {u_wsc, P_tot, 0u, voc_off};
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(sc_.logits_lo, DType::F32, V_loc, T),
            tpc_tensor_1d(use_wsc ? lm_head_f8_sc_ : sc_.logits_lo, DType::F32, V_loc),
            tpc_tensor_2d(x_sc, DType::F32, 1u, T),
            tpc_tensor_3d(sc_.topk_part_val, DType::F32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_idx, DType::I32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_meta, DType::F32, 64u, P_tot, T),
        };
        pb.tpc(k_.logits_topk_f32, t, srf, {rows, 1u, 1u, 1u, 1u}, 0u,
               std::min<uint32_t>(rows, 24u), wait_sob, sig_sob);
        return;
    }

    if (T == 1u) {
        // TP1 T == 1: single launch over the contiguous 262144-deep sc_.logits_full [V, 1].
        const uint32_t srf[4] = {u_wsc, P_tot, 0u, 0u};
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(sc_.logits_full, DType::F32, V, 1u),
            tpc_tensor_1d(use_wsc ? lm_head_f8_sc_ : sc_.logits_full, DType::F32, V),
            tpc_tensor_2d(x_sc, DType::F32, 1u, 1u),
            tpc_tensor_3d(sc_.topk_part_val, DType::F32, 256u, P_tot, 1u),
            tpc_tensor_3d(sc_.topk_part_idx, DType::I32, 256u, P_tot, 1u),
            tpc_tensor_3d(sc_.topk_part_meta, DType::F32, 64u, P_tot, 1u),
        };
        pb.tpc(k_.logits_topk_f32, t, srf, {P_tot, 1u, 1u, 1u, 1u}, 0u,
               std::min<uint32_t>(P_tot, 24u), wait_sob, sig_sob);
        return;
    }

    // TP1 T > 1: two SOB-chained launches over sc_.logits_lo [VH, T] and sc_.logits_hi [VH, T].
    // Partition slots are disjoint (p_off = 0 then P_half) and vocab ids are biased by VH on launch 1,
    // so both halves land in one [256, P_tot, T] certificate exactly like the T == 1 single launch.
    const uint32_t P_half = P_tot / 2u;
    const uint32_t rows = P_half * T;
    const auto s_mid = pb.alloc_sob();
    {
        const uint32_t srf[4] = {u_wsc, P_half, 0u, 0u};
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(sc_.logits_lo, DType::F32, VH, T),
            tpc_tensor_1d(use_wsc ? lm_head_f8_sc_ : sc_.logits_lo, DType::F32, VH),
            tpc_tensor_2d(x_sc, DType::F32, 1u, T),
            tpc_tensor_3d(sc_.topk_part_val, DType::F32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_idx, DType::I32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_meta, DType::F32, 64u, P_tot, T),
        };
        pb.tpc(k_.logits_topk_f32, t, srf, {rows, 1u, 1u, 1u, 1u}, 0u,
               std::min<uint32_t>(rows, 24u), wait_sob, s_mid);
    }
    {
        const uint32_t srf[4] = {u_wsc, P_half, P_half, VH};
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(sc_.logits_hi, DType::F32, VH, T),
            tpc_tensor_1d(use_wsc ? (lm_head_f8_sc_ + uint64_t(VH) * 4ull) : sc_.logits_hi, DType::F32, VH),
            tpc_tensor_2d(x_sc, DType::F32, 1u, T),
            tpc_tensor_3d(sc_.topk_part_val, DType::F32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_idx, DType::I32, 256u, P_tot, T),
            tpc_tensor_3d(sc_.topk_part_meta, DType::F32, 64u, P_tot, T),
        };
        pb.tpc(k_.logits_topk_f32, t, srf, {rows, 1u, 1u, 1u, 1u}, 0u,
               std::min<uint32_t>(rows, 24u), s_mid, sig_sob);
    }
}

void Mistral5Engine::download_topk_certs(uint32_t T_chain, uint32_t n_real,
                                         std::vector<M5TopKCert>& out_certs) {
    out_certs.clear();
    if (n_real == 0u) return;
    if (T_chain == 0u || T_chain > kM5TopkTCap) {
        throw std::invalid_argument("mistral5: download_topk_certs T_chain out of scratch range");
    }
    if (n_real > T_chain) {
        throw std::invalid_argument("mistral5: download_topk_certs n_real exceeds T_chain");
    }
    const uint32_t P = topk_part_count_for(T_chain);
    const size_t row_val = size_t(P) * 256u;
    const size_t row_meta = size_t(P) * 64u;
    host_topk_val_.resize(size_t(n_real) * row_val);
    host_topk_idx_.resize(size_t(n_real) * row_val);
    host_topk_meta_.resize(size_t(n_real) * row_meta);
    std::vector<DirectRuntime::PdmaD2H> xf;
    xf.reserve(3u);
    xf.push_back({sc_.topk_part_val, host_topk_val_.data(), uint32_t(host_topk_val_.size() * 4u)});
    xf.push_back({sc_.topk_part_idx, host_topk_idx_.data(), uint32_t(host_topk_idx_.size() * 4u)});
    xf.push_back({sc_.topk_part_meta, host_topk_meta_.data(), uint32_t(host_topk_meta_.size() * 4u)});
    rt_->pdma_d2h_scatter_sync(xf);

    // Exact certificate over n_src sources x `p_per_src` partitions:
    //   max_bound = max over all partitions of max64(m5), which the streaming top-4 network proves to be
    //   an upper bound for EVERY token outside the union of per-partition top-4. Candidates strictly
    //   greater than max_bound are therefore the complete set of tokens clearing the threshold (ties at
    //   max_bound are dropped by construction, so every retained candidate is strictly greater).
    auto build_cert = [](const float* const* v_src, const int32_t* const* i_src,
                         const float* const* m_src, uint32_t n_src, uint32_t p_per_src, M5TopKCert& c) {
        c.n_cands = 0u;
        c.max_bound = -std::numeric_limits<float>::infinity();
        c.max_logit = -std::numeric_limits<float>::infinity();
        c.row_xsc = (n_src > 0u) ? m_src[0][2] : 1.0f;
        for (uint32_t s = 0; s < n_src; ++s) {
            for (uint32_t p = 0; p < p_per_src; ++p) {
                const float* m = m_src[s] + size_t(p) * 64u;
                if (m[0] > c.max_bound) c.max_bound = m[0];
                if (m[1] > c.max_logit) c.max_logit = m[1];
            }
        }
        for (uint32_t s = 0; s < n_src; ++s) {
            for (uint32_t p = 0; p < p_per_src; ++p) {
                const float* v = v_src[s] + size_t(p) * 256u;
                const int32_t* ix = i_src[s] + size_t(p) * 256u;
                for (uint32_t l = 0u; l < 256u && c.n_cands < M5TopKCert::kMaxCands; ++l) {
                    const float x = v[l];
                    if (std::isfinite(x)) {
                        c.val[c.n_cands] = x;
                        c.idx[c.n_cands] = ix[l];
                        ++c.n_cands;
                    }
                }
            }
        }
    };

    if (tp_world_ <= 1) {
        out_certs.resize(n_real);
        for (uint32_t r = 0; r < n_real; ++r) {
            const float* vs[1] = {host_topk_val_.data() + size_t(r) * row_val};
            const int32_t* is[1] = {host_topk_idx_.data() + size_t(r) * row_val};
            const float* ms[1] = {host_topk_meta_.data() + size_t(r) * row_meta};
            build_cert(vs, is, ms, 1u, P, out_certs[r]);
        }
        return;
    }

    // TP > 1: pack every rank's per-row partitions and allgather through the SHM board (chunked
    // internally at 1024 B/rank/round); only rank 0 assembles certificates for host-side sampling.
    const size_t row_bytes = (row_val * 2u + row_meta) * 4u;
    std::vector<uint8_t> send(size_t(n_real) * row_bytes, 0u);
    for (uint32_t r = 0; r < n_real; ++r) {
        uint8_t* d = send.data() + size_t(r) * row_bytes;
        std::memcpy(d, host_topk_val_.data() + size_t(r) * row_val, row_val * 4u);
        std::memcpy(d + row_val * 4u, host_topk_idx_.data() + size_t(r) * row_val, row_val * 4u);
        std::memcpy(d + row_val * 8u, host_topk_meta_.data() + size_t(r) * row_meta, row_meta * 4u);
    }
    std::vector<uint8_t> recv(size_t(tp_world_) * send.size(), 0u);
    coord_->oob_allgather(tp_rank_, send.data(), recv.data(), send.size());
    if (tp_rank_ != 0) return;

    out_certs.resize(n_real);
    const uint32_t n_src = uint32_t(std::min<int>(tp_world_, 8));
    for (uint32_t r = 0; r < n_real; ++r) {
        const float* vs[8] = {};
        const int32_t* is[8] = {};
        const float* ms[8] = {};
        for (uint32_t rk = 0; rk < n_src; ++rk) {
            const uint8_t* src = recv.data() + (size_t(rk) * size_t(n_real) + size_t(r)) * row_bytes;
            vs[rk] = reinterpret_cast<const float*>(src);
            is[rk] = reinterpret_cast<const int32_t*>(src + row_val * 4u);
            ms[rk] = reinterpret_cast<const float*>(src + row_val * 8u);
        }
        build_cert(vs, is, ms, n_src, P, out_certs[r]);
    }
}

void Mistral5Engine::extract_argmax_from_topk(uint32_t T_chain, uint32_t n_real,
                                              std::vector<int32_t>& out_toks) {
    out_toks.clear();
    if (n_real == 0u) return;
    if (T_chain == 0u || T_chain > kM5TopkTCap) {
        throw std::invalid_argument("mistral5: extract_argmax_from_topk T_chain out of scratch range");
    }
    if (n_real > T_chain) {
        throw std::invalid_argument("mistral5: extract_argmax_from_topk n_real exceeds T_chain");
    }
    const uint32_t P = topk_part_count_for(T_chain);
    const size_t row_val = size_t(P) * 256u;
    host_topk_val_.resize(size_t(n_real) * row_val);
    host_topk_idx_.resize(size_t(n_real) * row_val);
    std::vector<DirectRuntime::PdmaD2H> xf;
    xf.reserve(2u);
    xf.push_back({sc_.topk_part_val, host_topk_val_.data(), uint32_t(host_topk_val_.size() * 4u)});
    xf.push_back({sc_.topk_part_idx, host_topk_idx_.data(), uint32_t(host_topk_idx_.size() * 4u)});
    rt_->pdma_d2h_scatter_sync(xf);

    // Per-partition m1[0..63] already holds that partition's exact top-1 (the streaming top-4 network uses
    // strict '>' in ascending index order, so equal values never displace the smaller index).
    std::vector<float> best_v(n_real, 0.0f);
    std::vector<int32_t> best_i(n_real, 0);
    for (uint32_t r = 0; r < n_real; ++r) {
        const float* vr = host_topk_val_.data() + size_t(r) * row_val;
        const int32_t* ir = host_topk_idx_.data() + size_t(r) * row_val;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0x7fffffff;
        for (uint32_t p = 0; p < P; ++p) {
            const float* v1 = vr + size_t(p) * 256u;
            const int32_t* i1 = ir + size_t(p) * 256u;
            for (uint32_t l = 0u; l < 64u; ++l) {
                const float x = v1[l];
                const int32_t id = i1[l];
                if (x > bv || (x == bv && id < bi)) {
                    bv = x;
                    bi = id;
                }
            }
        }
        best_v[r] = bv;
        best_i[r] = bi;
    }
    if (tp_world_ <= 1) {
        out_toks = best_i;
        return;
    }
    // TP > 1: partition ids are already biased by vocab_offset, so merging (val, id) by value is exact
    // (smallest global index wins ties). n_real * 8 B per rank through the SHM board; all ranks agree.
    std::vector<uint32_t> send(size_t(n_real) * 2u, 0u);
    for (uint32_t r = 0; r < n_real; ++r) {
        std::memcpy(&send[size_t(r) * 2u], &best_v[r], 4u);
        std::memcpy(&send[size_t(r) * 2u + 1u], &best_i[r], 4u);
    }
    std::vector<uint32_t> recv(size_t(tp_world_) * send.size(), 0u);
    coord_->oob_allgather(tp_rank_, send.data(), recv.data(), send.size() * 4u);
    out_toks.resize(n_real);
    for (uint32_t r = 0; r < n_real; ++r) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0x7fffffff;
        for (int rk = 0; rk < tp_world_; ++rk) {
            const uint32_t* e = recv.data() + (size_t(rk) * size_t(n_real) + size_t(r)) * 2u;
            float v = 0.0f;
            int32_t id = 0;
            std::memcpy(&v, &e[0], 4u);
            std::memcpy(&id, &e[1], 4u);
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
        out_toks[r] = bi;
    }
}

bool Mistral5Engine::test_topk() {
    auto cpu_topk2048_asc = [](const uint16_t* ord, uint32_t S) -> std::vector<int32_t> {
        std::array<uint32_t, 65536> hist{};
        for (uint32_t i = 0; i < S; ++i) hist[ord[i]]++;
        uint32_t above = 0u;
        uint32_t thresh = 0u;
        for (int b = 65535; b >= 0; --b) {
            if (above + hist[size_t(b)] >= 2048u) {
                thresh = uint32_t(b);
                break;
            }
            above += hist[size_t(b)];
        }
        uint32_t eq_rem = 2048u - above;
        std::vector<int32_t> out;
        out.reserve(2048u);
        for (uint32_t i = 0; i < S && out.size() < 2048u; ++i) {
            if (ord[i] > thresh) {
                out.push_back(int32_t(i));
            } else if (ord[i] == thresh && eq_rem > 0u) {
                --eq_rem;
                out.push_back(int32_t(i));
            }
        }
        return out;
    };

    auto cpu_f32_to_ord_u16 = [](float x) -> uint16_t {
        float xn = x + 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &xn, 4);
        const uint32_t bits = u >> 16;
        const uint32_t ord = (bits > 32767u) ? ((~bits) & 65535u) : (bits ^ 32768u);
        return uint16_t((ord > 0u) ? ord : 1u);
    };

    auto make_pattern = [](uint16_t* dst, uint32_t S, uint32_t pat, uint32_t seed) {
        uint32_t rng = seed ^ (S * 0x9e3779b1u);
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        if (pat == 0u) {
            // Uniform random in [1..65535]
            for (uint32_t i = 0; i < S; ++i) dst[i] = uint16_t(1u + (next_u32() % 65535u));
        } else if (pat == 1u) {
            // Heavy ties around threshold: only 3 distinct values
            static const uint16_t kVals[3] = {1000u, 32768u, 50000u};
            for (uint32_t i = 0; i < S; ++i) dst[i] = kVals[next_u32() % 3u];
        } else if (pat == 2u) {
            // All equal (2048 lowest indices must be selected)
            for (uint32_t i = 0; i < S; ++i) dst[i] = 32768u;
        } else if (pat == 3u) {
            // All 1 (minimum ord16)
            for (uint32_t i = 0; i < S; ++i) dst[i] = 1u;
        } else if (pat == 4u) {
            // All 65535 (maximum ord16)
            for (uint32_t i = 0; i < S; ++i) dst[i] = 65535u;
        } else if (pat == 5u) {
            // Strictly descending (0..2047 must be selected)
            for (uint32_t i = 0; i < S; ++i) dst[i] = uint16_t(65535u - ((i * 65534u) / S));
        } else if (pat == 6u) {
            // Strictly ascending (S-2048..S-1 must be selected)
            for (uint32_t i = 0; i < S; ++i) dst[i] = uint16_t(1u + ((i * 65534u) / S));
        } else {
            // Sparse high spikes + heavy mid ties
            for (uint32_t i = 0; i < S; ++i) {
                const uint32_t r = next_u32() & 1023u;
                dst[i] = (r == 0u) ? 65000u : ((r < 128u) ? 40000u : ((r < 512u) ? 20000u : 1u));
            }
        }
    };

    // CPU reference for the 128-key tile-max summary emitted by m5_idx_score.
    auto cpu_tile_max = [](const uint16_t* ord, uint32_t S, uint16_t* tmax) {
        const uint32_t nv = S / 128u;
        for (uint32_t v = 0; v < nv; ++v) {
            const uint16_t* p = ord + size_t(v) * 128u;
            uint16_t m = 0u;
            for (uint32_t i = 0; i < 128u; ++i) {
                if (p[i] > m) m = p[i];
            }
            tmax[v] = m;
        }
    };

    const std::array<uint32_t, 5> kSizes = {4096u, 8192u, 65536u, 73728u, 262144u};
    const uint32_t max_S = 262144u;
    const uint32_t T_pf = 32u;
    const uint32_t max_tnz = m5_detail::idx_tnz_stride(max_S);

    // Buffer sizing: T=32 prefill tops out at S=262144 (16 MiB ord16); the S=1048576
    // cases only ever run with T<=4 (8 MiB ord16 + 1 MiB bm), so nothing is sized for T=32 @ 1M.
    DeviceBuffer d_ord(*dev_, uint64_t(max_S) * T_pf * 2ull);
    DeviceBuffer d_tmax(*dev_, uint64_t(max_S / 128u) * T_pf * 2ull);
    DeviceBuffer d_bm(*dev_, uint64_t(max_S / 16u) * T_pf * 4ull);
    DeviceBuffer d_tnz(*dev_, uint64_t(max_tnz) * T_pf * 4ull);
    DeviceBuffer d_meta(*dev_, 64ull * T_pf * 4ull);
    DeviceBuffer d_sel(*dev_, 2048ull * T_pf * 4ull);
    DeviceBuffer d_hist(*dev_, 256ull * 24ull * 4ull);
    DeviceBuffer d_lo(*dev_, 256ull * 24ull * 4ull);

    std::vector<uint16_t> h_ord(size_t(max_S) * T_pf);
    std::vector<uint16_t> h_tmax(size_t(max_S / 128u) * T_pf);
    HostBuffer hb_ord(*dev_, al256(uint64_t(max_S) * T_pf * 2ull));
    HostBuffer hb_tmax(*dev_, al256(uint64_t(max_S / 128u) * T_pf * 2ull));
    std::vector<int32_t> h_sel(size_t(2048u) * T_pf);

    int n_pass = 0;
    int n_fail = 0;

    // Wave P5.5: legacy scalar dec_p1..pack deleted; verify Wave P5.1 VPU dec + pf1/pf2 below.

    // 2. Wave P5.1 VPU decode path: 4 radix passes (d_lo -> d_hist -> d_lo -> d_hist -> d_lo)
    //    followed by bm + emit, both reading part_last = d_lo.
    auto run_dec_vpu = [&](uint32_t S, uint32_t T, uint32_t W) {
        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        SobHandle prev{};
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint64_t pin = (pass & 1u) ? d_hist.address() : d_lo.address();
            const uint64_t pout = (pass & 1u) ? d_lo.address() : d_hist.address();
            const uint32_t s_pass[1] = {pass};
            DirectTpcTensor t_r[4] = {
                tpc_tensor_2d(d_ord.address(), DType::I16, S, T),
                tpc_tensor_2d(d_tmax.address(), DType::I16, S / 128u, T),
                tpc_tensor_3d(pin, DType::I32, 64u, W, T),
                tpc_tensor_3d(pout, DType::I32, 64u, W, T),
            };
            const auto s = pb.alloc_sob();
            pb.tpc(k_.idx_topk2048_dec_vpu_radix, t_r, s_pass, {W * T, 1, 1, 1, 1}, 0, 24u, prev, s);
            prev = s;
        }
        {
            DirectTpcTensor t_bm[4] = {
                tpc_tensor_2d(d_ord.address(), DType::I16, S, T),
                tpc_tensor_2d(d_tmax.address(), DType::I16, S / 128u, T),
                tpc_tensor_3d(d_lo.address(), DType::I32, 64u, W, T),
                tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T),
            };
            const auto s = pb.alloc_sob();
            pb.tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {W * T, 1, 1, 1, 1}, 0, 24u, prev, s);
            prev = s;
        }
        {
            DirectTpcTensor t_em[4] = {
                tpc_tensor_2d(d_tmax.address(), DType::I16, S / 128u, T),
                tpc_tensor_3d(d_lo.address(), DType::I32, 64u, W, T),
                tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T),
                tpc_tensor_2d(d_sel.address(), DType::I32, 2048u, T),
            };
            pb.tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {W * T, 1, 1, 1, 1}, 0, 24u, prev, SobHandle{});
        }
        pl.prepare();
        DirectPlan* plist[1] = {&pl};
        rt_->run_chain(plist);
    };

    // 3. Wave P5.1b VPU prefill path: pf1 -> pf2 (2-stage).
    auto run_pf_vpu = [&](uint32_t S, uint32_t T) {
        const uint32_t tnz_s = m5_detail::idx_tnz_stride(S);
        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        const auto s1 = pb.alloc_sob();
        {
            DirectTpcTensor t1[4] = {
                tpc_tensor_2d(d_ord.address(), DType::I16, S, T),
                tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T),
                tpc_tensor_2d(d_tnz.address(), DType::F32, tnz_s, T),
                tpc_tensor_2d(d_meta.address(), DType::I32, 64u, T),
            };
            pb.tpc(k_.idx_topk2048_pf1, t1, {}, {T, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s1);
        }
        {
            DirectTpcTensor t2[4] = {
                tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T),
                tpc_tensor_2d(d_tnz.address(), DType::F32, tnz_s, T),
                tpc_tensor_2d(d_meta.address(), DType::I32, 64u, T),
                tpc_tensor_2d(d_sel.address(), DType::I32, 2048u, T),
            };
            pb.tpc(k_.idx_topk2048_pf2, t2, {}, {3u * T, 1, 1, 1, 1}, 0, 24u, s1, SobHandle{});
        }
        pl.prepare();
        DirectPlan* plist[1] = {&pl};
        rt_->run_chain(plist);
    };

    auto upload_ord_tmax = [&](uint32_t S, uint32_t T) {
        const uint64_t ob = uint64_t(S) * T * 2ull;
        const uint64_t tb = uint64_t(S / 128u) * T * 2ull;
        std::memcpy(hb_ord.data(), h_ord.data(), size_t(ob));
        std::memcpy(hb_tmax.data(), h_tmax.data(), size_t(tb));
        stream_->upload(hb_ord, 0, d_ord, 0, ob);
        stream_->upload(hb_tmax, 0, d_tmax, 0, tb);
        stream_->synchronize();
    };

    auto check_out = [&](const char* tag, uint32_t S, uint32_t T, uint32_t pat_base) -> int {
        rt_->download_sync(d_sel.address(), h_sel.data(), size_t(2048u) * T * 4u);
        int bad_toks = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const auto ref = cpu_topk2048_asc(h_ord.data() + size_t(t) * S, S);
            const int32_t* got = h_sel.data() + size_t(t) * 2048u;
            int bad = -1;
            for (size_t i = 0; i < 2048u; ++i) {
                if (got[i] != ref[i]) { bad = int(i); break; }
            }
            if (bad >= 0) {
                ++bad_toks;
                if (bad_toks <= 3) {
                    std::fprintf(stderr, "[test_topk] FAIL %s S=%u T=%u t=%u pat=%u first_bad=%d got=%d ref=%d\n",
                                 tag, S, T, t, (pat_base + t) & 7u, bad, got[size_t(bad)], ref[size_t(bad)]);
                }
            }
        }
        return bad_toks;
    };

    // 2a. dec_vpu T=1 (W=24): all 8 patterns, S up to 1M.
    {
        const std::array<uint32_t, 6> kDecSizes = {4096u, 8192u, 65536u, 73728u, 262144u, 1048576u};
        for (uint32_t S : kDecSizes) {
            int bad_pats = 0;
            for (uint32_t pat = 0; pat < 8u; ++pat) {
                make_pattern(h_ord.data(), S, pat, 0x12345u + pat * 997u);
                cpu_tile_max(h_ord.data(), S, h_tmax.data());
                upload_ord_tmax(S, 1u);
                run_dec_vpu(S, 1u, 24u);
                const int bad_toks = check_out("dec_vpu", S, 1u, pat);
                if (bad_toks == 0) {
                    ++n_pass;
                } else {
                    ++n_fail;
                    ++bad_pats;
                }
            }
            if (bad_pats == 0) {
                std::printf("[test_topk] PASS dec_vpu T=1 S=%7u (8/8 patterns bit-exact)\n", S);
            }
        }
    }

    // 2b. dec_vpu T=4 (W=6): 4 distinct patterns per run.
    {
        const std::array<uint32_t, 5> kDec4Sizes = {4096u, 8192u, 65536u, 73728u, 262144u};
        for (uint32_t S : kDec4Sizes) {
            for (uint32_t t = 0; t < 4u; ++t) {
                make_pattern(h_ord.data() + size_t(t) * S, S, t, 0x24680u + t * 733u);
                cpu_tile_max(h_ord.data() + size_t(t) * S, S, h_tmax.data() + size_t(t) * (S / 128u));
            }
            upload_ord_tmax(S, 4u);
            run_dec_vpu(S, 4u, 6u);
            const int bad_toks = check_out("dec_vpu", S, 4u, 0u);
            if (bad_toks == 0) {
                ++n_pass;
                std::printf("[test_topk] PASS dec_vpu T=4 S=%7u (4/4 tokens bit-exact)\n", S);
            } else {
                ++n_fail;
            }
        }
    }

    // 3a. pf1 -> pf2 (T=32): 8 patterns cycled across 32 tokens.
    for (uint32_t S : kSizes) {
        for (uint32_t t = 0; t < T_pf; ++t) {
            make_pattern(h_ord.data() + size_t(t) * S, S, t & 7u, 0x54321u + t * 131u);
            cpu_tile_max(h_ord.data() + size_t(t) * S, S, h_tmax.data() + size_t(t) * (S / 128u));
        }
        upload_ord_tmax(S, T_pf);
        run_pf_vpu(S, T_pf);
        const int bad_toks = check_out("pf_vpu", S, T_pf, 0u);
        if (bad_toks == 0) {
            ++n_pass;
            std::printf("[test_topk] PASS pf_vpu T=32 S=%7u (32/32 tokens bit-exact)\n", S);
        } else {
            ++n_fail;
        }
    }

    // 3b. pf1 -> pf2 at S=1048576 with T=4 (8 MiB ord16 + 1 MiB bm).
    {
        const uint32_t S = 1048576u;
        const uint32_t T = 4u;
        for (uint32_t t = 0; t < T; ++t) {
            make_pattern(h_ord.data() + size_t(t) * S, S, t, 0x77777u + t * 313u);
            cpu_tile_max(h_ord.data() + size_t(t) * S, S, h_tmax.data() + size_t(t) * (S / 128u));
        }
        upload_ord_tmax(S, T);
        run_pf_vpu(S, T);
        const int bad_toks = check_out("pf_vpu", S, T, 0u);
        if (bad_toks == 0) {
            ++n_pass;
            std::printf("[test_topk] PASS pf_vpu T=4 S=%7u (4/4 tokens bit-exact)\n", S);
        } else {
            ++n_fail;
        }
    }

    // Helper for Wave M5-P0.3 r2 single-kernel 2-tensor exact ST_TNSR_SQZ prefill Top-2048.
    auto run_pf_sqz = [&](uint32_t S, uint32_t T) {
        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        DirectTpcTensor t2[2] = {
            tpc_tensor_2d(d_ord.address(), DType::I16, S, T),
            tpc_tensor_2d(d_sel.address(), DType::I32, 2048u, T),
        };
        pb.tpc(k_.idx_topk2048_pf_sqz, t2, {}, {T, 1, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        pl.prepare();
        DirectPlan* plist[1] = {&pl};
        rt_->run_chain(plist);
    };

    // 3c. Single-kernel pf_sqz across S in {2048..262144}, T=32 + S=1M, T=4.
    {
        const std::array<uint32_t, 9> kSqzSizes = {
            2048u, 4096u, 8192u, 16384u, 32768u, 34816u, 65536u, 73728u, 262144u
        };
        for (uint32_t S : kSqzSizes) {
            for (uint32_t t = 0; t < T_pf; ++t) {
                make_pattern(h_ord.data() + size_t(t) * S, S, t & 7u, 0x61234u + t * 149u);
            }
            upload_ord_tmax(S, T_pf);
            run_pf_sqz(S, T_pf);
            const int bad_toks = check_out("pf_sqz", S, T_pf, 0u);
            if (bad_toks == 0) {
                ++n_pass;
                std::printf("[test_topk] PASS pf_sqz T=32 S=%7u (32/32 tokens bit-exact)\n", S);
            } else {
                ++n_fail;
            }
        }
        const uint32_t S1m = 1048576u;
        const uint32_t T4 = 4u;
        for (uint32_t t = 0; t < T4; ++t) {
            make_pattern(h_ord.data() + size_t(t) * S1m, S1m, t, 0x88888u + t * 331u);
        }
        upload_ord_tmax(S1m, T4);
        run_pf_sqz(S1m, T4);
        const int bad_toks = check_out("pf_sqz", S1m, T4, 0u);
        if (bad_toks == 0) {
            ++n_pass;
            std::printf("[test_topk] PASS pf_sqz T=4 S=%7u (4/4 tokens bit-exact)\n", S1m);
        } else {
            ++n_fail;
        }
    }

    // 3e. Multi-workitem SQZ_CNTR rotation stress test: T=128 (wi=0..5 >= 4) at S=4096.
    {
        const uint32_t S_rot = 4096u;
        const uint32_t T_rot = 128u;
        const uint64_t ord_bytes = uint64_t(S_rot) * uint64_t(T_rot) * 2ull;
        const uint64_t sel_bytes = 2048ull * uint64_t(T_rot) * 4ull;
        DeviceBuffer d_ord128(*dev_, ord_bytes);
        DeviceBuffer d_sel128(*dev_, sel_bytes);
        HostBuffer hb_ord128(*dev_, al256(ord_bytes));
        std::vector<uint16_t> h_ord128(size_t(S_rot) * size_t(T_rot));
        std::vector<int32_t> h_sel128(size_t(2048u) * size_t(T_rot));
        for (uint32_t t = 0; t < T_rot; ++t) {
            make_pattern(h_ord128.data() + size_t(t) * S_rot, S_rot, t & 7u, 0x91234u + t * 173u);
        }
        std::memcpy(hb_ord128.data(), h_ord128.data(), size_t(ord_bytes));
        stream_->upload(hb_ord128, 0, d_ord128, 0, ord_bytes);
        stream_->synchronize();
        {
            DirectPlan pl(*rt_);
            PlanBuilder pb(pl);
            DirectTpcTensor t2[2] = {
                tpc_tensor_2d(d_ord128.address(), DType::I16, S_rot, T_rot),
                tpc_tensor_2d(d_sel128.address(), DType::I32, 2048u, T_rot),
            };
            pb.tpc(k_.idx_topk2048_pf_sqz, t2, {}, {T_rot, 1, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
            pl.prepare();
            DirectPlan* plist[1] = {&pl};
            rt_->run_chain(plist);
        }
        rt_->download_sync(d_sel128.address(), h_sel128.data(), size_t(sel_bytes));
        int bad_toks = 0;
        for (uint32_t t = 0; t < T_rot; ++t) {
            const auto ref = cpu_topk2048_asc(h_ord128.data() + size_t(t) * S_rot, S_rot);
            const int32_t* got = h_sel128.data() + size_t(t) * 2048u;
            for (size_t i = 0; i < 2048u; ++i) {
                if (got[i] != ref[i]) {
                    if (bad_toks < 3) {
                        std::fprintf(stderr, "[test_topk] FAIL pf_sqz_rot128 t=%u pat=%u first_bad=%zu got=%d ref=%d\n",
                                     t, t & 7u, i, got[i], ref[i]);
                    }
                    ++bad_toks;
                    break;
                }
            }
        }
        if (bad_toks == 0) {
            ++n_pass;
            std::printf("[test_topk] PASS pf_sqz_rot128 T=128 S=%7u (128/128 tokens bit-exact)\n", S_rot);
        } else {
            ++n_fail;
        }
    }

    // 3f. Diagnostic A/B silicon microbench: old pf1+pf2 vs new pf_sqz (T=32, median of 10 runs after 3 warmup).
    {
        struct BenchCase { uint32_t S; uint32_t pat; };
        const std::array<BenchCase, 5> kBench = {{
            {4096u, 7u}, {32768u, 7u}, {65536u, 7u}, {65536u, 0u}, {262144u, 7u}
        }};
        auto bench_median_us = [&](DirectPlan& pl) -> double {
            DirectPlan* plist[1] = {&pl};
            for (int w = 0; w < 3; ++w) rt_->run_chain(plist);
            std::array<double, 10> samples{};
            for (int i = 0; i < 10; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                rt_->run_chain(plist);
                const auto t1 = std::chrono::steady_clock::now();
                samples[size_t(i)] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            std::sort(samples.begin(), samples.end());
            return 0.5 * (samples[4] + samples[5]);
        };
        for (const auto& bc : kBench) {
            const uint32_t S = bc.S;
            for (uint32_t t = 0; t < T_pf; ++t) {
                make_pattern(h_ord.data() + size_t(t) * S, S, bc.pat, 0x33333u + t * 191u);
            }
            upload_ord_tmax(S, T_pf);

            DirectPlan pl_old(*rt_);
            {
                const uint32_t tnz_s = m5_detail::idx_tnz_stride(S);
                PlanBuilder pb(pl_old);
                const auto s1 = pb.alloc_sob();
                DirectTpcTensor t1[4] = {
                    tpc_tensor_2d(d_ord.address(), DType::I16, S, T_pf),
                    tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T_pf),
                    tpc_tensor_2d(d_tnz.address(), DType::F32, tnz_s, T_pf),
                    tpc_tensor_2d(d_meta.address(), DType::I32, 64u, T_pf),
                };
                pb.tpc(k_.idx_topk2048_pf1, t1, {}, {T_pf, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s1);
                DirectTpcTensor t2[4] = {
                    tpc_tensor_2d(d_bm.address(), DType::F32, S / 16u, T_pf),
                    tpc_tensor_2d(d_tnz.address(), DType::F32, tnz_s, T_pf),
                    tpc_tensor_2d(d_meta.address(), DType::I32, 64u, T_pf),
                    tpc_tensor_2d(d_sel.address(), DType::I32, 2048u, T_pf),
                };
                pb.tpc(k_.idx_topk2048_pf2, t2, {}, {3u * T_pf, 1, 1, 1, 1}, 0, 24u, s1, SobHandle{});
                pl_old.prepare();
            }
            DirectPlan pl_new(*rt_);
            {
                PlanBuilder pb(pl_new);
                DirectTpcTensor t2[2] = {
                    tpc_tensor_2d(d_ord.address(), DType::I16, S, T_pf),
                    tpc_tensor_2d(d_sel.address(), DType::I32, 2048u, T_pf),
                };
                pb.tpc(k_.idx_topk2048_pf_sqz, t2, {}, {T_pf, 1, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                pl_new.prepare();
            }
            const double old_us = bench_median_us(pl_old);
            const double new_us = bench_median_us(pl_new);
            std::printf("[test_topk] BENCH S=%7u pat=%u old_us=%8.1f new_us=%8.1f speedup=%.2fx\n",
                        S, bc.pat, old_us, new_us, old_us / std::max(new_us, 1.0));
        }
    }

    // 4. Test m5_idx_score causal masking with off_k > 65536 (straddle, all-masked, all-visible)
    //    and verify BOTH out_ord16 and the 128-key tile_max summary bit-exact.
    {
        const uint32_t Sc = 4096u;
        const uint32_t T_sc = 4u;
        const float ws = 0.0625f;
        DeviceBuffer d_raw(*dev_, uint64_t(Sc) * 4ull * T_sc * 4ull);
        DeviceBuffer d_ikw(*dev_, 132ull * T_sc * 2ull);
        DeviceBuffer d_p0(*dev_, 256ull);
        DeviceBuffer d_o16(*dev_, uint64_t(Sc) * T_sc * 2ull);
        DeviceBuffer d_tm(*dev_, uint64_t(Sc / 128u) * T_sc * 2ull);
        HostBuffer hb_raw(*dev_, al256(uint64_t(Sc) * 4ull * T_sc * 4ull));
        HostBuffer hb_ikw(*dev_, al256(132ull * T_sc * 2ull));
        HostBuffer hb_p0(*dev_, 256ull);

        float* raw_p = hb_raw.as<float>();
        uint16_t* ikw_p = hb_ikw.as<uint16_t>();
        std::memset(ikw_p, 0, 132u * T_sc * 2u);
        for (uint32_t t = 0; t < T_sc; ++t) {
            for (uint32_t h = 0; h < 4u; ++h) {
                ikw_p[size_t(t) * 132u + 128u + h] = f32_to_bf16_rne(float(h + 1u) * 0.5f);
                for (uint32_t j = 0; j < Sc; ++j) {
                    const int v = int((j + t * 17u + h * 13u) % 64u) - 16;
                    raw_p[(size_t(t) * 4u + h) * Sc + j] = float(v);
                }
            }
        }
        stream_->upload(hb_raw, 0, d_raw, 0, uint64_t(Sc) * 4ull * T_sc * 4ull);
        stream_->upload(hb_ikw, 0, d_ikw, 0, 132ull * T_sc * 2ull);
        stream_->synchronize();

        const uint32_t off_k = 73728u;
        const std::array<int32_t, 3> p0_cases = {70000, 75000, 100000};
        std::vector<uint16_t> got16(size_t(Sc) * T_sc);
        std::vector<uint16_t> got_tm(size_t(Sc / 128u) * T_sc);
        std::vector<uint16_t> ref16(size_t(Sc) * T_sc);
        std::vector<uint16_t> ref_tm(size_t(Sc / 128u) * T_sc);
        for (int32_t p0 : p0_cases) {
            std::memset(hb_p0.data(), 0, 256u);
            *hb_p0.as<int32_t>() = p0;
            stream_->upload(hb_p0, 0, d_p0, 0, 256ull);
            stream_->synchronize();

            DirectPlan pl(*rt_);
            PlanBuilder pb(pl);
            const uint32_t s_params[2] = {m5_detail::f32_bits(ws), off_k};
            DirectTpcTensor t_is[5] = {
                tpc_tensor_3d(d_raw.address(), DType::F32, Sc, 4u, T_sc),
                tpc_tensor_2d(d_ikw.address(), DType::BF16, 132u, T_sc),
                tpc_tensor_1d(d_p0.address(), DType::I32, 1u),
                tpc_tensor_2d(d_o16.address(), DType::I16, Sc, T_sc),
                tpc_tensor_2d(d_tm.address(), DType::I16, Sc / 128u, T_sc),
            };
            pb.tpc(k_.idx_score, t_is, s_params, {Sc / 128u, T_sc, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
            pl.prepare();
            DirectPlan* plist[1] = {&pl};
            rt_->run_chain(plist);

            rt_->download_sync(d_o16.address(), got16.data(), size_t(Sc) * T_sc * 2u);
            rt_->download_sync(d_tm.address(), got_tm.data(), size_t(Sc / 128u) * T_sc * 2u);
            int bad = 0;
            int first_t = -1, first_j = -1;
            uint16_t fg = 0, fr = 0;
            for (uint32_t t = 0; t < T_sc; ++t) {
                const int64_t lim = int64_t(p0) + int64_t(t) + 1;
                for (uint32_t j = 0; j < Sc; ++j) {
                    float val = -1.0e30f;
                    if (int64_t(off_k) + int64_t(j) < lim) {
                        float acc = 0.0f;
                        for (uint32_t h = 0; h < 4u; ++h) {
                            const float r = std::max(0.0f, raw_p[(size_t(t) * 4u + h) * Sc + j]);
                            const float w = bf16_bits_to_f32(ikw_p[size_t(t) * 132u + 128u + h]) * ws;
                            acc += r * w;
                        }
                        val = acc;
                    }
                    const uint16_t ref = cpu_f32_to_ord_u16(val);
                    ref16[size_t(t) * Sc + j] = ref;
                    const uint16_t got = got16[size_t(t) * Sc + j];
                    if (got != ref) {
                        if (bad == 0) { first_t = int(t); first_j = int(j); fg = got; fr = ref; }
                        ++bad;
                    }
                }
                cpu_tile_max(ref16.data() + size_t(t) * Sc, Sc, ref_tm.data() + size_t(t) * (Sc / 128u));
            }
            int bad_tm = 0;
            int first_tm_t = -1, first_tm_v = -1;
            uint16_t tg = 0, tr = 0;
            for (uint32_t t = 0; t < T_sc; ++t) {
                for (uint32_t v = 0; v < Sc / 128u; ++v) {
                    const uint16_t got = got_tm[size_t(t) * (Sc / 128u) + v];
                    const uint16_t ref = ref_tm[size_t(t) * (Sc / 128u) + v];
                    if (got != ref) {
                        if (bad_tm == 0) { first_tm_t = int(t); first_tm_v = int(v); tg = got; tr = ref; }
                        ++bad_tm;
                    }
                }
            }
            if (bad == 0 && bad_tm == 0) {
                ++n_pass;
                std::printf("[test_topk] PASS idx_score off_k=%u pos0=%d (Sc=%u T=%u ord16+tile_max bit-exact)\n",
                            off_k, p0, Sc, T_sc);
            } else {
                ++n_fail;
                std::fprintf(stderr, "[test_topk] FAIL idx_score off_k=%u pos0=%d ord_bad=%d first=(t=%d j=%d got=%u ref=%u) tm_bad=%d first_tm=(t=%d v=%d got=%u ref=%u)\n",
                             off_k, p0, bad, first_t, first_j, unsigned(fg), unsigned(fr),
                             bad_tm, first_tm_t, first_tm_v, unsigned(tg), unsigned(tr));
            }
        }
    }

    // 4b. idx_score T=32 (T > 4 branch): ord16-only bit-exact check (tile_max not written).
    {
        const uint32_t Sc = 4096u;
        const uint32_t T_sc = 32u;
        const float ws = 0.0625f;
        DeviceBuffer d_raw32(*dev_, uint64_t(Sc) * 4ull * T_sc * 4ull);
        DeviceBuffer d_ikw32(*dev_, 132ull * T_sc * 2ull);
        DeviceBuffer d_p032(*dev_, 256ull);
        DeviceBuffer d_o16_32(*dev_, uint64_t(Sc) * T_sc * 2ull);
        DeviceBuffer d_tm32(*dev_, uint64_t(Sc / 128u) * T_sc * 2ull);
        HostBuffer hb_raw32(*dev_, al256(uint64_t(Sc) * 4ull * T_sc * 4ull));
        HostBuffer hb_ikw32(*dev_, al256(132ull * T_sc * 2ull));
        HostBuffer hb_p032(*dev_, 256ull);

        float* raw_p = hb_raw32.as<float>();
        uint16_t* ikw_p = hb_ikw32.as<uint16_t>();
        std::memset(ikw_p, 0, 132u * T_sc * 2u);
        for (uint32_t t = 0; t < T_sc; ++t) {
            for (uint32_t h = 0; h < 4u; ++h) {
                ikw_p[size_t(t) * 132u + 128u + h] = f32_to_bf16_rne(float(h + 1u) * 0.5f);
                for (uint32_t j = 0; j < Sc; ++j) {
                    const int v = int((j + t * 17u + h * 13u) % 64u) - 16;
                    raw_p[(size_t(t) * 4u + h) * Sc + j] = float(v);
                }
            }
        }
        stream_->upload(hb_raw32, 0, d_raw32, 0, uint64_t(Sc) * 4ull * T_sc * 4ull);
        stream_->upload(hb_ikw32, 0, d_ikw32, 0, 132ull * T_sc * 2ull);
        stream_->synchronize();

        const uint32_t off_k = 73728u;
        const int32_t p0 = 75000;
        std::memset(hb_p032.data(), 0, 256u);
        *hb_p032.as<int32_t>() = p0;
        stream_->upload(hb_p032, 0, d_p032, 0, 256ull);
        stream_->synchronize();

        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        const uint32_t s_params[2] = {m5_detail::f32_bits(ws), off_k};
        DirectTpcTensor t_is[5] = {
            tpc_tensor_3d(d_raw32.address(), DType::F32, Sc, 4u, T_sc),
            tpc_tensor_2d(d_ikw32.address(), DType::BF16, 132u, T_sc),
            tpc_tensor_1d(d_p032.address(), DType::I32, 1u),
            tpc_tensor_2d(d_o16_32.address(), DType::I16, Sc, T_sc),
            tpc_tensor_2d(d_tm32.address(), DType::I16, Sc / 128u, T_sc),
        };
        pb.tpc(k_.idx_score, t_is, s_params, {(Sc / 256u) * T_sc, 1, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        pl.prepare();
        DirectPlan* plist[1] = {&pl};
        rt_->run_chain(plist);

        std::vector<uint16_t> got16(size_t(Sc) * T_sc);
        rt_->download_sync(d_o16_32.address(), got16.data(), size_t(Sc) * T_sc * 2u);
        int bad = 0;
        int first_t = -1, first_j = -1;
        uint16_t fg = 0, fr = 0;
        for (uint32_t t = 0; t < T_sc; ++t) {
            const int64_t lim = int64_t(p0) + int64_t(t) + 1;
            for (uint32_t j = 0; j < Sc; ++j) {
                float val = -1.0e30f;
                if (int64_t(off_k) + int64_t(j) < lim) {
                    float acc = 0.0f;
                    for (uint32_t h = 0; h < 4u; ++h) {
                        const float r = std::max(0.0f, raw_p[(size_t(t) * 4u + h) * Sc + j]);
                        const float w = bf16_bits_to_f32(ikw_p[size_t(t) * 132u + 128u + h]) * ws;
                        acc += r * w;
                    }
                    val = acc;
                }
                const uint16_t ref = cpu_f32_to_ord_u16(val);
                const uint16_t got = got16[size_t(t) * Sc + j];
                if (got != ref) {
                    if (bad == 0) { first_t = int(t); first_j = int(j); fg = got; fr = ref; }
                    ++bad;
                }
            }
        }
        if (bad == 0) {
            ++n_pass;
            std::printf("[test_topk] PASS idx_score off_k=%u pos0=%d (Sc=%u T=%u ord16-only bit-exact)\n",
                        off_k, p0, Sc, T_sc);
        } else {
            ++n_fail;
            std::fprintf(stderr, "[test_topk] FAIL idx_score off_k=%u pos0=%d (Sc=%u T=%u) ord_bad=%d first=(t=%d j=%d got=%u ref=%u)\n",
                         off_k, p0, Sc, T_sc, bad, first_t, first_j, unsigned(fg), unsigned(fr));
        }
    }

    // 4c. M5-P1.3 end-to-end SRAM ping-pong (4 MiB csz=4096 + 16 MiB csz=16384 -> m5_idx_score) + audit_sync_manager().
    {
        constexpr uint32_t T_sc = 32u;
        const float ws = 0.0625f;
        const std::array<std::pair<uint32_t, uint32_t>, 6> cases = {{
            {4096u, 1u}, {4096u, 2u}, {4096u, 3u}, {4096u, 5u}, {16384u, 2u}, {16384u, 3u}
        }};
        for (const auto& [Csz, n_waves] : cases) {
            const auto pp = m5_detail::compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32, Csz);
            if (!pp.enabled || pp.max_pf32_chunk < Csz) continue;
            const std::string mme_name = "m5_pf32_idx_sc_" + std::to_string(Csz);
            const uint32_t S_tot = n_waves * Csz;
            DeviceBuffer d_iq(*dev_, 128ull * 128ull * 2ull);
            DeviceBuffer d_ik(*dev_, uint64_t(S_tot) * 128ull * 2ull);
            DeviceBuffer d_ikw(*dev_, al256(132ull * T_sc * 2ull));
            DeviceBuffer d_p0(*dev_, 256ull);
            DeviceBuffer d_o_sram(*dev_, uint64_t(S_tot) * T_sc * 2ull);
            DeviceBuffer d_o_hbm(*dev_, uint64_t(S_tot) * T_sc * 2ull);
            DeviceBuffer d_tm(*dev_, uint64_t(S_tot / 128u) * T_sc * 2ull);
            HostBuffer hb_iq(*dev_, al256(128ull * 128ull * 2ull));
            HostBuffer hb_ik(*dev_, al256(uint64_t(S_tot) * 128ull * 2ull));
            HostBuffer hb_ikw(*dev_, al256(132ull * T_sc * 2ull));
            HostBuffer hb_p0(*dev_, 256ull);

            uint16_t* iq_p = hb_iq.as<uint16_t>();
            uint16_t* ik_p = hb_ik.as<uint16_t>();
            uint16_t* ikw_p = hb_ikw.as<uint16_t>();
            for (uint32_t i = 0; i < 128u * 128u; ++i) {
                iq_p[i] = f32_to_bf16_rne(float(int((i * 17u + 5u) % 31u) - 15) * 0.0625f);
            }
            for (uint32_t i = 0; i < S_tot * 128u; ++i) {
                ik_p[i] = f32_to_bf16_rne(float(int((i * 29u + 7u) % 31u) - 15) * 0.0625f);
            }
            std::memset(ikw_p, 0, 132u * T_sc * 2u);
            for (uint32_t t = 0; t < T_sc; ++t) {
                for (uint32_t h = 0; h < 4u; ++h) {
                    ikw_p[size_t(t) * 132u + 128u + h] = f32_to_bf16_rne(float(h + 1u) * 0.375f);
                }
            }
            const int32_t p0 = int32_t(S_tot - 200u);  // straddles causal boundary in final wave
            std::memset(hb_p0.data(), 0, 256u);
            *hb_p0.as<int32_t>() = p0;
            stream_->upload(hb_iq, 0, d_iq, 0, 128ull * 128ull * 2ull);
            stream_->upload(hb_ik, 0, d_ik, 0, uint64_t(S_tot) * 128ull * 2ull);
            stream_->upload(hb_ikw, 0, d_ikw, 0, 132ull * T_sc * 2ull);
            stream_->upload(hb_p0, 0, d_p0, 0, 256ull);
            stream_->synchronize();

            // Reference plan: serial MME -> HBM -> TPC
            {
                DirectPlan pl_ref(*rt_);
                PlanBuilder pb(pl_ref);
                SobHandle s_prev{};
                for (uint32_t wi = 0u; wi < n_waves; ++wi) {
                    const uint32_t ok = wi * Csz;
                    const auto s_raw = pb.alloc_sob();
                    pb.mme(require_mme(mme_name),
                           d_iq.address(), d_ik.address() + uint64_t(ok) * 128ull * 2ull,
                           sc_.idx_raw_f32, s_prev, s_raw);
                    const SobHandle s_sc = (wi + 1u < n_waves) ? pb.alloc_sob() : SobHandle{};
                    const uint32_t sp[2] = {m5_detail::f32_bits(ws), ok};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(sc_.idx_raw_f32, DType::F32, Csz, 4u, T_sc),
                        tpc_tensor_2d(d_ikw.address(), DType::BF16, 132u, T_sc),
                        tpc_tensor_1d(d_p0.address(), DType::I32, 1u),
                        tpc_tensor_strided(d_o_hbm.address() + uint64_t(ok) * 2ull, DType::I16, 2,
                                           {Csz, T_sc, 1, 1, 1}, {1u, S_tot, 0, 0, 0}),
                        tpc_tensor_strided(d_tm.address() + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                           {Csz / 128u, T_sc, 1, 1, 1}, {1u, S_tot / 128u, 0, 0, 0}),
                    };
                    pb.tpc(k_.idx_score, t_is, sp, {(Csz / 256u) * T_sc, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc);
                    s_prev = s_sc;
                }
                pl_ref.prepare();
                DirectPlan* plist[1] = {&pl_ref};
                rt_->run_chain(plist);
            }

            // Candidate plan: 4 MiB SRAM ping-pong with tpc_merge + tpc_lean + mme_merge
            DirectPlan pl_pp(*rt_);
            pl_pp.set_tpc_merge(true);
            pl_pp.set_tpc_lean(true);
            pl_pp.set_mme_merge(true);
            {
                PlanBuilder pb(pl_pp);
                if (pp.enabled && n_waves >= 2u) {
                    const SobHandle sob_m[2] = {pb.alloc_sob(), pb.alloc_sob()};
                    const SobHandle sob_r[2] = {
                        (n_waves > 2u) ? pb.alloc_sob() : SobHandle{},
                        (n_waves > 3u) ? pb.alloc_sob() : SobHandle{},
                    };
                    auto emit_m = [&](uint32_t wi) {
                        const uint32_t bi = wi & 1u;
                        const int fb = (bi == 0u) ? 3 : 2;
                        const uint32_t ok = wi * Csz;
                        pb.mme(require_mme(mme_name),
                               d_iq.address(), d_ik.address() + uint64_t(ok) * 128ull * 2ull,
                               pp.buf[bi], (wi < 2u) ? SobHandle{} : sob_r[bi], sob_m[bi], {}, 0u, fb);
                    };
                    auto emit_t = [&](uint32_t wi) {
                        const uint32_t bi = wi & 1u;
                        const int fb = (bi == 0u) ? 3 : 2;
                        const uint32_t ok = wi * Csz;
                        const uint32_t sp[2] = {m5_detail::f32_bits(ws), ok};
                        DirectTpcTensor t_is[5] = {
                            tpc_tensor_3d(pp.buf[bi], DType::F32, Csz, 4u, T_sc),
                            tpc_tensor_2d(d_ikw.address(), DType::BF16, 132u, T_sc),
                            tpc_tensor_1d(d_p0.address(), DType::I32, 1u),
                            tpc_tensor_strided(d_o_sram.address() + uint64_t(ok) * 2ull, DType::I16, 2,
                                               {Csz, T_sc, 1, 1, 1}, {1u, S_tot, 0, 0, 0}),
                            tpc_tensor_strided(d_tm.address() + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                               {Csz / 128u, T_sc, 1, 1, 1}, {1u, S_tot / 128u, 0, 0, 0}),
                        };
                        pb.tpc(k_.idx_score, t_is, sp, {(Csz / 256u) * T_sc, 1, 1, 1, 1}, 0, 24u,
                               sob_m[bi], (wi + 2u < n_waves) ? sob_r[bi] : SobHandle{}, 0xa, {}, {}, fb);
                    };
                    emit_m(0u);
                    for (uint32_t wi = 0u; wi < n_waves; ++wi) {
                        if (wi + 1u < n_waves) emit_m(wi + 1u);
                        emit_t(wi);
                    }
                } else {
                    const auto s_raw = pb.alloc_sob();
                    pb.mme(require_mme(mme_name), d_iq.address(), d_ik.address(),
                           pp.buf[0], SobHandle{}, s_raw);
                    const uint32_t sp[2] = {m5_detail::f32_bits(ws), 0u};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(pp.buf[0], DType::F32, Csz, 4u, T_sc),
                        tpc_tensor_2d(d_ikw.address(), DType::BF16, 132u, T_sc),
                        tpc_tensor_1d(d_p0.address(), DType::I32, 1u),
                        tpc_tensor_2d(d_o_sram.address(), DType::I16, Csz, T_sc),
                        tpc_tensor_2d(d_tm.address(), DType::I16, Csz / 128u, T_sc),
                    };
                    pb.tpc(k_.idx_score, t_is, sp, {(Csz / 256u) * T_sc, 1, 1, 1, 1}, 0, 24u, s_raw, SobHandle{});
                }
            }
            const auto rep = pl_pp.audit_sync_manager(~uint64_t(0));
            pl_pp.prepare();
            DirectPlan* plist[1] = {&pl_pp};
            rt_->run_chain(plist);

            std::vector<uint16_t> got_sram(size_t(S_tot) * T_sc);
            std::vector<uint16_t> got_hbm(size_t(S_tot) * T_sc);
            rt_->download_sync(d_o_sram.address(), got_sram.data(), got_sram.size() * 2u);
            rt_->download_sync(d_o_hbm.address(), got_hbm.data(), got_hbm.size() * 2u);
            int bad = 0;
            for (size_t i = 0; i < got_sram.size(); ++i) {
                if (got_sram[i] != got_hbm[i]) ++bad;
            }
            if (bad == 0 && rep.ok && rep.warnings.empty()) {
                ++n_pass;
                std::printf("[test_topk] PASS sram_pingpong csz=%u waves=%u S=%u (sram=%d audit=OK bit-exact)\n",
                            Csz, n_waves, S_tot, pp.enabled ? 1 : 0);
            } else {
                ++n_fail;
                std::fprintf(stderr, "[test_topk] FAIL sram_pingpong csz=%u waves=%u S=%u bad=%d audit_ok=%d errs=%zu warns=%zu\n",
                             Csz, n_waves, S_tot, bad, rep.ok ? 1 : 0, rep.errors.size(), rep.warnings.size());
                for (const auto& e : rep.errors) std::fprintf(stderr, "  err: %s\n", e.c_str());
                for (const auto& w : rep.warnings) std::fprintf(stderr, "  warn: %s\n", w.c_str());
            }
        }
    }

    // 4d. G6-B: verify mme_pair(m5_t128_idx_wq.with_outer_loop(2)) + 4-SOB SRAM ping-pong vs 16x m5_t32_idx_wq.
    {
        const auto iq_sram = m5_detail::compute_m5_idx_iq_sram(rt_->sram_base(), rt_->sram_usable());
        if (iq_sram.enabled) {
            constexpr uint32_t T_test = 1024u;
            const uint32_t H = cfg_.hidden;
            const uint32_t iq_dim = cfg_.index_heads * cfg_.index_head_dim;  // 512
            DeviceBuffer d_x(*dev_, uint64_t(T_test) * H * 2ull);
            DeviceBuffer d_w(*dev_, uint64_t(iq_dim) * H * 2ull);
            DeviceBuffer d_nw(*dev_, uint64_t(H) * 2ull);
            DeviceBuffer d_nb(*dev_, uint64_t(H) * 2ull);
            DeviceBuffer d_o_ref(*dev_, uint64_t(T_test) * iq_dim * 2ull);
            DeviceBuffer d_o_g6(*dev_, uint64_t(T_test) * iq_dim * 2ull);
            HostBuffer hb_x(*dev_, al256(uint64_t(T_test) * H * 2ull));
            HostBuffer hb_w(*dev_, al256(uint64_t(iq_dim) * H * 2ull));
            HostBuffer hb_nw(*dev_, al256(uint64_t(H) * 2ull));
            HostBuffer hb_nb(*dev_, al256(uint64_t(H) * 2ull));
            for (size_t i = 0; i < size_t(T_test) * H; ++i)
                hb_x.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 13u + 7u) % 29u) - 14) * 0.0625f);
            for (size_t i = 0; i < size_t(iq_dim) * H; ++i)
                hb_w.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 19u + 3u) % 23u) - 11) * 0.03125f);
            for (uint32_t i = 0; i < H; ++i) {
                hb_nw.as<uint16_t>()[i] = f32_to_bf16_rne(1.0f + float(int(i % 7u) - 3) * 0.05f);
                hb_nb.as<uint16_t>()[i] = f32_to_bf16_rne(float(int(i % 5u) - 2) * 0.02f);
            }
            stream_->upload(hb_x, 0, d_x, 0, uint64_t(T_test) * H * 2ull);
            stream_->upload(hb_w, 0, d_w, 0, uint64_t(iq_dim) * H * 2ull);
            stream_->upload(hb_nw, 0, d_nw, 0, uint64_t(H) * 2ull);
            stream_->upload(hb_nb, 0, d_nb, 0, uint64_t(H) * 2ull);
            stream_->synchronize();

            const uint32_t s_eps[1] = {m5_detail::f32_bits(cfg_.indexer_norm_eps)};
            // Reference: 32 x (layernorm(32) -> m5_t32_idx_wq)
            for (uint32_t off = 0; off < T_test; off += 32u) {
                DirectPlan pl_r(*rt_);
                PlanBuilder pb(pl_r);
                const auto s_q = pb.alloc_sob();
                DirectTpcTensor t_q[4] = {
                    tpc_tensor_2d(d_x.address() + uint64_t(off) * H * 2ull, DType::BF16, H, 32u),
                    tpc_tensor_1d(d_nw.address(), DType::BF16, H),
                    tpc_tensor_1d(d_nb.address(), DType::BF16, H),
                    tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 32u),
                };
                pb.tpc(k_.layernorm, t_q, s_eps, {32u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_q);
                pb.mme(require_mme("m5_t32_idx_wq"), sc_.idx_q_in, d_w.address(),
                       d_o_ref.address() + uint64_t(off) * iq_dim * 2ull, s_q, SobHandle{});
                pl_r.prepare();
                DirectPlan* plist[1] = {&pl_r};
                rt_->run_chain(plist);
            }

            // Candidate G6-B: 2 strips of 512 via 4-SOB ping-pong + Dual-MME m5_t128_idx_wq.with_outer_loop(4)
            DirectPlan pl_g6(*rt_);
            pl_g6.set_tpc_merge(true);
            pl_g6.set_tpc_lean(true);
            pl_g6.set_mme_merge(true);
            {
                PlanBuilder pb(pl_g6);
                const MmeTemplate wq_ol4 =
                    require_mme("m5_t128_idx_wq").with_outer_loop(4u, 128u * H, 0u, 128u * iq_dim, /*engine0_only=*/false);
                const SobHandle sob_t[2] = {pb.alloc_sob(), pb.alloc_sob()};
                for (uint32_t s_i = 0u; s_i < 2u; ++s_i) {
                    const int fb = (s_i == 0u) ? 3 : 2;
                    const uint64_t off_t = uint64_t(s_i) * 512ull;
                    DirectTpcTensor t_q[4] = {
                        tpc_tensor_2d(d_x.address() + off_t * H * 2ull, DType::BF16, H, 512u),
                        tpc_tensor_1d(d_nw.address(), DType::BF16, H),
                        tpc_tensor_1d(d_nb.address(), DType::BF16, H),
                        tpc_tensor_2d(iq_sram.qin_pp[s_i], DType::BF16, H, 512u),
                    };
                    pb.tpc(k_.layernorm, t_q, s_eps, {512u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, sob_t[s_i], 0xa, {}, {}, fb);
                }
                for (uint32_t s_i = 0u; s_i < 2u; ++s_i) {
                    const int fb = (s_i == 0u) ? 3 : 2;
                    const uint64_t off_t = uint64_t(s_i) * 512ull;
                    const uint64_t c0 = d_o_g6.address() + off_t * iq_dim * 2ull;
                    pb.mme(wq_ol4, iq_sram.qin_pp[s_i], d_w.address(), c0, sob_t[s_i], SobHandle{}, {}, 0u, fb);
                }
            }
            const auto rep = pl_g6.audit_sync_manager(~uint64_t(0));
            pl_g6.prepare();
            DirectPlan* plist[1] = {&pl_g6};
            rt_->run_chain(plist);

            std::vector<uint16_t> got_r(size_t(T_test) * iq_dim);
            std::vector<uint16_t> got_g(size_t(T_test) * iq_dim);
            rt_->download_sync(d_o_ref.address(), got_r.data(), got_r.size() * 2u);
            rt_->download_sync(d_o_g6.address(), got_g.data(), got_g.size() * 2u);
            int bad = 0;
            for (size_t i = 0; i < got_r.size(); ++i) {
                if (got_r[i] != got_g[i]) ++bad;
            }
            if (bad == 0 && rep.ok && rep.warnings.empty()) {
                ++n_pass;
                std::printf("[test_topk] PASS g6b_mme_pair_ol2_idx_wq T=%u (audit=OK bit-exact)\n", T_test);
            } else {
                ++n_fail;
                std::fprintf(stderr, "[test_topk] FAIL g6b_mme_pair_ol2_idx_wq bad=%d audit_ok=%d errs=%zu warns=%zu\n",
                             bad, rep.ok ? 1 : 0, rep.errors.size(), rep.warnings.size());
                for (const auto& e : rep.errors) std::fprintf(stderr, "  err: %s\n", e.c_str());
            }
        }
    }

    // 4e. G6-A: verify ensure_mqa_tok_pair_plan (Dual-MME mme_pair QK/PV + overlapped layernorm)
    //     is 100% bit-exact vs single-token ensure_mqa_tok_plan for both distinct-slot and same-slot (p, p+1)
    //     across all 4 dense buckets Sb in {256, 512, 1024, 2048}, with 0 audit errors/warnings.
    {
        const uint32_t D = cfg_.head_dim;
        const uint32_t mq_loc = mqa_q_loc();
        const uint32_t mqkv_loc = mqa_qkv_loc();
        const uint32_t mi = 0u;
        const uint32_t kBuckets[4] = {256u, 512u, 1024u, 2048u};
        const uint32_t kPos0[4]    = {199u, 381u, 777u, 1555u};

        // Pre-seed two KV/IK buffers on slot 0 and slot 1 with deterministic finite BF16 patterns.
        ensure_slot_kv_cap(0u, 2048u);
        if (max_slots_ > 1u) ensure_slot_kv_cap(1u, 2048u);
        const uint32_t sl_a = 0u;
        const uint32_t sl_b = (max_slots_ > 1u) ? 1u : 0u;
        {
            HostBuffer hb_kv(*dev_, al256(uint64_t(2048u) * D * 2ull));
            for (size_t i = 0; i < size_t(2048u) * D; ++i)
                hb_kv.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 17u + 5u) % 29u) - 14) * 0.03125f);
            rt_->pdma_h2d_sync(hb_kv.data(), k_slice_addr(sl_a, mi), uint64_t(2048u) * D * 2ull);
            for (size_t i = 0; i < size_t(2048u) * D; ++i)
                hb_kv.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 23u + 11u) % 31u) - 15) * 0.03125f);
            rt_->pdma_h2d_sync(hb_kv.data(), v_slice_addr(sl_a, mi), uint64_t(2048u) * D * 2ull);
            if (sl_b != sl_a) {
                for (size_t i = 0; i < size_t(2048u) * D; ++i)
                    hb_kv.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 13u + 3u) % 27u) - 13) * 0.03125f);
                rt_->pdma_h2d_sync(hb_kv.data(), k_slice_addr(sl_b, mi), uint64_t(2048u) * D * 2ull);
                for (size_t i = 0; i < size_t(2048u) * D; ++i)
                    hb_kv.as<uint16_t>()[i] = f32_to_bf16_rne(float(int((i * 29u + 7u) % 23u) - 11) * 0.03125f);
                rt_->pdma_h2d_sync(hb_kv.data(), v_slice_addr(sl_b, mi), uint64_t(2048u) * D * 2ull);
            }
        }
        std::vector<uint16_t> h_qkv(size_t(2u) * mqkv_loc);
        std::vector<uint16_t> h_ikw(size_t(2u) * 132u);
        for (size_t i = 0; i < h_qkv.size(); ++i)
            h_qkv[i] = f32_to_bf16_rne(float(int((i * 31u + 9u) % 37u) - 18) * 0.03125f);
        for (size_t i = 0; i < h_ikw.size(); ++i)
            h_ikw[i] = f32_to_bf16_rne(float(int((i * 11u + 1u) % 25u) - 12) * 0.0625f);
        rt_->pdma_h2d_sync(h_qkv.data(), sc_.mqa_qkv, h_qkv.size() * 2u);
        rt_->pdma_h2d_sync(h_ikw.data(), sc_.idx_ikw, h_ikw.size() * 2u);

        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t Sb = kBuckets[bi];
            const bool same_slot = (bi % 2 == 1) || (sl_b == sl_a);
            const uint32_t sl0 = sl_a;
            const uint32_t sl1 = same_slot ? sl_a : sl_b;
            const uint32_t p0 = kPos0[bi];
            const uint32_t p1 = same_slot ? (p0 + 1u) : (p0 - 7u);
            rt_->pdma_h2d_sync(&p0, sc_.pos0 + 0ull, 4u);
            rt_->pdma_h2d_sync(&p1, sc_.pos0 + 256ull, 4u);

            // Reference: two single-token plans.
            auto& mp0 = ensure_mqa_tok_plan(mi, 0u, Sb);
            auto& mp1 = ensure_mqa_tok_plan(mi, 1u, Sb);
            const auto rep_s = mp0.plan->audit_sync_manager(~uint64_t(0));
            patch_addr(*mp0.plan, mp0.h_k, k_slice_addr(sl0, mi));
            patch_addr(*mp0.plan, mp0.h_v, v_slice_addr(sl0, mi));
            patch_addr(*mp0.plan, mp0.h_ik, ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull);
            patch_addr(*mp1.plan, mp1.h_k, k_slice_addr(sl1, mi));
            patch_addr(*mp1.plan, mp1.h_v, v_slice_addr(sl1, mi));
            patch_addr(*mp1.plan, mp1.h_ik, ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull);
            DirectPlan* ref_chain[2] = {mp0.plan.get(), mp1.plan.get()};
            rt_->run_chain(ref_chain);
            std::vector<uint16_t> o_ref(size_t(2u) * mq_loc), ik0_ref(128u), ik1_ref(128u);
            rt_->download_sync(sc_.mqa_o, o_ref.data(), o_ref.size() * 2u);
            rt_->download_sync(ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull, ik0_ref.data(), 256u);
            rt_->download_sync(ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull, ik1_ref.data(), 256u);

            // Zero outputs before running paired plan.
            std::vector<uint16_t> z_o(size_t(2u) * mq_loc, 0u), z_ik(128u, 0u);
            rt_->pdma_h2d_sync(z_o.data(), sc_.mqa_o, z_o.size() * 2u);
            rt_->pdma_h2d_sync(z_ik.data(), ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull, 256u);
            rt_->pdma_h2d_sync(z_ik.data(), ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull, 256u);

            // Candidate G6-A: paired plan.
            auto& pp = ensure_mqa_tok_pair_plan(mi, 0u, Sb);
            const auto rep_p = pp.plan->audit_sync_manager(~uint64_t(0));
            patch_addr(*pp.plan, pp.h_qkv0, sc_.mqa_qkv);
            patch_addr(*pp.plan, pp.h_pos0, sc_.pos0);
            patch_addr(*pp.plan, pp.h_q0,   sc_.mqa_q);
            patch_addr(*pp.plan, pp.h_k0,   k_slice_addr(sl0, mi));
            patch_addr(*pp.plan, pp.h_v0,   v_slice_addr(sl0, mi));
            patch_addr(*pp.plan, pp.h_ikw0, sc_.idx_ikw);
            patch_addr(*pp.plan, pp.h_ik0,  ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull);
            patch_addr(*pp.plan, pp.h_o0,   sc_.mqa_o);
            patch_addr(*pp.plan, pp.h_qkv1, sc_.mqa_qkv + uint64_t(mqkv_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_pos1, sc_.pos0 + 256ull);
            patch_addr(*pp.plan, pp.h_q1,   sc_.mqa_q + uint64_t(mq_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_k1,   k_slice_addr(sl1, mi));
            patch_addr(*pp.plan, pp.h_v1,   v_slice_addr(sl1, mi));
            patch_addr(*pp.plan, pp.h_ikw1, sc_.idx_ikw + 132ull * 2ull);
            patch_addr(*pp.plan, pp.h_ik1,  ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull);
            patch_addr(*pp.plan, pp.h_o1,   sc_.mqa_o + uint64_t(mq_loc) * 2ull);
            DirectPlan* pair_chain[1] = {pp.plan.get()};
            rt_->run_chain(pair_chain);

            std::vector<uint16_t> o_got(size_t(2u) * mq_loc), ik0_got(128u), ik1_got(128u);
            rt_->download_sync(sc_.mqa_o, o_got.data(), o_got.size() * 2u);
            rt_->download_sync(ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull, ik0_got.data(), 256u);
            rt_->download_sync(ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull, ik1_got.data(), 256u);

            int bad = 0;
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_got[i]) ++bad;
            for (size_t i = 0; i < 128u; ++i) if (ik0_ref[i] != ik0_got[i]) ++bad;
            for (size_t i = 0; i < 128u; ++i) if (ik1_ref[i] != ik1_got[i]) ++bad;
            const bool aud_ok = rep_s.ok && rep_s.warnings.empty() && rep_p.ok && rep_p.warnings.empty();
            if (bad == 0 && aud_ok) {
                ++n_pass;
                std::printf("[test_topk] PASS g6a_mqa_tok_pair Sb=%u mode=%s (audit=OK bit-exact)\n",
                            Sb, same_slot ? "same_slot" : "diff_slot");
            } else {
                ++n_fail;
                std::fprintf(stderr, "[test_topk] FAIL g6a_mqa_tok_pair Sb=%u mode=%s bad=%d aud_s=%d/%zu aud_p=%d/%zu\n",
                             Sb, same_slot ? "same_slot" : "diff_slot", bad,
                             rep_s.ok ? 1 : 0, rep_s.warnings.size(), rep_p.ok ? 1 : 0, rep_p.warnings.size());
                for (const auto& e : rep_s.errors) std::fprintf(stderr, "  s_err: %s\n", e.c_str());
                for (const auto& e : rep_p.errors) std::fprintf(stderr, "  p_err: %s\n", e.c_str());
            }
        }
        reset_slot(sl_a);
        if (sl_b != sl_a) reset_slot(sl_b);
    }

    std::printf("[test_topk] SUMMARY: pass=%d fail=%d\n", n_pass, n_fail);
    return n_fail == 0;
}

}  // namespace g2m
