// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 runtime-native MME template synthesis (ICD-V2-1).
//
// Wave V2.1: retires the offline Synapse `mme_descs_m5/` capture tree in favour of
// native MmeTemplate::synthesize(const GemmParams&) descriptors. Every key name and
// (B, M, K, N, dtype_in, dtype_out, trans_a, trans_b, fp8_bias_a, fp8_bias_b) table row
// below is transcribed 1:1 from tools/m5_mme_manifest*.json
// (420 text + 28 Pixtral-30L vision = 448 specs, zero Synapse at runtime).
// Wave V2.1b appends 24 natively designed 3D-batched specs (12 text MQA QK/PV + 12 strided
// vision QK/PV), giving 432 text + 40 vision = 472 templates.
// Wave M5-P0.1 appends 111 natively synthesized macro-chunk prefill specs
// (T in {512, 2048, 4096} unsharded + sharded TP=1/2/4) and larger Rolling-SRAM MoE
// tiles (m in {96, 128, 192, 256}). Wave M5-P0.2 appends 12 natively synthesized draft
// FP8->F32 lm_head specs (M in {1, 2, 4, 8}, K=3072, N=131072 TP=1/2 and N=65536 TP=4),
// giving 555 text templates. Wave Y3 (Commit 1) appends 5 natively synthesized fused MoE
// gate+down BF16->F32 specs (M in {1, 2, 4, 8, 32}, K=3072, N=1280), giving 560 text
// templates. Zero-loss FP8 policy:
// ONLY gdp_qkvg_f8 / dense_w1_f8 / sh_w1_f8 / *_lmhead_f8 use DType::F8 (bias 7/7).
// All specs request MmeGeometry::Auto so V2.1 can A/B the analytic geometry against
// Synapse offline dumps on module 0.
#pragma once

#include "g2m/direct_mme.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace g2m::m5_detail {

// One Mistral 5 MME template request.
//   batch       manifest key "B" (3D batched GEMM, default 1)
//   trans_a     false = HW transA=1, row-major A[b,M,K] (manifest ta absent/false)
//               true  = HW transA=0, A stored as [b,K,M] (m5_wy_b{6,12,24}_ds_ta only)
//   trans_b     true  = HW transB=1, B stored as [b,N,K]^T; false = B[b,K,N]
//   dtype_in    manifest "a"/"b" (always equal across all 448 manifests)
struct M5MmeSpec {
    const char* name;
    uint32_t batch;
    uint32_t M;
    uint32_t K;
    uint32_t N;
    DType dtype_in;
    DType dtype_out;
    bool trans_a;
    bool trans_b;
    uint8_t fp8_bias_a;
    uint8_t fp8_bias_b;
};

// DType aliases used by the spec tables below.
inline constexpr DType kM5Bf16 = DType::BF16;
inline constexpr DType kM5F32 = DType::F32;
inline constexpr DType kM5F8 = DType::F8;
inline constexpr DType kM5F16 = DType::F16;
inline constexpr DType kM5F8_152 = DType::F8_152;

// tools/m5_mme_manifest.json (107 specs): TP=1 decode/prefill GEMMs, lm_head, MQA QK/PV, indexer scores
inline constexpr M5MmeSpec kM5MmeTextMain[] = {
    {"m5_t1_gdp_qkvg", 1, 1, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_gdp_db", 1, 1, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_gdp_wo", 1, 1, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_mqa_qkv", 1, 1, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_mqa_wo", 1, 1, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_idx_wkw", 1, 1, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_idx_wq", 1, 1, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_dense_w1", 1, 1, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_dense_w2", 1, 1, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_moe_down", 1, 1, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_moe_up", 1, 1, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_sh_w1", 1, 1, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_sh_w2", 1, 1, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t1_moe_gate", 1, 1, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t1_lmhead_h", 1, 1, 3072, 131072, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t2_lmhead_h", 1, 2, 3072, 131072, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_lmhead_h", 1, 4, 3072, 131072, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t8_lmhead_h", 1, 8, 3072, 131072, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t2_gdp_qkvg", 1, 2, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_gdp_db", 1, 2, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_gdp_wo", 1, 2, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_mqa_qkv", 1, 2, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_mqa_wo", 1, 2, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_idx_wkw", 1, 2, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_idx_wq", 1, 2, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_dense_w1", 1, 2, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_dense_w2", 1, 2, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_moe_down", 1, 2, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_moe_up", 1, 2, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_sh_w1", 1, 2, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t2_moe_gate", 1, 2, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t2_sh_w2", 1, 2, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_gdp_qkvg", 1, 4, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_gdp_db", 1, 4, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_gdp_wo", 1, 4, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_mqa_qkv", 1, 4, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_mqa_wo", 1, 4, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_idx_wkw", 1, 4, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_idx_wq", 1, 4, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_dense_w1", 1, 4, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_dense_w2", 1, 4, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_moe_down", 1, 4, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_moe_up", 1, 4, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_sh_w1", 1, 4, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t4_moe_gate", 1, 4, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_sh_w2", 1, 4, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_gdp_qkvg", 1, 8, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_gdp_db", 1, 8, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_gdp_wo", 1, 8, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_mqa_qkv", 1, 8, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_mqa_wo", 1, 8, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_idx_wkw", 1, 8, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_idx_wq", 1, 8, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_dense_w1", 1, 8, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_dense_w2", 1, 8, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_moe_down", 1, 8, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_moe_up", 1, 8, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_sh_w1", 1, 8, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t8_moe_gate", 1, 8, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t8_sh_w2", 1, 8, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_gdp_qkvg", 1, 32, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_gdp_db", 1, 32, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_gdp_wo", 1, 32, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_mqa_qkv", 1, 32, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_mqa_wo", 1, 32, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_idx_wkw", 1, 32, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_idx_wq", 1, 32, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_dense_w1", 1, 32, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_dense_w2", 1, 32, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_moe_down", 1, 32, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_moe_up", 1, 32, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_sh_w1", 1, 32, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t32_moe_gate", 1, 32, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t32_sh_w2", 1, 32, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_gdp_qkvg", 1, 128, 3072, 18432, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_gdp_db", 1, 128, 3072, 128, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_gdp_wo", 1, 128, 1536, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_mqa_qkv", 1, 128, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_mqa_wo", 1, 128, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_idx_wkw", 1, 128, 3072, 132, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_idx_wq", 1, 128, 3072, 512, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_dense_w1", 1, 128, 3072, 12288, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_dense_w2", 1, 128, 12288, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_moe_down", 1, 128, 3072, 768, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_moe_up", 1, 128, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_sh_w1", 1, 128, 3072, 4096, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_t128_moe_gate", 1, 128, 3072, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t128_sh_w2", 1, 128, 4096, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_d1_mqa_qk_256", 1, 16, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_mqa_pv_256", 1, 16, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_d1_mqa_qk_512", 1, 16, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_mqa_pv_512", 1, 16, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_d1_mqa_qk_1024", 1, 16, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_mqa_pv_1024", 1, 16, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_d1_mqa_qk_2048", 1, 16, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_mqa_pv_2048", 1, 16, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_t8_mqa_qk_256", 1, 128, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t8_mqa_pv_256", 1, 128, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_t32_mqa_qk_256", 1, 512, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t32_mqa_pv_256", 1, 512, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_t128_mqa_qk_256", 1, 2048, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t128_mqa_pv_256", 1, 2048, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_d1_idx_sc_4096", 1, 4, 128, 4096, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_idx_sc_8192", 1, 4, 128, 8192, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_idx_sc_16384", 1, 4, 128, 16384, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_idx_sc_32768", 1, 4, 128, 32768, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d1_idx_sc_65536", 1, 4, 128, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
};
static_assert(sizeof(kM5MmeTextMain) / sizeof(kM5MmeTextMain[0]) == 107u,
              "tools/m5_mme_manifest.json must contribute 107 specs");

// tools/m5_mme_manifest_tp.json (116 specs): TP=2/TP=4 sharded GEMMs, MQA QK/PV, TP=4 lm_head
inline constexpr M5MmeSpec kM5MmeTextTp[] = {
    {"m5_tp2_t1_gdp_qkvg", 1, 1, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_gdp_wo", 1, 1, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_mqa_qkv", 1, 1, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_mqa_wo", 1, 1, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_dense_w1", 1, 1, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_dense_w2", 1, 1, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_sh_w1", 1, 1, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_sh_w2", 1, 1, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_gdp_qkvg", 1, 2, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_gdp_wo", 1, 2, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_mqa_qkv", 1, 2, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_mqa_wo", 1, 2, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_dense_w1", 1, 2, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_dense_w2", 1, 2, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_sh_w1", 1, 2, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_sh_w2", 1, 2, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_gdp_qkvg", 1, 4, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_gdp_wo", 1, 4, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_mqa_qkv", 1, 4, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_mqa_wo", 1, 4, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_dense_w1", 1, 4, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_dense_w2", 1, 4, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_sh_w1", 1, 4, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_sh_w2", 1, 4, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_gdp_qkvg", 1, 8, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_gdp_wo", 1, 8, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_mqa_qkv", 1, 8, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_mqa_wo", 1, 8, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_dense_w1", 1, 8, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_dense_w2", 1, 8, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_sh_w1", 1, 8, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_sh_w2", 1, 8, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_gdp_qkvg", 1, 32, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_gdp_wo", 1, 32, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_mqa_qkv", 1, 32, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_mqa_wo", 1, 32, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_dense_w1", 1, 32, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_dense_w2", 1, 32, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_sh_w1", 1, 32, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_sh_w2", 1, 32, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_gdp_qkvg", 1, 128, 3072, 9216, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_gdp_wo", 1, 128, 768, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_mqa_qkv", 1, 128, 3072, 2560, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_mqa_wo", 1, 128, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_dense_w1", 1, 128, 3072, 6144, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_dense_w2", 1, 128, 6144, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_sh_w1", 1, 128, 3072, 2048, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_sh_w2", 1, 128, 2048, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_d1_mqa_qk_256", 1, 8, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d1_mqa_pv_256", 1, 8, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_d1_mqa_qk_512", 1, 8, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d1_mqa_pv_512", 1, 8, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_d1_mqa_qk_1024", 1, 8, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d1_mqa_pv_1024", 1, 8, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_d1_mqa_qk_2048", 1, 8, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d1_mqa_pv_2048", 1, 8, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t1_gdp_qkvg", 1, 1, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_gdp_wo", 1, 1, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_mqa_qkv", 1, 1, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_mqa_wo", 1, 1, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_dense_w1", 1, 1, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_dense_w2", 1, 1, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_sh_w1", 1, 1, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_sh_w2", 1, 1, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_gdp_qkvg", 1, 2, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_gdp_wo", 1, 2, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_mqa_qkv", 1, 2, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_mqa_wo", 1, 2, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_dense_w1", 1, 2, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_dense_w2", 1, 2, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_sh_w1", 1, 2, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_sh_w2", 1, 2, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_gdp_qkvg", 1, 4, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_gdp_wo", 1, 4, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_mqa_qkv", 1, 4, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_mqa_wo", 1, 4, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_dense_w1", 1, 4, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_dense_w2", 1, 4, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_sh_w1", 1, 4, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_sh_w2", 1, 4, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_gdp_qkvg", 1, 8, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_gdp_wo", 1, 8, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_mqa_qkv", 1, 8, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_mqa_wo", 1, 8, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_dense_w1", 1, 8, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_dense_w2", 1, 8, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_sh_w1", 1, 8, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_sh_w2", 1, 8, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_gdp_qkvg", 1, 32, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_gdp_wo", 1, 32, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_mqa_qkv", 1, 32, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_mqa_wo", 1, 32, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_dense_w1", 1, 32, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_dense_w2", 1, 32, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_sh_w1", 1, 32, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_sh_w2", 1, 32, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_gdp_qkvg", 1, 128, 3072, 4608, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_gdp_wo", 1, 128, 384, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_mqa_qkv", 1, 128, 3072, 1536, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_mqa_wo", 1, 128, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_dense_w1", 1, 128, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_dense_w2", 1, 128, 3072, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_sh_w1", 1, 128, 3072, 1024, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_sh_w2", 1, 128, 1024, 3072, kM5Bf16, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_d1_mqa_qk_256", 1, 4, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d1_mqa_pv_256", 1, 4, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_d1_mqa_qk_512", 1, 4, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d1_mqa_pv_512", 1, 4, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_d1_mqa_qk_1024", 1, 4, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d1_mqa_pv_1024", 1, 4, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_d1_mqa_qk_2048", 1, 4, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d1_mqa_pv_2048", 1, 4, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t1_lmhead", 1, 1, 3072, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t2_lmhead", 1, 2, 3072, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t4_lmhead", 1, 4, 3072, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t8_lmhead", 1, 8, 3072, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
};
static_assert(sizeof(kM5MmeTextTp) / sizeof(kM5MmeTextTp[0]) == 116u,
              "tools/m5_mme_manifest_tp.json must contribute 116 specs");

// tools/m5_mme_manifest_p2.json (55 specs): T=32 MQA QK/PV, TP=2/TP=4 T=32 MQA, pf32 indexer scores, SRAM MoE
inline constexpr M5MmeSpec kM5MmeTextP2[] = {
    {"m5_t32_mqa_qk_512", 1, 512, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t32_mqa_pv_512", 1, 512, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_t32_mqa_qk_1024", 1, 512, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t32_mqa_pv_1024", 1, 512, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_t32_mqa_qk_2048", 1, 512, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t32_mqa_pv_2048", 1, 512, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_t32_mqa_qk_256", 1, 256, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_t32_mqa_pv_256", 1, 256, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_t32_mqa_qk_512", 1, 256, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_t32_mqa_pv_512", 1, 256, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_t32_mqa_qk_1024", 1, 256, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_t32_mqa_pv_1024", 1, 256, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_t32_mqa_qk_2048", 1, 256, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_t32_mqa_pv_2048", 1, 256, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t32_mqa_qk_256", 1, 128, 256, 256, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t32_mqa_pv_256", 1, 128, 256, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t32_mqa_qk_512", 1, 128, 256, 512, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t32_mqa_pv_512", 1, 128, 512, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t32_mqa_qk_1024", 1, 128, 256, 1024, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t32_mqa_pv_1024", 1, 128, 1024, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_t32_mqa_qk_2048", 1, 128, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_t32_mqa_pv_2048", 1, 128, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_pf32_idx_sc_4096", 1, 128, 128, 4096, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_pf32_idx_sc_8192", 1, 128, 128, 8192, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_pf32_idx_sc_16384", 1, 128, 128, 16384, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp1_moe_sram_w1_m4", 1, 4, 768, 4096, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w1_m8", 1, 8, 768, 4096, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w1_m16", 1, 16, 768, 4096, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w1_m32", 1, 32, 768, 4096, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w1_m64", 1, 64, 768, 4096, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w2_m4", 1, 4, 4096, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w2_m8", 1, 8, 4096, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w2_m16", 1, 16, 4096, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w2_m32", 1, 32, 4096, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp1_moe_sram_w2_m64", 1, 64, 4096, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w1_m4", 1, 4, 768, 2048, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w1_m8", 1, 8, 768, 2048, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w1_m16", 1, 16, 768, 2048, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w1_m32", 1, 32, 768, 2048, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w1_m64", 1, 64, 768, 2048, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w2_m4", 1, 4, 2048, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w2_m8", 1, 8, 2048, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w2_m16", 1, 16, 2048, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w2_m32", 1, 32, 2048, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_moe_sram_w2_m64", 1, 64, 2048, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w1_m4", 1, 4, 768, 1024, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w1_m8", 1, 8, 768, 1024, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w1_m16", 1, 16, 768, 1024, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w1_m32", 1, 32, 768, 1024, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w1_m64", 1, 64, 768, 1024, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w2_m4", 1, 4, 1024, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w2_m8", 1, 8, 1024, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w2_m16", 1, 16, 1024, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w2_m32", 1, 32, 1024, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_moe_sram_w2_m64", 1, 64, 1024, 768, kM5Bf16, kM5Bf16, false, false, 7, 7},
};
static_assert(sizeof(kM5MmeTextP2) / sizeof(kM5MmeTextP2[0]) == 55u,
              "tools/m5_mme_manifest_p2.json must contribute 55 specs");

// tools/m5_mme_manifest_p5.json (5 specs): T=4 indexer scores
inline constexpr M5MmeSpec kM5MmeTextP5[] = {
    {"m5_t4_idx_sc_4096", 1, 16, 128, 4096, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_idx_sc_8192", 1, 16, 128, 8192, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_idx_sc_16384", 1, 16, 128, 16384, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_idx_sc_32768", 1, 16, 128, 32768, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_t4_idx_sc_65536", 1, 16, 128, 65536, kM5Bf16, kM5F32, false, true, 7, 7},
};
static_assert(sizeof(kM5MmeTextP5) / sizeof(kM5MmeTextP5[0]) == 5u,
              "tools/m5_mme_manifest_p5.json must contribute 5 specs");

// tools/m5_mme_manifest_p5_wy.json (47 specs): GDP WY 3D batched GEMMs (B=6..768), including ta=true ds_ta variants
inline constexpr M5MmeSpec kM5MmeTextWy[] = {
    {"m5_wy_b48_gkk", 48, 48, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b48_gqk", 48, 16, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b48_w", 48, 48, 48, 128, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b48_u0", 48, 48, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b48_yi", 48, 16, 48, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b96_gkk", 96, 48, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b96_gqk", 96, 16, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b96_w", 96, 48, 48, 128, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b96_u0", 96, 48, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b96_yi", 96, 16, 48, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b192_gkk", 192, 48, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b192_gqk", 192, 16, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b192_w", 192, 48, 48, 128, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b192_u0", 192, 48, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b192_yi", 192, 16, 48, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b384_gkk", 384, 48, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b384_gqk", 384, 16, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b384_w", 384, 48, 48, 128, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b384_u0", 384, 48, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b384_yi", 384, 16, 48, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b768_gkk", 768, 48, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b768_gqk", 768, 16, 128, 48, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b768_w", 768, 48, 48, 128, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b768_u0", 768, 48, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b768_yi", 768, 16, 48, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b6_p", 6, 48, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b6_yinter", 6, 16, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b6_ds", 6, 64, 48, 128, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b12_p", 12, 48, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b12_yinter", 12, 16, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b12_ds", 12, 64, 48, 128, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b24_p", 24, 48, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b24_yinter", 24, 16, 128, 64, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_wy_b24_ds", 24, 64, 48, 128, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b48_mm48", 48, 48, 48, 48, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b48_yi_nt", 48, 16, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b96_mm48", 96, 48, 48, 48, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b96_yi_nt", 96, 16, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b192_mm48", 192, 48, 48, 48, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b192_yi_nt", 192, 16, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b384_mm48", 384, 48, 48, 48, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b384_yi_nt", 384, 16, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b768_mm48", 768, 48, 48, 48, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_wy_b768_yi_nt", 768, 16, 48, 64, kM5Bf16, kM5F32, false, false, 7, 7},
    {"m5_wy_b6_ds_ta", 6, 64, 48, 128, kM5Bf16, kM5F32, true, false, 7, 7},
    {"m5_wy_b12_ds_ta", 12, 64, 48, 128, kM5Bf16, kM5F32, true, false, 7, 7},
    {"m5_wy_b24_ds_ta", 24, 64, 48, 128, kM5Bf16, kM5F32, true, false, 7, 7},
};
static_assert(sizeof(kM5MmeTextWy) / sizeof(kM5MmeTextWy[0]) == 47u,
              "tools/m5_mme_manifest_p5_wy.json must contribute 47 specs");

// tools/m5_mme_manifest_p5_dense_fp8.json (90 specs): FP8_143 (bias 7/7) GDP/shared/dense projections for TP=1/TP=2/TP=4
inline constexpr M5MmeSpec kM5MmeTextDenseFp8[] = {
    {"m5_t1_gdp_qkvg_f8", 1, 1, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t2_gdp_qkvg_f8", 1, 2, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t4_gdp_qkvg_f8", 1, 4, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t8_gdp_qkvg_f8", 1, 8, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t32_gdp_qkvg_f8", 1, 32, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t128_gdp_qkvg_f8", 1, 128, 3072, 18432, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t1_sh_w1_f8", 1, 1, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t2_sh_w1_f8", 1, 2, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t4_sh_w1_f8", 1, 4, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t8_sh_w1_f8", 1, 8, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t32_sh_w1_f8", 1, 32, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t128_sh_w1_f8", 1, 128, 3072, 4096, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t1_sh_w2_f8", 1, 1, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t2_sh_w2_f8", 1, 2, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t4_sh_w2_f8", 1, 4, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t8_sh_w2_f8", 1, 8, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t32_sh_w2_f8", 1, 32, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t128_sh_w2_f8", 1, 128, 4096, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t1_dense_w1_f8", 1, 1, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t2_dense_w1_f8", 1, 2, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t4_dense_w1_f8", 1, 4, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t8_dense_w1_f8", 1, 8, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t32_dense_w1_f8", 1, 32, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t128_dense_w1_f8", 1, 128, 3072, 12288, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t1_dense_w2_f8", 1, 1, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t2_dense_w2_f8", 1, 2, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t4_dense_w2_f8", 1, 4, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t8_dense_w2_f8", 1, 8, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t32_dense_w2_f8", 1, 32, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_t128_dense_w2_f8", 1, 128, 12288, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_gdp_qkvg_f8", 1, 1, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_gdp_qkvg_f8", 1, 2, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_gdp_qkvg_f8", 1, 4, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_gdp_qkvg_f8", 1, 8, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_gdp_qkvg_f8", 1, 32, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_gdp_qkvg_f8", 1, 128, 3072, 9216, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_sh_w1_f8", 1, 1, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_sh_w1_f8", 1, 2, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_sh_w1_f8", 1, 4, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_sh_w1_f8", 1, 8, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_sh_w1_f8", 1, 32, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_sh_w1_f8", 1, 128, 3072, 2048, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_sh_w2_f8", 1, 1, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_sh_w2_f8", 1, 2, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_sh_w2_f8", 1, 4, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_sh_w2_f8", 1, 8, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_sh_w2_f8", 1, 32, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_sh_w2_f8", 1, 128, 2048, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_dense_w1_f8", 1, 1, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_dense_w1_f8", 1, 2, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_dense_w1_f8", 1, 4, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_dense_w1_f8", 1, 8, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_dense_w1_f8", 1, 32, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_dense_w1_f8", 1, 128, 3072, 6144, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t1_dense_w2_f8", 1, 1, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t2_dense_w2_f8", 1, 2, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t4_dense_w2_f8", 1, 4, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t8_dense_w2_f8", 1, 8, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t32_dense_w2_f8", 1, 32, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp2_t128_dense_w2_f8", 1, 128, 6144, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_gdp_qkvg_f8", 1, 1, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_gdp_qkvg_f8", 1, 2, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_gdp_qkvg_f8", 1, 4, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_gdp_qkvg_f8", 1, 8, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_gdp_qkvg_f8", 1, 32, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_gdp_qkvg_f8", 1, 128, 3072, 4608, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_sh_w1_f8", 1, 1, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_sh_w1_f8", 1, 2, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_sh_w1_f8", 1, 4, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_sh_w1_f8", 1, 8, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_sh_w1_f8", 1, 32, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_sh_w1_f8", 1, 128, 3072, 1024, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_sh_w2_f8", 1, 1, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_sh_w2_f8", 1, 2, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_sh_w2_f8", 1, 4, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_sh_w2_f8", 1, 8, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_sh_w2_f8", 1, 32, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_sh_w2_f8", 1, 128, 1024, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_dense_w1_f8", 1, 1, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_dense_w1_f8", 1, 2, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_dense_w1_f8", 1, 4, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_dense_w1_f8", 1, 8, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_dense_w1_f8", 1, 32, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_dense_w1_f8", 1, 128, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t1_dense_w2_f8", 1, 1, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t2_dense_w2_f8", 1, 2, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t4_dense_w2_f8", 1, 4, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t8_dense_w2_f8", 1, 8, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t32_dense_w2_f8", 1, 32, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
    {"m5_tp4_t128_dense_w2_f8", 1, 128, 3072, 3072, kM5F8, kM5Bf16, false, true, 7, 7},
};
static_assert(sizeof(kM5MmeTextDenseFp8) / sizeof(kM5MmeTextDenseFp8[0]) == 90u,
              "tools/m5_mme_manifest_p5_dense_fp8.json must contribute 90 specs");

// Wave V2.1b (12 specs): 3D batched MQA QK/PV for 8-token DSA32 prefill micro-groups and
// 4-token DSA verify decode tails. Replaces the per-token MME loops with one batched
// activation each (B = tokens, M = local query heads, K/N = head-dim vs selected KV).
//   TP=1: M=16 (dq heads), TP=2: M=8, TP=4: M=4.
inline constexpr M5MmeSpec kM5MmeTextV21b[] = {
    {"m5_d4_mqa_qk_2048", 4, 16, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d4_mqa_pv_2048", 4, 16, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_d8_mqa_qk_2048", 8, 16, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_d8_mqa_pv_2048", 8, 16, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_d4_mqa_qk_2048", 4, 8, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d4_mqa_pv_2048", 4, 8, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp2_d8_mqa_qk_2048", 8, 8, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp2_d8_mqa_pv_2048", 8, 8, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_d4_mqa_qk_2048", 4, 4, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d4_mqa_pv_2048", 4, 4, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
    {"m5_tp4_d8_mqa_qk_2048", 8, 4, 256, 2048, kM5Bf16, kM5F32, false, true, 7, 7},
    {"m5_tp4_d8_mqa_pv_2048", 8, 4, 2048, 256, kM5Bf16, kM5Bf16, false, false, 7, 7},
};
static_assert(sizeof(kM5MmeTextV21b) / sizeof(kM5MmeTextV21b[0]) == 12u,
              "Wave V2.1b must contribute 12 batched text MQA QK/PV specs");

// ICD-V2-1 synthesis loop: one native MME template per spec (zero Synapse dependency).
inline void synthesize_m5_mme_specs(std::unordered_map<std::string, MmeTemplate>& out,
                                    const M5MmeSpec* specs, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const M5MmeSpec& s = specs[i];
        GemmParams gp;
        gp.M = s.M;
        gp.N = s.N;
        gp.K = s.K;
        gp.dtype_in = s.dtype_in;
        gp.dtype_out = s.dtype_out;
        gp.trans_a = s.trans_a;
        gp.trans_b = s.trans_b;
        gp.batch = s.batch;
        gp.fp8_bias_a = s.fp8_bias_a;
        gp.fp8_bias_b = s.fp8_bias_b;
        gp.fp8_bias_out = 7;
        gp.geometry = MmeGeometry::Auto;
        gp.name = s.name;
        out.emplace(std::string(s.name), MmeTemplate::synthesize(gp));
    }
}

template <std::size_t N>
inline void synthesize_m5_mme_table(std::unordered_map<std::string, MmeTemplate>& out,
                                    const M5MmeSpec (&specs)[N]) {
    synthesize_m5_mme_specs(out, specs, N);
}

// Wave M5-P0.1: native macro-chunk prefill templates (T = 512 / 2048 / 4096) and larger
// Rolling-SRAM MoE tiles (m = 96 / 128 / 192 / 256). Contributes 111 templates:
//   3 * 5  = 15 unsharded TP=1 macro-chunk specs
//   3 * 3 * 8 = 72 sharded TP=1/2/4 macro-chunk specs
//   3 * 4 * 2 = 24 Rolling-SRAM MoE big tiles
// Zero-loss quality rule: ONLY gdp_qkvg_f8, dense_w1_f8 and sh_w1_f8 may use FP8
// (DType::F8, bias 7/7). gdp_wo / mqa_qkv / mqa_wo / dense_w2 / sh_w2 / moe_down /
// moe_up stay BF16->BF16 and moe_gate stays BF16->F32.
// Names already present in `out` are skipped so existing T<=128 specs are never clobbered.
inline void synthesize_m5_p01_prefill_templates(std::unordered_map<std::string, MmeTemplate>& out) {
    constexpr uint32_t kPrefillTs[] = {512u, 2048u, 4096u};
    constexpr uint32_t kTps[] = {1u, 2u, 4u};
    constexpr uint32_t kSramMs[] = {96u, 128u, 192u, 256u};

    auto emit = [&out](const std::string& name, uint32_t M, uint32_t K, uint32_t N,
                       DType dtype_in, DType dtype_out, bool trans_b) {
        if (out.find(name) != out.end()) return;  // never duplicate / clobber an existing spec
        GemmParams gp;
        gp.M = M;
        gp.N = N;
        gp.K = K;
        gp.dtype_in = dtype_in;
        gp.dtype_out = dtype_out;
        gp.trans_a = false;
        gp.trans_b = trans_b;
        gp.batch = 1u;
        gp.fp8_bias_a = 7;
        gp.fp8_bias_b = 7;
        gp.fp8_bias_out = 7;
        gp.geometry = MmeGeometry::Auto;
        gp.name = name;
        out.emplace(name, MmeTemplate::synthesize(gp));
    };

    // (1) Unsharded macro-chunk specs (TP=1), 3 * 5 = 15 templates.
    for (uint32_t T : kPrefillTs) {
        const std::string pfx = "m5_t" + std::to_string(T) + "_";
        emit(pfx + "gdp_db",   T, 3072u, 128u,  kM5Bf16, kM5Bf16, true);
        emit(pfx + "idx_wkw",  T, 3072u, 132u,  kM5Bf16, kM5Bf16, true);
        emit(pfx + "moe_gate", T, 3072u, 512u,  kM5Bf16, kM5F32,  true);
        emit(pfx + "moe_down", T, 3072u, 768u,  kM5Bf16, kM5Bf16, true);
        emit(pfx + "moe_up",   T, 768u,  3072u, kM5Bf16, kM5Bf16, true);
    }

    // (2) Sharded macro-chunk specs for TP=1/2/4, 3 * 3 * 8 = 72 templates.
    for (uint32_t tp : kTps) {
        for (uint32_t T : kPrefillTs) {
            const std::string pfx = (tp == 1u)
                ? ("m5_t" + std::to_string(T) + "_")
                : ("m5_tp" + std::to_string(tp) + "_t" + std::to_string(T) + "_");
            emit(pfx + "gdp_qkvg_f8", T, 3072u,       18432u / tp,        kM5F8,   kM5Bf16, true);
            emit(pfx + "gdp_wo",      T, 1536u / tp,  3072u,             kM5Bf16, kM5Bf16, true);
            emit(pfx + "mqa_qkv",     T, 3072u,       4096u / tp + 512u, kM5Bf16, kM5Bf16, true);
            emit(pfx + "mqa_wo",      T, 4096u / tp,  3072u,             kM5Bf16, kM5Bf16, true);
            emit(pfx + "dense_w1_f8", T, 3072u,       12288u / tp,       kM5F8,   kM5Bf16, true);
            emit(pfx + "dense_w2",    T, 12288u / tp, 3072u,             kM5Bf16, kM5Bf16, true);
            emit(pfx + "sh_w1_f8",    T, 3072u,       4096u / tp,        kM5F8,   kM5Bf16, true);
            emit(pfx + "sh_w2",       T, 4096u / tp,  3072u,             kM5Bf16, kM5Bf16, true);
        }
    }

    // (3) Rolling-SRAM MoE big tiles for TP=1/2/4, 3 * 4 * 2 = 24 templates.
    for (uint32_t tp : kTps) {
        for (uint32_t m : kSramMs) {
            const std::string pfx = "m5_tp" + std::to_string(tp) + "_moe_sram_";
            emit(pfx + "w1_m" + std::to_string(m), m, 768u,        4096u / tp, kM5Bf16, kM5Bf16, false);
            emit(pfx + "w2_m" + std::to_string(m), m, 4096u / tp,  768u,       kM5Bf16, kM5Bf16, false);
        }
    }
}

// Wave M5-P0.2: 12 native draft FP8 lm_head templates (DType::F8 -> DType::F32, trans_b=true,
// bias 7/7/7, K=3072, M in {1, 2, 4, 8}). These feed the draft-model vocab projection on
// device (F32 logits straight into the on-device top-K certificate) instead of the BF16
// lm_head path:
//   TP=1: m5_t{1,2,4,8}_lmhead_h_f8   (N = 131072, unsharded full-vocab head)
//   TP=2: m5_tp2_t{1,2,4,8}_lmhead_f8 (N = 131072)
//   TP=4: m5_tp4_t{1,2,4,8}_lmhead_f8 (N = 65536)
// Names already present in `out` are skipped so existing specs are never clobbered.
inline void synthesize_m5_p02_draft_lmhead_templates(std::unordered_map<std::string, MmeTemplate>& out) {
    constexpr uint32_t kMs[] = {1u, 2u, 4u, 8u};

    auto emit = [&out](const std::string& name, uint32_t M, uint32_t N) {
        if (out.find(name) != out.end()) return;  // never duplicate / clobber an existing spec
        GemmParams gp;
        gp.M = M;
        gp.N = N;
        gp.K = 3072u;
        gp.dtype_in = kM5F8;
        gp.dtype_out = kM5F32;
        gp.trans_a = false;
        gp.trans_b = true;
        gp.batch = 1u;
        gp.fp8_bias_a = 7;
        gp.fp8_bias_b = 7;
        gp.fp8_bias_out = 7;
        gp.geometry = MmeGeometry::Auto;
        gp.name = name;
        out.emplace(name, MmeTemplate::synthesize(gp));
    };

    for (uint32_t m : kMs) {
        const std::string ms = std::to_string(m);
        emit("m5_t" + ms + "_lmhead_h_f8", m, 131072u);
        emit("m5_tp2_t" + ms + "_lmhead_f8", m, 131072u);
        emit("m5_tp4_t" + ms + "_lmhead_f8", m, 65536u);
    }
}

// Wave Y3 (Commit 1): 5 native fused MoE gate+down templates (DType::BF16 -> DType::F32,
// trans_b=true, K=3072, N=1280 = 512 gate logits + 768 latent cols, bias 7/7/7,
// M in {1, 2, 4, 8, 32}). One MME activation per token group replaces the separate
// moe_gate (N=512) and moe_down (N=768) projections for the fused gd buffer.
// Names already present in `out` are skipped so existing specs are never clobbered.
inline void synthesize_m5_y3_gate_down_templates(std::unordered_map<std::string, MmeTemplate>& out) {
    constexpr uint32_t kMs[] = {1u, 2u, 4u, 8u, 32u};

    auto emit = [&out](const std::string& name, uint32_t M) {
        if (out.find(name) != out.end()) return;  // never duplicate / clobber an existing spec
        GemmParams gp;
        gp.M = M;
        gp.N = 1280u;
        gp.K = 3072u;
        gp.dtype_in = kM5Bf16;
        gp.dtype_out = kM5F32;
        gp.trans_a = false;
        gp.trans_b = true;
        gp.batch = 1u;
        gp.fp8_bias_a = 7;
        gp.fp8_bias_b = 7;
        gp.fp8_bias_out = 7;
        gp.geometry = MmeGeometry::Auto;
        gp.name = name;
        out.emplace(name, MmeTemplate::synthesize(gp));
    };

    for (uint32_t m : kMs) {
        emit("m5_t" + std::to_string(m) + "_moe_gate_down", m);
    }
}

// Synthesize all 560 Mistral 5 text MME templates (432 manifest/V2.1b + 111 Wave M5-P0.1
// + 12 Wave M5-P0.2 + 5 Wave Y3).
inline void synthesize_m5_text_mme_templates(std::unordered_map<std::string, MmeTemplate>& out) {
    synthesize_m5_mme_table(out, kM5MmeTextMain);
    synthesize_m5_mme_table(out, kM5MmeTextTp);
    synthesize_m5_mme_table(out, kM5MmeTextP2);
    synthesize_m5_mme_table(out, kM5MmeTextP5);
    synthesize_m5_mme_table(out, kM5MmeTextWy);
    synthesize_m5_mme_table(out, kM5MmeTextDenseFp8);
    synthesize_m5_mme_table(out, kM5MmeTextV21b);
    synthesize_m5_p01_prefill_templates(out);
    synthesize_m5_p02_draft_lmhead_templates(out);
    synthesize_m5_y3_gate_down_templates(out);
}


}  // namespace g2m::m5_detail
