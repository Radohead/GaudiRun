// Phase 5: Native C++20 Multi-Card AngelSlim/DS-V4.1-Flash-DFly2-B6 Direct MME + TPC + SRAM + Tier-2 HCCL Drafter.
// Architecture (exact match to Tencent/AngelSpec DFlyDeepseekV41DraftModel):
//   - Block size = 6 ([anchor, 128799 x 5], bidirectional), predicts 5 draft tokens -> reuses target K=6 verify!
//   - MTP Fusion ("slot0"): slot 0 adds gate * eh_proj([enorm(E(anchor)); hnorm(prev_h)]) when pos > 0.
//   - 3 MoE Backbone layers (128 routed experts, pure BF16 dense, FP8_152/MXFP4 routed, mHC=4) paired with target
//     layers [28, 32, 36]: reads target win_kv[28/32/36] (<=128) + target cmp_kv[L20][c_idxs] (<=512) + 6 block keys
//     via 48 MiB SRAM Direct MME Attention (zero drafter KV cache, constant cost at any context length up to 1M!).
//   - Final Norm + Slot-by-Slot HiddenStatesCorrection + DSV41AttentiveCorrection (context L36 pinned in SRAM across
//     all 5 steps + gated block prefix attention over K_blk[0..k] in SRAM + unclamped SwiGLU MLP + fused hc_in_h/e!).
#include "g2m/dsv41_engine.hpp"
#include "g2m/mme_selector_guards.hpp"
#include "g2m/numeric.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

namespace {

constexpr int kDim = 5120;
constexpr int kInterDim = 2304;
constexpr int kNumHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kQLora = 1280;
constexpr int kOGroups = 8;
constexpr int kOLora = 1024;
constexpr int kIdxTopK = 512;
constexpr int kWinSize = 128;
constexpr int kWinCap = 256;
constexpr int kVocab = 129280;
constexpr int kDflyExperts = 128;
constexpr int kDflyBlock = 6;
constexpr int kDflyPred = 5;
constexpr int32_t kMaskTokenId = 128799;
constexpr float kNormEps = 1.0e-20f;
constexpr float kHcEps = 1.0e-6f;
constexpr float kRouteScale = 1.5f;
constexpr float kSwigluLimit = 10.0f;
constexpr float kAttnScale = 0.04419417382415922f;  // 512^-0.5
constexpr int kPairedTgtLayers[3] = {28, 32, 36};

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    return {addr, dt, 1, {d0, 1, 1, 1, 1}, {0, 0, 0, 0, 0}, 0};
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t pad = 0u) {
    return {addr, dt, 2, {d0, d1, 1, 1, 1}, {0, 0, 0, 0, 0}, pad};
}
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    return {addr, dt, 3, {d0, d1, d2, 1, 1}, {0, 0, 0, 0, 0}, 0};
}

struct SobTracker {
    int next_sob = 0;
    int last_sob = -1;
    uint32_t last_credits = 0;

    uint32_t add_tpc(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                     std::span<const uint32_t> srfs, uint32_t rows, bool is_final = false,
                     int wait_sob_override = -2, uint32_t wait_tgt_override = 0, uint32_t tpcs = 24) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        const uint32_t active = std::min(tpcs, rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, 0, tpcs, wsob, wtgt, ssob);
        if (!is_final) {
            last_sob = ssob;
            last_credits = active;
        }
        return active;
    }

    uint32_t add_tpc_into(DirectPlan& pl, uint64_t isa, std::span<const DirectTpcTensor> ts,
                          std::span<const uint32_t> srfs, uint32_t rows, int wsob, uint32_t wtgt,
                          int ssob, uint32_t tpcs = 24) {
        const uint32_t active = std::min(tpcs, rows);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, 0, tpcs, wsob, wtgt, ssob);
        return active;
    }

    uint32_t add_mme(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                     bool is_final = false, int wait_sob_override = -2, uint32_t wait_tgt_override = 0) {
        const int wsob = (wait_sob_override == -2) ? last_sob : wait_sob_override;
        const uint32_t wtgt = (wait_sob_override == -2) ? last_credits : wait_tgt_override;
        const int ssob = is_final ? -1 : next_sob++;
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob);
        if (!is_final) {
            last_sob = ssob;
            last_credits = tmpl.signal_count;
        }
        return tmpl.signal_count;
    }

    uint32_t add_mme_into(DirectPlan& pl, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                          int wsob, uint32_t wtgt, int ssob) {
        pl.add_mme(tmpl, a, b, c0, 0, wsob, wtgt, ssob);
        return tmpl.signal_count;
    }
};

struct DflyAcSram {
    uint64_t kv = 0;     // bf16 [512, N_kv_ac, B] (L36 context KV pinned across all 5 steps!)
    uint64_t k_blk = 0;  // bf16 [512, 6, B]       (block keys K_blk[0..5] built incrementally!)
    uint64_t S = 0;      // f32  [N_kv_ac, 64, B]
    uint64_t P = 0;      // bf16 [N_kv_ac, 64, B]
    uint64_t O = 0;      // bf16 [512, 64, B]
};

DflyAcSram compute_ac_sram(uint64_t sram_base, uint32_t B, uint32_t N_kv_ac) {
    DflyAcSram s;
    uint64_t sp = align256(sram_base);
    s.kv    = sp; sp = align256(sp + uint64_t(B) * N_kv_ac * kHeadDim * 2ull);
    s.k_blk = sp; sp = align256(sp + uint64_t(B) * kDflyBlock * kHeadDim * 2ull);
    s.S     = sp; sp = align256(sp + uint64_t(B) * kNumHeads * N_kv_ac * 4ull);
    s.P     = sp; sp = align256(sp + uint64_t(B) * kNumHeads * N_kv_ac * 2ull);
    s.O     = sp;
    return s;
}

}  // namespace

void Dsv41Engine::load_dfly2_templates() {
    auto ld = [&](const char* name) {
        return MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + name + "/mme_debug");
    };
    auto ld_opt = [&](const char* name, MmeTemplate& dst) {
        const std::string dir = cfg_.mme_desc_dir + "/" + name + "/mme_debug";
        if (std::filesystem::exists(dir)) dst = MmeTemplate::load_dir(dir);
    };
    mme_att_qk_384_768_ = ld("d_att_qk_384_768");
    mme_att_pv_384_768_ = ld("d_att_pv_384_768");
    mme_att_qk_64_256_  = ld("d_att_qk_64_256");
    mme_att_pv_64_256_  = ld("d_att_pv_64_256");

    mme_mtpgate_t6_   = ld("d_mtpgate_t6");
    mme_mtpgate_t48_  = ld("d_mtpgate_t48");
    mme_mtpgate_t96_  = ld("d_mtpgate_t96");
    mme_mtpgate_t192_ = ld("d_mtpgate_t192");
    mme_mtpgate_t384_ = ld("d_mtpgate_t384");

    mme_dfly_eh_t1_ = ld("d_dfly_eh_t1");
    mme_dfly_eh_t2_ = ld("d_dfly_eh_t2");
    mme_dfly_eh_t4_ = ld("d_dfly_eh_t4");
    mme_dfly_eh_t8_ = ld("d_dfly_eh_t8");
    ld_opt("d_dfly_eh_t16", mme_dfly_eh_t16_);

    mme_dfly_hcin_t1_  = ld("d_dfly_hcin_t1");
    mme_dfly_hcin_t2_  = ld("d_dfly_hcin_t2");
    mme_dfly_hcin_t4_  = ld("d_dfly_hcin_t4");
    mme_dfly_hcin_t6_  = ld("d_dfly_hcin_t6");
    mme_dfly_hcin_t8_  = ld("d_dfly_hcin_t8");
    mme_dfly_hcin_t12_ = ld("d_dfly_hcin_t12");
    mme_dfly_hcin_t24_ = ld("d_dfly_hcin_t24");
    mme_dfly_hcin_t48_ = ld("d_dfly_hcin_t48");
    ld_opt("d_dfly_hcin_t16", mme_dfly_hcin_t16_);
    ld_opt("d_dfly_hcin_t96", mme_dfly_hcin_t96_);

    mme_dfly_hcdn_t1_ = ld("d_dfly_hcdn_t1");
    mme_dfly_hcdn_t2_ = ld("d_dfly_hcdn_t2");
    mme_dfly_hcdn_t4_ = ld("d_dfly_hcdn_t4");
    mme_dfly_hcdn_t8_ = ld("d_dfly_hcdn_t8");
    ld_opt("d_dfly_hcdn_t16", mme_dfly_hcdn_t16_);

    mme_wqb_t1_    = ld("d_wqb_full_t1");
    mme_wqb_t2_    = ld("d_wqb_full_t2");
    mme_woa_t1_    = ld("d_woa_t1");
    mme_woa_t2_    = ld("d_woa_t2");
    mme_wob_t1_    = ld("d_wob_full_t1");
    mme_wob_t2_    = ld("d_wob_full_t2");
    mme_lmhead_t2_ = ld("d_lmhead_t2");
    if (dfly2_fp8_head_) {
        mme_lmhead_f8_t1_ = ld("d_lmhead_f8_t1");
        mme_lmhead_f8_t2_ = ld("d_lmhead_f8_t2");
        mme_lmhead_f8_t4_ = ld("d_lmhead_f8_t4");
        mme_lmhead_f8_t8_ = ld("d_lmhead_f8_t8");
        ld_opt("d_lmhead_f8_t16", mme_lmhead_f8_t16_);
    }

    // DFly2 dense weights are natively BF16 even on 4-card EP4 (!use_hbm_bf16_dense_), so ensure these templates are loaded!
    if (!use_hbm_bf16_dense_) {
        mme_wqa_t6_   = ld("d_wqa_t6");       mme_wqa_t12_  = ld("d_wqa_t12");
        mme_wqa_t24_  = ld("d_wqa_t24");      mme_wqa_t48_  = ld("d_wqa_t48");
        ld_opt("d_wqa_t96", mme_wqa_t96_);
        mme_wkv_t6_   = ld("d_wkv_t6");       mme_wkv_t12_  = ld("d_wkv_t12");
        mme_wkv_t24_  = ld("d_wkv_t24");      mme_wkv_t48_  = ld("d_wkv_t48");
        ld_opt("d_wkv_t96", mme_wkv_t96_);
        mme_wqb_t4_   = ld("d_wqb_full_t4");  mme_wqb_t8_   = ld("d_wqb_full_t8");
        ld_opt("d_wqb_full_t16", mme_wqb_t16_);
        mme_wqb_t6_   = ld("d_wqb_full_t6");  mme_wqb_t12_  = ld("d_wqb_full_t12");
        mme_wqb_t24_  = ld("d_wqb_full_t24"); mme_wqb_t48_  = ld("d_wqb_full_t48");
        ld_opt("d_wqb_full_t96", mme_wqb_t96_);
        mme_woa_t4_   = ld("d_woa_t4");       mme_woa_t8_   = ld("d_woa_t8");
        ld_opt("d_woa_t16", mme_woa_t16_);
        mme_woa_t6_   = ld("d_woa_t6");       mme_woa_t12_  = ld("d_woa_t12");
        mme_woa_t24_  = ld("d_woa_t24");      mme_woa_t48_  = ld("d_woa_t48");
        ld_opt("d_woa_t96", mme_woa_t96_);
        mme_wob_t4_   = ld("d_wob_full_t4");  mme_wob_t8_   = ld("d_wob_full_t8");
        ld_opt("d_wob_full_t16", mme_wob_t16_);
        mme_wob_t6_   = ld("d_wob_full_t6");  mme_wob_t12_  = ld("d_wob_full_t12");
        mme_wob_t24_  = ld("d_wob_full_t24"); mme_wob_t48_  = ld("d_wob_full_t48");
        ld_opt("d_wob_full_t96", mme_wob_t96_);
        mme_sh13_t6_  = ld("d_sh13_full_t6"); mme_sh13_t12_ = ld("d_sh13_full_t12");
        mme_sh13_t24_ = ld("d_sh13_full_t24");mme_sh13_t48_ = ld("d_sh13_full_t48");
        ld_opt("d_sh13_full_t96", mme_sh13_t96_);
        mme_sh2_t6_   = ld("d_sh2_t6");       mme_sh2_t12_  = ld("d_sh2_t12");
        mme_sh2_t24_  = ld("d_sh2_t24");      mme_sh2_t48_  = ld("d_sh2_t48");
        ld_opt("d_sh2_t96", mme_sh2_t96_);
        mme_hcmix_t6_ = ld("d_hcmix_t6");     mme_hcmix_t12_= ld("d_hcmix_t12");
        mme_hcmix_t24_= ld("d_hcmix_t24");    mme_hcmix_t48_= ld("d_hcmix_t48");
        ld_opt("d_hcmix_t96", mme_hcmix_t96_);
    }
    // Track S S4: Synthesized V4A (G=8, ldc=8192, stride_c=1024) eliminates woa_transpose + 8-group loop in DFly2.
    mme_woa_v4a_g8_t1_  = synth_woa_bf16_v4(1u,  uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t2_  = synth_woa_bf16_v4(2u,  uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t4_  = synth_woa_bf16_v4(4u,  uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t6_  = synth_woa_bf16_v4(6u,  uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t8_  = synth_woa_bf16_v4(8u,  uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t12_ = synth_woa_bf16_v4(12u, uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t16_ = synth_woa_bf16_v4(16u, uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t24_ = synth_woa_bf16_v4(24u, uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t48_ = synth_woa_bf16_v4(48u, uint32_t(kOGroups), /*dual_io=*/false);
    mme_woa_v4a_g8_t96_ = synth_woa_bf16_v4(96u, uint32_t(kOGroups), /*dual_io=*/false);
}

// =================================================================================================
// Step A: Embed Init + MTP Fusion ("slot0")
// =================================================================================================

void Dsv41Engine::emit_dfly_embed(DirectPlan& pl, int B_local) {
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(kDflyBlock * B_local);
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    SobTracker sob;

    // 1. [enorm(E(anchor)); hnorm(prev_h)] -> sc_.dfly_eh_in [10240, B]
    DirectTpcTensor t_mp[6] = {
        t1(sc_.tok_ids, DType::I32, UT),
        t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
        t2(sc_.dfly_prev_h, DType::BF16, kDim, UB),
        t1(dfly2_shared_w_->addr("dfly.mtp_fusion.enorm"), DType::BF16, kDim),
        t1(dfly2_shared_w_->addr("dfly.mtp_fusion.hnorm"), DType::BF16, kDim),
        t2(sc_.dfly_eh_in, DType::BF16, 2 * kDim, UB),
    };
    sob.add_tpc(pl, k_.dfly_mtp_prep, t_mp, s_eps, 2u * UB);

    // 2. Direct MME eh_proj: [B, 10240] @ [10240, 5120] -> sc_.dfly_eh_out [B, 5120]
    const MmeTemplate& tmpl_eh = pick_dfly_b_mme_checked(
        B_local, mme_dfly_eh_t1_, mme_dfly_eh_t2_, mme_dfly_eh_t4_, mme_dfly_eh_t8_, mme_dfly_eh_t16_);
    sob.add_mme(pl, tmpl_eh, sc_.dfly_eh_in, dfly2_shared_w_->addr("dfly.mtp_fusion.eh_proj"), sc_.dfly_eh_out);

    // 3. Embed lookup + slot0 gate * eh_out (when pos > 0) -> 4-copy mHC h [5120, 4, 6*B] + pre_mix_a [4, 6*B]
    DirectTpcTensor t_ef[7] = {
        t1(sc_.tok_ids, DType::I32, UT),
        t1(sc_.pos_buf, DType::I32, UT),
        t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
        t2(sc_.dfly_eh_out, DType::BF16, kDim, UB),
        t1(dfly2_shared_w_->addr("dfly.mtp_fusion.gate"), DType::BF16, kDim),
        t3(sc_.h, DType::BF16, kDim, 4, UT),
        t2(sc_.pre_mix_a, DType::F32, 4, UT),
    };
    sob.add_tpc(pl, k_.dfly_embed_fuse, t_ef, {}, 40u * UT, /*is_final=*/true);
}

// =================================================================================================
// Step B: 3-Layer DFly2 Backbone (Two-Segment Target KV + Index Reuse via 48 MiB SRAM Direct MME!)
// =================================================================================================

void Dsv41Engine::emit_dfly_layer_pre(DirectPlan& pl, int m, int B_local, bool include_c1_moe, int ctx_bucket) {
    const std::string dp = "dfly" + std::to_string(m);
    const int tgt_l = kPairedTgtLayers[m];  // 28, 32, 36
    const int T = kDflyBlock * B_local;     // 6, 12, 24, 48
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(T);
    const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
    const uint64_t c_idx_plane = sc_.dfly_c_idxs + uint64_t(m) * uint64_t(max_sl) * uint64_t(kIdxTopK) * 4ull;
    const bool use_mme_hcmix = true;

    auto pick_mme = [&](const MmeTemplate& t6, const MmeTemplate& t12,
                        const MmeTemplate& t24, const MmeTemplate& t48,
                        const MmeTemplate& t96) -> const MmeTemplate& {
        return pick_dfly_mme_checked(T, t6, t12, t24, t48, t96);
    };

    SobTracker sob;

    // 1. HC Attn mixes (Direct BF16 MME!) + Sinkhorn + hc_pre + attn_norm
    const uint32_t tb6 = (UT + 5u) / 6u;
    {
        if (use_mme_hcmix) {
            const MmeTemplate& tmpl_hc = pick_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_);
            sob.add_mme(pl, tmpl_hc, sc_.h, dfly2_shared_w_->addr(dp + ".hc_attn.fn_bf16"), sc_.hc_mixes);
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(dfly2_shared_w_->addr(dp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(dfly2_shared_w_->addr(dp + ".hc_attn.scale"), DType::F32, 3),
            t1(dfly2_shared_w_->addr(dp + ".hc_attn.base"), DType::F32, 24),
            t1(dfly2_shared_w_->addr(dp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT);
    }

    // 2. Q & Bidirectional Draft-Block KV projections (pure BF16 Direct MME + YaRN theta=160000 RoPE!)
    const int sob_xnorm = sob.last_sob;
    const uint32_t cred_xnorm = sob.last_credits;
    {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0;
        const MmeTemplate& tmpl_qa = pick_mme(mme_wqa_t6_, mme_wqa_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_);
        const MmeTemplate& tmpl_kv = pick_mme(mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_);
        cred_w1 += sob.add_mme_into(pl, tmpl_qa, sc_.x_norm, dfly2_shared_w_->addr(dp + ".attn.wq_a"), sc_.qr,
                                    sob_xnorm, cred_xnorm, sob_w1);
        cred_w1 += sob.add_mme_into(pl, tmpl_kv, sc_.x_norm, dfly2_shared_w_->addr(dp + ".attn.wkv"), sc_.kv_cur,
                                    -1, 0, sob_w1);

        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0;
        DirectTpcTensor t_qn[3] = {
            t2(sc_.qr, DType::BF16, kQLora, UT),
            t1(dfly2_shared_w_->addr(dp + ".attn.q_norm"), DType::BF16, kQLora),
            t2(sc_.qr, DType::BF16, kQLora, UT),
        };
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT, sob_w1, cred_w1, sob_w2);

        DirectTpcTensor t_kvn[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t1(dfly2_shared_w_->addr(dp + ".attn.kv_norm"), DType::BF16, kHeadDim),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
        };
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UT, -1, 0, sob_w2);

        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0;
        const MmeTemplate& tmpl_qb = pick_mme(mme_wqb_t6_, mme_wqb_t12_, mme_wqb_t24_, mme_wqb_t48_, mme_wqb_t96_);
        cred_w3 += sob.add_mme_into(pl, tmpl_qb, sc_.qr, dfly2_shared_w_->addr(dp + ".attn.wq_b"), sc_.q,
                                    sob_w2, cred_w2, sob_w3);

        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_cmp->address(), rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UT, sob_w2, cred_w2, sob_w3);

        // Apply YaRN RoPE to Q (sc_.kv_cur is already ready as unquantized BF16 draft block keys!)
        DirectTpcTensor t_qrp[4] = {
            t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UT),
            rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_cmp->address(), rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_qrp, s_qrp, uint32_t(kNumHeads) * UT, false, sob_w3, cred_w3);
    }

    // 3. Two-Segment Target KV + Index Sharing + 6 Bidirectional Block Keys via 48 MiB SRAM Direct MME Attention!
    {
        const uint32_t mode = (ctx_bucket == 0) ? 0u : 1u;
        const uint32_t use_sparse = (ctx_bucket >= 2) ? 1u : 0u;
        const uint32_t N_kv = (ctx_bucket == 0) ? 256u : 768u;
        constexpr uint32_t Q_rows = uint32_t(kDflyBlock * kNumHeads);  // 384
        const MmeTemplate& tmpl_qk = (N_kv == 256u) ? mme_att_qk_384_256_ : mme_att_qk_384_768_;
        const MmeTemplate& tmpl_pv = (N_kv == 256u) ? mme_att_pv_384_256_ : mme_att_pv_384_768_;

        uint64_t sp = align256(rt_.sram_base());
        const uint64_t s_kv = sp; sp = align256(sp + uint64_t(UB) * N_kv * kHeadDim * 2ull);
        const uint64_t s_S  = sp; sp = align256(sp + uint64_t(UB) * Q_rows * N_kv * 4ull);
        const uint64_t s_P  = sp; sp = align256(sp + uint64_t(UB) * Q_rows * N_kv * 2ull);
        const uint64_t s_O  = sp;

        // 3a. Pack [win_kv[tgt_l], cmp_kv[L20][c_idxs], sc_.kv_cur(6)] into SRAM s_kv [512, N_kv, B]
        const uint32_t s_pk[4] = {mode, use_sparse, 1u /*include_block*/, uint32_t(kWinSize)};
        if (kv_.compact_win) {
            DirectTpcTensor t_pk_swa[8] = {
                t3(kv_.win_kv_addr[tgt_l], DType::U8, kHeadDim, kWinCap, UB),
                t3(kv_.win_kv_sc_addr[tgt_l], DType::U8, 16u, kWinCap, UB),
                t3(kv_.cmp_kv_addr[3], DType::U8, 256u, uint32_t(kv_.cmp_hbm_cap(3)), UB),
                t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, uint32_t(kv_.cmp_hbm_cap(3)), UB),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t2(c_idx_plane, DType::I32, kIdxTopK, UB),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, UB),
            };
            sob.add_tpc(pl, k_.dfly_pack_kv_swa, t_pk_swa, s_pk, N_kv * UB);
        } else if (kv_.compact_cmp) {
            const uint32_t hbm_cmp = uint32_t(kv_.cmp_hbm_cap(3));
            DirectTpcTensor t_pk_f4[7] = {
                t3(kv_.win_kv_addr[tgt_l], DType::BF16, kHeadDim, kWinCap, UB),
                t3(kv_.cmp_kv_addr[3], DType::U8, 256u, hbm_cmp, UB),
                t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, hbm_cmp, UB),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t2(c_idx_plane, DType::I32, kIdxTopK, UB),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, UB),
            };
            sob.add_tpc(pl, k_.dfly_pack_kv_f4, t_pk_f4, s_pk, N_kv * UB);
        } else {
            DirectTpcTensor t_pk[6] = {
                t3(kv_.win_kv_addr[tgt_l], DType::BF16, kHeadDim, kWinCap, UB),
                t3(kv_.cmp_kv_addr[3], DType::BF16, kHeadDim, uint32_t(kv_.max_cmp_r1), UB),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t2(c_idx_plane, DType::I32, kIdxTopK, UB),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, UB),
            };
            sob.add_tpc(pl, k_.dfly_pack_kv, t_pk, s_pk, N_kv * UB);
        }

        // 3b. Direct MME QK -> SRAM s_S
        const int s_qk = sob.next_sob++;
        const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
        const uint64_t kv_stride = uint64_t(N_kv) * kHeadDim * 2ull;
        const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
        for (uint32_t b = 0; b < UB; ++b) {
            pl.add_mme(tmpl_qk,
                       sc_.q + uint64_t(b) * q_stride,
                       s_kv  + uint64_t(b) * kv_stride,
                       s_S   + uint64_t(b) * sc_stride,
                       0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_qk);
        }
        sob.last_sob = s_qk;
        sob.last_credits = tmpl_qk.signal_count * UB;

        // 3c. 64-wide SIMD SRAM Softmax + Attention Sink -> SRAM s_P
        DirectTpcTensor t_sm[5] = {
            t3(s_S, DType::F32, N_kv, kNumHeads, UT),
            t1(dfly2_shared_w_->addr(dp + ".attn.sink"), DType::F32, kNumHeads),
            t2(c_idx_plane, DType::I32, kIdxTopK, UB),
            t1(sc_.next_pos_buf, DType::I32, UB),
            t3(s_P, DType::BF16, N_kv, kNumHeads, UT),
        };
        const uint32_t s_sm[5] = {mode, use_sparse, 1u /*include_block*/, uint32_t(kWinSize), f32_bits(kAttnScale)};
        sob.add_tpc(pl, k_.dfly_softmax, t_sm, s_sm, uint32_t(kNumHeads) * UT);

        // 3d. Direct MME PV -> SRAM s_O
        const int s_pv = sob.next_sob++;
        const uint64_t p_stride = uint64_t(Q_rows) * N_kv * 2ull;
        for (uint32_t b = 0; b < UB; ++b) {
            pl.add_mme(tmpl_pv,
                       s_P  + uint64_t(b) * p_stride,
                       s_kv + uint64_t(b) * kv_stride,
                       s_O  + uint64_t(b) * q_stride,
                       0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_pv);
        }
        sob.last_sob = s_pv;
        sob.last_credits = tmpl_pv.signal_count * UB;

        // 3e. Fused InvRoPE (YaRN theta=160000!) + 3D Transpose SRAM s_O -> sc_.o_grp [4096, UT, 8]
        DirectTpcTensor t_ir[5] = {
            t3(s_O, DType::BF16, kHeadDim, kNumHeads, UT),
            rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_cmp->address(), rope_),
            t1(sc_.pos_buf, DType::I32, UT),
            t3(sc_.o_grp, DType::BF16, 4096, UT, kOGroups),
        };
        sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, uint32_t(kNumHeads) * UT);

        // 3f. Track S S4: Single batched V4A (ldc=8192, stride_c=1024) Direct MME wo_a -> Direct MME wo_b (0 woa_transpose).
        const MmeTemplate& tmpl_woa = pick_mme(
            mme_woa_v4a_g8_t6_, mme_woa_v4a_g8_t12_, mme_woa_v4a_g8_t24_, mme_woa_v4a_g8_t48_, mme_woa_v4a_g8_t96_);
        sob.add_mme(pl, tmpl_woa, sc_.o_grp, dfly2_shared_w_->addr(dp + ".attn.wo_a"), sc_.o_proj);

        const MmeTemplate& tmpl_wob = pick_mme(mme_wob_t6_, mme_wob_t12_, mme_wob_t24_, mme_wob_t48_, mme_wob_t96_);
        sob.add_mme(pl, tmpl_wob, sc_.o_proj, dfly2_shared_w_->addr(dp + ".attn.wo_b"), sc_.attn_out);

        // 3g. HC post (attn residual into sc_.h)
        DirectTpcTensor t_hp[6] = {
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
    }

    // 4. HC FFN mixes + Sinkhorn + hc_pre + ffn_norm -> sc_.x_norm [5120, UT]
    {
        if (use_mme_hcmix) {
            const MmeTemplate& tmpl_hc = pick_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_);
            sob.add_mme(pl, tmpl_hc, sc_.h, dfly2_shared_w_->addr(dp + ".hc_ffn.fn_bf16"), sc_.hc_mixes);
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(dfly2_shared_w_->addr(dp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(dfly2_shared_w_->addr(dp + ".hc_ffn.scale"), DType::F32, 3),
            t1(dfly2_shared_w_->addr(dp + ".hc_ffn.base"), DType::F32, 24),
            t1(dfly2_shared_w_->addr(dp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/!include_c1_moe);
    }

    if (!include_c1_moe) return;

    // 5. C1 Draft (T=6, 128 experts, top_k=dfly2_top_k_, e_loc=16 on EP8): grouped FP8_152/MXFP4 TPC!
    const int e_loc = kDflyExperts / cfg_.world_size;
    const int e_start = cfg_.rank * e_loc;
    const uint32_t topk = uint32_t(dfly2_top_k_);
    const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;

    sob.add_mme(pl, mme_mtpgate_t6_, sc_.x_norm, dfly2_shared_w_->addr(dp + ".gate.w"), sc_.gate_logits);
    pl.end_mme_stage();
    pl.add_mme(mme_sh13_t6_, sc_.x_norm, dfly2_shared_w_->addr(dp + ".shared.w13"), sc_.sh_y, 0, sob.last_sob, sob.last_credits, -1);

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kDflyExperts, UT),
        t1(dfly2_shared_w_->addr(dp + ".gate.bias"), DType::F32, kDflyExperts),
        t2(sc_.idx_local, DType::I32, topk, UT),
        t2(sc_.top_w, DType::F32, topk, UT),
        t2(sc_.idx_glob, DType::I32, topk, UT),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), topk, uint32_t(e_start), uint32_t(e_loc)};
    sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);

    DirectTpcTensor t_pl[3] = {
        t2(sc_.idx_local, DType::I32, topk, UT),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if ((use_hbm_fp8_moe_ || use_draft_fp8_moe_) && fp8_mtp_w13_addr_[m] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, topk, UT),
            t3(fp8_mtp_w13_addr_[m], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_mtp_w2_addr_[m], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, topk, UT),
            t3(dfly2_expert_w_->addr(dp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(dfly2_expert_w_->addr(dp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(dfly2_expert_w_->addr(dp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(dfly2_expert_w_->addr(dp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UT),
        t2(sc_.idx_local, DType::I32, topk, UT),
        t2(y_dst, DType::BF16, kDim, UT),
    };
    const uint32_t s_rd[1] = {0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_dfly_layer_moe_glob(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr) {
    const std::string dp = "dfly" + std::to_string(m);
    const int e_loc = kDflyExperts / cfg_.world_size;  // 16 on EP8, 32 on EP4
    const int e_start = cfg_.rank * e_loc;
    const uint32_t topk = uint32_t(dfly2_top_k_);
    const uint32_t UG = uint32_t(T_glob);
    const uint32_t tg4 = uint32_t((T_glob + 3) / 4);
    SobTracker sob;

    const int dfly_mme_min = 48;
    const bool use_moe_mme = (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && (fp8_mtp_w13_addr_[m] != 0) && (T_glob >= dfly_mme_min);

    const MmeTemplate* gt_tmpl = nullptr;
    if (T_glob == 48) gt_tmpl = &mme_mtpgate_t48_;
    else if (T_glob == 96) gt_tmpl = &mme_mtpgate_t96_;
    else if (T_glob == 192) gt_tmpl = &mme_mtpgate_t192_;
    else if (T_glob == 384) gt_tmpl = &mme_mtpgate_t384_;

    int s_ready_gather = -1;
    uint32_t cred_ready_gather = 0;
    if (gt_tmpl != nullptr) {
        const int s_gate = sob.next_sob++;
        pl.add_mme(*gt_tmpl, x_in_addr, dfly2_shared_w_->addr(dp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
        sob.last_sob = s_gate;
        sob.last_credits = gt_tmpl->signal_count;
        if (use_moe_mme) {
            s_ready_gather = sob.next_sob++;
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready_gather);
        }
    } else {
        DirectTpcTensor t_gt[3] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(dfly2_shared_w_->addr(dp + ".gate.w"), DType::BF16, kDim, kDflyExperts),
            t2(sc_.gate_logits, DType::F32, kDflyExperts, UG),
        };
        const uint32_t s_one[1] = {f32_bits(1.0f)};
        sob.add_tpc(pl, k_.bf16_gemm4, t_gt, s_one, uint32_t(kDflyExperts) * tg4);
        if (use_moe_mme) {
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            sob.add_tpc(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG);
        }
    }

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kDflyExperts, UG),
        t1(dfly2_shared_w_->addr(dp + ".gate.bias"), DType::F32, kDflyExperts),
        t2(sc_.idx_local, DType::I32, topk, UG),
        t2(sc_.top_w, DType::F32, topk, UG),
        t2(sc_.idx_glob, DType::I32, topk, UG),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), topk, uint32_t(e_start), uint32_t(e_loc)};
    if (s_ready_gather >= 0) {
        cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG,
                                              sob.last_sob, sob.last_credits, s_ready_gather);
        sob.last_sob = s_ready_gather;
        sob.last_credits = cred_ready_gather;
    } else {
        sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UG);
    }

    if (use_moe_mme) {
        // 16 local DFly2 experts: overflow-proof even when 320/384 tokens are identical MASK tokens at C64!
        //   TG=48  -> 1 chunk x m_cap=64   (48  <= 64,  0% overflow)
        //   TG=96  -> 1 chunk x m_cap=128  (96  <= 128, 0% overflow)
        //   TG=192 -> 1 chunk x m_cap=256  (192 <= 256, 0% overflow)
        //   TG=384 -> 2 chunks of 192 x m_cap=256 (192 <= 256, 0% overflow!)
        const int n_chunks = (T_glob > 256) ? 2 : 1;
        const uint32_t chunk_tg = uint32_t(T_glob / n_chunks);
        const uint32_t m_cap = (chunk_tg <= 48u) ? 64u : ((chunk_tg <= 96u) ? 128u : 256u);
        const MmeTemplate& t_m13 = (m_cap == 64u) ? mme_moe13_fp8_t64_
                                 : ((m_cap == 128u) ? mme_moe13_fp8_t128_ : mme_moe13_fp8_t256_);
        const MmeTemplate& t_m2  = (m_cap == 64u) ? mme_moe2_fp8_t64_
                                 : ((m_cap == 128u) ? mme_moe2_fp8_t128_  : mme_moe2_fp8_t256_);

        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2;
        const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2;
        const uint32_t s_mcap[1] = {m_cap};
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};

        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint64_t t_off = uint64_t(ch) * uint64_t(chunk_tg);
            const uint64_t x_ch   = sc_.x_glob_fp8 + t_off * uint64_t(kDim);
            const uint64_t il_ch  = sc_.idx_local  + t_off * uint64_t(topk) * 4ull;
            const uint64_t tw_ch  = sc_.top_w      + t_off * uint64_t(topk) * 4ull;
            const uint64_t y_ch   = y_out_addr     + t_off * uint64_t(kDim) * 2ull;
            const bool is_last_ch = (ch + 1 == n_chunks);

            DirectTpcTensor t_ga[7] = {
                t2(x_ch, DType::U8, kDim, chunk_tg),
                t1(il_ch, DType::I32, topk * chunk_tg),
                t1(tw_ch, DType::F32, topk * chunk_tg),
                t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
                t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
                t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
                t3(sc_.moe_tok_em, DType::I32, 64, topk, chunk_tg),
            };
            sob.add_tpc(pl, k_.moe_mme_gather, t_ga, s_mcap, uint32_t(e_loc));

            const int s_w13 = sob.next_sob++;
            for (int e = 0; e < e_loc; ++e) {
                pl.add_mme(t_m13,
                           sc_.moe_x_exp + uint64_t(e) * x_stride,
                           fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                           sc_.moe_y_w13 + uint64_t(e) * y13_stride,
                           0, (e == 0) ? sob.last_sob : -1, (e == 0) ? sob.last_credits : 0u, s_w13);
            }
            sob.last_sob = s_w13;
            sob.last_credits = t_m13.signal_count * uint32_t(e_loc);

            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, uint32_t(e_loc)),
                t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
                t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, uint32_t(e_loc)),
            };
            sob.add_tpc(pl, k_.moe_mme_swiglu, t_sw, s_lim, 3u * uint32_t(e_loc));

            const int s_w2 = sob.next_sob++;
            for (int e = 0; e < e_loc; ++e) {
                pl.add_mme(t_m2,
                           sc_.moe_act_exp + uint64_t(e) * a_stride,
                           fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                           sc_.moe_y_w2 + uint64_t(e) * y2_stride,
                           0, (e == 0) ? sob.last_sob : -1, (e == 0) ? sob.last_credits : 0u, s_w2);
            }
            sob.last_sob = s_w2;
            sob.last_credits = t_m2.signal_count * uint32_t(e_loc);

            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, uint32_t(e_loc)),
                t2(il_ch, DType::I32, topk, chunk_tg),
                t3(sc_.moe_tok_em, DType::I32, 64, topk, chunk_tg),
                t2(y_ch, DType::BF16, kDim, chunk_tg),
            };
            const uint32_t g_sh = (chunk_tg >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh};
            sob.add_tpc(pl, k_.moe_mme_reduce, t_rd, s_rd, chunk_tg << g_sh, /*is_final=*/is_last_ch);
        }
        return;
    }

    // Grouped TPC fallback (C8 TG=48 or EP4)
    DirectTpcTensor t_mp[3] = {
        t2(sc_.idx_local, DType::I32, topk, UG),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_mp, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if ((use_hbm_fp8_moe_ || use_draft_fp8_moe_) && fp8_mtp_w13_addr_[m] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, topk, UG),
            t3(fp8_mtp_w13_addr_[m], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_mtp_w2_addr_[m], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, topk, UG),
            t3(dfly2_expert_w_->addr(dp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(dfly2_expert_w_->addr(dp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, topk, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(dfly2_expert_w_->addr(dp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(dfly2_expert_w_->addr(dp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, topk, UG),
        t2(sc_.idx_local, DType::I32, topk, UG),
        t2(y_out_addr, DType::BF16, kDim, UG),
    };
    const uint32_t s_rd[1] = {0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UG, /*is_final=*/true);
}

void Dsv41Engine::emit_dfly_layer_shared(DirectPlan& pl, int m, int T_loc, bool skip_sh13) {
    const std::string dp = "dfly" + std::to_string(m);
    const uint32_t UT = uint32_t(T_loc);
    SobTracker sob;

    const MmeTemplate& t_s13 = pick_dfly_mme_checked(T_loc, mme_sh13_t6_, mme_sh13_t12_, mme_sh13_t24_, mme_sh13_t48_, mme_sh13_t96_);
    const MmeTemplate& t_s2  = pick_dfly_mme_checked(T_loc, mme_sh2_t6_,  mme_sh2_t12_,  mme_sh2_t24_,  mme_sh2_t48_,  mme_sh2_t96_);
    if (!skip_sh13) sob.add_mme(pl, t_s13, sc_.x_norm, dfly2_shared_w_->addr(dp + ".shared.w13"), sc_.sh_y);
    DirectTpcTensor t_sw[2] = {
        t2(sc_.sh_y, DType::BF16, 2 * kInterDim, UT),
        t2(sc_.sh_act, DType::BF16, kInterDim, UT),
    };
    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, 18u * UT);
    sob.add_mme(pl, t_s2, sc_.sh_act, dfly2_shared_w_->addr(dp + ".shared.w2"), sc_.s_out, /*is_final=*/true);
}

void Dsv41Engine::emit_dfly_layer_shared_up(DirectPlan& pl, int m, int T_loc) {
    const std::string dp = "dfly" + std::to_string(m);
    const uint32_t UT = uint32_t(T_loc);
    SobTracker sob;

    const MmeTemplate& t_s13 = pick_dfly_mme_checked(T_loc, mme_sh13_t6_, mme_sh13_t12_, mme_sh13_t24_, mme_sh13_t48_, mme_sh13_t96_);
    sob.add_mme(pl, t_s13, sc_.x_norm, dfly2_shared_w_->addr(dp + ".shared.w13"), sc_.sh_y);
    DirectTpcTensor t_sw[2] = {
        t2(sc_.sh_y, DType::BF16, 2 * kInterDim, UT),
        t2(sc_.sh_act, DType::BF16, kInterDim, UT),
    };
    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, 18u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_dfly_layer_shared_dn(DirectPlan& pl, int m, int T_loc) {
    const std::string dp = "dfly" + std::to_string(m);
    SobTracker sob;
    const MmeTemplate& t_s2 = pick_dfly_mme_checked(T_loc, mme_sh2_t6_, mme_sh2_t12_, mme_sh2_t24_, mme_sh2_t48_, mme_sh2_t96_);
    sob.add_mme(pl, t_s2, sc_.sh_act, dfly2_shared_w_->addr(dp + ".shared.w2"), sc_.s_out, /*is_final=*/true);
}

void Dsv41Engine::emit_dfly_layer_moe_prep(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint32_t m_cap, bool route_only) {
    const std::string dp = "dfly" + std::to_string(m);
    const int e_loc = kDflyExperts / cfg_.world_size;
    const int e_start = cfg_.rank * e_loc;
    const uint32_t topk = uint32_t(dfly2_top_k_);
    const uint32_t UG = uint32_t(T_glob);
    SobTracker sob;

    const MmeTemplate* gt_tmpl = nullptr;
    if (T_glob == 48) gt_tmpl = &mme_mtpgate_t48_;
    else if (T_glob == 96) gt_tmpl = &mme_mtpgate_t96_;
    else if (T_glob == 192) gt_tmpl = &mme_mtpgate_t192_;
    else if (T_glob == 384) gt_tmpl = &mme_mtpgate_t384_;

    int s_ready_gather = -1;
    uint32_t cred_ready_gather = 0;
    if (gt_tmpl != nullptr) {
        const int s_gate = sob.next_sob++;
        pl.add_mme(*gt_tmpl, x_in_addr, dfly2_shared_w_->addr(dp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
        sob.last_sob = s_gate;
        sob.last_credits = gt_tmpl->signal_count;
        s_ready_gather = sob.next_sob++;
        DirectTpcTensor t_cast[2] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
        };
        cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready_gather);
    } else {
        const uint32_t tg4 = uint32_t((T_glob + 3) / 4);
        DirectTpcTensor t_gt[3] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(dfly2_shared_w_->addr(dp + ".gate.w"), DType::BF16, kDim, kDflyExperts),
            t2(sc_.gate_logits, DType::F32, kDflyExperts, UG),
        };
        const uint32_t s_one[1] = {f32_bits(1.0f)};
        sob.add_tpc(pl, k_.bf16_gemm4, t_gt, s_one, uint32_t(kDflyExperts) * tg4);
        DirectTpcTensor t_cast[2] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
        };
        sob.add_tpc(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG);
    }

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kDflyExperts, UG),
        t1(dfly2_shared_w_->addr(dp + ".gate.bias"), DType::F32, kDflyExperts),
        t2(sc_.idx_local, DType::I32, topk, UG),
        t2(sc_.top_w, DType::F32, topk, UG),
        t2(sc_.idx_glob, DType::I32, topk, UG),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), topk, uint32_t(e_start), uint32_t(e_loc)};
    if (s_ready_gather >= 0) {
        cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG,
                                              sob.last_sob, sob.last_credits, s_ready_gather);
        sob.last_sob = s_ready_gather;
        sob.last_credits = cred_ready_gather;
    } else {
        sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UG);
    }

    if (e_loc <= 64 && rt_.sram_usable() >= (256ull << 10)) {
        const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UG + 23u) / 24u);
        const uint64_t s_cnt  = align256(rt_.sram_base());
        const uint64_t s_hits = align256(s_cnt + 64ull * 24ull * 4ull);
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, topk * UG),
            t2(s_cnt, DType::I32, 64u, 24u),
            t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
            t2(sc_.moe_route_cnt, DType::I32, 64u, 24u),
            t1(sc_.tok_active, DType::I32, 1u),
        };
        const uint32_t s_rp[2] = {topk, uint32_t(e_loc)};
        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/route_only);
        if (route_only) return;

        DirectTpcTensor t_gs[8] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t1(sc_.top_w, DType::F32, topk * UG),
            t2(s_cnt, DType::I32, 64u, 24u),
            t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
            t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
            t3(sc_.moe_tok_em, DType::I32, 64, topk, UG),
        };
        const uint32_t s_gs[2] = {m_cap, topk};
        sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, uint32_t(e_loc), /*is_final=*/true);
        return;
    }

    DirectTpcTensor t_ga[7] = {
        t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
        t1(sc_.idx_local, DType::I32, topk * UG),
        t1(sc_.top_w, DType::F32, topk * UG),
        t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
        t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
        t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
        t3(sc_.moe_tok_em, DType::I32, 64, topk, UG),
    };
    const uint32_t s_mcap[1] = {m_cap};
    sob.add_tpc(pl, k_.moe_mme_gather, t_ga, s_mcap, uint32_t(e_loc), /*is_final=*/true);
}

// =================================================================================================
// Step C: Final Norm + HiddenStatesCorrection + DSV41AttentiveCorrection (SRAM-Pinned L36 Context!)
// =================================================================================================

void Dsv41Engine::emit_dfly_hc_prep(DirectPlan& pl, int B_local, int ctx_bucket) {
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(kDflyBlock * B_local);
    const uint32_t mode = (ctx_bucket == 0) ? 0u : 1u;
    const uint32_t use_sparse = (ctx_bucket >= 2) ? 1u : 0u;
    const uint32_t N_kv_ac = (ctx_bucket == 0) ? 256u : 640u;
    const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
    const uint64_t c_idx_l36 = sc_.dfly_c_idxs + 2ull * uint64_t(max_sl) * uint64_t(kIdxTopK) * 4ull;
    const DflyAcSram sram = compute_ac_sram(rt_.sram_base(), UB, N_kv_ac);
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    SobTracker sob;

    // 1. Final mHC collapse + RMSNorm -> sc_.dfly_draft_h [5120, 6*B]
    DirectTpcTensor t_fn[4] = {
        t3(sc_.h, DType::BF16, kDim, 4, UT),
        t2(sc_.pre_mix_a, DType::F32, 4, UT),
        t1(dfly2_shared_w_->addr("dfly.final_norm"), DType::BF16, kDim),
        t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
    };
    sob.add_tpc(pl, k_.final_norm, t_fn, s_eps, UT);
    const int s_fn = sob.last_sob;
    const uint32_t cred_fn = sob.last_credits;

    // 2. Wave 2: hidden_norm(draft_h) + embed_norm(anchor) + pack L36 KV into SRAM
    //    AND (when Top-K lm_head rescoring is enabled) 1x batched lm_head(draft_h) overlapped on MME!
    const int s_norms = sob.next_sob++;
    uint32_t cred_norms = 0;
    DirectTpcTensor t_hn[3] = {
        t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
        t1(dfly2_shared_w_->addr("dfly.hc.hidden_norm"), DType::BF16, kDim),
        t2(sc_.h_norm, DType::BF16, kDim, UT),
    };
    cred_norms += sob.add_tpc_into(pl, k_.rmsnorm, t_hn, s_eps, UT, s_fn, cred_fn, s_norms);

    DirectTpcTensor t_en[4] = {
        t1(sc_.dfly_prev_tok, DType::I32, UB),
        t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
        t1(dfly2_shared_w_->addr("dfly.hc.embed_norm"), DType::BF16, kDim),
        t2(sc_.dfly_enorm, DType::BF16, kDim, UB),
    };
    cred_norms += sob.add_tpc_into(pl, k_.dfly_embed_norm, t_en, s_eps, UB, -1, 0, s_norms);

    const bool use_fp8_hc_lm = (dfly2_topk_head_ > 0 && B_local == 1 && draft_fp8_head_ && fp8_head_addr_ != 0);
    if (use_fp8_hc_lm) {
        DirectTpcTensor t_q[4] = {
            t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
            t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
            t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
            t2(sc_.dfly_h_corr, DType::U8, kDim, UT),
        };
        const uint32_t s_q_params[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
        cred_norms += sob.add_tpc_into(pl, k_.dfly_add3, t_q, s_q_params, UT, -1, 0, s_norms);
    }

    int s_lm = -1;
    uint32_t cred_lm = 0;
    if (dfly2_topk_head_ > 0) {
        s_lm = sob.next_sob++;
        if (use_fp8_hc_lm) {
            cred_lm = sob.add_mme_into(pl, mme_lmhead_f8_t8_, sc_.dfly_h_corr, fp8_head_addr_,
                                       sc_.logits, s_norms, cred_norms, s_lm);
        } else {
            const MmeTemplate& tmpl_lm_all = pick_dfly_b_mme_checked(
                B_local, mme_lmhead_t6_, mme_lmhead_t12_, mme_lmhead_t24_, mme_lmhead_t48_, mme_lmhead_t96_);
            cred_lm = sob.add_mme_into(pl, tmpl_lm_all, sc_.dfly_draft_h, shared_w_->addr("head.weight"),
                                       sc_.logits, s_fn, cred_fn, s_lm);
        }
        pl.end_mme_stage();
    }

    // Pack L36 context KV (win_kv[36] + cmp_kv[L20][c_idxs[2]]) into SRAM sram.kv (overlapped with MME!)
    const int s_ready_fuse = sob.next_sob++;
    uint32_t cred_ready_fuse = 0;
    const uint32_t s_pk[4] = {mode, use_sparse, 0u /*include_block=0*/, uint32_t(kWinSize)};
    if (kv_.compact_win) {
        DirectTpcTensor t_pk_swa[8] = {
            t3(kv_.win_kv_addr[36], DType::U8, kHeadDim, kWinCap, UB),
            t3(kv_.win_kv_sc_addr[36], DType::U8, 16u, kWinCap, UB),
            t3(kv_.cmp_kv_addr[3], DType::U8, 256u, uint32_t(kv_.cmp_hbm_cap(3)), UB),
            t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, uint32_t(kv_.cmp_hbm_cap(3)), UB),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(c_idx_l36, DType::I32, kIdxTopK, UB),
            t1(sc_.next_pos_buf, DType::I32, UB),
            t3(sram.kv, DType::BF16, kHeadDim, N_kv_ac, UB),
        };
        cred_ready_fuse += sob.add_tpc_into(pl, k_.dfly_pack_kv_swa, t_pk_swa, s_pk, N_kv_ac * UB, -1, 0, s_ready_fuse);
    } else if (kv_.compact_cmp) {
        const uint32_t hbm_cmp = uint32_t(kv_.cmp_hbm_cap(3));
        DirectTpcTensor t_pk_f4[7] = {
            t3(kv_.win_kv_addr[36], DType::BF16, kHeadDim, kWinCap, UB),
            t3(kv_.cmp_kv_addr[3], DType::U8, 256u, hbm_cmp, UB),
            t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, hbm_cmp, UB),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(c_idx_l36, DType::I32, kIdxTopK, UB),
            t1(sc_.next_pos_buf, DType::I32, UB),
            t3(sram.kv, DType::BF16, kHeadDim, N_kv_ac, UB),
        };
        cred_ready_fuse += sob.add_tpc_into(pl, k_.dfly_pack_kv_f4, t_pk_f4, s_pk, N_kv_ac * UB, -1, 0, s_ready_fuse);
    } else {
        DirectTpcTensor t_pk[6] = {
            t3(kv_.win_kv_addr[36], DType::BF16, kHeadDim, kWinCap, UB),
            t3(kv_.cmp_kv_addr[3], DType::BF16, kHeadDim, uint32_t(kv_.max_cmp_r1), UB),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(c_idx_l36, DType::I32, kIdxTopK, UB),
            t1(sc_.next_pos_buf, DType::I32, UB),
            t3(sram.kv, DType::BF16, kHeadDim, N_kv_ac, UB),
        };
        cred_ready_fuse += sob.add_tpc_into(pl, k_.dfly_pack_kv, t_pk, s_pk, N_kv_ac * UB, -1, 0, s_ready_fuse);
    }

    // 3. Wave 3: Precompute hc_in_h @ h_norm & hc_in_e @ e_norm(anchor) on MME
    //    || (when Top-K enabled) 24-TPC dfly_topk_cand selecting 256/512 candidates per slot (~15 us, 100% hidden!)
    const MmeTemplate& tmpl_hch = pick_dfly_b_mme_checked(
        B_local, mme_dfly_hcin_t6_, mme_dfly_hcin_t12_, mme_dfly_hcin_t24_, mme_dfly_hcin_t48_, mme_dfly_hcin_t96_);
    const MmeTemplate& tmpl_hce = pick_dfly_b_mme_checked(
        B_local, mme_dfly_hcin_t1_, mme_dfly_hcin_t2_, mme_dfly_hcin_t4_, mme_dfly_hcin_t8_, mme_dfly_hcin_t16_);
    cred_ready_fuse += sob.add_mme_into(pl, tmpl_hch, sc_.h_norm, dfly2_shared_w_->addr("dfly.hc.in_h"),
                                        sc_.dfly_hc_h,
                                        use_fp8_hc_lm ? -1 : s_norms,
                                        use_fp8_hc_lm ? 0u : cred_norms,
                                        s_ready_fuse);
    cred_ready_fuse += sob.add_mme_into(pl, tmpl_hce, sc_.dfly_enorm, dfly2_shared_w_->addr("dfly.hc.in_e"),
                                        sc_.dfly_hc_e, -1, 0, s_ready_fuse);
    if (dfly2_topk_head_ > 0) {
        const uint32_t K_cand = uint32_t(dfly2_topk_head_);
        const uint32_t keep_top2 = (K_cand > 256u) ? 1u : 0u;
        DirectTpcTensor t_tk[2] = {
            t2(sc_.logits, DType::F32, kVocab, UT),
            t3(sc_.dfly_cand_ids, DType::I32, K_cand, kDflyPred, UB),
        };
        const uint32_t s_tk[2] = {uint32_t(kVocab), keep_top2};
        cred_ready_fuse += sob.add_tpc_into(pl, k_.dfly_topk_cand, t_tk, s_tk, 20u * UB,
                                            s_lm, cred_lm, s_ready_fuse);
    }

    // 4. Populate slot-0 block key K_blk[0] into SRAM sram.k_blk (hc_fuse with slot_k=0 ONLY writes K_blk[0]!)
    //    AND sc_.dfly_hc_e remains ready with e_norm(anchor) for slot_k=1!
    DirectTpcTensor t_hf[12] = {
        t2(sc_.dfly_hc_h, DType::BF16, 12096, UT),
        t2(sc_.dfly_hc_e, DType::BF16, 12096, UB),
        t1(dfly2_shared_w_->addr("dfly.ac.q_norm"), DType::BF16, kQLora),
        t1(dfly2_shared_w_->addr("dfly.ac.kv_norm"), DType::BF16, kHeadDim),
        t2(dfly2_shared_w_->addr("dfly.ac.block_gate_bias"), DType::F32, kNumHeads, 16),
        rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
        rope_tensor(rope_.sin_cmp->address(), rope_),
        t1(sc_.pos_buf, DType::I32, UT),
        t2(sc_.dfly_hc_act, DType::BF16, kDim, UB),
        t2(sc_.qr, DType::BF16, kQLora, UB),
        t3(sram.k_blk, DType::BF16, kHeadDim, kDflyBlock, UB),
        t2(sc_.dfly_bg_gate, DType::F32, kNumHeads, UB),
    };
    const uint32_t s_hf[2] = {0u /*slot_k=0*/, f32_bits(kNormEps)};
    sob.add_tpc(pl, k_.dfly_hc_fuse, t_hf, s_hf, 43u * UB, /*is_final=*/true, s_ready_fuse, cred_ready_fuse);
}

void Dsv41Engine::emit_dfly_hc_step(DirectPlan& pl, int B_local, int ctx_bucket, int slot_k) {
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(kDflyBlock * B_local);
    const uint32_t mode = (ctx_bucket == 0) ? 0u : 1u;
    const uint32_t use_sparse = (ctx_bucket >= 2) ? 1u : 0u;
    const uint32_t N_kv_ac = (ctx_bucket == 0) ? 256u : 640u;
    const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
    const uint64_t c_idx_l36 = sc_.dfly_c_idxs + 2ull * uint64_t(max_sl) * uint64_t(kIdxTopK) * 4ull;
    const DflyAcSram sram = compute_ac_sram(rt_.sram_base(), UB, N_kv_ac);
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};

    auto pick_b = [&](const MmeTemplate& t1_, const MmeTemplate& t2_,
                      const MmeTemplate& t4_, const MmeTemplate& t8_,
                      const MmeTemplate& t16_) -> const MmeTemplate& {
        return pick_dfly_b_mme_checked(B_local, t1_, t2_, t4_, t8_, t16_);
    };

    SobTracker sob;

    // 1. For slot_k >= 2: embed_norm(E(y_{k-1})) -> MME hc_in_e -> sc_.dfly_hc_e [12096, B].
    //    (For slot_k == 1, prev_tok == anchor_tok, so sc_.dfly_hc_e is ALREADY computed by hc_prep!)
    if (slot_k >= 2) {
        DirectTpcTensor t_en[4] = {
            t1(sc_.dfly_prev_tok, DType::I32, UB),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t1(dfly2_shared_w_->addr("dfly.hc.embed_norm"), DType::BF16, kDim),
            t2(sc_.dfly_enorm, DType::BF16, kDim, UB),
        };
        sob.add_tpc(pl, k_.dfly_embed_norm, t_en, s_eps, UB);

        const MmeTemplate& tmpl_hce = pick_b(mme_dfly_hcin_t1_, mme_dfly_hcin_t2_, mme_dfly_hcin_t4_, mme_dfly_hcin_t8_, mme_dfly_hcin_t16_);
        sob.add_mme(pl, tmpl_hce, sc_.dfly_enorm, dfly2_shared_w_->addr("dfly.hc.in_e"), sc_.dfly_hc_e);
    }

    // 2. Fused split/add/SwiGLU/q_norm/kv_norm+RoPE->SRAM K_blk[slot_k]/tanh block_gate!
    DirectTpcTensor t_hf[12] = {
        t2(sc_.dfly_hc_h, DType::BF16, 12096, UT),
        t2(sc_.dfly_hc_e, DType::BF16, 12096, UB),
        t1(dfly2_shared_w_->addr("dfly.ac.q_norm"), DType::BF16, kQLora),
        t1(dfly2_shared_w_->addr("dfly.ac.kv_norm"), DType::BF16, kHeadDim),
        t2(dfly2_shared_w_->addr("dfly.ac.block_gate_bias"), DType::F32, kNumHeads, 16),
        rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
        rope_tensor(rope_.sin_cmp->address(), rope_),
        t1(sc_.pos_buf, DType::I32, UT),
        t2(sc_.dfly_hc_act, DType::BF16, kDim, UB),
        t2(sc_.qr, DType::BF16, kQLora, UB),
        t3(sram.k_blk, DType::BF16, kHeadDim, kDflyBlock, UB),
        t2(sc_.dfly_bg_gate, DType::F32, kNumHeads, UB),
    };
    const uint32_t s_hf[2] = {uint32_t(slot_k), f32_bits(kNormEps)};
    sob.add_tpc(pl, k_.dfly_hc_fuse, t_hf, s_hf, 43u * UB);

    // 3. MME ac.wq_b (sc_.qr -> sc_.q) FIRST so rope_64(q) starts immediately!
    //    (down_proj has zero dependency until step 8 dfly_add3 -> overlapped on MME behind dfly_blk_attn!)
    {
        const MmeTemplate& tmpl_qb = pick_b(mme_wqb_t1_, mme_wqb_t2_, mme_wqb_t4_, mme_wqb_t8_, mme_wqb_t16_);
        sob.add_mme(pl, tmpl_qb, sc_.qr, dfly2_shared_w_->addr("dfly.ac.wq_b"), sc_.q);
    }

    // 4. Forward YaRN RoPE on sc_.q [512, 64, B] at position next_pos_buf[b] + slot_k!
    DirectTpcTensor t_qrp[4] = {
        t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UB),
        rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
        rope_tensor(rope_.sin_cmp->address(), rope_),
        t1(sc_.next_pos_buf, DType::I32, UB),
    };
    const uint32_t s_qrp[3] = {0u, 1u, uint32_t(slot_k)};
    sob.add_tpc(pl, k_.rope_64, t_qrp, s_qrp, uint32_t(kNumHeads) * UB);

    // 5. Context Attention against SRAM-pinned L36 sram.kv (N_kv_ac in {256, 640}, Q_rows = 64)
    {
        const MmeTemplate& tmpl_qk = (N_kv_ac == 256u) ? mme_att_qk_64_256_ : mme_att_qk_64_640_;
        const MmeTemplate& tmpl_pv = (N_kv_ac == 256u) ? mme_att_pv_64_256_ : mme_att_pv_64_640_;
        const uint64_t q_stride  = uint64_t(kNumHeads) * kHeadDim * 2ull;
        const uint64_t kv_stride = uint64_t(N_kv_ac) * kHeadDim * 2ull;
        const uint64_t sc_stride = uint64_t(kNumHeads) * N_kv_ac * 4ull;
        const uint64_t p_stride  = uint64_t(kNumHeads) * N_kv_ac * 2ull;

        const int s_qk = sob.next_sob++;
        for (uint32_t b = 0; b < UB; ++b) {
            pl.add_mme(tmpl_qk,
                       sc_.q   + uint64_t(b) * q_stride,
                       sram.kv + uint64_t(b) * kv_stride,
                       sram.S  + uint64_t(b) * sc_stride,
                       0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_qk);
        }
        sob.last_sob = s_qk;
        sob.last_credits = tmpl_qk.signal_count * UB;

        DirectTpcTensor t_sm[5] = {
            t3(sram.S, DType::F32, N_kv_ac, kNumHeads, UB),
            t1(dfly2_shared_w_->addr("dfly.ac.attn_sink"), DType::F32, kNumHeads),
            t2(c_idx_l36, DType::I32, kIdxTopK, UB),
            t1(sc_.next_pos_buf, DType::I32, UB),
            t3(sram.P, DType::BF16, N_kv_ac, kNumHeads, UB),
        };
        const uint32_t s_sm[5] = {mode, use_sparse, 0u /*include_block=0*/, uint32_t(kWinSize), f32_bits(kAttnScale)};
        sob.add_tpc(pl, k_.dfly_softmax, t_sm, s_sm, uint32_t(kNumHeads) * UB);

        const int s_pv = sob.next_sob++;
        for (uint32_t b = 0; b < UB; ++b) {
            pl.add_mme(tmpl_pv,
                       sram.P  + uint64_t(b) * p_stride,
                       sram.kv + uint64_t(b) * kv_stride,
                       sram.O  + uint64_t(b) * q_stride,
                       0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_pv);
        }
        sob.last_sob = s_pv;
        sob.last_credits = tmpl_pv.signal_count * UB;
    }

    // 6. Overlap MME down_proj (dfly_hc_act -> dfly_hc_mlp) BEHIND TPC dfly_blk_attn!
    //    Both down_proj and wo_b fan-in to s_add_in before step 8 dfly_add3 (100% race-free!).
    const int s_add_in = sob.next_sob++;
    uint32_t cred_add_in = 0;
    {
        const MmeTemplate& tmpl_dn = pick_b(mme_dfly_hcdn_t1_, mme_dfly_hcdn_t2_, mme_dfly_hcdn_t4_, mme_dfly_hcdn_t8_, mme_dfly_hcdn_t16_);
        pl.end_mme_stage();
        cred_add_in += sob.add_mme_into(pl, tmpl_dn, sc_.dfly_hc_act, dfly2_shared_w_->addr("dfly.hc.down"),
                                        sc_.dfly_hc_mlp, sob.last_sob, sob.last_credits, s_add_in);
        pl.end_mme_stage();
    }

    // Fused Gated Block Prefix Attention (K_blk[0..slot_k]) + ctx_O + gate*blk_O + InvRoPE + 3D Transpose -> sc_.o_grp!
    DirectTpcTensor t_ba[10] = {
        t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UB),
        t3(sram.k_blk, DType::BF16, kHeadDim, kDflyBlock, UB),
        t3(sram.O, DType::BF16, kHeadDim, kNumHeads, UB),
        t2(sc_.dfly_bg_gate, DType::F32, kNumHeads, UB),
        t2(dfly2_shared_w_->addr("dfly.ac.block_rel_bias"), DType::F32, kNumHeads, 16),
        t1(dfly2_shared_w_->addr("dfly.ac.block_sink"), DType::F32, kNumHeads),
        rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u),
        rope_tensor(rope_.sin_cmp->address(), rope_),
        t1(sc_.pos_buf, DType::I32, UT),
        t3(sc_.o_grp, DType::BF16, 4096, UB, kOGroups),
    };
    const uint32_t s_ba[2] = {uint32_t(slot_k), f32_bits(kAttnScale)};
    sob.add_tpc(pl, k_.dfly_blk_attn, t_ba, s_ba, uint32_t(kNumHeads) * UB);

    // 7. Track S S4: Single batched V4A (ldc=8192, stride_c=1024) Direct MME ac.wo_a -> Direct MME ac.wo_b (0 woa_transpose)!
    {
        const MmeTemplate& tmpl_woa = pick_b(
            mme_woa_v4a_g8_t1_, mme_woa_v4a_g8_t2_, mme_woa_v4a_g8_t4_, mme_woa_v4a_g8_t8_, mme_woa_v4a_g8_t16_);
        sob.add_mme(pl, tmpl_woa, sc_.o_grp, dfly2_shared_w_->addr("dfly.ac.wo_a"), sc_.o_proj);

        const MmeTemplate& tmpl_wob = pick_b(mme_wob_t1_, mme_wob_t2_, mme_wob_t4_, mme_wob_t8_, mme_wob_t16_);
        cred_add_in += sob.add_mme_into(pl, tmpl_wob, sc_.o_proj, dfly2_shared_w_->addr("dfly.ac.wo_b"), sc_.attn_out,
                                        sob.last_sob, sob.last_credits, s_add_in);
        sob.last_sob = s_add_in;
        sob.last_credits = cred_add_in;
    }

    // 8. h_corr = draft_h[slot_k] + delta_mlp + delta_attn -> sc_.dfly_h_corr (fused FP8_143 cast when dfly2_fp8_head_!)
    if (dfly2_fp8_head_) {
        DirectTpcTensor t_a3[4] = {
            t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
            t2(sc_.dfly_hc_mlp, DType::BF16, kDim, UB),
            t2(sc_.attn_out, DType::BF16, kDim, UB),
            t2(sc_.dfly_h_corr, DType::U8, kDim, UB),
        };
        const uint32_t s_a3[3] = {uint32_t(slot_k), 1u /*mode=1 FP8_143*/, f32_bits(8.0f)};
        sob.add_tpc(pl, k_.dfly_add3, t_a3, s_a3, 20u * UB);
    } else {
        DirectTpcTensor t_a3[4] = {
            t2(sc_.dfly_draft_h, DType::BF16, kDim, UT),
            t2(sc_.dfly_hc_mlp, DType::BF16, kDim, UB),
            t2(sc_.attn_out, DType::BF16, kDim, UB),
            t2(sc_.dfly_h_corr, DType::BF16, kDim, UB),
        };
        const uint32_t s_a3[3] = {uint32_t(slot_k), 0u /*mode=0 BF16*/, f32_bits(1.0f)};
        sob.add_tpc(pl, k_.dfly_add3, t_a3, s_a3, 40u * UB);
    }

    // 9. LM Head (Native FP8_143 Full-129280 MME ~300 us OR BF16 Full-129280 MME OR Sparse Top-K) + On-Device Argmax!
    const uint32_t K_cand = (dfly2_topk_head_ > 0) ? uint32_t(dfly2_topk_head_) : 256u;
    const bool use_fp8_cand = (dfly2_topk_head_ > 0) && draft_fp8_head_ && (fp8_head_addr_ != 0);
    DirectTpcTensor t_clm[7] = {
        t2(sc_.dfly_h_corr, DType::BF16, kDim, UB),
        use_fp8_cand ? t2(fp8_head_addr_, DType::U8, kDim, kVocab)
                     : t2(shared_w_->addr("head.weight"), DType::BF16, kDim, kVocab),
        t3(sc_.dfly_cand_ids, DType::I32, K_cand, kDflyPred, UB),
        t3(sc_.argmax_val, DType::F32, 64, 24, UB),
        t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
        t1(sc_.dfly_prev_tok, DType::I32, UB),
        t1(sc_.dfly_out_toks, DType::I32, kDflyPred * UB),
    };
    if (dfly2_topk_head_ > 0) {
        const uint32_t s_cl0[2] = {uint32_t(slot_k - 1), use_fp8_cand ? 2u : 0u};
        sob.add_tpc(pl, k_.dfly_cand_lmhead, t_clm, s_cl0, 24u * UB);
    } else {
        if (dfly2_fp8_head_) {
            const MmeTemplate& tmpl_lm = pick_b(mme_lmhead_f8_t1_, mme_lmhead_f8_t2_, mme_lmhead_f8_t4_, mme_lmhead_f8_t8_, mme_lmhead_f8_t16_);
            sob.add_mme(pl, tmpl_lm, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits);
        } else {
            const MmeTemplate& tmpl_lm = pick_b(mme_lmhead_t1_, mme_lmhead_t2_, mme_lmhead_t4_, mme_lmhead_t8_, mme_lmhead_t16_);
            sob.add_mme(pl, tmpl_lm, sc_.dfly_h_corr, shared_w_->addr("head.weight"), sc_.logits);
        }

        DirectTpcTensor t_am[3] = {
            t2(sc_.logits, DType::F32, kVocab, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
        };
        const uint32_t s_am[2] = {uint32_t(kVocab), 0u};
        sob.add_tpc(pl, k_.argmax, t_am, s_am, 24u * UB);
    }
    // On-device 24-way argmax reduce -> writes sc_.dfly_prev_tok[b] & sc_.dfly_out_toks[b*5 + (slot_k-1)] (ZERO host sync!)
    const uint32_t s_cl1[2] = {uint32_t(slot_k - 1), 1u};
    sob.add_tpc(pl, k_.dfly_cand_lmhead, t_clm, s_cl1, UB, /*is_final=*/true);
}

// =================================================================================================
// Plan Preparation: C1 & DPxEP DFly2-B6 Buckets
// =================================================================================================

void Dsv41Engine::ensure_dfly2_c1_ctx(int ctx_bucket) {
    auto& df = dfly2_c1_;
    if (df.ctx_built[ctx_bucket]) return;
    if (rt_.code_pool_used_bytes() > (110ull << 20)) {
        for (int other = 0; other < 3; ++other) {
            if (other == ctx_bucket || !df.ctx_built[other]) continue;
            for (int m = 0; m < 3; ++m) df.layer_pre[m][other].reset();
            df.hc_prep[other].reset();
            for (int s = 0; s < kDflyPred; ++s) df.hc_step[other][s].reset();
            df.ctx_built[other] = false;
        }
    }
    for (int m = 0; m < 3; ++m) {
        df.layer_pre[m][ctx_bucket] = std::make_unique<DirectPlan>(rt_);
        emit_dfly_layer_pre(*df.layer_pre[m][ctx_bucket], m, /*B_local=*/1, /*include_c1_moe=*/true, ctx_bucket);
        df.layer_pre[m][ctx_bucket]->prepare();
    }
    df.hc_prep[ctx_bucket] = std::make_unique<DirectPlan>(rt_);
    emit_dfly_hc_prep(*df.hc_prep[ctx_bucket], /*B_local=*/1, ctx_bucket);
    df.hc_prep[ctx_bucket]->prepare();
    for (int s = 0; s < kDflyPred; ++s) {
        df.hc_step[ctx_bucket][s] = std::make_unique<DirectPlan>(rt_);
        emit_dfly_hc_step(*df.hc_step[ctx_bucket][s], /*B_local=*/1, ctx_bucket, s + 1);
        df.hc_step[ctx_bucket][s]->prepare();
    }
    df.ctx_built[ctx_bucket] = true;
}

void Dsv41Engine::prepare_dfly2_c1() {
    auto& df = dfly2_c1_;
    if (df.built) return;

    df.embed = std::make_unique<DirectPlan>(rt_);
    emit_dfly_embed(*df.embed, /*B_local=*/1);
    df.embed->prepare();

    for (int m = 0; m < 3; ++m) {
        auto& dl = df.layers[m];
        dl.shared = std::make_unique<DirectPlan>(rt_);
        emit_dfly_layer_shared(*dl.shared, m, kDflyBlock, /*skip_sh13=*/true);
        dl.shared->prepare();
    }
    df.post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*df.post_moe, 0, kDflyBlock);
    df.post_moe->prepare();
    ensure_dfly2_c1_ctx(0);
    df.built = true;
}

void Dsv41Engine::ensure_dfly2_dp_ctx(int B_local, int ctx_bucket) {
    if (B_local <= 0 || B_local > 16)
        throw std::invalid_argument("dsv41: dfly2_dp supports B_local in {1,2,4,8,16}");
    const int keep_bi = dp_bucket_index(B_local);
    auto& bk = dfly2_dp_[keep_bi];
    if (bk.ctx_built[ctx_bucket]) return;
    evict_idle_dp_plans(keep_bi);
    if (rt_.code_pool_used_bytes() > (110ull << 20)) {
        for (int other = 0; other < 3; ++other) {
            if (other == ctx_bucket || !bk.ctx_built[other]) continue;
            for (int m = 0; m < 3; ++m) bk.layer_pre[m][other].reset();
            bk.hc_prep[other].reset();
            for (int s = 0; s < kDflyPred; ++s) bk.hc_step[other][s].reset();
            bk.ctx_built[other] = false;
        }
    }
    for (int m = 0; m < 3; ++m) {
        bk.layer_pre[m][ctx_bucket] = std::make_unique<DirectPlan>(rt_);
        emit_dfly_layer_pre(*bk.layer_pre[m][ctx_bucket], m, B_local, /*include_c1_moe=*/false, ctx_bucket);
        bk.layer_pre[m][ctx_bucket]->prepare();
    }
    bk.hc_prep[ctx_bucket] = std::make_unique<DirectPlan>(rt_);
    emit_dfly_hc_prep(*bk.hc_prep[ctx_bucket], B_local, ctx_bucket);
    bk.hc_prep[ctx_bucket]->prepare();
    for (int s = 0; s < kDflyPred; ++s) {
        bk.hc_step[ctx_bucket][s] = std::make_unique<DirectPlan>(rt_);
        emit_dfly_hc_step(*bk.hc_step[ctx_bucket][s], B_local, ctx_bucket, s + 1);
        bk.hc_step[ctx_bucket][s]->prepare();
    }
    bk.ctx_built[ctx_bucket] = true;
}

void Dsv41Engine::prepare_dfly2_dp(int B_local) {
    if (B_local <= 0 || B_local > 16)
        throw std::invalid_argument("dsv41: dfly2_dp supports B_local in {1,2,4,8,16}");
    const int bi = dp_bucket_index(B_local);
    auto& bk = dfly2_dp_[bi];
    if (bk.built) return;
    bk.B_local = B_local;

    const int T_drf = kDflyBlock * B_local;
    const int TG_drf = cfg_.world_size * T_drf;
    const uint64_t x_moe_in = (cfg_.world_size > 1) ? sc_.x_glob : sc_.x_norm;
    const uint64_t y_moe_out = (cfg_.world_size > 1) ? sc_.y_moe_glob : sc_.y_moe_sum;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const int dfly_mme_min = 48;
    const int dyn_max_b = 16;
    DirectDynMmeSet* dset = dspark_dp_[bi].dyn_moe_set.get();
    bk.use_dyn_moe = use_t2 && (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && (fp8_mtp_w13_addr_[0] != 0) && (dset != nullptr) &&
                     (B_local <= dyn_max_b) && (TG_drf >= dfly_mme_min) &&
                     (TG_drf == 48 || TG_drf == 96 || TG_drf == 192 || TG_drf == 384);
    const uint32_t dyn_m_cap = (TG_drf <= 48) ? 64u : ((TG_drf <= 96) ? 128u : 256u);
    const uint32_t e_loc_u = uint32_t(kDflyExperts / cfg_.world_size);
    const uint32_t topk_u = uint32_t(dfly2_top_k_);

    bk.embed = std::make_unique<DirectPlan>(rt_);
    emit_dfly_embed(*bk.embed, B_local);
    bk.embed->prepare();

    const bool use_async_gather = bk.use_dyn_moe && (int(e_loc_u) <= 64) && (rt_.sram_usable() >= (256ull << 10));
    for (int m = 0; m < 3; ++m) {
        auto& dl = bk.layers[m];
        if (use_t2) {
            dl.shared_up = std::make_unique<DirectPlan>(rt_);
            emit_dfly_layer_shared_up(*dl.shared_up, m, T_drf);
            dl.shared_up->prepare();

            dl.shared_dn = std::make_unique<DirectPlan>(rt_);
            emit_dfly_layer_shared_dn(*dl.shared_dn, m, T_drf);
            dl.shared_dn->prepare();
        } else {
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_dfly_layer_shared(*dl.shared, m, T_drf);
            dl.shared->prepare();
        }

        if (bk.use_dyn_moe) {
            dl.moe_prep = std::make_unique<DirectPlan>(rt_);
            emit_dfly_layer_moe_prep(*dl.moe_prep, m, TG_drf, x_moe_in, dyn_m_cap, /*route_only=*/use_async_gather);
            dl.moe_prep->prepare();
            // Keep 2-chunk moe_glob ONLY when TG_drf > dyn_m_cap (C64 exact overflow safety fallback!)
            if (TG_drf > int(dyn_m_cap)) {
                dl.moe_glob = std::make_unique<DirectPlan>(rt_);
                emit_dfly_layer_moe_glob(*dl.moe_glob, m, TG_drf, x_moe_in, y_moe_out);
                dl.moe_glob->prepare();
            }
        } else {
            dl.moe_glob = std::make_unique<DirectPlan>(rt_);
            emit_dfly_layer_moe_glob(*dl.moe_glob, m, TG_drf, x_moe_in, y_moe_out);
            dl.moe_glob->prepare();
        }
    }
    if (use_async_gather) {
        bk.moe_gather = std::make_unique<DirectPlan>(rt_);
        emit_moe_gather_plan(*bk.moe_gather, TG_drf, dyn_m_cap, topk_u, e_loc_u);
        bk.moe_gather->prepare();
    }
    bk.post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*bk.post_moe, 0, T_drf);
    bk.post_moe->prepare();
    if (bk.use_dyn_moe) {
        // A) Fallback 2-stage plan (used if one expert half has 0 active experts)
        bk.dyn_moe_exec = std::make_unique<DirectPlan>(rt_);
        {
            auto& pe = *bk.dyn_moe_exec;
            pe.add_dyn_mme(dset, 0u, -1, 0);
            pe.set_next_dyn_wait(0);
            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_loc_u),
            };
            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
            pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
            pe.add_dyn_mme(dset, 1u, 1, 2);
            pe.set_next_dyn_wait(1);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.idx_local, DType::I32, topk_u, uint32_t(TG_drf)),
                t3(sc_.moe_tok_em, DType::I32, 64, topk_u, uint32_t(TG_drf)),
                t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_drf)),
            };
            const uint32_t g_sh = (uint32_t(TG_drf) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh};
            pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(TG_drf) << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
            pe.prepare();
        }
        // B) Primary 4-stage MME||TPC pipelined plan (hides swiglu behind w13_B & w2_A!)
        if (e_loc_u >= 16u) {
            const uint32_t e_half = e_loc_u / 2u;  // 8 on EP8 -> 3 * 8 = 24 TPCs on both halves
            const uint64_t y13_stride = uint64_t(dyn_m_cap) * (2 * kInterDim) * 2ull;
            const uint64_t a_stride   = uint64_t(dyn_m_cap) * kInterDim;
            const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
            bk.dyn_moe_exec_pipe = std::make_unique<DirectPlan>(rt_);
            auto& pp = *bk.dyn_moe_exec_pipe;
            pp.add_dyn_mme(dset, 0u, -1, 0, 3);
            pp.add_dyn_mme(dset, 1u, -1, 1, 2);
            pp.set_next_dyn_wait(0);
            DirectTpcTensor t_swa[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_half),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swa, s_lim, {3u * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                            0xa, {}, 0, {}, 3);
            pp.set_next_dyn_wait(1);
            DirectTpcTensor t_swb[4] = {
                t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u - e_half),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, dyn_m_cap, e_loc_u - e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                            0xa, {}, 0, {}, 2);
            pp.add_dyn_mme(dset, 2u, 2, 4, 3);
            pp.add_dyn_mme(dset, 3u, 3, 4, 2);
            pp.set_next_dyn_wait(2);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.idx_local, DType::I32, topk_u, uint32_t(TG_drf)),
                t3(sc_.moe_tok_em, DType::I32, 64, topk_u, uint32_t(TG_drf)),
                t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_drf)),
            };
            const uint32_t g_sh = (uint32_t(TG_drf) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh};
            pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(TG_drf) << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                            0xa, {}, 0, {}, 3);
            pp.prepare();
        }
    }
    ensure_dfly2_dp_ctx(B_local, 0);
    bk.built = true;
}

// =================================================================================================
// Runtime Execution: C1 & DPxEP DFly2-B6 Draft
// =================================================================================================

Dsv41DraftResult Dsv41Engine::dfly2_draft_c1(int32_t anchor_tok, int next_pos) {
    prepare_dspark_c1();
    const int cb = (next_pos <= 116) ? 0 : ((next_pos <= 512) ? 1 : 2);
    ensure_dfly2_c1_ctx(cb);
    auto& df = dfly2_c1_;
    const double t0 = now_ms();

    int32_t draft_in[kDflyBlock] = {anchor_tok, kMaskTokenId, kMaskTokenId, kMaskTokenId, kMaskTokenId, kMaskTokenId};
    int32_t draft_pos[kDflyBlock] = {next_pos, next_pos + 1, next_pos + 2, next_pos + 3, next_pos + 4, next_pos + 5};
    int32_t npos = next_pos;
    int32_t prev_tok = anchor_tok;
    DirectRuntime::PdmaH2D h2ds[4] = {
        {draft_in, sc_.tok_ids, sizeof(draft_in)},
        {draft_pos, sc_.pos_buf, sizeof(draft_pos)},
        {&npos, sc_.next_pos_buf, 4u},
        {&prev_tok, sc_.dfly_prev_tok, 4u},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);

    constexpr bool dump_this_step = false;
    constexpr bool do_dump = false;
    const std::string dump_dir;
    constexpr bool dump_logits = false;
    constexpr int dump_seq = 0;
    constexpr size_t win_rows = 0;
    constexpr size_t cmp_rows = 0;
    auto dump_raw = [&](const std::string&, uint64_t, size_t) {};
    if (do_dump) {
        dump_raw("prev_h.bf16", sc_.dfly_prev_h, size_t(kDim) * 2);
        const uint64_t max_sl = uint64_t(std::max(8, cfg_.max_slots));
        for (int m = 0; m < 3; ++m) {
            const int tl = kPairedTgtLayers[m];
            dump_raw("win_kv_" + std::to_string(tl) + ".bf16",
                     kv_.win_kv_addr[tl], win_rows * kv_.win_row_bytes());
            const uint64_t c_idx_addr = sc_.dfly_c_idxs + uint64_t(m) * max_sl * uint64_t(kIdxTopK) * 4ull;
            dump_raw("c_idxs_l" + std::to_string(tl) + ".i32",
                     c_idx_addr, size_t(kIdxTopK) * 4);
        }
        if (kv_.compact_cmp) {
            dump_raw("cmp_kv_20_f4.u8", kv_.cmp_kv_addr[3], cmp_rows * 256u);
            dump_raw("cmp_kv_20_sc.u8", kv_.cmp_kv_sc_addr[3], cmp_rows * 32u);
        } else {
            dump_raw("cmp_kv_20.bf16", kv_.cmp_kv_addr[3], cmp_rows * kHeadDim * 2);
        }
    }

    df.embed->run();
    if (do_dump) dump_raw("h_after_embed.bf16", sc_.h, size_t(kDflyBlock) * 4 * kDim * 2);

    if (!dump_this_step && cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported()) {
        for (int m = 0; m < 3; ++m) {
            auto& dl = df.layers[m];
            const bool is_last = (m == 2);
            const uint64_t seq = rt_.submit_plan_signal_hcl(*df.layer_pre[m][cb], /*also_fence63=*/true, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDflyBlock) * kDim, hcclBfloat16, hcclSum);
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *df.post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
        }
        rt_.wait_host_credits(1);
    } else {
        for (int m = 0; m < 3; ++m) {
            auto& dl = df.layers[m];
            df.layer_pre[m][cb]->run();
            if (do_dump) {
                const std::string lp = "l" + std::to_string(m);
                dump_raw(lp + "_xnorm.bf16", sc_.x_norm, size_t(kDflyBlock) * kDim * 2);
                dump_raw(lp + "_aout.bf16", sc_.attn_out, size_t(kDflyBlock) * kDim * 2);
                dump_raw(lp + "_idx_glob.i32", sc_.idx_glob, size_t(dfly2_top_k_) * kDflyBlock * 4);
                dump_raw(lp + "_top_w.f32", sc_.top_w, size_t(dfly2_top_k_) * kDflyBlock * 4);
                dump_raw(lp + "_ymoe_part.bf16", sc_.y_moe_part, size_t(kDflyBlock) * kDim * 2);
            }
            if (cfg_.world_size > 1 && comm_) {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDflyBlock) * kDim, hcclBfloat16, hcclSum);
                dl.shared->run();
                comm_->synchronize();
                if (do_dump) dump_raw("l" + std::to_string(m) + "_ymoe_sum.bf16", sc_.y_moe_sum, size_t(kDflyBlock) * kDim * 2);
            } else {
                dl.shared->run();
            }
            if (do_dump) dump_raw("l" + std::to_string(m) + "_sout.bf16", sc_.s_out, size_t(kDflyBlock) * kDim * 2);
            df.post_moe->run();
            if (do_dump) dump_raw("l" + std::to_string(m) + "_h.bf16", sc_.h, size_t(kDflyBlock) * 4 * kDim * 2);
        }
    }

    // Final norm + precompute hc_in_h + pin L36 KV in SRAM + K_blk[0] + ALL 5 sequential attentive-correction steps!
    // ZERO host syncs between slots 1..5 via hardware-chained rt_.run_chain(...) + 1 single 20-byte PDMA D2H!
    Dsv41DraftResult res;
    res.draft_tokens.resize(kDflyPred);
    if (!dump_this_step) {
        DirectPlan* hc_chain[6] = {
            df.hc_prep[cb].get(),
            df.hc_step[cb][0].get(), df.hc_step[cb][1].get(), df.hc_step[cb][2].get(),
            df.hc_step[cb][3].get(), df.hc_step[cb][4].get(),
        };
        rt_.run_chain(hc_chain);
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.draft_tokens.data(), uint32_t(kDflyPred * 4));
    } else {
        df.hc_prep[cb]->run();
        if (do_dump) {
            dump_raw("draft_h.bf16", sc_.dfly_draft_h, size_t(kDflyBlock) * kDim * 2);
            dump_raw("hc_h.bf16", sc_.dfly_hc_h, size_t(kDflyBlock) * 12096u * 2);
            dump_raw("hc_e_s1.bf16", sc_.dfly_hc_e, size_t(12096u) * 2);
            dump_raw("bg_gate_s0.f32", sc_.dfly_bg_gate, size_t(kNumHeads) * 4);
        }
        for (int s = 0; s < kDflyPred; ++s) {
            df.hc_step[cb][s]->run();
            if (do_dump) {
                const std::string ss = std::to_string(s + 1);
                dump_raw("dm_s" + ss + ".bf16", sc_.dfly_hc_mlp, size_t(kDim) * 2);
                dump_raw("da_s" + ss + ".bf16", sc_.attn_out, size_t(kDim) * 2);
                dump_raw("bg_gate_s" + ss + ".f32", sc_.dfly_bg_gate, size_t(kNumHeads) * 4);
                if (dfly2_fp8_head_) {
                    dump_raw("hc_s" + ss + "_f8.u8", sc_.dfly_h_corr, size_t(kDim));
                } else {
                    dump_raw("hc_s" + ss + ".bf16", sc_.dfly_h_corr, size_t(kDim) * 2);
                }
                if (dump_logits) dump_raw("logits_s" + ss + ".f32", sc_.logits, size_t(kVocab) * 4);
                if (s + 1 < kDflyPred) dump_raw("hc_e_s" + std::to_string(s + 2) + ".bf16", sc_.dfly_hc_e, size_t(12096u) * 2);
            }
        }
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.draft_tokens.data(), uint32_t(kDflyPred * 4));
        if (do_dump) {
            std::ofstream mf(dump_dir + "/meta.json");
            mf << "{\"anchor\":" << anchor_tok
               << ",\"next_pos\":" << next_pos
               << ",\"cb\":" << cb
               << ",\"dump_seq\":" << dump_seq
               << ",\"world_size\":" << cfg_.world_size
               << ",\"compact_cmp\":" << (kv_.compact_cmp ? "true" : "false")
               << ",\"use_hbm_fp8_dense\":" << (use_hbm_fp8_dense_ ? "true" : "false")
               << ",\"use_draft_fp8_moe\":" << (use_draft_fp8_moe_ ? "true" : "false")
               << ",\"use_hbm_fp8_moe\":" << (use_hbm_fp8_moe_ ? "true" : "false")
               << ",\"dfly2_fp8_head\":" << (dfly2_fp8_head_ ? "true" : "false")
               << ",\"dfly2_fp8_cand_head\":true"
               << ",\"dfly2_top_k\":" << dfly2_top_k_
               << ",\"dfly2_topk_head\":" << dfly2_topk_head_
               << ",\"win_rows\":" << win_rows
               << ",\"cmp_rows\":" << cmp_rows
               << ",\"cpp_draft\":[" << res.draft_tokens[0] << "," << res.draft_tokens[1] << ","
               << res.draft_tokens[2] << "," << res.draft_tokens[3] << "," << res.draft_tokens[4] << "]}\n";
        }
    }
    res.draft_ms = now_ms() - t0;
    return res;
}

Dsv41DraftResult Dsv41Engine::dfly2_draft_batch(const int32_t* anchor_toks, const int32_t* next_positions, int B_local) {
    if (B_local <= 0 || B_local > 16)
        throw std::invalid_argument("dsv41: dfly2_draft_batch supports B_local in {1,2,4,8,16}");
    prepare_dspark_dp(B_local);
    int max_p = 0;
    for (int b = 0; b < B_local; ++b) max_p = std::max(max_p, int(next_positions[b]));
    const int cb = (max_p <= 116) ? 0 : ((max_p <= 512) ? 1 : 2);
    ensure_dfly2_dp_ctx(B_local, cb);
    const int bi = dp_bucket_index(B_local);
    auto& bk = dfly2_dp_[bi];
    const double t0 = now_ms();

    const int T_drf = kDflyBlock * B_local;
    const int TG_drf = cfg_.world_size * T_drf;
    int32_t draft_in[Dsv41Engine::kVerifyBatchMax * kDflyBlock];
    int32_t draft_pos[Dsv41Engine::kVerifyBatchMax * kDflyBlock];
    for (int b = 0; b < B_local; ++b) {
        draft_in[b * kDflyBlock] = anchor_toks[b];
        for (int k = 1; k < kDflyBlock; ++k) draft_in[b * kDflyBlock + k] = kMaskTokenId;
        for (int k = 0; k < kDflyBlock; ++k) draft_pos[b * kDflyBlock + k] = next_positions[b] + k;
    }

    DirectRuntime::PdmaH2D h2ds[4] = {
        {draft_in, sc_.tok_ids, uint32_t(T_drf * 4)},
        {draft_pos, sc_.pos_buf, uint32_t(T_drf * 4)},
        {next_positions, sc_.next_pos_buf, uint32_t(B_local * 4)},
        {anchor_toks, sc_.dfly_prev_tok, uint32_t(B_local * 4)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);

    bk.embed->run();

    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    if (use_t2 && bk.use_dyn_moe) {
        DirectDynMmeSet* dset = dspark_dp_[bi].dyn_moe_set.get();
        const int e_loc = kDflyExperts / cfg_.world_size;
        const int e_half = e_loc / 2;
        const uint32_t dyn_m_cap = (TG_drf <= 48) ? 64u : ((TG_drf <= 96) ? 128u : 256u);
        const uint64_t x_stride = uint64_t(dyn_m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(dyn_m_cap) * (2 * kInterDim) * 2ull;
        const uint64_t a_stride = uint64_t(dyn_m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(dyn_m_cap) * kDim * 2ull;
        const MmeTemplate* m13_tiers[6] = {&mme_moe13_fp8_t8_, &mme_moe13_fp8_t16_, &mme_moe13_fp8_t32_, &mme_moe13_fp8_t64_,
                                           &mme_moe13_fp8_t128_, &mme_moe13_fp8_t256_};
        const MmeTemplate* m2_tiers[6]  = {&mme_moe2_fp8_t8_,  &mme_moe2_fp8_t16_,  &mme_moe2_fp8_t32_,  &mme_moe2_fp8_t64_,
                                           &mme_moe2_fp8_t128_, &mme_moe2_fp8_t256_};
        const bool async_gather = (bk.moe_gather != nullptr);
        const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
        std::vector<DirectMmeJob> j13_a, j2_a, j13_b, j2_b;
        j13_a.reserve(size_t(e_loc));
        j2_a.reserve(size_t(e_loc));
        j13_b.reserve(size_t(e_loc));
        j2_b.reserve(size_t(e_loc));
        int32_t cnt_raw[64 * 64];
        int32_t exp_cnts[64];

        for (int m = 0; m < 3; ++m) {
            auto& dl = bk.layers[m];
            const bool is_last = (m == 2);
            const uint64_t seq_ag = rt_.submit_plan_signal_hcl(*bk.layer_pre[m][cb], /*also_fence63=*/true, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
            comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
            const auto ev_ag = comm_->record_long_so();

            DirectPlan& ov_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
            bool overflow = false;
            if (async_gather) {
                rt_.submit_overlap_then_route_rx_gather(ov_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                        *dl.moe_prep, sc_.moe_route_cnt, 64u * 24u * 4u, *bk.moe_gather);
                rt_.wait_host_credits(1);
                const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                for (int e = 0; e < e_loc; ++e) exp_cnts[e] = 0;
                for (int p = 0; p < 24; ++p) {
                    const int32_t* row = rcnt + p * 64;
                    for (int e = 0; e < e_loc; ++e) exp_cnts[e] += row[e];
                }
                for (int e = 0; e < e_loc; ++e) {
                    if (exp_cnts[e] > int(dyn_m_cap)) {
                        overflow = true;
                        exp_cnts[e] = int(dyn_m_cap);
                    }
                }
            } else {
                rt_.submit_overlap_then_join_hcl(ov_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                 *dl.moe_prep, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                rt_.wait_host_credits(1);
                rt_.pdma_d2h_sync(sc_.moe_exp_cnt, cnt_raw, uint32_t(e_loc * 64 * 4));
                for (int e = 0; e < e_loc; ++e) {
                    exp_cnts[e] = cnt_raw[e * 64];
                    if (cnt_raw[e * 64 + 1] > int(dyn_m_cap)) overflow = true;
                }
            }

            DirectPlan* exec_pl = nullptr;
            DirectDynMmeSet* upload_dset = nullptr;
            if (overflow && dl.moe_glob) {
                exec_pl = dl.moe_glob.get();
            } else {
                j13_a.clear(); j2_a.clear();
                j13_b.clear(); j2_b.clear();
                for (int ti = 0; ti < 6; ++ti) {
                    const int lo = (ti == 0) ? 1 : ((ti == 1) ? 9 : ((ti == 2) ? 17 : ((ti == 3) ? 33 : ((ti == 4) ? 65 : 129))));
                    const int hi = (ti == 0) ? 8 : ((ti == 1) ? 16 : ((ti == 2) ? 32 : ((ti == 3) ? 64 : ((ti == 4) ? 128 : 256))));
                    for (int e = 0; e < e_loc; ++e) {
                        const int c = exp_cnts[e];
                        if (c < lo || c > hi) continue;
                        DirectMmeJob jm13{m13_tiers[ti],
                                          sc_.moe_x_exp + uint64_t(e) * x_stride,
                                          fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                                          sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                        DirectMmeJob jm2{m2_tiers[ti],
                                         sc_.moe_act_exp + uint64_t(e) * a_stride,
                                         fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                                         sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                        if (e < e_half) {
                            j13_a.push_back(jm13);
                            j2_a.push_back(jm2);
                        } else {
                            j13_b.push_back(jm13);
                            j2_b.push_back(jm2);
                        }
                    }
                }
                dset->reset();
                if (bk.dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                    const uint32_t c13_a = dset->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c13_b = dset->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                    const uint32_t c2_a  = dset->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                    const uint32_t c2_b  = dset->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                    if (!async_gather) dset->upload();
                    bk.dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                    bk.dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                    bk.dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                    exec_pl = bk.dyn_moe_exec_pipe.get();
                } else {
                    std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                    std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                    if (j13_all.empty()) {
                        j13_all.push_back({&mme_moe13_fp8_t8_, sc_.moe_x_exp, fp8_mtp_w13_addr_[m], sc_.moe_y_w13, 0});
                        j2_all.push_back({&mme_moe2_fp8_t8_, sc_.moe_act_exp, fp8_mtp_w2_addr_[m], sc_.moe_y_w2, 0});
                    }
                    const uint32_t sw_tpcs = std::min<uint32_t>(24u, 3u * uint32_t(e_loc));
                    const uint32_t c13 = dset->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = dset->set_stage(1u, j2_all,  /*has_wait=*/true, sw_tpcs, 3u, rt_.sob_base() + 2u);
                    if (!async_gather) dset->upload();
                    bk.dyn_moe_exec->set_dyn_wait(0, c13);
                    bk.dyn_moe_exec->set_dyn_wait(1, c2);
                    exec_pl = bk.dyn_moe_exec.get();
                }
                upload_dset = dset;
            }

            const bool has_sh_dn = (dl.shared_dn != nullptr);
            const uint64_t seq_rs = async_gather
                                        ? rt_.submit_dyn_upload_join_gather_signal_hcl(
                                              upload_dset, gather_credits, *exec_pl,
                                              /*also_fence63=*/has_sh_dn, /*also_host=*/false)
                                        : rt_.submit_plan_signal_hcl(*exec_pl, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
            comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
            const auto ev_rs = comm_->record_long_so();

            if (has_sh_dn) {
                rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            } else {
                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            }
            if (is_last) rt_.wait_host_credits(1);
        }
    } else if (use_t2) {
        for (int m = 0; m < 3; ++m) {
            auto& dl = bk.layers[m];
            const bool is_last = (m == 2);
            const uint64_t seq_ag = rt_.submit_plan_signal_hcl(*bk.layer_pre[m][cb], /*also_fence63=*/true, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
            comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
            const auto ev_ag = comm_->record_long_so();

            uint64_t seq_rs = 0;
            if (dl.shared_up && dl.shared_dn) {
                rt_.submit_overlap_then_join_hcl(*dl.shared_up, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                 *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/true);

                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                const auto ev_rs = comm_->record_long_so();

                rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            } else {
                rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                 *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/false);

                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                const auto ev_rs = comm_->record_long_so();

                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            }
        }
        rt_.wait_host_credits(1);
    } else {
        for (int m = 0; m < 3; ++m) {
            auto& dl = bk.layers[m];
            bk.layer_pre[m][cb]->run();
            if (cfg_.world_size > 1 && comm_) {
                comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
                if (dl.shared) dl.shared->run();
                else { dl.shared_up->run(); dl.shared_dn->run(); }
                comm_->synchronize();
                dl.moe_glob->run();
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                comm_->synchronize();
            } else {
                if (dl.shared) dl.shared->run();
                else { dl.shared_up->run(); dl.shared_dn->run(); }
                dl.moe_glob->run();
            }
            bk.post_moe->run();
        }
    }

    // Final norm + precompute hc_in_h + pin L36 KV in SRAM + K_blk[0] + ALL 5 batched attentive-correction steps!
    // 100% local per card, ZERO HCCL, ZERO host syncs between slots 1..5 -> 1 single <=160-byte PDMA D2H!
    DirectPlan* hc_chain[6] = {
        bk.hc_prep[cb].get(),
        bk.hc_step[cb][0].get(), bk.hc_step[cb][1].get(), bk.hc_step[cb][2].get(),
        bk.hc_step[cb][3].get(), bk.hc_step[cb][4].get(),
    };
    rt_.run_chain(hc_chain);

    Dsv41DraftResult res;
    res.draft_tokens.resize(size_t(B_local) * kDflyPred);
    rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.draft_tokens.data(), uint32_t(res.draft_tokens.size() * 4));
    res.draft_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::profile_dfly2_breakdown() {
    if (!dfly2_enabled_ || cfg_.rank != 0) return;
    auto bench_pl = [&](DirectPlan& pl, int iters = 10) -> double {
        pl.run();
        const double t0 = now_ms();
        for (int i = 0; i < iters; ++i) pl.run();
        return (now_ms() - t0) * 1000.0 / double(iters);
    };

    std::printf("\n=== DFly2-B6 Per-Phase Microsecond Breakdown (rank 0, top_k=%d, fp8_head=%d, topk_head=%d, device-only, zero HCL) ===\n",
                dfly2_top_k_, dfly2_fp8_head_ ? 1 : 0, dfly2_topk_head_);
    prepare_dspark_c1();
    for (int cb : {0, 1}) {
        const int base_pos = (cb == 0) ? 32 : 256;
        ensure_dfly2_c1_ctx(cb);
        int32_t pos6[6];
        for (int k = 0; k < 6; ++k) pos6[k] = base_pos + k;
        int32_t npos = base_pos;
        rt_.pdma_h2d_sync(pos6, sc_.pos_buf, sizeof(pos6));
        rt_.pdma_h2d_sync(&npos, sc_.next_pos_buf, 4);
        auto& df = dfly2_c1_;
        DirectPlan* ch[6] = {df.hc_prep[cb].get(), df.hc_step[cb][0].get(), df.hc_step[cb][1].get(),
                             df.hc_step[cb][2].get(), df.hc_step[cb][3].get(), df.hc_step[cb][4].get()};
        rt_.run_chain(ch);
        double hc_all = 0;
        for (int i = 0; i < 6; ++i) hc_all += rt_.run_chain(ch);
        hc_all /= 6.0;
        std::printf("  [C1 DFly2 pos=%3d cb=%d] emb=%4.0f | L0=%4.0f sh=%3.0f post=%3.0f | hc_prep=%4.0f s1=%4.0f s2=%4.0f (chain=%4.0f) | commit=%3.0f us\n",
                    base_pos, cb,
                    bench_pl(*df.embed), bench_pl(*df.layer_pre[0][cb]),
                    bench_pl(*df.layers[0].shared), bench_pl(*df.post_moe),
                    bench_pl(*df.hc_prep[cb]), bench_pl(*df.hc_step[cb][0]), bench_pl(*df.hc_step[cb][1]),
                    hc_all, bench_pl(*dspark_c1_.commit_plan));
    }
    for (int B : {1, 2, 4, 8}) {
        if (B > cfg_.max_slots) continue;
        prepare_dspark_dp(B);
        const int cb = 1;
        const int base_pos = 256;
        ensure_dfly2_dp_ctx(B, cb);
        auto& bk = dfly2_dp_[dp_bucket_index(B)];
        const int TD = kDflyBlock * B;
        std::vector<int32_t> posv(size_t(TD), 0);
        for (int b = 0; b < B; ++b)
            for (int k = 0; k < kDflyBlock; ++k) posv[size_t(b * kDflyBlock + k)] = base_pos + k;
        std::vector<int32_t> nposv(size_t(B), base_pos);
        rt_.pdma_h2d_sync(posv.data(), sc_.pos_buf, uint32_t(TD * 4));
        rt_.pdma_h2d_sync(nposv.data(), sc_.next_pos_buf, uint32_t(B * 4));
        DirectPlan* ch[6] = {bk.hc_prep[cb].get(), bk.hc_step[cb][0].get(), bk.hc_step[cb][1].get(),
                             bk.hc_step[cb][2].get(), bk.hc_step[cb][3].get(), bk.hc_step[cb][4].get()};
        rt_.run_chain(ch);
        double hc_all = 0;
        for (int i = 0; i < 6; ++i) hc_all += rt_.run_chain(ch);
        hc_all /= 6.0;
        const double t_sh = bk.layers[0].shared
                                ? bench_pl(*bk.layers[0].shared, 6)
                                : (bench_pl(*bk.layers[0].shared_up, 6) + bench_pl(*bk.layers[0].shared_dn, 6));
        const double t_moe = bk.layers[0].moe_glob ? bench_pl(*bk.layers[0].moe_glob, 6)
                                                   : bench_pl(*bk.layers[0].moe_prep, 6);
        std::printf("  [C%-2d B=%d TD=%2d pos=%3d] emb=%4.0f | L0=%4.0f sh=%3.0f %s=%4.0f post=%3.0f | hc_prep=%4.0f s1=%4.0f s2=%4.0f (chain=%4.0f) | commit=%3.0f us\n",
                    cfg_.world_size * B, B, TD, base_pos,
                    bench_pl(*bk.embed, 6), bench_pl(*bk.layer_pre[0][cb], 6),
                    t_sh, bk.layers[0].moe_glob ? "moe" : "prep", t_moe,
                    bench_pl(*bk.post_moe, 6), bench_pl(*bk.hc_prep[cb], 6),
                    bench_pl(*bk.hc_step[cb][0], 6), bench_pl(*bk.hc_step[cb][1], 6),
                    hc_all, bench_pl(*dspark_dp_[dp_bucket_index(B)].commit_plan, 6));
    }
}

}  // namespace g2m
