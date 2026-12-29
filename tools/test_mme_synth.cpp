// L0 CPU + L1 Silicon validation for the ICD-V2-1 native MME descriptor synthesizer
// (MmeTemplate::synthesize / select_geometry / count_activations).
//
//   ./test_mme_synth                              # L0 CPU structural matrix (zero card access)
//   ./test_mme_synth --silicon [--module N]       # L1 silicon numerical correctness
//   ./test_mme_synth --p02-silicon [--module N]   # L2 draft FP8 lm_head silicon parity (12 templates)
//   ./test_mme_synth --silicon --compare-dir DIR  # L1 + dump-loaded vs synthesized perf table
//
// SPDX-License-Identifier: Apache-2.0
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

// Wave M5-P0.1 template tables (g2m::m5_detail) are header-only in src/, so no extra
// link dependency is needed; test_mme_synth only puts include/ + third_party/ on its
// include path, hence the source-relative include.
#include "../src/mistral5_mme_synth.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef G2M_SOURCE_DIR
#define G2M_SOURCE_DIR "."
#endif

namespace {

using g2m::DType;
using g2m::GemmParams;
using g2m::MmeGeometry;
using g2m::MmeTemplate;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
        std::fflush(stderr);
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

DType dtype_from_tag(const std::string& t) {
    if (t == "BF16") return DType::BF16;
    if (t == "F16") return DType::F16;
    if (t == "F32") return DType::F32;
    if (t == "F8") return DType::F8;
    if (t == "F8_152") return DType::F8_152;
    throw std::invalid_argument("unknown dtype tag: " + t);
}

const char* dtype_tag(DType d) {
    switch (d) {
        case DType::BF16:   return "BF16";
        case DType::F16:    return "F16";
        case DType::F32:    return "F32";
        case DType::F8:     return "F8";
        case DType::F8_152: return "F8_152";
        default:            return "?";
    }
}

GemmParams make_params(uint32_t M, uint32_t K, uint32_t N, DType in, DType out,
                       bool tb, const std::string& name) {
    GemmParams p;
    p.M = M;
    p.K = K;
    p.N = N;
    p.dtype_in = in;
    p.dtype_out = out;
    p.trans_b = tb;
    p.name = name;
    if (in == DType::F8) {
        p.fp8_bias_a = 7;
        p.fp8_bias_b = 7;
    }
    if (in == DType::F8_152) {
        p.fp8_bias_a = 15;
        p.fp8_bias_b = 15;
    }
    return p;
}

// ---------------------------------------------------------------------------
// L0 CPU structural invariants
// ---------------------------------------------------------------------------

void run_structural_case(const GemmParams& p, bool expect_throw = false) {
    const std::string tag = p.name.empty() ? "<unnamed>" : p.name;
    if (expect_throw) {
        bool threw = false;
        try {
            (void)MmeTemplate::synthesize(p);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "L0 " + tag + ": expected synthesize() to throw");
        return;
    }

    const MmeTemplate t = MmeTemplate::synthesize(p);
    check(!t.descs.empty(), "L0 " + tag + ": descs non-empty");

    uint32_t sigs = 0;
    bool engines_ok = true;
    std::vector<uint32_t> acts;
    for (const auto& d : t.descs) {
        if (d.signals()) ++sigs;
        if ((d.off_a & 127ull) || (d.off_b & 127ull) ||
            (d.off_c0 & 127ull) || (d.off_c1 & 127ull)) {
            check(false, "L0 " + tag + ": 128B-aligned off_* violated");
        }
        bool first8_zero = true;
        for (size_t i = 0; i < 8; ++i) {
            if (d.words[i] != 0u) first8_zero = false;
        }
        if (!first8_zero) check(false, "L0 " + tag + ": words[0..7] must be 0 (base_addr)");
        if (std::find(acts.begin(), acts.end(), d.act) == acts.end()) acts.push_back(d.act);
        if (p.single_engine0 && d.engine != 0u) engines_ok = false;
    }
    check(sigs == t.signal_count, "L0 " + tag + ": signal_count matches sum(d.signals())");
    check(t.signal_count > 0u, "L0 " + tag + ": signal_count > 0");
    check(acts.size() == MmeTemplate::count_activations(p),
          "L0 " + tag + ": count_activations matches unique act count");
    if (p.single_engine0) {
        check(engines_ok && t.engine_mask == 1u,
              "L0 " + tag + ": single_engine0 => engine_mask==1 && all engine==0");
    }
}

// ---------------------------------------------------------------------------
// L0 CPU: Wave M5-P0.1 native macro-chunk prefill + Rolling-SRAM MoE big tiles
// ---------------------------------------------------------------------------
// Host-only (zero card access): exercises g2m::m5_detail::synthesize_m5_text_mme_templates()
// and validates the 111 templates Wave M5-P0.1 appends on top of the 432 baseline ones.
void run_l0_m5_p01_templates() {
    std::unordered_map<std::string, MmeTemplate> mme;
    g2m::m5_detail::synthesize_m5_text_mme_templates(mme);

    // 432 baseline (420 manifest + 12 Wave V2.1b) + 111 Wave M5-P0.1 + 12 Wave M5-P0.2
    // + 5 Wave Y3 = 560.
    check(mme.size() == 560u,
          "L0 P0-1: 560 Mistral 5 text MME templates synthesized (got " +
              std::to_string(mme.size()) + ")");

    // Enumerate the 111 Wave M5-P0.1 names: 15 unsharded + 72 sharded + 24 SRAM MoE tiles.
    const std::array<uint32_t, 3> prefill_ts = {512u, 2048u, 4096u};
    const std::array<uint32_t, 3> tps = {1u, 2u, 4u};
    const std::array<uint32_t, 4> sram_ms = {96u, 128u, 192u, 256u};
    std::vector<std::string> p01_names;
    p01_names.reserve(111u);
    for (uint32_t T : prefill_ts) {
        const std::string pfx = "m5_t" + std::to_string(T) + "_";
        for (const char* sfx : {"gdp_db", "idx_wkw", "moe_gate", "moe_down", "moe_up"}) {
            p01_names.push_back(pfx + sfx);
        }
    }
    for (uint32_t tp : tps) {
        for (uint32_t T : prefill_ts) {
            const std::string pfx =
                (tp == 1u) ? ("m5_t" + std::to_string(T) + "_")
                           : ("m5_tp" + std::to_string(tp) + "_t" + std::to_string(T) + "_");
            for (const char* sfx : {"gdp_qkvg_f8", "gdp_wo", "mqa_qkv", "mqa_wo",
                                    "dense_w1_f8", "dense_w2", "sh_w1_f8", "sh_w2"}) {
                p01_names.push_back(pfx + sfx);
            }
        }
    }
    for (uint32_t tp : tps) {
        for (uint32_t m : sram_ms) {
            const std::string pfx = "m5_tp" + std::to_string(tp) + "_moe_sram_";
            p01_names.push_back(pfx + "w1_m" + std::to_string(m));
            p01_names.push_back(pfx + "w2_m" + std::to_string(m));
        }
    }
    check(p01_names.size() == 111u, "L0 P0-1: enumerated 111 Wave M5-P0.1 template names");

    // Every Wave M5-P0.1 template must satisfy the ICD-V2-1 descriptor invariants.
    for (const std::string& name : p01_names) {
        const auto it = mme.find(name);
        check(it != mme.end(), "L0 P0-1 " + name + ": template present");
        if (it == mme.end()) continue;
        const MmeTemplate& t = it->second;
        check(!t.descs.empty(), "L0 P0-1 " + name + ": descs non-empty");
        check(t.signal_count > 0u, "L0 P0-1 " + name + ": signal_count > 0");
        check(t.engine_mask != 0u, "L0 P0-1 " + name + ": engine_mask != 0");
        bool align_ok = true;
        for (const auto& d : t.descs) {
            if ((d.off_a & 127ull) || (d.off_b & 127ull) ||
                (d.off_c0 & 127ull) || (d.off_c1 & 127ull)) {
                align_ok = false;
            }
        }
        check(align_ok, "L0 P0-1 " + name + ": 128B-aligned off_a/off_b/off_c0/off_c1");
    }

    // Explicit spot-checks across the (T, TP) prefill grid and the big SRAM MoE tiles.
    for (const char* name : {"m5_t4096_idx_wkw", "m5_t4096_dense_w2", "m5_t2048_moe_gate",
                             "m5_t512_gdp_db", "m5_tp1_moe_sram_w1_m256",
                             "m5_tp1_moe_sram_w2_m192", "m5_tp4_t4096_gdp_qkvg_f8",
                             "m5_tp2_t2048_mqa_qkv", "m5_tp2_t512_dense_w2"}) {
        check(mme.find(name) != mme.end(), std::string("L0 P0-1 spot-check present: ") + name);
    }

    // Zero-loss FP8 policy: ONLY gdp_qkvg_f8 / dense_w1_f8 / sh_w1_f8 may carry FP8;
    // no other Wave M5-P0.1 projection may be named or emitted as an FP8 variant
    // (gdp_wo / mqa_qkv / mqa_wo / dense_w2 / sh_w2 / moe_down / moe_up / lm_head stay BF16).
    for (const std::string& name : p01_names) {
        const bool fp8_allowed = name.find("gdp_qkvg_f8") != std::string::npos ||
                                 name.find("dense_w1_f8") != std::string::npos ||
                                 name.find("sh_w1_f8") != std::string::npos;
        if (!fp8_allowed) {
            check(name.find("_f8") == std::string::npos &&
                      name.find("fp8") == std::string::npos,
                  "L0 P0-1 " + name + ": non-FP8 projection (zero-loss policy)");
        }
    }

    // Table rows must be byte-identical to a direct synthesize() of the same shape.
    struct RowCheck {
        const char* name;
        uint32_t M, K, N;
        DType in, out;
        bool tb;
    };
    const std::array<RowCheck, 6> rows = {{
        {"m5_t4096_idx_wkw",        4096, 3072, 132,  DType::BF16, DType::BF16, true},
        {"m5_t512_gdp_db",           512, 3072, 128,  DType::BF16, DType::BF16, true},
        {"m5_t2048_moe_gate",       2048, 3072, 512,  DType::BF16, DType::F32,  true},
        {"m5_tp2_t512_dense_w2",     512, 6144, 3072, DType::BF16, DType::BF16, true},
        {"m5_tp4_t4096_gdp_qkvg_f8", 4096, 3072, 4608, DType::F8,  DType::BF16, true},
        {"m5_tp1_moe_sram_w1_m256",   256, 768,  4096, DType::BF16, DType::BF16, false},
    }};
    for (const auto& r : rows) {
        const auto it = mme.find(r.name);
        if (it == mme.end()) {
            check(false, std::string("L0 P0-1 row check, missing template: ") + r.name);
            continue;
        }
        const GemmParams gp = make_params(r.M, r.K, r.N, r.in, r.out, r.tb, r.name);
        const MmeTemplate direct = MmeTemplate::synthesize(gp);
        const bool same = it->second.descs.size() == direct.descs.size() &&
                          it->second.signal_count == direct.signal_count &&
                          it->second.engine_mask == direct.engine_mask;
        check(same, std::string("L0 P0-1 ") + r.name +
                        ": table row matches direct synthesize() of the same (M, K, N, dtype)");
    }
}

// ---------------------------------------------------------------------------
// L0 CPU: Wave M5-P0.2 draft FP8 lm_head templates (12)
// ---------------------------------------------------------------------------
// Host-only (zero card access): validates the 12 native FP8->F32 lm_head templates that
// g2m::m5_detail::synthesize_m5_p02_draft_lmhead_templates() appends (K=3072, trans_b=true).
void run_l0_m5_p02_templates() {
    std::unordered_map<std::string, MmeTemplate> p02;
    g2m::m5_detail::synthesize_m5_p02_draft_lmhead_templates(p02);
    check(p02.size() == 12u,
          "L0 P0-2: 12 draft FP8 lm_head templates synthesized (got " +
              std::to_string(p02.size()) + ")");

    // Idempotent: a second call must neither duplicate nor clobber existing entries.
    g2m::m5_detail::synthesize_m5_p02_draft_lmhead_templates(p02);
    check(p02.size() == 12u, "L0 P0-2: re-synthesis is idempotent (still 12)");

    struct P02Row {
        const char* name;
        uint32_t M, K, N;
    };
    const std::array<P02Row, 12> rows = {{
        {"m5_t1_lmhead_h_f8",     1, 3072, 131072},
        {"m5_t2_lmhead_h_f8",     2, 3072, 131072},
        {"m5_t4_lmhead_h_f8",     4, 3072, 131072},
        {"m5_t8_lmhead_h_f8",     8, 3072, 131072},
        {"m5_tp2_t1_lmhead_f8",   1, 3072, 131072},
        {"m5_tp2_t2_lmhead_f8",   2, 3072, 131072},
        {"m5_tp2_t4_lmhead_f8",   4, 3072, 131072},
        {"m5_tp2_t8_lmhead_f8",   8, 3072, 131072},
        {"m5_tp4_t1_lmhead_f8",   1, 3072,  65536},
        {"m5_tp4_t2_lmhead_f8",   2, 3072,  65536},
        {"m5_tp4_t4_lmhead_f8",   4, 3072,  65536},
        {"m5_tp4_t8_lmhead_f8",   8, 3072,  65536},
    }};

    for (const auto& r : rows) {
        const auto it = p02.find(r.name);
        check(it != p02.end(), std::string("L0 P0-2 ") + r.name + ": template present");
        if (it == p02.end()) continue;
        const MmeTemplate& t = it->second;
        check(!t.descs.empty(), std::string("L0 P0-2 ") + r.name + ": descs non-empty");
        check(t.signal_count > 0u, std::string("L0 P0-2 ") + r.name + ": signal_count > 0");
        check(t.engine_mask != 0u, std::string("L0 P0-2 ") + r.name + ": engine_mask != 0");
        bool align_ok = true;
        for (const auto& d : t.descs) {
            if ((d.off_a & 127ull) || (d.off_b & 127ull) ||
                (d.off_c0 & 127ull) || (d.off_c1 & 127ull)) {
                align_ok = false;
            }
        }
        check(align_ok, std::string("L0 P0-2 ") + r.name + ": 128B-aligned off_a/off_b/off_c0/off_c1");

        // Table entry must be byte-identical to a direct synthesize() of the same FP8->F32 shape.
        const GemmParams gp = make_params(r.M, r.K, r.N, DType::F8, DType::F32, true, r.name);
        const MmeTemplate direct = MmeTemplate::synthesize(gp);
        const bool same = t.descs.size() == direct.descs.size() &&
                          t.signal_count == direct.signal_count &&
                          t.engine_mask == direct.engine_mask;
        check(same, std::string("L0 P0-2 ") + r.name +
                        ": table row matches direct synthesize() of the same (M, K, N, F8->F32)");
    }

    // The combined 560-template text table must contain all 12 P0.2 names without clobbering
    // any pre-existing entry (560 = 432 baseline + 111 P0.1 + 12 P0.2 + 5 Y3).
    std::unordered_map<std::string, MmeTemplate> all;
    g2m::m5_detail::synthesize_m5_text_mme_templates(all);
    check(all.size() == 560u,
          "L0 P0-2: synthesize_m5_text_mme_templates() emits 560 templates (got " +
              std::to_string(all.size()) + ")");
    bool all_present = true;
    for (const auto& r : rows) {
        if (all.find(r.name) == all.end()) all_present = false;
    }
    check(all_present, "L0 P0-2: all 12 P0.2 lmhead_f8 names present in the 560-template table");
}

// ---------------------------------------------------------------------------
// L0 CPU: Wave Y3 Commit 1 fused MoE gate+down templates (5)
// ---------------------------------------------------------------------------
// Host-only (zero card access): validates the 5 native BF16->F32 fused gate+down templates
// that g2m::m5_detail::synthesize_m5_y3_gate_down_templates() appends
// (M in {1, 2, 4, 8, 32}, K=3072, N=1280, trans_b=true, batch=1).
void run_l0_m5_y3_templates() {
    std::unordered_map<std::string, MmeTemplate> y3;
    g2m::m5_detail::synthesize_m5_y3_gate_down_templates(y3);
    check(y3.size() == 5u,
          "L0 Y3: 5 fused gate+down templates synthesized (got " +
              std::to_string(y3.size()) + ")");

    // Idempotent: a second call must neither duplicate nor clobber existing entries.
    g2m::m5_detail::synthesize_m5_y3_gate_down_templates(y3);
    check(y3.size() == 5u, "L0 Y3: re-synthesis is idempotent (still 5)");

    struct Y3Row {
        const char* name;
        uint32_t M, K, N;
    };
    const std::array<Y3Row, 5> rows = {{
        {"m5_t1_moe_gate_down",   1, 3072, 1280},
        {"m5_t2_moe_gate_down",   2, 3072, 1280},
        {"m5_t4_moe_gate_down",   4, 3072, 1280},
        {"m5_t8_moe_gate_down",   8, 3072, 1280},
        {"m5_t32_moe_gate_down", 32, 3072, 1280},
    }};

    for (const auto& r : rows) {
        const auto it = y3.find(r.name);
        check(it != y3.end(), std::string("L0 Y3 ") + r.name + ": template present");
        if (it == y3.end()) continue;
        const MmeTemplate& t = it->second;
        check(!t.descs.empty(), std::string("L0 Y3 ") + r.name + ": descs non-empty");
        check(t.signal_count > 0u, std::string("L0 Y3 ") + r.name + ": signal_count > 0");
        check(t.engine_mask != 0u, std::string("L0 Y3 ") + r.name + ": engine_mask != 0");
        bool align_ok = true;
        for (const auto& d : t.descs) {
            if ((d.off_a & 127ull) || (d.off_b & 127ull) ||
                (d.off_c0 & 127ull) || (d.off_c1 & 127ull)) {
                align_ok = false;
            }
        }
        check(align_ok, std::string("L0 Y3 ") + r.name + ": 128B-aligned off_a/off_b/off_c0/off_c1");

        // Table entry must be byte-identical to a direct synthesize() of the same BF16->F32 shape.
        const GemmParams gp = make_params(r.M, r.K, r.N, DType::BF16, DType::F32, true, r.name);
        const MmeTemplate direct = MmeTemplate::synthesize(gp);
        const bool same = t.descs.size() == direct.descs.size() &&
                          t.signal_count == direct.signal_count &&
                          t.engine_mask == direct.engine_mask;
        check(same, std::string("L0 Y3 ") + r.name +
                        ": table row matches direct synthesize() of the same (M, K, N, BF16->F32)");
    }

    // The combined 560-template text table must contain all 5 Wave Y3 names as well.
    std::unordered_map<std::string, MmeTemplate> all;
    g2m::m5_detail::synthesize_m5_text_mme_templates(all);
    check(all.size() == 560u,
          "L0 Y3: synthesize_m5_text_mme_templates() emits 560 templates (got " +
              std::to_string(all.size()) + ")");
    bool all_present = true;
    for (const auto& r : rows) {
        if (all.find(r.name) == all.end()) all_present = false;
    }
    check(all_present,
          "L0 Y3: all 5 m5_t{1,2,4,8,32}_moe_gate_down names present in the 560-template table");
}

int run_l0_cpu() {
    const std::vector<DType> ins = {DType::BF16, DType::F16, DType::F8, DType::F8_152};
    const std::vector<std::pair<DType, DType>> dt_pairs = {
        {DType::BF16, DType::BF16}, {DType::BF16, DType::F32},
        {DType::F16, DType::F16},   {DType::F16, DType::F32},
        {DType::F8, DType::BF16},   {DType::F8, DType::F8},
        {DType::F8_152, DType::BF16}, {DType::F8_152, DType::F32},
    };

    // 1. Dtype sweep x trans_a/trans_b.
    for (const auto& [in, out] : dt_pairs) {
        for (bool ta : {false, true}) {
            for (bool tb : {false, true}) {
                GemmParams p = make_params(128, 256, 512, in, out, tb,
                                           std::string("dt_") + dtype_tag(in) + "_" +
                                               dtype_tag(out) + "_ta" + (ta ? "1" : "0") +
                                               "_tb" + (tb ? "1" : "0"));
                p.trans_a = ta;
                run_structural_case(p);
            }
        }
    }

    // 2. FP8 bias sweep.
    for (uint8_t bias : {3, 7, 11, 15}) {
        GemmParams p = make_params(64, 128, 256, DType::F8, DType::BF16, true,
                                   "bias_" + std::to_string(bias));
        p.fp8_bias_a = bias;
        p.fp8_bias_b = bias;
        p.fp8_bias_out = bias;
        run_structural_case(p);
    }

    // 3. Batch sweep.
    for (uint32_t b : {1u, 6u, 12u, 24u, 48u, 256u, 384u, 768u}) {
        GemmParams p = make_params(48, 128, 64, DType::BF16, DType::F32, true,
                                   "batch_" + std::to_string(b));
        p.batch = b;
        run_structural_case(p);
    }

    // 4. accumulate=true (BF16/F16/F32/F8_152 OK; F8 must throw).
    for (DType out : {DType::BF16, DType::F16, DType::F32, DType::F8_152}) {
        GemmParams p = make_params(32, 128, 128, DType::BF16, out, true,
                                   std::string("accum_") + dtype_tag(out));
        p.accumulate = true;
        run_structural_case(p);
    }
    {
        GemmParams p = make_params(32, 128, 128, DType::F8, DType::F8, true, "accum_f8_throws");
        p.accumulate = true;
        run_structural_case(p, /*expect_throw=*/true);
    }

    // 5. Strided ldc > N.
    {
        GemmParams p = make_params(128, 128, 1024, DType::BF16, DType::BF16, true, "strided_ldc");
        p.ldc = 8192;
        run_structural_case(p);
    }

    // 6. Explicit geometries.
    for (MmeGeometry g : {MmeGeometry::G_4w1h, MmeGeometry::G_2w2h,
                          MmeGeometry::G_1w4h, MmeGeometry::Auto}) {
        GemmParams p = make_params(512, 128, 128, DType::BF16, DType::BF16, true,
                                   std::string("geo_") + g2m::mme_geometry_name(g));
        p.geometry = g;
        run_structural_case(p);
    }

    // 7. single_engine0.
    {
        GemmParams p = make_params(128, 128, 256, DType::BF16, DType::BF16, true, "single_engine0");
        p.single_engine0 = true;
        run_structural_case(p);
    }

    // 8. Backward compat: with_outer_loop & with_cout_row_stride_mult.
    {
        GemmParams p = make_params(128, 128, 512, DType::BF16, DType::BF16, true, "outer_loop_base");
        p.geometry = MmeGeometry::G_4w1h;
        p.single_engine0 = true;
        const MmeTemplate base = MmeTemplate::synthesize(p);
        check(base.can_outer_loop(), "L0 outer_loop: base template can_outer_loop()");
        const MmeTemplate ol = base.with_outer_loop(8, 128 * 128, 512 * 128, 128 * 512, true);
        check(!ol.descs.empty(), "L0 outer_loop: with_outer_loop non-empty");
        const MmeTemplate rs = base.with_cout_row_stride_mult(2);
        check(!rs.descs.empty(), "L0 cout_row_stride_mult: non-empty");
    }

    // 8b. Wave V2.1b batched MQA + strided Vision structural checks.
    {
        struct V21bSpec {
            const char* name;
            uint32_t B, M, K, N;
            DType out;
            bool tb;
            int64_t sa, sb, sc;
        };
        const std::array<V21bSpec, 10> v21b_specs = {{
            {"m5_tp4_d8_mqa_qk_2048",  8,   4,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_tp4_d8_mqa_pv_2048",  8,   4, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_d8_mqa_qk_2048",      8,  16,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_d8_mqa_pv_2048",      8,  16, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_tp4_d4_mqa_qk_2048",  4,   4,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_tp4_d4_mqa_pv_2048",  4,   4, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_vis_qk_b8_128_128",   8, 128,  128,  128, DType::F32,  true,   524288, 524288,   16384},
            {"m5_vis_pv_b8_128_128",   8, 128,  128,  128, DType::BF16, false,   16384, 524288,  524288},
            {"m5_vis_qk_b8_256_4096",  8, 256,  128, 4096, DType::F32,  true,   524288, 524288, 1048576},
            {"m5_vis_pv_b8_256_4096",  8, 256, 4096,  128, DType::BF16, false, 1048576, 524288,  524288},
        }};
        for (const auto& s : v21b_specs) {
            GemmParams p = make_params(s.M, s.K, s.N, DType::BF16, s.out, s.tb, s.name);
            p.batch = s.B;
            p.stride_a = s.sa;
            p.stride_b = s.sb;
            p.stride_c = s.sc;
            run_structural_case(p);
        }
    }

    // 8c. Track S O4/S4 row-interleaved V4A/V4B/V4C structural checks + negative guards.
    {
        for (uint32_t G : {2u, 8u}) {
            for (uint32_t M : {1u, 16u, 128u, 256u, 512u, 1024u, 4096u}) {
                for (const auto& [di, dout] : std::array<std::pair<DType, DType>, 3>{{
                         {DType::BF16, DType::BF16},
                         {DType::F8, DType::BF16},
                         {DType::F8, DType::F8},
                     }}) {
                    auto mk_woa = [&](const char* v, uint32_t lda, int64_t sa, uint32_t batch, int64_t sc) {
                        GemmParams p{};
                        p.M = M;
                        p.K = 4096u;
                        p.N = 1024u;
                        p.dtype_in = di;
                        p.dtype_out = dout;
                        p.trans_a = false;
                        p.trans_b = false;
                        p.batch = batch;
                        p.lda = lda;
                        p.stride_a = sa;
                        p.stride_b = (batch > 1u) ? (4096ll * 1024ll) : -1ll;
                        p.ldc = G * 1024u;
                        p.stride_c = sc;
                        if (di == DType::F8) {
                            p.fp8_bias_a = 7;
                            p.fp8_bias_b = 11;
                        }
                        p.fp8_bias_out = (dout == DType::F8) ? 7 : 0;
                        p.name = std::string("s4_") + v + "_G" + std::to_string(G) + "_M" +
                                 std::to_string(M) + "_" + dtype_tag(di) + "_" + dtype_tag(dout);
                        return p;
                    };
                    run_structural_case(mk_woa("V4A", 0u, -1ll, G, 1024ll));
                    run_structural_case(mk_woa("V4B", G * 4096u, 4096ll, G, 1024ll));
                    run_structural_case(mk_woa("V4C", 0u, -1ll, 1u, -1ll));
                }
            }
        }
        // Negative guards: overlapping output batches, zero stride_c, ldc < N.
        {
            GemmParams p = make_params(6, 4096, 1024, DType::BF16, DType::BF16, false, "neg_overlap_ldc4096_g8");
            p.batch = 8; p.ldc = 4096; p.stride_c = 1024;
            run_structural_case(p, /*expect_throw=*/true);
        }
        {
            GemmParams p = make_params(6, 4096, 1024, DType::BF16, DType::BF16, false, "neg_overlap_ldc1024_g2");
            p.batch = 2; p.ldc = 1024; p.stride_c = 1024;
            run_structural_case(p, /*expect_throw=*/true);
        }
        {
            GemmParams p = make_params(6, 4096, 1024, DType::BF16, DType::BF16, false, "neg_stride_c0");
            p.batch = 2; p.ldc = 2048; p.stride_c = 0;
            run_structural_case(p, /*expect_throw=*/true);
        }
        {
            GemmParams p = make_params(6, 4096, 1024, DType::BF16, DType::BF16, false, "neg_ldc_lt_N");
            p.batch = 1; p.ldc = 512;
            run_structural_case(p, /*expect_throw=*/true);
        }
    }

    const int synthetic_checks = g_checks;

    // 9. All 448 manifest specs from the 7 tools/m5_mme_manifest*.json files.
    const std::array<const char*, 7> manifest_files = {
        "tools/m5_mme_manifest.json",
        "tools/m5_mme_manifest_tp.json",
        "tools/m5_mme_manifest_p2.json",
        "tools/m5_mme_manifest_p4_vis.json",
        "tools/m5_mme_manifest_p5.json",
        "tools/m5_mme_manifest_p5_wy.json",
        "tools/m5_mme_manifest_p5_dense_fp8.json",
    };

    int manifest_total = 0;
    int manifest_ok = 0;
    for (const char* rel : manifest_files) {
        const std::string path = std::string(G2M_SOURCE_DIR) + "/" + rel;
        std::ifstream ifs(path);
        if (!ifs) {
            check(false, std::string("L0 manifest: cannot open ") + path);
            continue;
        }
        nlohmann::json j;
        ifs >> j;
        for (const auto& e : j) {
            ++manifest_total;
            GemmParams p;
            p.name = e.value("name", std::string("<noname>"));
            p.M = e.value("M", 0u);
            p.K = e.value("K", 0u);
            p.N = e.value("N", 0u);
            p.batch = e.value("B", 1u);
            p.dtype_in = dtype_from_tag(e.value("a", std::string("BF16")));
            p.dtype_out = dtype_from_tag(e.value("out", std::string("BF16")));
            p.trans_a = e.value("ta", false);
            p.trans_b = e.value("tb", false);
            p.fp8_bias_a = static_cast<uint8_t>(e.value("bias_a", p.dtype_in == DType::F8_152 ? 15 : 7));
            p.fp8_bias_b = static_cast<uint8_t>(e.value("bias_b", p.dtype_in == DType::F8_152 ? 15 : 7));
            try {
                const MmeTemplate t = MmeTemplate::synthesize(p);
                bool ok = !t.descs.empty() && t.signal_count > 0u;
                for (const auto& d : t.descs) {
                    if ((d.off_a & 127ull) || (d.off_b & 127ull) ||
                        (d.off_c0 & 127ull) || (d.off_c1 & 127ull)) ok = false;
                    if (d.words.size() != 182) ok = false;
                }
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] L0 manifest spec %s invalid\n", p.name.c_str());
                    ++g_failures;
                } else {
                    ++manifest_ok;
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[FAIL] L0 manifest spec %s threw: %s\n",
                             p.name.c_str(), ex.what());
                ++g_failures;
            }
        }
    }
    check(manifest_ok == 448,
          "L0 manifest: 448/448 specs verified (got " + std::to_string(manifest_ok) + ")");

    if (g_failures == 0) {
        std::printf("[test_mme_synth] L0 CPU PASS: %d synthetic unit checks + %d/%d manifest specs verified\n",
                    synthetic_checks, manifest_ok, manifest_total);
        return 0;
    }
    std::fprintf(stderr, "[test_mme_synth] L0 CPU FAIL: failures=%d checks=%d manifest=%d/%d\n",
                 g_failures, g_checks, manifest_ok, manifest_total);
    return 1;
}

// ---------------------------------------------------------------------------
// L1 silicon helpers
// ---------------------------------------------------------------------------

// Deterministic pseudo-random generator (no global state).
uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t float_to_fp16(float x) {
    if (x == 0.0f || std::isnan(x)) return 0u;
    const uint16_t sign = (x < 0.0f) ? 0x8000u : 0x0000u;
    const float a = std::fabs(x);
    int exp2 = 0;
    const float m = std::frexp(a, &exp2);  // a = m * 2^exp2, m in [0.5, 1.0)
    const int E = (exp2 - 1) + 15;
    if (E <= 0) {
        const long mant = std::lrint(std::ldexp(a, 24));  // 14 + 10
        if (mant <= 0) return sign;
        if (mant >= 1024) return static_cast<uint16_t>(sign | (1u << 10));
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(mant));
    }
    if (E >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    int mant = static_cast<int>(std::lrint((m * 2.0f - 1.0f) * 1024.0f));
    int E_out = E;
    if (mant >= 1024) {
        mant = 0;
        ++E_out;
        if (E_out >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(E_out) << 10) |
                                 static_cast<uint16_t>(mant));
}

float fp16_to_float(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int frac = h & 0x3FF;
    const float f = (exp == 0) ? (static_cast<float>(frac) * std::ldexp(1.0f, -24))
                               : (static_cast<float>(frac + 1024) * std::ldexp(1.0f, exp - 25));
    return sign ? -f : f;
}

uint8_t float_to_fp8_143(float x, int bias = 7) {
    if (x == 0.0f || std::isnan(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float a = std::fabs(x);
    int exp2 = 0;
    const float m = std::frexp(a, &exp2);
    const int E = (exp2 - 1) + bias;
    if (E <= 0) {
        const long mant = std::lrint(std::ldexp(a, bias - 1 + 3));
        if (mant <= 0) return sign;
        if (mant >= 8) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(mant));
    }
    if (E >= 15) {
        if (E > 15) return static_cast<uint8_t>(sign | 0x7Eu);
        const int mant = static_cast<int>(std::lrint((m * 2.0f - 1.0f) * 8.0f));
        return static_cast<uint8_t>(sign | (15u << 3) | static_cast<uint8_t>(std::min(mant, 6)));
    }
    int mant = static_cast<int>(std::lrint((m * 2.0f - 1.0f) * 8.0f));
    int E_out = E;
    if (mant >= 8) {
        mant = 0;
        ++E_out;
        if (E_out >= 15) return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(E_out) << 3) |
                                static_cast<uint8_t>(mant));
}

float fp8_143_to_float(uint8_t b, int bias = 7) {
    const int sign = (b >> 7) & 1;
    const int E = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    const float f = (E == 0) ? (static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, 1 - bias)
                             : (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, E - bias);
    return sign ? -f : f;
}

uint8_t float_to_fp8_152(float x, int bias = 15) {
    if (x == 0.0f || std::isnan(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const float a = std::fabs(x);
    int exp2 = 0;
    const float m = std::frexp(a, &exp2);
    const int E = (exp2 - 1) + bias;
    if (E <= 0) {
        const long mant = std::lrint(std::ldexp(a, bias - 1 + 2));
        if (mant <= 0) return sign;
        if (mant >= 4) return static_cast<uint8_t>(sign | (1u << 2));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(mant));
    }
    if (E >= 31) {
        return static_cast<uint8_t>(sign | 0x7Bu);
    }
    int mant = static_cast<int>(std::lrint((m * 2.0f - 1.0f) * 4.0f));
    int E_out = E;
    if (mant >= 4) {
        mant = 0;
        ++E_out;
        if (E_out >= 31) return static_cast<uint8_t>(sign | 0x7Bu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(E_out) << 2) |
                                static_cast<uint8_t>(mant));
}

float fp8_152_to_float(uint8_t b, int bias = 15) {
    const int sign = (b >> 7) & 1;
    const int E = (b >> 2) & 0x1F;
    const int mant = b & 0x3;
    const float f = (E == 0) ? (static_cast<float>(mant) / 4.0f) * std::ldexp(1.0f, 1 - bias)
                             : (1.0f + static_cast<float>(mant) / 4.0f) * std::ldexp(1.0f, E - bias);
    return sign ? -f : f;
}

// Quantize a uniform [-0.5, 0.5] deterministic stream to representable values.
std::vector<float> gen_host_values(size_t n, DType dt, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed ? seed : 0x1234567u;
    for (size_t i = 0; i < n; ++i) {
        const float r = (static_cast<float>(xorshift32(s) & 0xFFFFu) / 65535.0f) - 0.5f;
        if (dt == DType::BF16) {
            uint32_t bits;
            std::memcpy(&bits, &r, 4);
            bits &= 0xFFFF0000u;
            std::memcpy(&v[i], &bits, 4);
        } else if (dt == DType::F16) {
            v[i] = fp16_to_float(float_to_fp16(r));
        } else if (dt == DType::F8) {
            v[i] = fp8_143_to_float(float_to_fp8_143(r, 7), 7);
        } else if (dt == DType::F8_152) {
            v[i] = fp8_152_to_float(float_to_fp8_152(r, 15), 15);
        } else {
            v[i] = r;
        }
    }
    return v;
}

// Pack float values into the device byte layout for the given dtype.
std::vector<uint8_t> pack_values(const std::vector<float>& v, DType dt) {
    std::vector<uint8_t> out;
    if (dt == DType::F32) {
        out.resize(v.size() * 4);
        std::memcpy(out.data(), v.data(), out.size());
    } else if (dt == DType::BF16) {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t b;
            std::memcpy(&b, &v[i], 4);
            uint16_t h = static_cast<uint16_t>(b >> 16);
            std::memcpy(out.data() + i * 2, &h, 2);
        }
    } else if (dt == DType::F16) {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t h = float_to_fp16(v[i]);
            std::memcpy(out.data() + i * 2, &h, 2);
        }
    } else if (dt == DType::F8) {
        out.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            out[i] = float_to_fp8_143(v[i], 7);
        }
    } else {
        out.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            out[i] = float_to_fp8_152(v[i], 15);
        }
    }
    return out;
}

std::vector<float> unpack_values(const uint8_t* p, size_t n, DType dt) {
    std::vector<float> out(n);
    if (dt == DType::F32) {
        std::memcpy(out.data(), p, n * 4);
    } else if (dt == DType::BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + i * 2, 2);
            const uint32_t b = static_cast<uint32_t>(h) << 16;
            std::memcpy(&out[i], &b, 4);
        }
    } else if (dt == DType::F16) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + i * 2, 2);
            out[i] = fp16_to_float(h);
        }
    } else if (dt == DType::F8) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = fp8_143_to_float(p[i], 7);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            out[i] = fp8_152_to_float(p[i], 15);
        }
    }
    return out;
}

// CPU FP32 reference GEMM supporting trans_a, trans_b, batch, ldc, accumulate.
std::vector<float> ref_gemm(const std::vector<float>& A, const std::vector<float>& B,
                            const std::vector<float>& C_in, uint32_t M, uint32_t K, uint32_t N,
                            bool trans_a, bool trans_b, uint32_t batch, uint32_t ldc,
                            bool accumulate) {
    const uint32_t eff_ldc = ldc ? ldc : N;
    std::vector<float> C(batch * static_cast<size_t>(M) * eff_ldc, 0.0f);
    if (accumulate) {
        for (uint32_t b = 0; b < batch; ++b) {
            std::memcpy(C.data() + b * static_cast<size_t>(M) * eff_ldc, C_in.data() + b * static_cast<size_t>(M) * eff_ldc,
                        sizeof(float) * static_cast<size_t>(M) * eff_ldc);
        }
    }
    const size_t a_batch = static_cast<size_t>(M) * K;
    const size_t b_batch = static_cast<size_t>(K) * N;
    for (uint32_t b = 0; b < batch; ++b) {
        const float* Ab = A.data() + b * a_batch;
        const float* Bb = B.data() + b * b_batch;
        float* Cb = C.data() + b * static_cast<size_t>(M) * eff_ldc;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const float av = trans_a ? Ab[k * M + m] : Ab[m * K + k];
                    const float bv = trans_b ? Bb[n * K + k] : Bb[k * N + n];
                    acc += av * bv;
                }
                Cb[static_cast<size_t>(m) * eff_ldc + n] += acc;
            }
        }
    }
    return C;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

int run_l1_silicon(int module_id, const std::string& compare_dir, bool bench_tb) {
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[test_mme_synth] cannot locate scal-g2m.json\n");
        return 1;
    }
    g2m::Device dev(module_id);
    g2m::Stream stream(dev);
    g2m::run_direct_anchor(dev, stream);
    g2m::DirectRuntime rt(dev);

    // Run one synthesized GEMM on silicon through a DirectPlan and return the
    // cosine similarity vs the CPU FP32 reference.
    auto run_case = [&](const GemmParams& p, double min_cos, bool sentinel_ldc = false) {
        const std::string tag = p.name.empty() ? "<unnamed>" : p.name;
        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        const uint32_t eff_ldc = p.ldc ? p.ldc : p.N;
        const uint32_t batch = p.batch ? p.batch : 1u;
        const size_t a_elems = static_cast<size_t>(batch) * p.M * p.K;
        const size_t b_elems = static_cast<size_t>(batch) * p.K * p.N;
        const size_t c_elems = static_cast<size_t>(batch) * p.M * eff_ldc;
        const size_t c_bytes = c_elems * static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));

        std::vector<float> a_ref = gen_host_values(a_elems, p.dtype_in, 0x1001u + p.M + p.K);
        std::vector<float> b_ref = gen_host_values(b_elems, p.dtype_in, 0x2002u + p.K + p.N);
        std::vector<float> c_init(c_elems, 0.0f);
        if (sentinel_ldc) {
            std::fill(c_init.begin(), c_init.end(), 99.0f);
        } else if (p.accumulate) {
            c_init = gen_host_values(c_elems, p.dtype_out, 0x3333u + p.M + p.N);
        }
        std::vector<float> ref = ref_gemm(a_ref, b_ref, c_init, p.M, p.K, p.N,
                                          p.trans_a, p.trans_b, batch, eff_ldc, p.accumulate);

        std::vector<uint8_t> a_bytes = pack_values(a_ref, p.dtype_in);
        std::vector<uint8_t> b_bytes = pack_values(b_ref, p.dtype_in);
        std::vector<uint8_t> c_bytes_in = pack_values(c_init, p.dtype_out);

        g2m::DeviceBuffer dev_a(dev, std::max<size_t>(a_bytes.size(), 128));
        g2m::DeviceBuffer dev_b(dev, std::max<size_t>(b_bytes.size(), 128));
        g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes, 128));
        g2m::HostBuffer host_a(dev, std::max<size_t>(a_bytes.size(), 128));
        g2m::HostBuffer host_b(dev, std::max<size_t>(b_bytes.size(), 128));
        g2m::HostBuffer host_cin(dev, std::max<size_t>(c_bytes_in.size(), 128));
        g2m::HostBuffer host_cout(dev, std::max<size_t>(c_bytes, 128));

        std::memcpy(host_a.data(), a_bytes.data(), a_bytes.size());
        std::memcpy(host_b.data(), b_bytes.data(), b_bytes.size());
        std::memcpy(host_cin.data(), c_bytes_in.data(), c_bytes_in.size());

        stream.upload(host_a, 0, dev_a, 0, a_bytes.size());
        stream.upload(host_b, 0, dev_b, 0, b_bytes.size());
        stream.upload(host_cin, 0, dev_c, 0, c_bytes_in.size());
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        plan.add_mme(tmpl, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
        (void)plan.run();
        stream.download(dev_c, 0, host_cout, 0, c_bytes);
        stream.synchronize();

        std::vector<float> got = unpack_values(static_cast<const uint8_t*>(host_cout.data()),
                                               c_elems, p.dtype_out);
        if (sentinel_ldc) {
            size_t clobbered = 0;
            std::vector<float> ref_active, got_active;
            ref_active.reserve(static_cast<size_t>(batch) * p.M * p.N);
            got_active.reserve(static_cast<size_t>(batch) * p.M * p.N);
            for (uint32_t b = 0; b < batch; ++b) {
                for (uint32_t m = 0; m < p.M; ++m) {
                    const size_t row_off = (static_cast<size_t>(b) * p.M + m) * eff_ldc;
                    for (uint32_t n = 0; n < p.N; ++n) {
                        ref_active.push_back(ref[row_off + n]);
                        got_active.push_back(got[row_off + n]);
                    }
                    for (uint32_t n = p.N; n < eff_ldc; ++n) {
                        if (std::fabs(got[row_off + n] - 99.0f) != 0.0f) {
                            ++clobbered;
                        }
                    }
                }
            }
            check(clobbered == 0u, "L1 " + tag + ": sentinel padding intact (clobbered=" +
                                       std::to_string(clobbered) + ")");
            const double cs = cosine_sim(ref_active, got_active);
            check(cs >= min_cos, "L1 " + tag + ": active cosine " + std::to_string(cs) +
                                     " >= " + std::to_string(min_cos));
        } else {
            const double cs = cosine_sim(ref, got);
            check(cs >= min_cos, "L1 " + tag + ": cosine " + std::to_string(cs) +
                                     " >= " + std::to_string(min_cos));
        }
        std::fflush(stdout);
        std::fflush(stderr);
    };

    // Dense BF16: M=1,4,8,32,128,512 K=3072 N in {128,132,512,768,1536,3072,4608} (tb=true).
    for (uint32_t M : {1u, 4u, 8u, 32u, 128u, 512u}) {
        for (uint32_t N : {128u, 132u, 512u, 768u, 1536u, 3072u, 4608u}) {
            GemmParams p = make_params(M, 3072, N, DType::BF16, DType::BF16, true,
                                       "dense_bf16_M" + std::to_string(M) + "_N" + std::to_string(N));
            run_case(p, 0.9995);
        }
    }
    {
        GemmParams p = make_params(128, 768, 3072, DType::BF16, DType::BF16, false, "dense_bf16_tb0");
        run_case(p, 0.9995);
    }

    // Dense FP8_143(bias=7)->BF16.
    for (uint32_t M : {1u, 4u, 128u}) {
        for (uint32_t N : {4096u, 4608u, 18432u}) {
            GemmParams p = make_params(M, 3072, N, DType::F8, DType::BF16, true,
                                       "dense_fp8_M" + std::to_string(M) + "_N" + std::to_string(N));
            run_case(p, 0.995);
        }
    }

    // MQA QK/PV + Indexer.
    run_case(make_params(4, 256, 256, DType::BF16, DType::F32, true, "m5_d1_mqa_qk_256"), 0.9995);
    run_case(make_params(4, 256, 256, DType::BF16, DType::BF16, false, "m5_d1_mqa_pv_256"), 0.9995);
    run_case(make_params(128, 256, 256, DType::BF16, DType::F32, true, "m5_t32_mqa_qk_256"), 0.9995);
    run_case(make_params(128, 256, 256, DType::BF16, DType::BF16, false, "m5_t32_mqa_pv_256"), 0.9995);
    run_case(make_params(4, 128, 4096, DType::BF16, DType::F32, true, "indexer_m4_k128_n4096"), 0.9995);

    // GDP WY 3D batched.
    auto wy = [&](const char* name, uint32_t B, uint32_t M, uint32_t K, uint32_t N,
                  DType out, bool tb, bool ta) {
        GemmParams p = make_params(M, K, N, DType::BF16, out, tb, name);
        p.batch = B;
        p.trans_a = ta;
        run_case(p, 0.9995);
    };
    wy("m5_wy_b48_gkk", 48, 48, 128, 48, DType::F32, true, false);
    wy("m5_wy_b48_w", 48, 48, 48, 128, DType::BF16, false, false);
    wy("m5_wy_b48_u0", 48, 48, 48, 64, DType::F32, false, false);
    wy("m5_wy_b48_yi", 48, 16, 48, 64, DType::F32, true, false);
    wy("m5_wy_b48_mm48", 48, 48, 48, 48, DType::BF16, false, false);
    wy("m5_wy_b48_yi_nt", 48, 16, 48, 64, DType::F32, false, false);
    wy("m5_wy_b384_w", 384, 48, 48, 128, DType::BF16, false, false);
    wy("m5_wy_b768_gkk", 768, 48, 128, 48, DType::F32, true, false);
    wy("m5_wy_b6_ds_ta", 6, 64, 48, 128, DType::F32, false, true);
    wy("m5_wy_b12_ds_ta", 12, 64, 48, 128, DType::F32, false, true);
    wy("m5_wy_b24_ds_ta", 24, 64, 48, 128, DType::F32, false, true);
    // Packed 4x/2x BGEMM branch certification (B=768, odd-tail B=6, ta=true, tb=true).
    wy("m5_wy_b768_mm48", 768, 48, 48, 48, DType::BF16, false, false);
    wy("m5_wy_b6_p", 6, 48, 128, 64, DType::F32, true, false);
    wy("bgemm4x_ta_b6", 6, 48, 48, 48, DType::F32, false, true);
    wy("bgemm2x_tb_b6", 6, 96, 48, 96, DType::F32, true, false);

    // Vision.
    run_case(make_params(128, 640, 2048, DType::BF16, DType::BF16, true, "m5_vis_patch_128"), 0.9995);
    run_case(make_params(256, 128, 512, DType::BF16, DType::F32, true, "m5_vis_qk_256_512"), 0.9995);
    run_case(make_params(256, 512, 128, DType::BF16, DType::BF16, false, "m5_vis_pv_256_512"), 0.9995);

    // Strided ldc=8192 with sentinel fill.
    {
        for (uint32_t M : {4u, 128u}) {
            GemmParams p = make_params(M, 128, 1024, DType::BF16, DType::F32, true,
                                       "strided_M" + std::to_string(M));
            p.ldc = 8192;
            run_case(p, 0.9995, /*sentinel_ldc=*/true);
        }
    }

    // AXI RMW accumulate=true (BF16 and F32 output).
    {
        GemmParams p = make_params(32, 128, 128, DType::BF16, DType::BF16, true, "accum_bf16");
        p.accumulate = true;
        run_case(p, 0.9995);
        GemmParams q = make_params(32, 128, 128, DType::BF16, DType::F32, true, "accum_f32");
        q.accumulate = true;
        run_case(q, 0.9995);
    }

    // Explicit geometries (!trans_a).
    for (MmeGeometry g : {MmeGeometry::G_4w1h, MmeGeometry::G_2w2h, MmeGeometry::G_1w4h}) {
        GemmParams p = make_params(512, 128, 128, DType::BF16, DType::BF16, true,
                                   std::string("explicit_geo_") + g2m::mme_geometry_name(g));
        p.geometry = g;
        run_case(p, 0.9995);
    }

    // Explicit geometries (trans_a=true, verifying non-interleaved MASTER/SLAVE COUT halves).
    {
        GemmParams p = make_params(128, 48, 256, DType::BF16, DType::F32, false, "explicit_geo_ta_4w1h");
        p.trans_a = true;
        p.geometry = MmeGeometry::G_4w1h;
        run_case(p, 0.9995);
    }
    {
        GemmParams p = make_params(200, 48, 256, DType::BF16, DType::F32, false, "explicit_geo_ta_2w2h");
        p.trans_a = true;
        p.geometry = MmeGeometry::G_2w2h;
        run_case(p, 0.9995);
    }
    {
        GemmParams p = make_params(300, 48, 128, DType::BF16, DType::F32, false, "explicit_geo_ta_1w4h");
        p.trans_a = true;
        p.geometry = MmeGeometry::G_1w4h;
        run_case(p, 0.9995);
    }

    // single_engine0 + add_mme_pair (synthesizes batch=1 template and runs 2 instances in parallel).
    {
        GemmParams p = make_params(128, 128, 256, DType::BF16, DType::BF16, true, "single_engine0_pair");
        p.batch = 1;
        p.single_engine0 = true;
        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        check(tmpl.engine_mask == 1u, "L1 single_engine0: engine_mask == 1");

        const size_t a_elems = 2ull * 128 * 128;
        const size_t b_elems = 2ull * 128 * 256;
        const size_t c_elems = 2ull * 128 * 256;
        std::vector<float> a_ref = gen_host_values(a_elems, DType::BF16, 0x3003u);
        std::vector<float> b_ref = gen_host_values(b_elems, DType::BF16, 0x4004u);
        std::vector<float> c_init(c_elems, 0.0f);
        std::vector<float> ref = ref_gemm(a_ref, b_ref, c_init, 128, 128, 256, false, true, 2, 256, false);

        std::vector<uint8_t> ab = pack_values(a_ref, DType::BF16);
        std::vector<uint8_t> bb = pack_values(b_ref, DType::BF16);
        g2m::DeviceBuffer dev_a(dev, ab.size());
        g2m::DeviceBuffer dev_b(dev, bb.size());
        g2m::DeviceBuffer dev_c(dev, c_elems * 2);
        g2m::HostBuffer ha(dev, ab.size()), hb(dev, bb.size()), hc(dev, c_elems * 2);
        std::memcpy(ha.data(), ab.data(), ab.size());
        std::memcpy(hb.data(), bb.data(), bb.size());
        stream.upload(ha, 0, dev_a, 0, ab.size());
        stream.upload(hb, 0, dev_b, 0, bb.size());
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        const uint64_t a0 = dev_a.address();
        const uint64_t b0 = dev_b.address();
        const uint64_t c0 = dev_c.address();
        const uint64_t a_off = 128ull * 128 * 2;
        const uint64_t b_off = 128ull * 256 * 2;
        const uint64_t c_off = 128ull * 256 * 2;
        plan.add_mme_pair(tmpl, a0, b0, c0, a0 + a_off, b0 + b_off, c0 + c_off);
        (void)plan.run();
        stream.download(dev_c, 0, hc, 0, c_elems * 2);
        stream.synchronize();
        std::vector<float> got = unpack_values(static_cast<const uint8_t*>(hc.data()), c_elems, DType::BF16);
        double cs = cosine_sim(ref, got);
        check(cs >= 0.9995, "L1 single_engine0 add_mme_pair: cosine " + std::to_string(cs));
    }

    // patch_addr hot-patch: synthesize a trans_b template, run with buf1 then patch to buf2.
    {
        GemmParams p = make_params(128, 128, 512, DType::BF16, DType::BF16, true, "patch_addr_hot");
        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        const size_t a_elems = 128ull * 128;
        const size_t b_elems = 128ull * 512;
        const size_t c_elems = 128ull * 512;
        std::vector<float> a_ref = gen_host_values(a_elems, DType::BF16, 0x5005u);
        std::vector<float> b1_ref = gen_host_values(b_elems, DType::BF16, 0x6006u);
        std::vector<float> b2_ref = gen_host_values(b_elems, DType::BF16, 0x7007u);
        std::vector<float> c_init(c_elems, 0.0f);
        std::vector<float> ref1 = ref_gemm(a_ref, b1_ref, c_init, 128, 128, 512, false, true, 1, 512, false);
        std::vector<float> ref2 = ref_gemm(a_ref, b2_ref, c_init, 128, 128, 512, false, true, 1, 512, false);

        std::vector<uint8_t> ab = pack_values(a_ref, DType::BF16);
        std::vector<uint8_t> b1b = pack_values(b1_ref, DType::BF16);
        std::vector<uint8_t> b2b = pack_values(b2_ref, DType::BF16);
        g2m::DeviceBuffer dev_a(dev, ab.size());
        g2m::DeviceBuffer dev_b1(dev, b1b.size());
        g2m::DeviceBuffer dev_b2(dev, b2b.size());
        g2m::DeviceBuffer dev_c(dev, c_elems * 2);
        g2m::HostBuffer ha(dev, ab.size()), hb1(dev, b1b.size()), hb2(dev, b2b.size()), hc(dev, c_elems * 2);
        std::memcpy(ha.data(), ab.data(), ab.size());
        std::memcpy(hb1.data(), b1b.data(), b1b.size());
        std::memcpy(hb2.data(), b2b.data(), b2b.size());
        stream.upload(ha, 0, dev_a, 0, ab.size());
        stream.upload(hb1, 0, dev_b1, 0, b1b.size());
        stream.upload(hb2, 0, dev_b2, 0, b2b.size());
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        plan.add_mme(tmpl, dev_a.address(), dev_b1.address(), dev_c.address(), dev_c.address(),
                     -1, 0u, -1, {-1, 1, -1, -1});
        (void)plan.run();
        stream.download(dev_c, 0, hc, 0, c_elems * 2);
        stream.synchronize();
        std::vector<float> got1 = unpack_values(static_cast<const uint8_t*>(hc.data()), c_elems, DType::BF16);
        check(cosine_sim(ref1, got1) >= 0.9995, "L1 patch_addr: run1 cosine");

        // Hot-patch the B base address to dev_b2 and re-run.
        plan.patch_addr(1, dev_b2.address());
        (void)plan.run();
        stream.download(dev_c, 0, hc, 0, c_elems * 2);
        stream.synchronize();
        std::vector<float> got2 = unpack_values(static_cast<const uint8_t*>(hc.data()), c_elems, DType::BF16);
        check(cosine_sim(ref2, got2) >= 0.9995, "L1 patch_addr: run2 cosine after hot-patch");
    }

    // Wave V2.1b batched MQA + strided Vision numerical validation (distinct per-slice seeds,
    // exact FP64 accumulator CPU reference, per-batch cosine >= 0.9999).
    {
        auto run_batched_strided_case = [&](const GemmParams& p, double min_cos) {
            const std::string tag = p.name.empty() ? "<unnamed>" : p.name;
            const MmeTemplate tmpl = MmeTemplate::synthesize(p);
            const MmeGeometry geo = MmeTemplate::select_geometry(p);
            const uint32_t batch = p.batch ? p.batch : 1u;
            const uint32_t eff_ldc = p.ldc ? p.ldc : p.N;
            const size_t a_mat = static_cast<size_t>(p.M) * p.K;
            const size_t b_mat = static_cast<size_t>(p.K) * p.N;
            const size_t c_mat = static_cast<size_t>(p.M) * eff_ldc;
            const size_t sa = (p.stride_a < 0) ? a_mat : static_cast<size_t>(p.stride_a);
            const size_t sb = (p.stride_b < 0) ? b_mat : static_cast<size_t>(p.stride_b);
            const size_t sc = (p.stride_c < 0) ? c_mat : static_cast<size_t>(p.stride_c);
            const size_t a_total = (batch > 1u ? static_cast<size_t>(batch - 1u) * sa : 0u) + a_mat;
            const size_t b_total = (batch > 1u ? static_cast<size_t>(batch - 1u) * sb : 0u) + b_mat;
            const size_t c_total = (batch > 1u ? static_cast<size_t>(batch - 1u) * sc : 0u) + c_mat;
            const size_t in_b = static_cast<size_t>(g2m::dtype_bytes(p.dtype_in));
            const size_t out_b = static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));
            const size_t a_bytes_sz = a_total * in_b;
            const size_t b_bytes_sz = b_total * in_b;
            const size_t c_bytes_sz = c_total * out_b;

            std::vector<float> a_ref(a_total, 0.0f);
            std::vector<float> b_ref(b_total, 0.0f);
            std::vector<float> c_ref(c_total, 0.0f);
            for (uint32_t bi = 0; bi < batch; ++bi) {
                const uint32_t seed_a = 0x11001u + bi * 7919u + p.M * 17u + p.K;
                const uint32_t seed_b = 0x22003u + bi * 6551u + p.K * 13u + p.N;
                std::vector<float> a_s = gen_host_values(a_mat, p.dtype_in, seed_a);
                std::vector<float> b_s = gen_host_values(b_mat, p.dtype_in, seed_b);
                std::copy(a_s.begin(), a_s.end(), a_ref.begin() + static_cast<std::ptrdiff_t>(bi * sa));
                std::copy(b_s.begin(), b_s.end(), b_ref.begin() + static_cast<std::ptrdiff_t>(bi * sb));
                const float* ab = a_ref.data() + bi * sa;
                const float* bb = b_ref.data() + bi * sb;
                float* cb = c_ref.data() + bi * sc;
                for (uint32_t m = 0; m < p.M; ++m) {
                    for (uint32_t n = 0; n < p.N; ++n) {
                        double acc = 0.0;
                        if (!p.trans_a && p.trans_b) {
                            const float* ar = ab + static_cast<size_t>(m) * p.K;
                            const float* br = bb + static_cast<size_t>(n) * p.K;
                            for (uint32_t k = 0; k < p.K; ++k) {
                                acc += static_cast<double>(ar[k]) * static_cast<double>(br[k]);
                            }
                        } else if (!p.trans_a && !p.trans_b) {
                            const float* ar = ab + static_cast<size_t>(m) * p.K;
                            for (uint32_t k = 0; k < p.K; ++k) {
                                acc += static_cast<double>(ar[k]) * static_cast<double>(bb[static_cast<size_t>(k) * p.N + n]);
                            }
                        } else {
                            for (uint32_t k = 0; k < p.K; ++k) {
                                const float av = p.trans_a ? ab[static_cast<size_t>(k) * p.M + m] : ab[static_cast<size_t>(m) * p.K + k];
                                const float bv = p.trans_b ? bb[static_cast<size_t>(n) * p.K + k] : bb[static_cast<size_t>(k) * p.N + n];
                                acc += static_cast<double>(av) * static_cast<double>(bv);
                            }
                        }
                        cb[static_cast<size_t>(m) * eff_ldc + n] = static_cast<float>(acc);
                    }
                }
            }

            std::vector<uint8_t> a_pack = pack_values(a_ref, p.dtype_in);
            std::vector<uint8_t> b_pack = pack_values(b_ref, p.dtype_in);
            g2m::DeviceBuffer dev_a(dev, std::max<size_t>(a_bytes_sz, 128));
            g2m::DeviceBuffer dev_b(dev, std::max<size_t>(b_bytes_sz, 128));
            g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes_sz, 128));
            g2m::HostBuffer host_a(dev, std::max<size_t>(a_bytes_sz, 128));
            g2m::HostBuffer host_b(dev, std::max<size_t>(b_bytes_sz, 128));
            g2m::HostBuffer host_cout(dev, std::max<size_t>(c_bytes_sz, 128));
            std::memcpy(host_a.data(), a_pack.data(), a_pack.size());
            std::memcpy(host_b.data(), b_pack.data(), b_pack.size());
            stream.zero(dev_c, 0, c_bytes_sz);
            stream.upload(host_a, 0, dev_a, 0, a_pack.size());
            stream.upload(host_b, 0, dev_b, 0, b_pack.size());
            stream.synchronize();

            g2m::DirectPlan plan(rt);
            plan.add_mme(tmpl, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
            (void)plan.run();
            stream.download(dev_c, 0, host_cout, 0, c_bytes_sz);
            stream.synchronize();

            std::vector<float> got = unpack_values(static_cast<const uint8_t*>(host_cout.data()),
                                                   c_total, p.dtype_out);
            double min_slice_cos = 1.0;
            double max_abs_err = 0.0;
            int worst_slice = -1;
            for (uint32_t bi = 0; bi < batch; ++bi) {
                std::vector<float> r_sl(c_ref.begin() + static_cast<std::ptrdiff_t>(bi * sc),
                                        c_ref.begin() + static_cast<std::ptrdiff_t>(bi * sc + c_mat));
                std::vector<float> g_sl(got.begin() + static_cast<std::ptrdiff_t>(bi * sc),
                                        got.begin() + static_cast<std::ptrdiff_t>(bi * sc + c_mat));
                const double cs = cosine_sim(r_sl, g_sl);
                if (cs < min_slice_cos) {
                    min_slice_cos = cs;
                    worst_slice = static_cast<int>(bi);
                }
                for (size_t i = 0; i < c_mat; ++i) {
                    const double e = std::fabs(static_cast<double>(r_sl[i]) - static_cast<double>(g_sl[i]));
                    if (e > max_abs_err) max_abs_err = e;
                }
            }
            const bool ok = (min_slice_cos >= min_cos);
            std::printf("[V2.1b L1] %-24s geo=%-4s acts=%zu min_cos=%.6f (slice=%d) max_abs=%.6f %s\n",
                        tag.c_str(), g2m::mme_geometry_name(geo), tmpl.descs.size() / 2u,
                        min_slice_cos, worst_slice, max_abs_err, ok ? "PASS" : "FAIL");
            check(ok, "L1 V2.1b " + tag + ": min_slice_cos " + std::to_string(min_slice_cos) +
                          " (slice " + std::to_string(worst_slice) + ") >= " + std::to_string(min_cos));
            std::fflush(stdout);
            std::fflush(stderr);
        };

        struct V21bSilCase {
            const char* name;
            uint32_t B, M, K, N;
            DType out;
            bool tb;
            int64_t sa, sb, sc;
        };
        const std::array<V21bSilCase, 10> v21b_cases = {{
            {"m5_tp4_d8_mqa_qk_2048",  8,   4,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_tp4_d8_mqa_pv_2048",  8,   4, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_d8_mqa_qk_2048",      8,  16,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_d8_mqa_pv_2048",      8,  16, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_tp4_d4_mqa_qk_2048",  4,   4,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"m5_tp4_d4_mqa_pv_2048",  4,   4, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"m5_vis_qk_b8_128_128",   8, 128,  128,  128, DType::F32,  true,   524288, 524288,   16384},
            {"m5_vis_pv_b8_128_128",   8, 128,  128,  128, DType::BF16, false,   16384, 524288,  524288},
            {"m5_vis_qk_b8_256_4096",  8, 256,  128, 4096, DType::F32,  true,   524288, 524288, 1048576},
            {"m5_vis_pv_b8_256_4096",  8, 256, 4096,  128, DType::BF16, false, 1048576, 524288,  524288},
        }};
        for (const auto& sc : v21b_cases) {
            GemmParams p = make_params(sc.M, sc.K, sc.N, DType::BF16, sc.out, sc.tb, sc.name);
            p.batch = sc.B;
            p.stride_a = sc.sa;
            p.stride_b = sc.sb;
            p.stride_c = sc.sc;
            run_batched_strided_case(p, 0.9999);
        }
    }

    // --bench-tb: Part A (trans_b=true vs false) + Part B (batched vs 8x serial SOB-chained).
    if (bench_tb) {
        std::printf("\n[bench-tb] Timer: wall (steady_clock) via DirectPlan::run(), 5 warmup + 50 timed median\n");
        auto time_plan_median = [&](g2m::DirectPlan& plan) -> double {
            for (int w = 0; w < 5; ++w) (void)plan.run();
            std::vector<double> samples;
            samples.reserve(50);
            for (int i = 0; i < 50; ++i) samples.push_back(plan.run());
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        struct TbCfg {
            const char* name;
            uint32_t M, K, N;
            DType in, out;
        };
        const std::array<TbCfg, 16> tb_shapes = {{
            {"tp4_gdp_qkvg_f8_m1",     1, 3072,   4608, DType::F8,   DType::BF16},
            {"tp4_gdp_qkvg_f8_m4",     4, 3072,   4608, DType::F8,   DType::BF16},
            {"tp4_gdp_qkvg_f8_m128", 128, 3072,   4608, DType::F8,   DType::BF16},
            {"tp4_gdp_qkvg_bf16_m1",   1, 3072,   4608, DType::BF16, DType::BF16},
            {"tp4_gdp_qkvg_bf16_m128",128,3072,   4608, DType::BF16, DType::BF16},
            {"tp4_dense_w1_f8_m1",     1, 3072,   3072, DType::F8,   DType::BF16},
            {"tp4_dense_w1_f8_m4",     4, 3072,   3072, DType::F8,   DType::BF16},
            {"tp4_dense_w1_f8_m128", 128, 3072,   3072, DType::F8,   DType::BF16},
            {"tp4_dense_w2_bf16_m1",   1, 3072,   3072, DType::BF16, DType::BF16},
            {"tp4_dense_w2_bf16_m128",128,3072,   3072, DType::BF16, DType::BF16},
            {"tp4_mqa_qkv_bf16_m1",    1, 3072,   1536, DType::BF16, DType::BF16},
            {"tp4_mqa_qkv_bf16_m128",128, 3072,   1536, DType::BF16, DType::BF16},
            {"tp4_sh_w1_f8_m1",        1, 3072,   1024, DType::F8,   DType::BF16},
            {"tp4_sh_w1_f8_m128",    128, 3072,   1024, DType::F8,   DType::BF16},
            {"tp4_lmhead_65536_m1",    1, 3072,  65536, DType::BF16, DType::F32},
            {"tp4_lmhead_65536_m4",    4, 3072,  65536, DType::BF16, DType::F32},
        }};
        const std::array<TbCfg, 2> tb_shapes_extra = {{
            {"tp1_lmhead_131072_m1",   1, 3072, 131072, DType::BF16, DType::F32},
            {"tp1_lmhead_131072_m8",   8, 3072, 131072, DType::BF16, DType::F32},
        }};

        auto run_tb_row = [&](const TbCfg& sc) {
            const size_t in_b = static_cast<size_t>(g2m::dtype_bytes(sc.in));
            const size_t out_b = static_cast<size_t>(g2m::dtype_bytes(sc.out));
            const size_t a_bytes = std::max<size_t>(static_cast<size_t>(sc.M) * sc.K * in_b, 128);
            const size_t b_bytes = std::max<size_t>(static_cast<size_t>(sc.K) * sc.N * in_b, 128);
            const size_t c_bytes = std::max<size_t>(static_cast<size_t>(sc.M) * sc.N * out_b, 128);
            g2m::DeviceBuffer dev_a(dev, a_bytes);
            g2m::DeviceBuffer dev_b(dev, b_bytes);
            g2m::DeviceBuffer dev_c(dev, c_bytes);
            stream.zero(dev_a, 0, a_bytes);
            stream.zero(dev_b, 0, b_bytes);
            stream.zero(dev_c, 0, c_bytes);
            stream.synchronize();

            GemmParams pt = make_params(sc.M, sc.K, sc.N, sc.in, sc.out, true, std::string(sc.name) + "_tb1");
            GemmParams pf = make_params(sc.M, sc.K, sc.N, sc.in, sc.out, false, std::string(sc.name) + "_tb0");
            const MmeGeometry geo_t = MmeTemplate::select_geometry(pt);
            const MmeGeometry geo_f = MmeTemplate::select_geometry(pf);
            const MmeTemplate tmpl_t = MmeTemplate::synthesize(pt);
            const MmeTemplate tmpl_f = MmeTemplate::synthesize(pf);

            g2m::DirectPlan plan_t(rt);
            plan_t.add_mme(tmpl_t, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
            const double us_t = time_plan_median(plan_t);

            g2m::DirectPlan plan_f(rt);
            plan_f.add_mme(tmpl_f, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
            const double us_f = time_plan_median(plan_f);

            const double delta_pct = (us_t > 0.0) ? ((us_f - us_t) / us_t) * 100.0 : 0.0;
            std::printf("| %s | %.2f | %.2f | %+.2f%% | %s | %s |\n",
                        sc.name, us_t, us_f, delta_pct,
                        g2m::mme_geometry_name(geo_t), g2m::mme_geometry_name(geo_f));
            std::fflush(stdout);
        };

        std::printf("| shape | tb=true us | tb=false us | delta%% | geo_t | geo_f |\n");
        std::printf("| --- | ---: | ---: | ---: | :---: | :---: |\n");
        for (const auto& sc : tb_shapes) run_tb_row(sc);
        for (const auto& sc : tb_shapes_extra) run_tb_row(sc);

        // Part B: batched (B=8) vs 8x serial SOB-chained (B=1) in one DirectPlan.
        struct BatchCfg {
            const char* name;
            uint32_t M, K, N;
            DType out;
            bool tb;
            int64_t sa, sb, sc;
        };
        const std::array<BatchCfg, 6> batch_shapes = {{
            {"tp4_mqa_qk_2048",   4,  256, 2048, DType::F32,  true,       -1,     -1,      -1},
            {"tp4_mqa_pv_2048",   4, 2048,  256, DType::BF16, false,      -1,     -1,      -1},
            {"vis_qk_256_4096", 256,  128, 4096, DType::F32,  true,   524288, 524288, 1048576},
            {"vis_pv_256_4096", 256, 4096,  128, DType::BF16, false, 1048576, 524288,  524288},
            {"vis_qk_128_128",  128,  128,  128, DType::F32,  true,   524288, 524288,   16384},
            {"vis_pv_128_128",  128,  128,  128, DType::BF16, false,   16384, 524288,  524288},
        }};
        std::printf("\n| shape | batched us | 8x_serial us | speedup | delta%% |\n");
        std::printf("| --- | ---: | ---: | ---: | ---: |\n");
        for (const auto& sc : batch_shapes) {
            constexpr uint32_t B = 8u;
            const size_t a_mat = static_cast<size_t>(sc.M) * sc.K;
            const size_t b_mat = static_cast<size_t>(sc.K) * sc.N;
            const size_t c_mat = static_cast<size_t>(sc.M) * sc.N;
            const size_t sa = (sc.sa < 0) ? a_mat : static_cast<size_t>(sc.sa);
            const size_t sb = (sc.sb < 0) ? b_mat : static_cast<size_t>(sc.sb);
            const size_t sc_s = (sc.sc < 0) ? c_mat : static_cast<size_t>(sc.sc);
            const size_t in_b = 2u;
            const size_t out_b = static_cast<size_t>(g2m::dtype_bytes(sc.out));
            const size_t a_bytes = std::max<size_t>(((B - 1u) * sa + a_mat) * in_b, 128);
            const size_t b_bytes = std::max<size_t>(((B - 1u) * sb + b_mat) * in_b, 128);
            const size_t c_bytes = std::max<size_t>(((B - 1u) * sc_s + c_mat) * out_b, 128);
            g2m::DeviceBuffer dev_a(dev, a_bytes);
            g2m::DeviceBuffer dev_b(dev, b_bytes);
            g2m::DeviceBuffer dev_c(dev, c_bytes);
            stream.zero(dev_a, 0, a_bytes);
            stream.zero(dev_b, 0, b_bytes);
            stream.zero(dev_c, 0, c_bytes);
            stream.synchronize();

            GemmParams pb = make_params(sc.M, sc.K, sc.N, DType::BF16, sc.out, sc.tb, std::string(sc.name) + "_b8");
            pb.batch = B;
            pb.stride_a = sc.sa;
            pb.stride_b = sc.sb;
            pb.stride_c = sc.sc;
            const MmeTemplate tmpl_b8 = MmeTemplate::synthesize(pb);

            GemmParams p1 = make_params(sc.M, sc.K, sc.N, DType::BF16, sc.out, sc.tb, std::string(sc.name) + "_b1");
            p1.batch = 1u;
            const MmeTemplate tmpl_b1 = MmeTemplate::synthesize(p1);

            g2m::DirectPlan plan_b8(rt);
            plan_b8.add_mme(tmpl_b8, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
            const double us_b8 = time_plan_median(plan_b8);

            g2m::DirectPlan plan_ser(rt);
            int prev_sob = -1;
            uint32_t prev_cred = 0u;
            for (uint32_t u = 0; u < B; ++u) {
                const bool last = (u + 1u == B);
                const int sig_sob = last ? -1 : static_cast<int>(u);
                plan_ser.add_mme(tmpl_b1,
                                 dev_a.address() + static_cast<uint64_t>(u) * sa * in_b,
                                 dev_b.address() + static_cast<uint64_t>(u) * sb * in_b,
                                 dev_c.address() + static_cast<uint64_t>(u) * sc_s * out_b,
                                 0ull,
                                 prev_sob, prev_cred, sig_sob);
                prev_sob = sig_sob;
                prev_cred = tmpl_b1.signal_count;
            }
            const double us_ser = time_plan_median(plan_ser);
            const double speedup = (us_b8 > 0.0) ? (us_ser / us_b8) : 0.0;
            const double delta_pct = (us_ser > 0.0) ? ((us_b8 - us_ser) / us_ser) * 100.0 : 0.0;
            std::printf("| %s | %.2f | %.2f | %.2fx | %+.2f%% |\n",
                        sc.name, us_b8, us_ser, speedup, delta_pct);
            std::fflush(stdout);
        }
    }

    // --compare-dir: dump-loaded vs synthesized 12-shape perf table.
    if (!compare_dir.empty()) {
        struct ShapeCfg {
            const char* name;
            uint32_t M, K, N;
            DType in, out;
            bool tb;
            uint32_t batch;
            bool ta;
        };
        const std::array<ShapeCfg, 14> shapes = {{
            {"m5_tp4_t1_gdp_qkvg",      1,   3072, 4608, DType::BF16, DType::BF16, true,  1, false},
            {"m5_tp4_t128_gdp_qkvg",    128, 3072, 4608, DType::BF16, DType::BF16, true,  1, false},
            {"m5_tp4_t1_gdp_qkvg_f8",   1,   3072, 4608, DType::F8,   DType::BF16, true,  1, false},
            {"m5_tp4_t128_gdp_qkvg_f8", 128, 3072, 4608, DType::F8,   DType::BF16, true,  1, false},
            {"m5_tp4_t1_mqa_qkv",       1,   3072, 1536, DType::BF16, DType::BF16, true,  1, false},
            {"m5_tp4_t128_dense_w1",    128, 3072, 3072, DType::BF16, DType::BF16, true,  1, false},
            {"m5_tp4_t32_mqa_qk_512",   128, 256,  512,  DType::BF16, DType::F32,  true,  1, false},
            {"m5_tp4_t32_mqa_pv_512",   128, 512,  256,  DType::BF16, DType::BF16, false, 1, false},
            {"m5_tp4_moe_sram_w1_m64",  64,  768,  1024, DType::BF16, DType::BF16, false, 1, false},
            {"m5_tp4_moe_sram_w2_m64",  64,  1024, 768,  DType::BF16, DType::BF16, false, 1, false},
            {"m5_wy_b48_w",             48,  48,   128,  DType::BF16, DType::BF16, false, 48, false},
            {"m5_wy_b24_ds_ta",         64,  48,   128,  DType::BF16, DType::F32,  false, 24, true},
            {"m5_wy_b768_mm48",         48,  48,   48,   DType::BF16, DType::BF16, false, 768, false},
            {"m5_wy_b768_gkk",          48,  128,  48,   DType::BF16, DType::F32,  true,  768, false},
        }};

        std::printf("SHAPE | GEO | SYNAPSE_US | SYNTH_US | DELTA_PCT | COS_SIM | STATUS\n");
        for (const auto& sc : shapes) {
            GemmParams p = make_params(sc.M, sc.K, sc.N, sc.in, sc.out, sc.tb, sc.name);
            p.batch = sc.batch;
            p.trans_a = sc.ta;
            const MmeGeometry geo = MmeTemplate::select_geometry(p);
            const MmeTemplate synth = MmeTemplate::synthesize(p);

            const std::string dump_path = compare_dir + "/" + sc.name + "/mme_debug";
            MmeTemplate dumped;
            bool has_dump = false;
            try {
                dumped = MmeTemplate::load_dir(dump_path);
                has_dump = !dumped.descs.empty();
            } catch (const std::exception&) {
                has_dump = false;
            }

            const uint32_t eff_ldc = p.ldc ? p.ldc : p.N;
            const size_t a_elems = static_cast<size_t>(p.batch) * p.M * p.K;
            const size_t b_elems = static_cast<size_t>(p.batch) * p.K * p.N;
            const size_t c_elems = static_cast<size_t>(p.batch) * p.M * eff_ldc;
            std::vector<float> a_ref = gen_host_values(a_elems, p.dtype_in, 0x8008u);
            std::vector<float> b_ref = gen_host_values(b_elems, p.dtype_in, 0x9009u);
            std::vector<float> c_init(c_elems, 0.0f);
            std::vector<float> ref = ref_gemm(a_ref, b_ref, c_init, p.M, p.K, p.N,
                                              p.trans_a, p.trans_b, p.batch, eff_ldc, false);

            const size_t c_bytes = c_elems * static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));
            std::vector<uint8_t> ab = pack_values(a_ref, p.dtype_in);
            std::vector<uint8_t> bb = pack_values(b_ref, p.dtype_in);
            g2m::DeviceBuffer dev_a(dev, std::max<size_t>(ab.size(), 128));
            g2m::DeviceBuffer dev_b(dev, std::max<size_t>(bb.size(), 128));
            g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes, 128));
            g2m::HostBuffer ha(dev, std::max<size_t>(ab.size(), 128));
            g2m::HostBuffer hb(dev, std::max<size_t>(bb.size(), 128));
            g2m::HostBuffer hc(dev, std::max<size_t>(c_bytes, 128));
            std::memcpy(ha.data(), ab.data(), ab.size());
            std::memcpy(hb.data(), bb.data(), bb.size());
            stream.upload(ha, 0, dev_a, 0, ab.size());
            stream.upload(hb, 0, dev_b, 0, bb.size());
            stream.synchronize();

            auto time_template = [&](const MmeTemplate& tmpl) -> double {
                g2m::DirectPlan plan(rt);
                plan.add_mme(tmpl, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
                for (int w = 0; w < 5; ++w) (void)plan.run();
                std::vector<double> samples;
                samples.reserve(50);
                for (int i = 0; i < 50; ++i) samples.push_back(plan.run());
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const double synth_us = time_template(synth);
            stream.download(dev_c, 0, hc, 0, c_bytes);
            stream.synchronize();
            std::vector<float> got = unpack_values(static_cast<const uint8_t*>(hc.data()), c_elems, p.dtype_out);
            const double cs = cosine_sim(ref, got);

            double synapse_us = 0.0;
            bool ok = true;
            if (has_dump) {
                synapse_us = time_template(dumped);
            } else {
                ok = false;
            }
            const double delta_pct = (synapse_us > 0.0) ? ((synth_us - synapse_us) / synapse_us) * 100.0 : 0.0;
            const double min_cos = (p.dtype_in == DType::F8) ? 0.995 : 0.9995;
            if (cs < min_cos) ok = false;

            std::printf("%s | %s | %.2f | %.2f | %+.2f | %.6f | %s\n",
                        sc.name, g2m::mme_geometry_name(geo), synapse_us, synth_us,
                        delta_pct, cs, ok ? "PASS" : "FAIL");
            std::fflush(stdout);
            if (!ok) ++g_failures;
        }
    }

    std::printf("test_mme_synth L1 summary: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

int run_p01_silicon(int module_id) {
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[test_mme_synth] cannot locate scal-g2m.json\n");
        return 1;
    }
    g2m::Device dev(module_id);
    g2m::Stream stream(dev);
    g2m::run_direct_anchor(dev, stream);
    g2m::DirectRuntime rt(dev);

    struct P01Case {
        const char* name;
        uint32_t M, K, N;
        DType in, out;
        bool tb;
        double min_cos;
    };
    const std::array<P01Case, 34> cases = {{
        // 1. FP8 M=512 & M=2048 (G_2w2h / G_1w4h)
        {"m5_tp4_t512_gdp_qkvg_f8",   512, 3072, 4608, DType::F8,   DType::BF16, true,  0.995},
        {"m5_tp4_t512_dense_w1_f8",   512, 3072, 3072, DType::F8,   DType::BF16, true,  0.995},
        {"m5_tp4_t512_sh_w1_f8",      512, 3072, 1024, DType::F8,   DType::BF16, true,  0.995},
        {"m5_tp4_t2048_gdp_qkvg_f8", 2048, 3072, 4608, DType::F8,   DType::BF16, true,  0.995},
        {"m5_tp4_t2048_dense_w1_f8", 2048, 3072, 3072, DType::F8,   DType::BF16, true,  0.995},
        {"m5_tp4_t2048_sh_w1_f8",    2048, 3072, 1024, DType::F8,   DType::BF16, true,  0.995},
        // 2. BF16 M=512 & M=2048 (esp. G_1w4h hx2=1 + K-chunk roll_accum)
        {"m5_t512_gdp_db",            512, 3072,  128, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t512_idx_wkw",           512, 3072,  132, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t512_moe_gate",          512, 3072,  512, DType::BF16, DType::F32,  true,  0.9995},
        {"m5_t512_moe_down",          512, 3072,  768, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t512_moe_up",            512,  768, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t512_gdp_wo",        512,  384, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t512_mqa_qkv",       512, 3072, 1536, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t512_mqa_wo",        512, 1024, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t512_dense_w2",      512, 3072, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t512_sh_w2",         512, 1024, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t2048_gdp_db",          2048, 3072,  128, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t2048_idx_wkw",         2048, 3072,  132, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t2048_moe_gate",        2048, 3072,  512, DType::BF16, DType::F32,  true,  0.9995},
        {"m5_t2048_moe_down",        2048, 3072,  768, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_t2048_moe_up",          2048,  768, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t2048_gdp_wo",      2048,  384, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t2048_mqa_qkv",     2048, 3072, 1536, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t2048_mqa_wo",      2048, 1024, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t2048_dense_w2",    2048, 3072, 3072, DType::BF16, DType::BF16, true,  0.9995},
        {"m5_tp4_t2048_sh_w2",       2048, 1024, 3072, DType::BF16, DType::BF16, true,  0.9995},
        // 3. Rolling-SRAM MoE big tiles (tb=0)
        {"m5_tp4_moe_sram_w1_m96",     96,  768, 1024, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w1_m128",   128,  768, 1024, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w1_m192",   192,  768, 1024, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w1_m256",   256,  768, 1024, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w2_m96",     96, 1024,  768, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w2_m128",   128, 1024,  768, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w2_m192",   192, 1024,  768, DType::BF16, DType::BF16, false, 0.9995},
        {"m5_tp4_moe_sram_w2_m256",   256, 1024,  768, DType::BF16, DType::BF16, false, 0.9995},
    }};
    const std::array<uint32_t, 21> strat_rows = {
        0u, 1u, 63u, 127u, 128u, 129u, 255u, 256u, 383u, 511u, 512u,
        639u, 767u, 768u, 1023u, 1024u, 1279u, 1535u, 1536u, 1791u, 2047u
    };

    std::printf("name | geo | acts | min_row_cos | global_cos | worst_row | max_abs | STATUS\n");
    for (const auto& sc : cases) {
        GemmParams p = make_params(sc.M, sc.K, sc.N, sc.in, sc.out, sc.tb, sc.name);
        const MmeGeometry geo = MmeTemplate::select_geometry(p);
        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        const size_t a_elems = static_cast<size_t>(p.M) * p.K;
        const size_t b_elems = static_cast<size_t>(p.K) * p.N;
        const size_t c_elems = static_cast<size_t>(p.M) * p.N;
        const size_t c_bytes = c_elems * static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));

        std::vector<float> a_ref = gen_host_values(a_elems, p.dtype_in, 0x4101u + p.M * 7u + p.K);
        std::vector<float> b_ref = gen_host_values(b_elems, p.dtype_in, 0x5203u + p.K * 5u + p.N);
        std::vector<uint8_t> a_pack = pack_values(a_ref, p.dtype_in);
        std::vector<uint8_t> b_pack = pack_values(b_ref, p.dtype_in);

        g2m::DeviceBuffer dev_a(dev, std::max<size_t>(a_pack.size(), 128));
        g2m::DeviceBuffer dev_b(dev, std::max<size_t>(b_pack.size(), 128));
        g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes, 128));
        g2m::HostBuffer host_a(dev, std::max<size_t>(a_pack.size(), 128));
        g2m::HostBuffer host_b(dev, std::max<size_t>(b_pack.size(), 128));
        g2m::HostBuffer host_c(dev, std::max<size_t>(c_bytes, 128));
        std::memcpy(host_a.data(), a_pack.data(), a_pack.size());
        std::memcpy(host_b.data(), b_pack.data(), b_pack.size());
        stream.zero(dev_c, 0, c_bytes);
        stream.upload(host_a, 0, dev_a, 0, a_pack.size());
        stream.upload(host_b, 0, dev_b, 0, b_pack.size());
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        plan.add_mme(tmpl, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
        (void)plan.run();
        stream.download(dev_c, 0, host_c, 0, c_bytes);
        stream.synchronize();

        const auto* c_raw = static_cast<const uint8_t*>(host_c.data());
        const size_t out_b = static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));
        std::vector<float> got_row(p.N);
        double min_row_cos = 1.0;
        uint32_t worst_row = 0u;
        double g_dot = 0.0, g_nr = 0.0, g_ng = 0.0, max_abs = 0.0;
        bool all_finite = true;
        for (uint32_t m : strat_rows) {
            if (m >= p.M) continue;
            got_row = unpack_values(c_raw + static_cast<size_t>(m) * p.N * out_b, p.N, p.dtype_out);
            const float* ar = a_ref.data() + static_cast<size_t>(m) * p.K;
            double r_dot = 0.0, r_nr = 0.0, r_ng = 0.0;
            for (uint32_t n = 0; n < p.N; ++n) {
                double acc = 0.0;
                if (p.trans_b) {
                    const float* br = b_ref.data() + static_cast<size_t>(n) * p.K;
                    for (uint32_t k = 0; k < p.K; ++k) {
                        acc += static_cast<double>(ar[k]) * static_cast<double>(br[k]);
                    }
                } else {
                    for (uint32_t k = 0; k < p.K; ++k) {
                        acc += static_cast<double>(ar[k]) *
                               static_cast<double>(b_ref[static_cast<size_t>(k) * p.N + n]);
                    }
                }
                const double g = static_cast<double>(got_row[n]);
                if (!std::isfinite(g)) {
                    all_finite = false;
                    continue;
                }
                r_dot += acc * g;
                r_nr += acc * acc;
                r_ng += g * g;
                g_dot += acc * g;
                g_nr += acc * acc;
                g_ng += g * g;
                max_abs = std::max(max_abs, std::fabs(acc - g));
            }
            const double r_cos = (r_nr > 0.0 && r_ng > 0.0) ? (r_dot / (std::sqrt(r_nr) * std::sqrt(r_ng))) : 0.0;
            if (r_cos < min_row_cos) {
                min_row_cos = r_cos;
                worst_row = m;
            }
        }
        const double global_cos = (g_nr > 0.0 && g_ng > 0.0) ? (g_dot / (std::sqrt(g_nr) * std::sqrt(g_ng))) : 0.0;
        const bool ok = all_finite && (min_row_cos >= sc.min_cos);
        std::printf("%s | %s | %zu | %.6f | %.6f | %u | %.6f | %s\n",
                    sc.name, g2m::mme_geometry_name(geo), tmpl.descs.size() / 2u,
                    min_row_cos, global_cos, worst_row, max_abs, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        check(ok, std::string("P0.1 L1 ") + sc.name + ": min_row_cos=" + std::to_string(min_row_cos));
    }
    std::printf("test_mme_synth P0.1 silicon summary: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Wave M5-P0.2: draft FP8 lm_head (DType::F8 -> DType::F32) silicon parity
// ---------------------------------------------------------------------------

// 16-bit uniform -> FP8_143(bias=7) byte code: `lut[u]` is bit-identical to
// float_to_fp8_143((u / 65535.0f) - 0.5f, 7), i.e. the exact quantization performed by the
// shared gen_host_values()/pack_values() host helpers, only looked up instead of recomputed
// (a single B matrix is K*N = 402,653,184 elements for N=131072).
std::array<uint8_t, 65536> make_fp8_143_stream_lut() {
    std::array<uint8_t, 65536> lut{};
    for (uint32_t u = 0; u < 65536u; ++u) {
        const float r = (static_cast<float>(u) / 65535.0f) - 0.5f;
        lut[u] = float_to_fp8_143(r, 7);
    }
    return lut;
}

// 256-entry dequantization LUT built from the shared fp8_143_to_float(bias=7) helper.
std::array<float, 256> make_fp8_143_dequant_lut() {
    std::array<float, 256> lut{};
    for (uint32_t b = 0; b < 256u; ++b) {
        lut[b] = fp8_143_to_float(static_cast<uint8_t>(b), 7);
    }
    return lut;
}

int run_p02_silicon(int module_id) {
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[test_mme_synth] cannot locate scal-g2m.json\n");
        return 1;
    }
    g2m::Device dev(module_id);
    g2m::Stream stream(dev);
    g2m::run_direct_anchor(dev, stream);
    g2m::DirectRuntime rt(dev);

    // All 12 Wave M5-P0.2 draft FP8 lm_head templates (K=3072, F8 -> F32, trans_b=true).
    struct P02Case {
        const char* name;
        uint32_t M, K, N;
    };
    const std::array<P02Case, 12> cases = {{
        {"m5_t1_lmhead_h_f8",     1, 3072, 131072},
        {"m5_t2_lmhead_h_f8",     2, 3072, 131072},
        {"m5_t4_lmhead_h_f8",     4, 3072, 131072},
        {"m5_t8_lmhead_h_f8",     8, 3072, 131072},
        {"m5_tp2_t1_lmhead_f8",   1, 3072, 131072},
        {"m5_tp2_t2_lmhead_f8",   2, 3072, 131072},
        {"m5_tp2_t4_lmhead_f8",   4, 3072, 131072},
        {"m5_tp2_t8_lmhead_f8",   8, 3072, 131072},
        {"m5_tp4_t1_lmhead_f8",   1, 3072,  65536},
        {"m5_tp4_t2_lmhead_f8",   2, 3072,  65536},
        {"m5_tp4_t4_lmhead_f8",   4, 3072,  65536},
        {"m5_tp4_t8_lmhead_f8",   8, 3072,  65536},
    }};

    // The Wave M5-P0.2 header table must emit exactly these 12 templates.
    std::unordered_map<std::string, MmeTemplate> p02_tbl;
    g2m::m5_detail::synthesize_m5_p02_draft_lmhead_templates(p02_tbl);
    check(p02_tbl.size() == 12u,
          "P0.2 L1: synthesize_m5_p02_draft_lmhead_templates() emitted 12 templates (got " +
              std::to_string(p02_tbl.size()) + ")");

    const std::array<uint8_t, 65536> fp8_lut = make_fp8_143_stream_lut();
    const std::array<float, 256> fp8_deq = make_fp8_143_dequant_lut();

    std::printf("name | geo | acts | min_row_cos | global_cos | worst_row | max_abs | STATUS\n");
    for (const auto& sc : cases) {
        GemmParams p = make_params(sc.M, sc.K, sc.N, DType::F8, DType::F32, /*tb=*/true, sc.name);
        const MmeGeometry geo = MmeTemplate::select_geometry(p);
        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        const auto tbl_it = p02_tbl.find(sc.name);
        check(tbl_it != p02_tbl.end(), std::string("P0.2 L1 ") + sc.name + ": present in P0.2 table");
        if (tbl_it != p02_tbl.end()) {
            check(tbl_it->second.descs.size() == tmpl.descs.size() &&
                      tbl_it->second.signal_count == tmpl.signal_count &&
                      tbl_it->second.engine_mask == tmpl.engine_mask,
                  std::string("P0.2 L1 ") + sc.name + ": table matches direct synthesize()");
        }

        const size_t a_elems = static_cast<size_t>(p.M) * p.K;
        const size_t b_elems = static_cast<size_t>(p.K) * p.N;
        const size_t c_elems = static_cast<size_t>(p.M) * p.N;
        const size_t c_bytes = c_elems * static_cast<size_t>(g2m::dtype_bytes(p.dtype_out));

        // A stays tiny (M*K <= 24576 elements): reuse the shared host helpers verbatim.
        std::vector<float> a_ref = gen_host_values(a_elems, DType::F8, 0x6101u + sc.M * 11u + sc.N);
        std::vector<uint8_t> a_pack = pack_values(a_ref, DType::F8);

        g2m::DeviceBuffer dev_a(dev, std::max<size_t>(a_pack.size(), 128));
        g2m::DeviceBuffer dev_b(dev, std::max<size_t>(b_elems, 128));
        g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes, 128));
        g2m::HostBuffer host_a(dev, std::max<size_t>(a_pack.size(), 128));
        g2m::HostBuffer host_c(dev, std::max<size_t>(c_bytes, 128));
        std::memcpy(host_a.data(), a_pack.data(), a_pack.size());

        // N is 131072/65536, so only a stratified column sample is referenced on the CPU:
        // first / middle / last column of every 512-wide N tile (covers every 128/256/512
        // aligned MME N tile) while the full [M, N] output is still checked for finiteness.
        std::vector<uint32_t> strat_cols;
        strat_cols.reserve(static_cast<size_t>(sc.N / 512u) * 3u);
        for (uint32_t base = 0; base + 511u < sc.N; base += 512u) {
            strat_cols.push_back(base);
            strat_cols.push_back(base + 255u);
            strat_cols.push_back(base + 511u);
        }
        std::vector<int32_t> col_slot(static_cast<size_t>(sc.N), -1);
        for (size_t j = 0; j < strat_cols.size(); ++j) col_slot[strat_cols[j]] = int32_t(j);
        std::vector<uint8_t> sampled_b(strat_cols.size() * static_cast<size_t>(p.K), 0u);

        // B [N, K] (trans_b=true) is 402,653,184 FP8 bytes for N=131072: stream it to the device
        // in bounded 4096-column blocks through a single pinned staging buffer (12.6 MB) instead
        // of materializing a full K*N host float or packed copy, capturing the sampled reference
        // columns on the fly.
        {
            constexpr uint32_t kColBlock = 4096u;
            const uint32_t blk_cols = std::min<uint32_t>(kColBlock, sc.N);
            g2m::HostBuffer host_blk(dev, static_cast<uint64_t>(blk_cols) * p.K);
            uint32_t s = 0x7202u + sc.K * 3u + sc.N;
            for (uint32_t c0 = 0; c0 < sc.N; c0 += blk_cols) {
                const uint32_t nc = std::min<uint32_t>(blk_cols, sc.N - c0);
                auto* dst = static_cast<uint8_t*>(host_blk.data());
                for (uint32_t c = 0; c < nc; ++c) {
                    uint8_t* col_ptr = dst + static_cast<size_t>(c) * p.K;
                    for (uint32_t k = 0; k < p.K; ++k) {
                        col_ptr[k] = fp8_lut[xorshift32(s) & 0xFFFFu];
                    }
                    const int32_t slot = col_slot[static_cast<size_t>(c0 + c)];
                    if (slot >= 0) {
                        std::memcpy(sampled_b.data() + static_cast<size_t>(slot) * p.K,
                                    col_ptr, p.K);
                    }
                }
                stream.upload(host_blk, 0, dev_b, static_cast<uint64_t>(c0) * p.K,
                              static_cast<uint64_t>(nc) * p.K);
                stream.synchronize();
            }
        }

        stream.zero(dev_c, 0, c_bytes);
        stream.upload(host_a, 0, dev_a, 0, a_pack.size());
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        plan.add_mme(tmpl, dev_a.address(), dev_b.address(), dev_c.address(), dev_c.address());
        (void)plan.run();
        stream.download(dev_c, 0, host_c, 0, c_bytes);
        stream.synchronize();

        const std::vector<float> got =
            unpack_values(static_cast<const uint8_t*>(host_c.data()), c_elems, p.dtype_out);
        bool all_finite = true;
        for (size_t i = 0; i < c_elems; ++i) {
            if (!std::isfinite(got[i])) {
                all_finite = false;
                break;
            }
        }

        // Exact FP64 CPU reference for every M row over the stratified N columns.
        std::vector<double> row_dot(static_cast<size_t>(sc.M), 0.0);
        std::vector<double> row_nr(static_cast<size_t>(sc.M), 0.0);
        std::vector<double> row_ng(static_cast<size_t>(sc.M), 0.0);
        std::vector<float> b_col(static_cast<size_t>(p.K), 0.0f);
        double g_dot = 0.0, g_nr = 0.0, g_ng = 0.0, max_abs = 0.0;
        for (size_t j = 0; j < strat_cols.size(); ++j) {
            const uint32_t n = strat_cols[j];
            const uint8_t* b_bytes = sampled_b.data() + j * static_cast<size_t>(p.K);
            for (uint32_t k = 0; k < p.K; ++k) b_col[k] = fp8_deq[b_bytes[k]];
            for (uint32_t m = 0; m < sc.M; ++m) {
                const float* ar = a_ref.data() + static_cast<size_t>(m) * p.K;
                double acc = 0.0;
                for (uint32_t k = 0; k < p.K; ++k) {
                    acc += static_cast<double>(ar[k]) * static_cast<double>(b_col[k]);
                }
                const double g = static_cast<double>(got[static_cast<size_t>(m) * p.N + n]);
                row_dot[m] += acc * g;
                row_nr[m] += acc * acc;
                row_ng[m] += g * g;
                g_dot += acc * g;
                g_nr += acc * acc;
                g_ng += g * g;
                max_abs = std::max(max_abs, std::fabs(acc - g));
            }
        }
        double min_row_cos = 1.0;
        uint32_t worst_row = 0u;
        for (uint32_t m = 0; m < sc.M; ++m) {
            const double r_cos = (row_nr[m] > 0.0 && row_ng[m] > 0.0)
                                     ? (row_dot[m] / (std::sqrt(row_nr[m]) * std::sqrt(row_ng[m])))
                                     : 0.0;
            if (r_cos < min_row_cos) {
                min_row_cos = r_cos;
                worst_row = m;
            }
        }
        const double global_cos = (g_nr > 0.0 && g_ng > 0.0)
                                      ? (g_dot / (std::sqrt(g_nr) * std::sqrt(g_ng)))
                                      : 0.0;
        const bool ok = all_finite && (min_row_cos >= 0.999998) && (global_cos >= 0.999999);
        std::printf("%s | %s | %zu | %.6f | %.6f | %u | %.6f | %s\n",
                    sc.name, g2m::mme_geometry_name(geo), tmpl.descs.size() / 2u,
                    min_row_cos, global_cos, worst_row, max_abs, ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        check(all_finite, std::string("P0.2 L1 ") + sc.name + ": all C elements finite");
        check(min_row_cos >= 0.999998,
              std::string("P0.2 L1 ") + sc.name + ": min_row_cos " + std::to_string(min_row_cos) +
                  " >= 0.999998");
        check(global_cos >= 0.999999,
              std::string("P0.2 L1 ") + sc.name + ": global_cos " + std::to_string(global_cos) +
                  " >= 0.999999");
    }
    std::printf("test_mme_synth P0.2 silicon summary: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Track S O4/S4: Row-interleaved ldc=G*1024, stride_c=1024 L1 silicon matrix
// + 50 MHz DEVICE_TICK A/B benchmark vs dsv41_woa_transpose.
// ---------------------------------------------------------------------------
int run_row_interleaved_silicon(int module_id, bool bench_woa) {
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[test_mme_synth] cannot locate scal-g2m.json\n");
        return 1;
    }
    g2m::Device dev(module_id);
    g2m::Stream stream(dev);
    g2m::run_direct_anchor(dev, stream);
    g2m::DirectRuntime rt(dev);

    // Precompute fast dequant tables for FP8 bias 7 and bias 11.
    std::array<float, 256> fp8_deq_b7{}, fp8_deq_b11{};
    for (int i = 0; i < 256; ++i) {
        fp8_deq_b7[static_cast<size_t>(i)] = fp8_143_to_float(static_cast<uint8_t>(i), 7);
        fp8_deq_b11[static_cast<size_t>(i)] = fp8_143_to_float(static_cast<uint8_t>(i), 11);
    }
    auto bf16_to_f32 = [](uint16_t h) -> float {
        const uint32_t b = static_cast<uint32_t>(h) << 16;
        float f = 0.0f;
        std::memcpy(&f, &b, 4);
        return f;
    };
    auto f32_to_bf16_trunc = [](float x) -> uint16_t {
        uint32_t b = 0;
        std::memcpy(&b, &x, 4);
        return static_cast<uint16_t>(b >> 16);
    };

    // Build reusable LUTs for deterministic pseudo-random packed A and B elements.
    // A range: [-0.5, 0.5]; B range: [-0.03125, 0.03125] (fits F8 bias=11 & keeps K=4096 dot in [-5, 5]).
    std::array<uint16_t, 256> bf16_lut_a{}, bf16_lut_b{};
    std::array<uint8_t, 256> f8_lut_a{}, f8_lut_b{};
    for (int i = 0; i < 256; ++i) {
        const float u = (static_cast<float>(i) / 255.0f) - 0.5f;  // [-0.5, 0.5]
        bf16_lut_a[static_cast<size_t>(i)] = f32_to_bf16_trunc(u);
        bf16_lut_b[static_cast<size_t>(i)] = f32_to_bf16_trunc(u * 0.25f);
        f8_lut_a[static_cast<size_t>(i)] = float_to_fp8_143(u, 7);
        f8_lut_b[static_cast<size_t>(i)] = float_to_fp8_143(u * 0.0625f, 11);
    }

    auto run_row_interleaved_case = [&](const char* variant, uint32_t G, uint32_t M,
                                        DType dt_in, DType dt_out) {
        constexpr uint32_t K = 4096u;
        constexpr uint32_t N = 1024u;
        const bool is_v4a = (std::strcmp(variant, "V4A") == 0);
        const bool is_v4b = (std::strcmp(variant, "V4B") == 0);
        const bool is_v4c = (std::strcmp(variant, "V4C") == 0);

        GemmParams p{};
        p.M = M;
        p.K = K;
        p.N = N;
        p.dtype_in = dt_in;
        p.dtype_out = dt_out;
        p.trans_a = false;
        p.trans_b = false;
        p.batch = is_v4c ? 1u : G;
        p.lda = is_v4b ? (G * K) : 0u;
        p.stride_a = is_v4b ? int64_t(K) : -1ll;
        p.stride_b = is_v4c ? -1ll : int64_t(uint64_t(K) * N);
        p.ldc = G * N;
        p.stride_c = is_v4c ? -1ll : int64_t(N);
        if (dt_in == DType::F8) {
            p.fp8_bias_a = 7;
            p.fp8_bias_b = 11;
        }
        p.fp8_bias_out = (dt_out == DType::F8) ? 7 : 0;
        p.name = std::string(variant) + "_G" + std::to_string(G) + "_M" + std::to_string(M) +
                 "_" + dtype_tag(dt_in) + "_" + dtype_tag(dt_out);

        const MmeTemplate tmpl = MmeTemplate::synthesize(p);
        const MmeGeometry geo = MmeTemplate::select_geometry(p);

        const uint32_t active_groups = is_v4c ? 1u : G;
        const uint32_t target_gr = is_v4c ? (G > 1u ? 1u : 0u) : 0u;
        const size_t in_b = static_cast<size_t>(g2m::dtype_bytes(dt_in));
        const size_t out_b = static_cast<size_t>(g2m::dtype_bytes(dt_out));
        const size_t eff_ldc = static_cast<size_t>(G) * N;
        const size_t a_elems = static_cast<size_t>(active_groups) * M * K;
        const size_t b_elems = static_cast<size_t>(active_groups) * K * N;
        // Allocate 2 extra guard rows after row M-1 to verify zero trailing overwrite.
        const size_t guard_rows = 2u;
        const size_t c_elems = (static_cast<size_t>(M) + guard_rows) * eff_ldc;
        const size_t a_bytes = a_elems * in_b;
        const size_t b_bytes = b_elems * in_b;
        const size_t c_bytes = c_elems * out_b;

        g2m::DeviceBuffer dev_a(dev, std::max<size_t>(a_bytes, 128));
        g2m::DeviceBuffer dev_b(dev, std::max<size_t>(b_bytes, 128));
        g2m::DeviceBuffer dev_c(dev, std::max<size_t>(c_bytes, 128));
        g2m::HostBuffer host_a(dev, std::max<size_t>(a_bytes, 128));
        g2m::HostBuffer host_b(dev, std::max<size_t>(b_bytes, 128));
        g2m::HostBuffer host_c(dev, std::max<size_t>(c_bytes, 128));

        // Fill A and B directly in pinned host memory with deterministic distinct per-group data.
        uint32_t sa_seed = 0x13579u + G * 997u + M * 31u + (is_v4a ? 1u : (is_v4b ? 2u : 3u));
        uint32_t sb_seed = 0x2468au + G * 571u + M * 19u + (dt_in == DType::F8 ? 100u : 0u);
        if (dt_in == DType::BF16) {
            auto* pa = static_cast<uint16_t*>(host_a.data());
            auto* pb = static_cast<uint16_t*>(host_b.data());
            for (size_t i = 0; i < a_elems; ++i) pa[i] = bf16_lut_a[xorshift32(sa_seed) & 0xFFu];
            for (size_t i = 0; i < b_elems; ++i) pb[i] = bf16_lut_b[xorshift32(sb_seed) & 0xFFu];
        } else {
            auto* pa = static_cast<uint8_t*>(host_a.data());
            auto* pb = static_cast<uint8_t*>(host_b.data());
            for (size_t i = 0; i < a_elems; ++i) pa[i] = f8_lut_a[xorshift32(sa_seed) & 0xFFu];
            for (size_t i = 0; i < b_elems; ++i) pb[i] = f8_lut_b[xorshift32(sb_seed) & 0xFFu];
        }

        // Fill C with recognizable sentinel pattern (99.0 in BF16 or 15.0 in FP8_143 bias 7).
        const uint16_t sent_bf16 = f32_to_bf16_trunc(99.0f);
        const uint8_t sent_f8 = float_to_fp8_143(15.0f, 7);
        if (dt_out == DType::BF16) {
            auto* pc = static_cast<uint16_t*>(host_c.data());
            std::fill(pc, pc + c_elems, sent_bf16);
        } else {
            auto* pc = static_cast<uint8_t*>(host_c.data());
            std::fill(pc, pc + c_elems, sent_f8);
        }

        stream.upload(host_a, 0, dev_a, 0, a_bytes);
        stream.upload(host_b, 0, dev_b, 0, b_bytes);
        stream.upload(host_c, 0, dev_c, 0, c_bytes);
        stream.synchronize();

        g2m::DirectPlan plan(rt);
        const uint64_t c_base = dev_c.address() + (is_v4c ? (uint64_t(target_gr) * N * out_b) : 0ull);
        plan.add_mme(tmpl, dev_a.address(), dev_b.address(), c_base, c_base);
        (void)plan.run();

        stream.download(dev_c, 0, host_c, 0, c_bytes);
        stream.synchronize();

        // 1. Check 100% trailing sentinel guard rows untouched + V4C non-target group slots untouched + finiteness.
        size_t guard_stomps = 0;
        size_t non_target_stomps = 0;
        size_t non_finite = 0;
        if (dt_out == DType::BF16) {
            const auto* pc = static_cast<const uint16_t*>(host_c.data());
            for (size_t i = static_cast<size_t>(M) * eff_ldc; i < c_elems; ++i) {
                if (pc[i] != sent_bf16) ++guard_stomps;
            }
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t g = 0; g < G; ++g) {
                    const uint16_t* row = pc + static_cast<size_t>(m) * eff_ldc + static_cast<size_t>(g) * N;
                    if (is_v4c && g != target_gr) {
                        for (uint32_t n = 0; n < N; ++n) {
                            if (row[n] != sent_bf16) ++non_target_stomps;
                        }
                    } else {
                        for (uint32_t n = 0; n < N; ++n) {
                            if (!std::isfinite(bf16_to_f32(row[n]))) ++non_finite;
                        }
                    }
                }
            }
        } else {
            const auto* pc = static_cast<const uint8_t*>(host_c.data());
            for (size_t i = static_cast<size_t>(M) * eff_ldc; i < c_elems; ++i) {
                if (pc[i] != sent_f8) ++guard_stomps;
            }
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t g = 0; g < G; ++g) {
                    const uint8_t* row = pc + static_cast<size_t>(m) * eff_ldc + static_cast<size_t>(g) * N;
                    if (is_v4c && g != target_gr) {
                        for (uint32_t n = 0; n < N; ++n) {
                            if (row[n] != sent_f8) ++non_target_stomps;
                        }
                    } else {
                        for (uint32_t n = 0; n < N; ++n) {
                            if ((row[n] & 0x7Fu) == 0x7Fu) ++non_finite;
                        }
                    }
                }
            }
        }

        // 2. Build stratified row & column sample sets covering every MME tile boundary + edges.
        std::vector<uint32_t> sample_rows;
        if (M <= 16u) {
            for (uint32_t m = 0; m < M; ++m) sample_rows.push_back(m);
        } else {
            const std::array<uint32_t, 22> cand = {
                0u, 1u, 2u, 3u, 126u, 127u, 128u, 129u,
                254u, 255u, 256u, 257u, 510u, 511u, 512u, 513u,
                M / 2u - 1u, M / 2u, M - 4u, M - 3u, M - 2u, M - 1u,
            };
            for (uint32_t r : cand) {
                if (r < M && std::find(sample_rows.begin(), sample_rows.end(), r) == sample_rows.end()) {
                    sample_rows.push_back(r);
                }
            }
        }
        const std::array<uint32_t, 24> sample_cols = {
            0u, 1u, 2u, 3u, 63u, 64u, 127u, 128u,
            255u, 256u, 509u, 510u, 511u, 512u, 513u, 514u,
            639u, 640u, 767u, 768u, 1020u, 1021u, 1022u, 1023u,
        };

        auto read_a = [&](uint32_t g_idx, uint32_t m, uint32_t k) -> float {
            const size_t idx = is_v4b
                                   ? (static_cast<size_t>(m) * G * K + static_cast<size_t>(g_idx) * K + k)
                                   : (static_cast<size_t>(g_idx) * M * K + static_cast<size_t>(m) * K + k);
            if (dt_in == DType::BF16) {
                return bf16_to_f32(static_cast<const uint16_t*>(host_a.data())[idx]);
            }
            return fp8_deq_b7[static_cast<const uint8_t*>(host_a.data())[idx]];
        };
        auto read_b = [&](uint32_t g_idx, uint32_t k, uint32_t n) -> float {
            const size_t idx = static_cast<size_t>(g_idx) * K * N + static_cast<size_t>(k) * N + n;
            if (dt_in == DType::BF16) {
                return bf16_to_f32(static_cast<const uint16_t*>(host_b.data())[idx]);
            }
            return fp8_deq_b11[static_cast<const uint8_t*>(host_b.data())[idx]];
        };
        auto read_c = [&](uint32_t g_out, uint32_t m, uint32_t n) -> float {
            const size_t idx = static_cast<size_t>(m) * eff_ldc + static_cast<size_t>(g_out) * N + n;
            if (dt_out == DType::BF16) {
                return bf16_to_f32(static_cast<const uint16_t*>(host_c.data())[idx]);
            }
            return fp8_deq_b7[static_cast<const uint8_t*>(host_c.data())[idx]];
        };

        double min_grp_cos = 1.0;
        double max_abs_err = 0.0;
        uint32_t worst_g = 0u;
        for (uint32_t gi = 0; gi < active_groups; ++gi) {
            const uint32_t g_out = is_v4c ? target_gr : gi;
            double dot = 0.0, nr = 0.0, ng = 0.0;
            for (uint32_t m : sample_rows) {
                for (uint32_t n : sample_cols) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(read_a(gi, m, k)) * static_cast<double>(read_b(gi, k, n));
                    }
                    const double gv = static_cast<double>(read_c(g_out, m, n));
                    dot += acc * gv;
                    nr += acc * acc;
                    ng += gv * gv;
                    max_abs_err = std::max(max_abs_err, std::fabs(acc - gv));
                }
            }
            const double cs = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 0.0;
            if (cs < min_grp_cos) {
                min_grp_cos = cs;
                worst_g = g_out;
            }
        }

        const double cos_floor = (dt_out == DType::F8) ? 0.995 : 0.9999;
        const bool ok = (guard_stomps == 0u) && (non_target_stomps == 0u) &&
                        (non_finite == 0u) && (min_grp_cos >= cos_floor);
        std::printf("[S4 L1] %-28s geo=%-4s acts=%zu min_cos=%.6f (g=%u) max_abs=%.5f stomps=%zu/%zu %s\n",
                    p.name.c_str(), g2m::mme_geometry_name(geo), tmpl.descs.size() / 2u,
                    min_grp_cos, worst_g, max_abs_err, guard_stomps, non_target_stomps,
                    ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        check(guard_stomps == 0u, "S4 L1 " + p.name + ": zero trailing guard stomps");
        check(non_target_stomps == 0u, "S4 L1 " + p.name + ": zero cross-group stomps");
        check(non_finite == 0u, "S4 L1 " + p.name + ": all outputs finite");
        check(min_grp_cos >= cos_floor,
              "S4 L1 " + p.name + ": min_grp_cos " + std::to_string(min_grp_cos) +
                  " >= " + std::to_string(cos_floor));
    };

    const std::array<uint32_t, 7> Ms = {1u, 16u, 128u, 256u, 512u, 1024u, 4096u};
    const std::array<std::pair<DType, DType>, 3> dts = {{
        {DType::BF16, DType::BF16},
        {DType::F8, DType::BF16},
        {DType::F8, DType::F8},
    }};
    for (uint32_t G : {2u, 8u}) {
        for (const auto& [di, dout] : dts) {
            for (uint32_t M : Ms) {
                run_row_interleaved_case("V4A", G, M, di, dout);
                run_row_interleaved_case("V4B", G, M, di, dout);
                run_row_interleaved_case("V4C", G, M, di, dout);
            }
        }
    }

    if (bench_woa) {
        const std::string tpc_dir = g2m::resolve_tpc_obj_dir("", "dsv41_woa_transpose_gaudi2.o");
        const uint64_t k_tr = rt.load_tpc_elf(tpc_dir + "/dsv41_woa_transpose_gaudi2.o");
        rt.enable_device_tick_profiler(16384u);
        const double tick_mhz = rt.device_tick_mhz();
        std::printf("\n[S4 50MHz A/B] tick_mhz=%.5f tpc_dir=%s (3 warmup + 15 timed median)\n",
                    tick_mhz, tpc_dir.c_str());
        std::printf("| G | dt | M | tr+GxV4C_us | V4B_us | d_V4B_40L_us | GxB1+tr_us | V4A_us | GxV4C_only_us | d_V4A_vs_GxV4C_40L_us |\n");
        std::printf("| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");

        auto bench_plan_50mhz = [&](g2m::DirectPlan& pl) -> double {
            pl.prepare();
            for (int w = 0; w < 3; ++w) {
                rt.reset_device_tick_buffer();
                (void)pl.run();
            }
            std::vector<double> samples;
            samples.reserve(15);
            for (int i = 0; i < 15; ++i) {
                rt.reset_device_tick_buffer();
                const double wall_us = pl.run();
                const auto evs = rt.collect_device_ticks();
                bool any = false;
                uint32_t t0 = 0, t1 = 0;
                for (const auto& e : evs) {
                    if (!e.valid || !e.has_end) continue;
                    if (!any) {
                        t0 = e.t_start_min;
                        t1 = e.t_end_max;
                        any = true;
                    } else {
                        if (int32_t(e.t_start_min - t0) < 0) t0 = e.t_start_min;
                        if (int32_t(e.t_end_max - t1) > 0) t1 = e.t_end_max;
                    }
                }
                const double us = any ? (static_cast<double>(uint32_t(t1 - t0)) / tick_mhz) : wall_us;
                samples.push_back(us);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        auto mk_t3 = [](uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
            g2m::DirectTpcTensor t{};
            t.addr = addr;
            t.dtype = dt;
            t.dims = 3;
            t.sizes[0] = d0;
            t.sizes[1] = d1;
            t.sizes[2] = d2;
            return t;
        };

        // Pre-allocate worst-case scratch buffers (G=8, M=1024, BF16).
        constexpr uint32_t kMaxG = 8u, kMaxM = 1024u, K = 4096u, N = 1024u;
        g2m::DeviceBuffer buf_o(dev, uint64_t(kMaxG) * kMaxM * K * 2ull);
        g2m::DeviceBuffer buf_ogrp(dev, uint64_t(kMaxG) * kMaxM * K * 2ull);
        g2m::DeviceBuffer buf_w(dev, uint64_t(kMaxG) * K * N * 2ull);
        g2m::DeviceBuffer buf_c1(dev, uint64_t(kMaxG) * kMaxM * N * 2ull);
        g2m::DeviceBuffer buf_c2(dev, uint64_t(kMaxG) * kMaxM * N * 2ull);
        stream.zero(buf_o, 0, uint64_t(kMaxG) * kMaxM * K * 2ull);
        stream.zero(buf_ogrp, 0, uint64_t(kMaxG) * kMaxM * K * 2ull);
        stream.zero(buf_w, 0, uint64_t(kMaxG) * K * N * 2ull);
        stream.zero(buf_c1, 0, uint64_t(kMaxG) * kMaxM * N * 2ull);
        stream.zero(buf_c2, 0, uint64_t(kMaxG) * kMaxM * N * 2ull);
        stream.synchronize();

        const std::array<uint32_t, 12> bMs = {1u, 4u, 6u, 8u, 12u, 16u, 24u, 48u, 96u, 128u, 256u, 512u};
        for (uint32_t G : {2u, 8u}) {
            for (DType di : {DType::BF16, DType::F8}) {
                const uint64_t in_b = static_cast<uint64_t>(g2m::dtype_bytes(di));
                for (uint32_t M : bMs) {
                    auto mk_p = [&](uint32_t batch, uint32_t lda, int64_t sa, uint32_t ldc, int64_t sc) {
                        GemmParams p{};
                        p.M = M; p.K = K; p.N = N;
                        p.dtype_in = di; p.dtype_out = DType::BF16;
                        p.trans_a = false; p.trans_b = false;
                        p.batch = batch; p.lda = lda; p.stride_a = sa;
                        p.stride_b = (batch > 1u) ? int64_t(uint64_t(K) * N) : -1ll;
                        p.ldc = ldc; p.stride_c = sc;
                        if (di == DType::F8) { p.fp8_bias_a = 7; p.fp8_bias_b = 11; }
                        return p;
                    };
                    const MmeTemplate t_v4a = MmeTemplate::synthesize(mk_p(G, 0u, -1ll, G * N, int64_t(N)));
                    const MmeTemplate t_v4b = MmeTemplate::synthesize(mk_p(G, G * K, int64_t(K), G * N, int64_t(N)));
                    const MmeTemplate t_v4c = MmeTemplate::synthesize(mk_p(1u, 0u, -1ll, G * N, -1ll));
                    const MmeTemplate t_b1  = MmeTemplate::synthesize(mk_p(1u, 0u, -1ll, 0u, -1ll));

                    // 1. V4B (dual_io_ldc, 0 transpose)
                    g2m::DirectPlan pl_v4b(rt);
                    pl_v4b.set_prof_tag("v4b");
                    pl_v4b.add_mme(t_v4b, buf_o.address(), buf_w.address(), buf_c1.address());
                    const double us_v4b = bench_plan_50mhz(pl_v4b);

                    // 2. V4A (out_ldc, 0 transpose)
                    g2m::DirectPlan pl_v4a(rt);
                    pl_v4a.set_prof_tag("v4a");
                    pl_v4a.add_mme(t_v4a, buf_ogrp.address(), buf_w.address(), buf_c1.address());
                    const double us_v4a = bench_plan_50mhz(pl_v4a);

                    // 3. G x V4C only (no transpose, current Prefill pattern)
                    g2m::DirectPlan pl_gxc(rt);
                    pl_gxc.set_prof_tag("gxv4c");
                    const uint64_t a_grp_b = uint64_t(M) * K * in_b;
                    const uint64_t w_grp_b = uint64_t(K) * N * in_b;
                    for (uint32_t gr = 0; gr < G; ++gr) {
                        pl_gxc.add_mme(t_v4c,
                                       buf_ogrp.address() + gr * a_grp_b,
                                       buf_w.address() + gr * w_grp_b,
                                       buf_c1.address() + gr * uint64_t(N) * 2ull);
                    }
                    const double us_gxc = bench_plan_50mhz(pl_gxc);

                    double us_tr_gxc = 0.0;
                    double us_gxb1_tr = 0.0;
                    if (di == DType::BF16) {
                        // 4. tr(sc_.o -> sc_.o_grp) + G x V4C (exact current Decode/Verify BF16 path!)
                        g2m::DirectPlan pl_dec(rt);
                        pl_dec.set_prof_tag("tr_gxv4c");
                        g2m::DirectTpcTensor t_tr0[2] = {
                            mk_t3(buf_o.address(), DType::BF16, K, G, M),
                            mk_t3(buf_ogrp.address(), DType::BF16, K, M, G),
                        };
                        pl_dec.add_tpc(k_tr, t_tr0, {}, (K / 128u) * G * M, 24, -1, 0, 0);
                        for (uint32_t gr = 0; gr < G; ++gr) {
                            pl_dec.add_mme(t_v4c,
                                           buf_ogrp.address() + gr * a_grp_b,
                                           buf_w.address() + gr * w_grp_b,
                                           buf_c1.address() + gr * uint64_t(N) * 2ull,
                                           0ull, (gr == 0u) ? 0 : -1, (gr == 0u) ? 24u : 0u, -1);
                        }
                        us_tr_gxc = bench_plan_50mhz(pl_dec);

                        // 5. G x b1(contiguous) + tr(sc_.o_proj_grp -> sc_.o_proj) (exact current DFly2 path!)
                        g2m::DirectPlan pl_dfly(rt);
                        pl_dfly.set_prof_tag("gxb1_tr");
                        const uint64_t c_grp_b = uint64_t(M) * N * 2ull;
                        for (uint32_t gr = 0; gr < G; ++gr) {
                            pl_dfly.add_mme(t_b1,
                                            buf_ogrp.address() + gr * a_grp_b,
                                            buf_w.address() + gr * w_grp_b,
                                            buf_c2.address() + gr * c_grp_b,
                                            0ull, -1, 0u, 0);
                        }
                        g2m::DirectTpcTensor t_tr1[2] = {
                            mk_t3(buf_c2.address(), DType::BF16, N, M, G),
                            mk_t3(buf_c1.address(), DType::BF16, N, G, M),
                        };
                        pl_dfly.add_tpc(k_tr, t_tr1, {}, (N / 128u) * G * M, 24, 0, t_b1.signal_count * G, -1);
                        us_gxb1_tr = bench_plan_50mhz(pl_dfly);
                    }

                    const double d_v4b_40l = (di == DType::BF16) ? ((us_v4b - us_tr_gxc) * 40.0) : 0.0;
                    const double d_v4a_40l = (us_v4a - us_gxc) * 40.0;
                    std::printf("| %u | %s | %u | %.2f | %.2f | %+.1f | %.2f | %.2f | %.2f | %+.1f |\n",
                                G, dtype_tag(di), M,
                                us_tr_gxc, us_v4b, d_v4b_40l, us_gxb1_tr, us_v4a, us_gxc, d_v4a_40l);
                    std::fflush(stdout);
                }
            }
        }
    }

    std::printf("test_mme_synth row-interleaved silicon summary: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

int run_e8a_silicon(int module_id, const std::string& desc_dir) {
    if (!g2m::DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "[test_mme_synth] cannot locate scal-g2m.json\n");
        return 2;
    }
    g2m::Device dev(module_id);
    g2m::Stream stream(dev);
    g2m::run_direct_anchor(dev, stream);
    g2m::DirectRuntime rt(dev);

    const std::string dir = desc_dir.empty() ? "mme_descs" : desc_dir;
    static const uint32_t kMs[] = {6u, 12u, 24u, 48u, 96u, 128u, 256u, 512u};
    constexpr uint32_t K = 5120u;
    constexpr uint32_t N_QA = 1280u;
    constexpr uint32_t N_KV = 512u;
    constexpr uint32_t N_ALL = N_QA + N_KV;

    // Generate weights once so all M reuse identical B_wqa / B_wkv / B_merged.
    const std::vector<float> bqa_f = gen_host_values(size_t(K) * N_QA, DType::BF16, 0xA101u);
    const std::vector<float> bkv_f = gen_host_values(size_t(K) * N_KV, DType::BF16, 0xB202u);
    std::vector<uint8_t> bqa_b = pack_values(bqa_f, DType::BF16);
    std::vector<uint8_t> bkv_b = pack_values(bkv_f, DType::BF16);
    std::vector<uint8_t> bmg_b(size_t(K) * N_ALL * 2u, 0u);
    for (uint32_t k = 0; k < K; ++k) {
        std::memcpy(bmg_b.data() + size_t(k) * N_ALL * 2u,
                    bqa_b.data() + size_t(k) * N_QA * 2u, N_QA * 2u);
        std::memcpy(bmg_b.data() + (size_t(k) * N_ALL + N_QA) * 2u,
                    bkv_b.data() + size_t(k) * N_KV * 2u, N_KV * 2u);
    }

    g2m::DeviceBuffer dev_bqa(dev, bqa_b.size());
    g2m::DeviceBuffer dev_bkv(dev, bkv_b.size());
    g2m::DeviceBuffer dev_bmg1(dev, bmg_b.size());
    g2m::DeviceBuffer dev_bmg2(dev, bmg_b.size());
    g2m::HostBuffer host_b(dev, bmg_b.size());
    std::memcpy(host_b.data(), bqa_b.data(), bqa_b.size());
    stream.upload(host_b, 0, dev_bqa, 0, bqa_b.size());
    stream.synchronize();
    std::memcpy(host_b.data(), bkv_b.data(), bkv_b.size());
    stream.upload(host_b, 0, dev_bkv, 0, bkv_b.size());
    stream.synchronize();
    std::memcpy(host_b.data(), bmg_b.data(), bmg_b.size());
    stream.upload(host_b, 0, dev_bmg1, 0, bmg_b.size());
    stream.upload(host_b, 0, dev_bmg2, 0, bmg_b.size());
    stream.synchronize();

    auto ulp_diff = [](uint16_t a, uint16_t b) -> int {
        auto to_ord = [](uint16_t u) -> int32_t {
            return (u & 0x8000u) ? -int32_t(u & 0x7fffu) : int32_t(u);
        };
        return std::abs(to_ord(a) - to_ord(b));
    };

    for (uint32_t M : kMs) {
        const std::vector<float> a_f = gen_host_values(size_t(M) * K, DType::BF16, 0xC303u + M);
        const std::vector<uint8_t> a_b = pack_values(a_f, DType::BF16);
        const size_t cqa_sz = size_t(M) * N_QA * 2u;
        const size_t ckv_sz = size_t(M) * N_KV * 2u;
        const size_t cmg_sz = size_t(M) * N_ALL * 2u;
        g2m::DeviceBuffer dev_a(dev, a_b.size());
        g2m::DeviceBuffer dev_cqa(dev, cqa_sz);
        g2m::DeviceBuffer dev_ckv(dev, ckv_sz);
        g2m::DeviceBuffer dev_cmg(dev, cmg_sz);
        g2m::DeviceBuffer dev_ckvs(dev, ckv_sz);
        g2m::HostBuffer host_a(dev, a_b.size());
        g2m::HostBuffer host_cqa(dev, cqa_sz);
        g2m::HostBuffer host_ckv(dev, ckv_sz);
        g2m::HostBuffer host_cmg(dev, cmg_sz);
        g2m::HostBuffer host_ckvs(dev, ckv_sz);
        std::memcpy(host_a.data(), a_b.data(), a_b.size());
        stream.upload(host_a, 0, dev_a, 0, a_b.size());
        stream.zero(dev_cqa, 0, cqa_sz);
        stream.zero(dev_ckv, 0, ckv_sz);
        stream.zero(dev_cmg, 0, cmg_sz);
        stream.zero(dev_ckvs, 0, ckv_sz);
        stream.synchronize();

        const std::string qa_name = (M >= 128u) ? ("p_wq_a_" + std::to_string(M)) : ("d_wqa_t" + std::to_string(M));
        const std::string kv_name = (M >= 128u) ? ("p_wkv_" + std::to_string(M)) : ("d_wkv_t" + std::to_string(M));
        const MmeTemplate t_qa = MmeTemplate::load_dir(dir + "/" + qa_name + "/mme_debug");
        const MmeTemplate t_kv = MmeTemplate::load_dir(dir + "/" + kv_name + "/mme_debug");

        GemmParams p{};
        p.M = M; p.K = K; p.N = N_ALL;
        p.dtype_in = DType::BF16; p.dtype_out = DType::BF16;
        p.trans_a = false; p.trans_b = false;
        p.geometry = MmeGeometry::G_4w1h;
        p.name = "w48_e8a_wqkv_m" + std::to_string(M);
        const MmeTemplate t_mg = MmeTemplate::synthesize(p);

        {
            g2m::DirectPlan pl(rt);
            pl.add_mme(t_qa, dev_a.address(), dev_bqa.address(), dev_cqa.address(), dev_cqa.address());
            pl.add_mme(t_kv, dev_a.address(), dev_bkv.address(), dev_ckv.address(), dev_ckv.address());
            (void)pl.run();
        }
        {
            // Test both initial address AND patch_addr(1, dev_bmg2) to verify off_b addends!
            g2m::DirectPlan pl(rt);
            pl.add_mme(t_mg, dev_a.address(), dev_bmg1.address(), dev_cmg.address(), dev_cmg.address(),
                       -1, 0u, -1, {-1, 1, -1, -1});
            pl.prepare();
            pl.patch_addr(1, dev_bmg2.address());
            (void)pl.run();
        }
        stream.download(dev_cqa, 0, host_cqa, 0, cqa_sz);
        stream.download(dev_ckv, 0, host_ckv, 0, ckv_sz);
        stream.download(dev_cmg, 0, host_cmg, 0, cmg_sz);
        stream.synchronize();

        const auto* u_qa = static_cast<const uint16_t*>(host_cqa.data());
        const auto* u_kv = static_cast<const uint16_t*>(host_ckv.data());
        const auto* u_mg = static_cast<const uint16_t*>(host_cmg.data());
        auto bf16_to_f32 = [](uint16_t u) -> float {
            uint32_t bits = uint32_t(u) << 16;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        size_t qa_diff = 0, kv_diff = 0;
        int qa_max_ulp = 0, kv_max_ulp = 0;
        float qa_max_abs = 0.0f, kv_max_abs = 0.0f;
        std::vector<float> v_qa_syn, v_qa_mg, v_kv_syn, v_kv_mg;
        v_qa_syn.reserve(size_t(M) * N_QA); v_qa_mg.reserve(size_t(M) * N_QA);
        v_kv_syn.reserve(size_t(M) * N_KV); v_kv_mg.reserve(size_t(M) * N_KV);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N_QA; ++n) {
                const uint16_t a = u_qa[size_t(m) * N_QA + n];
                const uint16_t b = u_mg[size_t(m) * N_ALL + n];
                const float fa = bf16_to_f32(a), fb = bf16_to_f32(b);
                v_qa_syn.push_back(fa); v_qa_mg.push_back(fb);
                if (a != b) {
                    ++qa_diff;
                    qa_max_ulp = std::max(qa_max_ulp, ulp_diff(a, b));
                    qa_max_abs = std::max(qa_max_abs, std::fabs(fa - fb));
                }
            }
            for (uint32_t n = 0; n < N_KV; ++n) {
                const uint16_t a = u_kv[size_t(m) * N_KV + n];
                const uint16_t b = u_mg[size_t(m) * N_ALL + N_QA + n];
                const float fa = bf16_to_f32(a), fb = bf16_to_f32(b);
                v_kv_syn.push_back(fa); v_kv_mg.push_back(fb);
                if (a != b) {
                    ++kv_diff;
                    kv_max_ulp = std::max(kv_max_ulp, ulp_diff(a, b));
                    kv_max_abs = std::max(kv_max_abs, std::fabs(fa - fb));
                }
            }
        }
        const double qa_cos = cosine_sim(v_qa_syn, v_qa_mg);
        const double kv_cos = cosine_sim(v_kv_syn, v_kv_mg);
        std::printf("[E8a-SILICON] M=%3u | wqa: diff=%zu/%zu cos=%.8f max_abs=%.3e max_ulp=%d | wkv: diff=%zu/%zu cos=%.8f max_abs=%.3e max_ulp=%d\n",
                    M, qa_diff, size_t(M) * N_QA, qa_cos, qa_max_abs, qa_max_ulp,
                    kv_diff, size_t(M) * N_KV, kv_cos, kv_max_abs, kv_max_ulp);
        check(qa_cos >= 0.999999 && qa_max_abs <= 0.125f,
              "E8a wqa M=" + std::to_string(M) + " cos=" + std::to_string(qa_cos) + " max_abs=" + std::to_string(qa_max_abs));
        check(kv_cos >= 0.999999 && kv_max_abs <= 0.125f,
              "E8a wkv M=" + std::to_string(M) + " cos=" + std::to_string(kv_cos) + " max_abs=" + std::to_string(kv_max_abs));

        if (M == 6u || M == 12u || M == 48u || M >= 128u) {
            const bool small_k2560 = (M < 128u);
            GemmParams pqa{};
            pqa.M = M; pqa.K = K; pqa.N = N_QA; pqa.ldb = N_ALL;
            pqa.dtype_in = DType::BF16; pqa.dtype_out = DType::BF16;
            pqa.trans_a = false; pqa.trans_b = false;
            pqa.geometry = small_k2560 ? MmeGeometry::G_4w1h : MmeGeometry::Auto;
            pqa.force_k_chunk = small_k2560 ? 2560u : 0u;
            pqa.name = "w48_e8a_wqa_s1792_m" + std::to_string(M);
            const MmeTemplate t_qa_s = MmeTemplate::synthesize(pqa);
            g2m::DeviceBuffer dev_cqas(dev, cqa_sz);
            g2m::HostBuffer host_cqas(dev, cqa_sz);
            stream.zero(dev_cqas, 0, cqa_sz);
            stream.synchronize();
            {
                g2m::DirectPlan pl(rt);
                pl.add_mme(t_qa_s, dev_a.address(), dev_bmg1.address(),
                           dev_cqas.address(), dev_cqas.address(), -1, 0u, -1, {-1, 1, -1, -1});
                pl.prepare();
                pl.patch_addr(1, dev_bmg2.address());
                (void)pl.run();
            }
            stream.download(dev_cqas, 0, host_cqas, 0, cqa_sz);
            stream.synchronize();
            const auto* u_qas = static_cast<const uint16_t*>(host_cqas.data());
            size_t qas_diff = 0;
            int qas_max_ulp = 0;
            for (size_t i = 0; i < size_t(M) * N_QA; ++i) {
                if (u_qa[i] != u_qas[i]) { ++qas_diff; qas_max_ulp = std::max(qas_max_ulp, ulp_diff(u_qa[i], u_qas[i])); }
            }
            std::printf("[E8a-SILICON] M=%3u | wqa_s1792(%s): diff=%zu/%zu max_ulp=%d descs=%zu\n",
                        M, small_k2560 ? "G_4w1h,k2560" : "Auto", qas_diff, size_t(M) * N_QA, qas_max_ulp, t_qa_s.descs.size());
            check(qas_max_ulp == 0, "E8a wqa_s1792 M=" + std::to_string(M) + " max_ulp=" + std::to_string(qas_max_ulp));

            GemmParams ps{};
            ps.M = M; ps.K = K; ps.N = N_KV; ps.ldb = N_ALL;
            ps.dtype_in = DType::BF16; ps.dtype_out = DType::BF16;
            ps.trans_a = false; ps.trans_b = false;
            ps.geometry = MmeGeometry::G_4w1h;
            ps.name = "w48_e8a_wkv_s1792_m" + std::to_string(M);
            const MmeTemplate t_s = MmeTemplate::synthesize(ps);
            g2m::DirectPlan pl(rt);
            pl.add_mme(t_s, dev_a.address(), dev_bmg1.address() + uint64_t(N_QA) * 2ull,
                       dev_ckvs.address(), dev_ckvs.address(), -1, 0u, -1, {-1, 1, -1, -1});
            pl.prepare();
            pl.patch_addr(1, dev_bmg2.address() + uint64_t(N_QA) * 2ull);
            (void)pl.run();
            stream.download(dev_ckvs, 0, host_ckvs, 0, ckv_sz);
            stream.synchronize();
            const auto* u_ks = static_cast<const uint16_t*>(host_ckvs.data());
            size_t ks_diff = 0;
            int ks_max_ulp = 0;
            for (size_t i = 0; i < size_t(M) * N_KV; ++i) {
                if (u_kv[i] != u_ks[i]) { ++ks_diff; ks_max_ulp = std::max(ks_max_ulp, ulp_diff(u_kv[i], u_ks[i])); }
            }
            std::printf("[E8a-SILICON] M=%3u | wkv_s1792: diff=%zu/%zu max_ulp=%d\n",
                        M, ks_diff, size_t(M) * N_KV, ks_max_ulp);
            check(ks_max_ulp == 0, "E8a wkv_s1792 M=" + std::to_string(M) + " max_ulp=" + std::to_string(ks_max_ulp));
        }
    }
    std::printf("test_mme_synth E8a silicon summary: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bool silicon = false;
    bool p01_silicon = false;
    bool p02_silicon = false;
    bool row_interleaved_silicon = false;
    bool e8a_silicon = false;
    bool bench_tb = false;
    bool bench_woa = false;
    int module_id = 0;
    std::string compare_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--silicon") {
            silicon = true;
        } else if (arg == "--p01-silicon") {
            p01_silicon = true;
        } else if (arg == "--p02-silicon") {
            p02_silicon = true;
        } else if (arg == "--row-interleaved-silicon") {
            row_interleaved_silicon = true;
        } else if (arg == "--e8a-silicon") {
            e8a_silicon = true;
        } else if (arg == "--bench-tb") {
            bench_tb = true;
        } else if (arg == "--bench-woa") {
            bench_woa = true;
        } else if (arg == "--module") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[test_mme_synth] --module requires a value\n");
                return 2;
            }
            module_id = std::atoi(argv[++i]);
            if (module_id < 0 || module_id > 3) {
                std::fprintf(stderr, "[test_mme_synth] --module must be in {0,1,2,3}, got %d\n", module_id);
                return 2;
            }
        } else if (arg == "--compare-dir") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[test_mme_synth] --compare-dir requires a path\n");
                return 2;
            }
            compare_dir = argv[++i];
        } else {
            std::fprintf(stderr, "[test_mme_synth] unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (e8a_silicon) {
        return run_e8a_silicon(module_id, compare_dir);
    }

    if (p01_silicon) {
        return run_p01_silicon(module_id);
    }
    if (p02_silicon) {
        return run_p02_silicon(module_id);
    }
    if (row_interleaved_silicon) {
        return run_row_interleaved_silicon(module_id, bench_woa);
    }
    if (silicon) {
        return run_l1_silicon(module_id, compare_dir, bench_tb);
    }
    // Host-only Wave M5-P0.1 / M5-P0.2 template-table validation runs before the L0 CPU matrix;
    // it shares g_checks/g_failures, so run_l0_cpu() reports the combined verdict.
    // Phase 4A W4.8 (E8-a): verify synthesized 4c BF16 merged wqkv (N=1792, G_4w1h) & strided YOCO wkv (ldb=1792).
    {
        static const uint32_t kWqkvM[] = {6u, 12u, 16u, 24u, 48u, 96u, 128u, 256u, 512u};
        for (uint32_t M : kWqkvM) {
            GemmParams p{};
            p.M = M;
            p.K = 5120u;
            p.N = 1792u;
            p.dtype_in = DType::BF16;
            p.dtype_out = DType::BF16;
            p.trans_a = false;
            p.trans_b = false;
            p.geometry = MmeGeometry::G_4w1h;
            p.name = "w48_e8a_wqkv_m" + std::to_string(M);
            const MmeTemplate t = MmeTemplate::synthesize(p);
            const std::string tag = "w48_e8a_wqkv_m" + std::to_string(M);
            check(t.signal_count > 0u, (tag + " signal_count>0").c_str());
            check(t.engine_mask == 3u, (tag + " engine_mask==3").c_str());
            check(!t.descs.empty() && (t.descs.size() % 2u) == 0u, (tag + " even dual-MME waves").c_str());
        }
        static const uint32_t kWkvM[] = {6u, 12u, 48u, 128u, 256u, 512u};
        for (uint32_t M : kWkvM) {
            const bool small_k2560 = (M < 128u);
            GemmParams pqa{};
            pqa.M = M;
            pqa.K = 5120u;
            pqa.N = 1280u;
            pqa.ldb = 1792u;
            pqa.dtype_in = DType::BF16;
            pqa.dtype_out = DType::BF16;
            pqa.trans_a = false;
            pqa.trans_b = false;
            pqa.geometry = small_k2560 ? MmeGeometry::G_4w1h : MmeGeometry::Auto;
            pqa.force_k_chunk = small_k2560 ? 2560u : 0u;
            pqa.name = "w48_e8a_wqa_s1792_m" + std::to_string(M);
            const MmeTemplate tqa = MmeTemplate::synthesize(pqa);
            const std::string tag_qa = "w48_e8a_wqa_s1792_m" + std::to_string(M);
            check(tqa.signal_count > 0u, (tag_qa + " signal_count>0").c_str());
            if (small_k2560) {
                check(tqa.descs.size() == 4u, (tag_qa + " 2x2560 k-chunk acts").c_str());
            }

            GemmParams p{};
            p.M = M;
            p.K = 5120u;
            p.N = 512u;
            p.ldb = 1792u;
            p.dtype_in = DType::BF16;
            p.dtype_out = DType::BF16;
            p.trans_a = false;
            p.trans_b = false;
            p.geometry = MmeGeometry::G_4w1h;
            p.name = "w48_e8a_wkv_s1792_m" + std::to_string(M);
            const MmeTemplate t = MmeTemplate::synthesize(p);
            const std::string tag = "w48_e8a_wkv_s1792_m" + std::to_string(M);
            check(t.signal_count > 0u, (tag + " signal_count>0").c_str());
        }
    }
    run_l0_m5_p01_templates();
    run_l0_m5_p02_templates();
    run_l0_m5_y3_templates();
    return run_l0_cpu();
}
