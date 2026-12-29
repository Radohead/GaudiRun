#include "dsv41_internal.hpp"
#include "g2m/git_commit.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include <nlohmann/json.hpp>

namespace g2m {
using namespace dsv41_detail;

namespace {

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_predeq_mxfp8_tensor(const std::string& name) {
    if (!ends_with(name, ".w") && !ends_with(name, ".s")) return false;
    return name.find(".attn.wq_a.") != std::string::npos ||
           name.find(".attn.wkv.") != std::string::npos ||
           name.find(".attn.wq_b.") != std::string::npos ||
           name.find(".attn.wo_a.") != std::string::npos ||
           name.find(".attn.wo_b.") != std::string::npos ||
           name.find(".shared.w13.") != std::string::npos ||
           name.find(".shared.w2.") != std::string::npos ||
           name.find(".engram.wkv.") != std::string::npos ||
           name.find(".idx.wq_b.") != std::string::npos ||
           name == "mtp0.main_proj.w" || name == "mtp0.main_proj.s";
}

std::unique_ptr<WeightPack> open_ep_pack(const std::string& dir, const std::string& pfx, int world_size, int rank) {
    const std::string exact = dir + "/" + pfx + "_ep" + std::to_string(world_size) + "_r" + std::to_string(rank) + ".g2w";
    if (std::filesystem::exists(exact)) {
        return std::make_unique<WeightPack>(exact);
    }
    // Zero-repack 4-card EP4 fallback: merge adjacent EP8 shards r{2r} + r{2r+1} directly on load!
    if (world_size == 4) {
        const std::string a = dir + "/" + pfx + "_ep8_r" + std::to_string(rank * 2) + ".g2w";
        const std::string b = dir + "/" + pfx + "_ep8_r" + std::to_string(rank * 2 + 1) + ".g2w";
        if (std::filesystem::exists(a) && std::filesystem::exists(b)) {
            return std::make_unique<WeightPack>(a, b);
        }
    }
    throw std::runtime_error("dsv41: cannot find EP weight pack " + exact);
}

std::filesystem::path executable_dir() {
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return (!ec && !exe.empty()) ? exe.parent_path() : std::filesystem::path{};
}

std::filesystem::path resolve_tools_dir(const std::string& tpc_dir) {
    std::vector<std::filesystem::path> cands;
    if (!tpc_dir.empty()) {
        const std::filesystem::path tp(tpc_dir);
        cands.push_back(tp.parent_path() / "tools");
        cands.push_back(tp.parent_path().parent_path() / "tools");
    }
    const auto exe_dir = executable_dir();
    if (!exe_dir.empty()) {
        cands.push_back(exe_dir.parent_path() / "tools");
        cands.push_back(exe_dir / "tools");
    }
    cands.emplace_back("tools");
    cands.push_back(std::filesystem::path(G2M_TPC_OBJ_DIR).parent_path().parent_path() / "tools");
    for (const auto& dir : cands) {
        std::error_code ec;
        if (std::filesystem::exists(dir / "scal-g2m.json", ec) ||
            std::filesystem::exists(dir / "dsv41_ep4_eplb4.json", ec)) {
            return dir;
        }
    }
    return std::filesystem::path(G2M_TPC_OBJ_DIR).parent_path().parent_path() / "tools";
}

}  // namespace

MmeTemplate Dsv41Engine::synth_woa_bf16_v4(uint32_t M, uint32_t G, bool dual_io) {
    GemmParams p{};
    p.M = M;
    p.K = 4096u;
    p.N = uint32_t(kOLora);
    p.dtype_in = DType::BF16;
    p.dtype_out = DType::BF16;
    p.trans_a = false;
    p.trans_b = false;
    p.batch = G;
    p.lda = dual_io ? (G * 4096u) : 0u;
    p.stride_a = dual_io ? 4096ll : -1ll;
    p.stride_b = 4096ll * int64_t(kOLora);
    p.ldc = G * uint32_t(kOLora);
    p.stride_c = int64_t(kOLora);
    p.name = std::string(dual_io ? "dsv41_woa_v4b_g" : "dsv41_woa_v4a_g") +
             std::to_string(G) + "_m" + std::to_string(M);
    return MmeTemplate::synthesize(p);
}

// Phase 4A W4.8 (E8-a): merged 4c BF16 wq_a (1280x5120) + wkv (512x5120) -> [K=5120, N=1792].
// G_4w1h guarantees 4 x 512-col tiles = 2 exact dual-MME waves for ALL M (no odd 7-tile 2w2h at M>=256).
MmeTemplate Dsv41Engine::synth_bf16_wqkv(uint32_t M) {
    GemmParams p{};
    p.M = M;
    p.K = uint32_t(kDim);
    p.N = uint32_t(kQLora + kHeadDim);
    p.dtype_in = DType::BF16;
    p.dtype_out = DType::BF16;
    p.trans_a = false;
    p.trans_b = false;
    p.geometry = MmeGeometry::G_4w1h;
    p.name = "dsv41_bf16_wqkv_m" + std::to_string(M);
    return MmeTemplate::synthesize(p);
}

// Phase 4A W4.8 (E8-a): strided wq_a sub-block with ldb = 1792 (0-ULP vs Synapse: Auto->2w2h for M>=128, G_4w1h+k2560 for C1/B2/pf48).
MmeTemplate Dsv41Engine::synth_bf16_wqa_strided(uint32_t M, MmeGeometry geo, uint32_t force_k_chunk) {
    GemmParams p{};
    p.M = M;
    p.K = uint32_t(kDim);
    p.N = uint32_t(kQLora);
    p.ldb = uint32_t(kQLora + kHeadDim);
    p.dtype_in = DType::BF16;
    p.dtype_out = DType::BF16;
    p.trans_a = false;
    p.trans_b = false;
    p.geometry = geo;
    p.force_k_chunk = force_k_chunk;
    p.name = "dsv41_bf16_wqa_s1792_m" + std::to_string(M);
    return MmeTemplate::synthesize(p);
}

// Phase 4A W4.8 (E8-a) + Wave 1.5 R1-3: prefill M>=128 & YOCO qkv_kv_only read merged wkv with ldb = 1792.
// MmeGeometry::Auto selects G_2w2h for narrow N=512, M<=128 (both MME engines active!).
MmeTemplate Dsv41Engine::synth_bf16_wkv_strided(uint32_t M) {
    GemmParams p{};
    p.M = M;
    p.K = uint32_t(kDim);
    p.N = uint32_t(kHeadDim);
    p.ldb = uint32_t(kQLora + kHeadDim);
    p.dtype_in = DType::BF16;
    p.dtype_out = DType::BF16;
    p.trans_a = false;
    p.trans_b = false;
    p.geometry = MmeGeometry::Auto;
    p.name = "dsv41_bf16_wkv_s1792_m" + std::to_string(M);
    return MmeTemplate::synthesize(p);
}

Dsv41Engine::Dsv41Engine(const Dsv41Config& cfg,
                         const Device& dev,
                         const Stream& syn_st,
                         DirectRuntime& rt,
                         EpCommunicator* comm,
                         EpCommunicator* tp_comm,
                         EpCommunicator* dp_comm)
    : cfg_(cfg), dev_(dev), syn_st_(syn_st), rt_(rt), comm_(comm), tp_comm_(tp_comm), dp_comm_(dp_comm) {
    // Phase 4A W2 follow-up: clamp --max-prefill to [2..256] BEFORE any use of cfg_.max_prefill_tokens
    // (pf_macro_T_ selection below and init_scratch_impl() T/TG sizing). SP4 macro prefill auto-scales to
    // pf_macro_T=2048/rank independently, so values > 256 only waste scratch HBM and squeeze R_dec/hbmL.
    {
        const int req_max_pf = cfg_.max_prefill_tokens;
        const Dsv41MaxPrefillNorm pf_norm = normalize_dsv41_max_prefill_tokens(req_max_pf);
        cfg_.max_prefill_tokens = pf_norm.effective;
        if (cfg_.rank == 0 && (pf_norm.clamped_high || pf_norm.clamped_low)) {
            std::printf("[dsv41][WARN] --max-prefill=%d clamped -> %d (SP4 macro prefill auto-scales to pf_macro_T=2048/rank; values >256 only waste scratch HBM and squeeze R_dec/hbmL)\n",
                        req_max_pf, pf_norm.effective);
        }
    }
    if (kNumExperts % cfg_.world_size != 0)
        throw std::invalid_argument("dsv41: 384 experts must be divisible by world_size");
    if (cfg_.max_slots < 1 || cfg_.max_slots > kVerifyBatchMax + 1)
        throw std::invalid_argument("dsv41: max_slots out of Wave 5b supported range [1, " +
                                    std::to_string(kVerifyBatchMax + 1) + "]: " + std::to_string(cfg_.max_slots));
    if (cfg_.fb128_force_f2) {
        cp_hyst_.fb128_degraded_to_f2 = true;
        if (cfg_.rank == 0) {
            std::printf("[dsv41][CL-5] FB128->F2 (2x FB96) degradation latched via diagnostic CLI\n");
        }
    }
    // (Device tick profiler enabled after init_promoted_ep_weights so startup temp plans don't consume static tick slots.)

    auto env_int = [](const char* k, int def) {
        const char* v = std::getenv(k);
        return (v && *v) ? std::atoi(v) : def;
    };
    const char* env_dfly = std::getenv("G2M_DFLY2_DIR");
    if (cfg_.dfly2_dir.empty() && env_dfly && *env_dfly) cfg_.dfly2_dir = env_dfly;
    dfly2_enabled_ = !cfg_.dfly2_dir.empty();
    const int req_tp = cfg_.tp_size;
    if (req_tp != 0 && req_tp != 1 && req_tp != 4) {
        throw std::invalid_argument("dsv41: unsupported tp_size=" + std::to_string(req_tp) + " (expected 0, 1, or 4)");
    }
    if (req_tp == 4 && cfg_.world_size != 4 && cfg_.world_size != 8) {
        throw std::invalid_argument("dsv41: tp_size=4 requires world_size in {4, 8}, got " + std::to_string(cfg_.world_size));
    }
    use_tp4_dense_ = !dfly2_enabled_ &&
                     ((req_tp == 4 && (cfg_.world_size == 4 || cfg_.world_size == 8)) ||
                      (req_tp == 0 && cfg_.world_size == 4));
    tp_size_ = use_tp4_dense_ ? 4 : 1;
    dp_groups_ = cfg_.world_size / tp_size_;
    tp_rank_ = use_tp4_dense_ ? (cfg_.rank % tp_size_) : 0;
    dp_rank_ = cfg_.rank / tp_size_;
    if (is_dp2_tp4()) {
        if (!tp_comm_ || !dp_comm_ || tp_comm_->world_size() != 4 || dp_comm_->world_size() != 2) {
            throw std::invalid_argument("dsv41: 8-card DP2xTP4xEP8 requires valid tp_comm (W=4) and dp_comm (W=2)");
        }
    }
    // 1) Resolve 8c DP8xEP8 Option A defaults (k=14 WHT-64 26/40L + pf_hilo_mask=63 + pf_tbo=0).
    // 2) Resolve unified ep_size >= 8 comm_rs_fp32 SSOT across ALL 8-card topologies
    //    (DP8xEP8, DP2xTP4xEP8, TP8xEP8, 8c DFly2), honoring explicit --comm-rs-fp32 0 escape
    //    hatch, failing closed on --comm-rs-fp32 0 + --hcl-fp32, and keeping <=4c EP4 default false.
    Dsv41CommRsFp32DefaultDecision rs_f32_def{};
    {
        const int req_comm_rs_fp32_raw = cfg_.comm_rs_fp32;
        const Dp8DefaultTrackResolved dp8_def = resolve_dp8_default_track(
            make_dp8_default_track_input(
                cfg_.world_size,
                use_tp4_dense_,
                dfly2_enabled_,
                cfg_.moe_fp8_143,
                cfg_.moe_w2_wht64,
                cfg_.moe_w2_wht64_set,
                cfg_.moe_w2_wht32,
                cfg_.pf_hilo_mask,
                cfg_.pf_hilo_mask_set,
                cfg_.comm_rs_fp32,
                cfg_.pf_tbo,
                cfg_.moe_w2_wht64_hilo_keep_set,
                cfg_.moe_w2_wht64_hilo_keep,
                cfg_.moe_w2_wht64_scope_set,
                cfg_.moe_w2_wht64_scope));
        cfg_.moe_fp8_143 = dp8_def.moe_fp8_143;
        cfg_.moe_w2_wht64 = dp8_def.moe_w2_wht64;
        cfg_.pf_hilo_mask = dp8_def.pf_hilo_mask;
        cfg_.pf_tbo = dp8_def.pf_tbo;
        cfg_.moe_w2_wht64_scope = dp8_def.moe_w2_wht64_scope;
        cfg_.moe_w2_wht64_hilo_keep = dp8_def.moe_w2_wht64_hilo_keep;

        rs_f32_def = resolve_dsv41_comm_rs_fp32_default({
            cfg_.world_size,
            dsv41_default_ep_size(cfg_.world_size),
            use_tp4_dense_,
            req_comm_rs_fp32_raw,
            cfg_.hcl_fp32,
            /*use_pf_1cat_moe=*/!use_tp4_dense_});
        if (!rs_f32_def.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --comm-rs-fp32/--hcl-fp32: ") + rs_f32_def.reason);
        }
        cfg_.comm_rs_fp32 = rs_f32_def.resolved_comm_rs_fp32;

        if (dp8_def.is_dp8_ep8 && cfg_.rank == 0) {
            std::printf("[dsv41] 8c DP8xEP8 track resolved: option_a_default=%d(untouched=%d) moe_fp8_143=%d pf_hilo_mask=%d "
                        "moe_w2_wht64=%d(scope=%s,keep=%s) comm_rs_fp32=%d pf_tbo=%d\n",
                        dp8_def.option_a_default_applied ? 1 : 0, dp8_def.option_a_defaults_untouched ? 1 : 0,
                        cfg_.moe_fp8_143, cfg_.pf_hilo_mask,
                        cfg_.moe_w2_wht64 ? 1 : 0, cfg_.moe_w2_wht64_scope.c_str(),
                        cfg_.moe_w2_wht64_hilo_keep.empty() ? "none" : cfg_.moe_w2_wht64_hilo_keep.c_str(),
                        cfg_.comm_rs_fp32, cfg_.pf_tbo);
        } else if (rs_f32_def.default_promoted && cfg_.rank == 0) {
            std::printf("[dsv41] 8c EP%d comm_rs_fp32 default promoted -> 1 (SSOT: topo=%s use_hcl_fp32=%d eff_comm_rs_fp32=%d)\n",
                        rs_f32_def.ep_size,
                        use_tp4_dense_ ? "DP2xTP4xEP8" : (dfly2_enabled_ ? "DFly2xEP8" : "EP8"),
                        rs_f32_def.use_hcl_fp32 ? 1 : 0,
                        rs_f32_def.effective_comm_rs_fp32 ? 1 : 0);
        }
    }
    if (use_tp4_dense_) {
        // Fail-Closed (G2-BUG-57): TP4-Dense topologies require FP8_143_PC MoE weights;
        // explicit --moe-fp8-143 0 is rejected instead of silently ignored.
        const MoeFp8143PolicyResult fp8_pol = resolve_moe_fp8_143_policy(
            /*use_tp4_dense=*/true, cfg_.world_size, use_sram_fp8_moe_, cfg_.moe_fp8_143);
        if (!fp8_pol.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --moe-fp8-143 override: ") + fp8_pol.reason);
        }
        if (cfg_.world_size == 8) {
            // Phase 7 Wave 1: 8-card DP2 x TP4-Dense (BF16) x EP8 (40/40 HBM per-channel FP8_143 + w2_hilo, 48e/card).
            use_hbm_fp8_moe_ = true;
            use_sram_fp8_moe_ = false;
            use_moe_fp8_143_ = true;
            use_moe_w2_hilo_ = true;
            use_hcl_fp32_ = rs_f32_def.use_hcl_fp32;  // false on TP4-Dense (preserves C1 ZB / c1_wide; FP32 AR via cfg_.comm_rs_fp32==1)
            use_draft_fp8_moe_ = true;
            use_hbm_bf16_dense_ = true;
            dedup_shared_hbm_ = true;
            moe_mme_min_tg_ = 64;
            use_hbm_fp8_dense_ = false;
            use_hbm_fp8_dense_hilo_ = false;
            use_fp8_shared_expert_ = false;
            use_fp8_sh2_ = false;
            use_fp8_sh_hilo_ = false;
            use_fp8_wqa_ = false;
            use_fp8_wkv_ = false;
            use_mxfp8_engwkv_ = false;
            use_fp8_engwkv_ = false;
            use_fp8_idxqb_ = false;
        } else {
            // Canonical TP4-Dense x EP4 profile (Phase 3D single first-class 4-card architecture; DP4 frozen).
            use_hbm_fp8_moe_ = false;
            use_sram_fp8_moe_ = true;
            use_moe_fp8_143_ = true;
            use_moe_w2_hilo_ = true;
            use_hcl_fp32_ = rs_f32_def.use_hcl_fp32;  // false on 4c TP4-Dense
            use_draft_fp8_moe_ = true;
            use_hbm_bf16_dense_ = true;
            dedup_shared_hbm_ = true;
            moe_mme_min_tg_ = 64;
            use_hbm_fp8_dense_ = false;
            use_hbm_fp8_dense_hilo_ = false;
            use_fp8_shared_expert_ = false;
            use_fp8_sh2_ = false;
            use_fp8_sh_hilo_ = false;
            use_fp8_wqa_ = false;
            use_fp8_wkv_ = false;
            use_mxfp8_engwkv_ = false;
            use_fp8_engwkv_ = false;
            use_fp8_idxqb_ = false;
        }
    } else {
        use_hbm_fp8_moe_ = (cfg_.world_size == 8);
        use_sram_fp8_moe_ = !use_hbm_fp8_moe_ && (cfg_.world_size == 4);
        // Fail-Closed (G2-BUG-57): invalid explicit --moe-fp8-143 overrides throw instead of silently degrading.
        const MoeFp8143PolicyResult fp8_pol = resolve_moe_fp8_143_policy(
            /*use_tp4_dense=*/false, cfg_.world_size, use_sram_fp8_moe_, cfg_.moe_fp8_143);
        if (!fp8_pol.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --moe-fp8-143 override: ") + fp8_pol.reason);
        }
        use_moe_fp8_143_ = fp8_pol.use_moe_fp8_143;
        use_moe_w2_hilo_ = use_moe_fp8_143_;
        use_hcl_fp32_ = rs_f32_def.use_hcl_fp32;
        use_draft_fp8_moe_ = (cfg_.world_size == 8 || cfg_.world_size == 4);
        use_hbm_bf16_dense_ = (cfg_.world_size == 8 || cfg_.world_size == 4);
        dedup_shared_hbm_ = use_hbm_bf16_dense_ && !dfly2_enabled_;
        moe_mme_min_tg_ = 64;
        use_hbm_fp8_dense_ = use_hbm_bf16_dense_;
        use_hbm_fp8_dense_hilo_ = use_hbm_fp8_dense_;
        use_fp8_shared_expert_ = use_hbm_fp8_dense_;
        use_fp8_sh2_ = false;
        use_fp8_sh_hilo_ = use_fp8_shared_expert_ && use_hbm_fp8_dense_hilo_;
        use_fp8_wqa_ = use_hbm_fp8_dense_;
        use_fp8_wkv_ = use_hbm_fp8_dense_;
        use_mxfp8_engwkv_ = false;
        use_fp8_engwkv_ = false;
        use_fp8_idxqb_ = use_hbm_fp8_dense_;
    }
    // Wave 3B-P2 Fail-Closed SSOT: resolve --pf-tbo 0|1 against live topology, comm lanes & Fence 59 bridge.
    {
        const uint32_t comm_lanes = comm_ ? comm_->max_concurrent_lanes() : 1u;
        const uint32_t bridge_lanes = rt_.hcl_bridge_lanes();
        if (cfg_.pf_tbo_test_allow_4c && cfg_.pf_tbo == 1 && cfg_.world_size == 4 && !use_tp4_dense_) {
            if (comm_lanes < 2u || bridge_lanes < 2u) {
                throw std::invalid_argument(
                    "dsv41: test-only 4c --pf-tbo 1 requires dual-lane ScaleUpArc & Fence 59 bridge");
            }
            pf_tbo_enabled_ = true;
            if (cfg_.rank == 0) {
                std::printf("[dsv41] [TEST-ONLY] 4c DP4xEP4 Fence 59 2x1024 Prefill TBO ENABLED (comm_lanes=%u, bridge_lanes=%u)\n",
                            comm_lanes, bridge_lanes);
            }
        } else {
            const PfTboPolicyDecision tbo_pol = resolve_pf_tbo_policy({
                cfg_.world_size, use_tp4_dense_, cfg_.pf_tbo, comm_lanes, bridge_lanes});
            if (!tbo_pol.valid) {
                throw std::invalid_argument(std::string("dsv41: invalid --pf-tbo: ") + tbo_pol.reason);
            }
            pf_tbo_enabled_ = tbo_pol.enabled;
            if (pf_tbo_enabled_ && cfg_.rank == 0) {
                std::printf("[dsv41] Wave 3B-P2 Fence 59 2x1024 Prefill TBO ENABLED (comm_lanes=%u, bridge_lanes=%u)\n",
                            comm_lanes, bridge_lanes);
            }
        }
    }
    // Phase 4A W4.8 (E8-a): 4c/8c TP4-Dense BF16 merges attn.wq_a + attn.wkv into one [K=5120, N=1792] MME.
    use_bf16_wqkv_ = use_hbm_bf16_dense_ && !use_hbm_fp8_dense_ && !use_fp8_wqa_ && !use_fp8_wkv_;
    use_compact_kv_ = cfg_.kv_quant_sim;
    use_compact_idx_k_ = use_compact_kv_;
    if (!use_compact_kv_ && cfg_.world_size > 1 && cfg_.rank == 0) {
        std::printf("[dsv41][WARN] dp_mme_idx_enabled=false: --no-kv-quant / compact_idx=0 disables MME dp_mme_idx_seg and forces ~16.8x slower TPC dsv41_indexer_score_gaudi2 (G2-BUG-57)\n");
    }
    use_compact_win_ = false;
    use_prefix_compact_swa_ = use_compact_kv_;
    use_index_mirror_ = use_compact_idx_k_ && (cfg_.max_seq_len >= 4096);
    use_pf_stream_idx_ = true;
    use_pf_topk_1t_ = true;
    use_pf_topk_vpu_radix_ = true;
    use_pf_idx_reduce_fuse_ = true;
    // Phase 4A W1.4: Single 16 MiB 64K-key streaming BF16 idx_mirror window when >512K or >=128K multi-slot (-68 MiB HBM).
    use_stream_idx_mirror_ = use_index_mirror_ && use_pf_stream_idx_ &&
                             ((cfg_.max_seq_len > 525312) || (cfg_.max_seq_len >= 131072 && cfg_.max_slots > 1));
    use_c1_zero_bounce_ = true;
    use_c1_chain_commit_ = true;
    use_c6_journal_ = true;
    use_small_t_ag_ = (cfg_.world_size > 1);
    c1_sram_kcap_ = 8;
    use_c1_mega_mhc_ = true;
    c1_credit_stride_ = 8;
    use_c1_sram_oproj_ = true;
    // Phase 5 Wave 1.2: Early fail-closed validation of explicit CLI/env overrides BEFORE weight upload;
    // final offload / kv_paged / R_dec / hbmL decisions are solved cleanly by solve_adaptive_hbm_budget()
    // right after fixed model weights & RoPE are allocated (exact live dev_.info() budget).
    int explicit_host_offload = -1;
    {
        const char* hk_env = std::getenv("G2M_HOST_KV_OFFLOAD");
        if (hk_env && *hk_env) {
            explicit_host_offload = (std::atoi(hk_env) != 0) ? 1 : 0;
        }
        if (cfg_.host_kv_hbm_rows != 0) {
            (void)validate_host_kv_hbm_rows(cfg_.host_kv_hbm_rows);
        }
        if (explicit_host_offload == 0 && cfg_.host_kv_hbm_rows > 0) {
            throw std::invalid_argument(
                "dsv41: conflicting explicit G2M_HOST_KV_OFFLOAD=0 and --host-kv-hbm-rows=" +
                std::to_string(cfg_.host_kv_hbm_rows));
        }
        const bool explicit_req_offload =
            (explicit_host_offload == 1) || (cfg_.kv_paged == 1) || (cfg_.host_kv_hbm_rows > 0);
        if (explicit_req_offload) {
            validate_dfly2_offload_compat(dfly2_enabled_, true);
            if (!use_compact_kv_) {
                throw std::invalid_argument("dsv41: host_kv_offload requires compact_cmp");
            }
        }
        if (cfg_.kv_paged == 1 && (!use_compact_idx_k_ || !use_compact_kv_ || explicit_host_offload == 0 || dfly2_enabled_)) {
            throw std::invalid_argument(
                "dsv41: --kv-paged 1 requires compact_idx_k and host_kv_offload");
        }
    }
    use_sinkhorn_64lane_ = true;
    use_sp4_dev_chain_ = true;
    use_online_sram_idx_ = true;
    use_pf_w2_1pass_ = cfg_.pf_w2_1pass;
    use_pf_sp4_512_tail_ = true;
    use_pf_split_attn_ = true;
    pf_attn_fp8_ = std::clamp(cfg_.pf_attn_fp8, 0, 2);
    use_pf_union_attn_ = false;
    pf_union_q_ = 64;
    use_pf_1cat_moe_ = true;
    use_pf_dense_1pass_ = true;
    pf_hilo_mask_ = cfg_.pf_hilo_mask & 63;
    pf_dec_hilo_mode_ = 0;
    use_v41f_wqkv_ = true;
    use_pf_fp8_ag_ = true;
    use_pf_async_engram_ = true;
    use_pf_idx_bf16_out_ = true;
    use_pf_idx_fp8_ = cfg_.pf_idx_fp8;
    use_route3b_ = cfg_.route3b && use_hbm_bf16_dense_ && use_compact_idx_k_;
    if (cfg_.route3b && !use_route3b_ && cfg_.rank == 0) {
        std::printf("[dsv41][WARN] route3b=1 unsupported (requires HBM BF16 dense + compact_idx_k); falling back to route3b=0\n");
    }
    use_route1c_ = cfg_.route1c && use_hbm_bf16_dense_ && use_compact_idx_k_ && (cfg_.kv_paged != 0) &&
                   (rt_.sram_usable() >= (45ull << 20));
    if (cfg_.route1c && !use_route1c_ && cfg_.rank == 0) {
        std::printf("[dsv41][WARN] route1c=1 unsupported (requires HBM BF16 dense + compact_idx_k + paged_idx + >=45 MiB usable SRAM); falling back to route1c=0\n");
    }
    use_pf_cand_l24_ = false;
    use_pf_cand_mme_ = true;
    pf_cand_mme_min_pos_ = 32768;
    use_pf_sp4_overshoot_ = true;
    use_pf_attn_bgemm_ = true;
    use_rope_half_ = true;
    use_rope_2d_ = (cfg_.max_seq_len > 2048);

    // Phase 8 W3.1/W3.2:
    //   - 8c DP2xTP4: Full TP8-MoE (F_loc=288, balanced W13 trans_b=true, 0% skew, 0 B disk write).
    //   - 4c 128K (ONLY max_seq_len <= 131072): Full TP4-MoE (F_loc=576, interleaved NT1152 zero-transpose,
    //     drops EPLB -2.80 GiB -> auto hbmL 6->8/40 + batched 4e/8e SRAM PP; 4c 1M stays 100% untouched EP4!).
    {
        bool all_ep8 = true;
        for (int s = 0; s < 8; ++s) {
            if (!std::filesystem::exists(cfg_.weight_dir + "/dsv41_ep8_r" + std::to_string(s) + ".g2w")) {
                all_ep8 = false;
                break;
            }
        }
        use_tp8_moe_ = is_dp2_tp4() && use_hbm_fp8_moe_ && use_moe_fp8_143_ &&
                       !cfg_.c1_exact_moe && !dfly2_enabled_ && (cfg_.world_size == 8) && all_ep8;
        use_tp4_moe_ = (cfg_.world_size == 4) && use_tp4_dense_ && (cfg_.max_seq_len <= 131072) &&
                       use_sram_fp8_moe_ && use_moe_fp8_143_ && !use_hbm_fp8_moe_ &&
                       !cfg_.c1_exact_moe && !dfly2_enabled_ && all_ep8;
        if (use_tp4_moe_) {
            sram_moe_max_mcap_ = 64;  // 384 * 64 = 24,576 rows (same as EP4 96*256 -> saves 200 MiB scratch!)
        }
    }

    // 1. Load Direct TPC kernels & Direct MME templates FIRST (needed by on-device pre-dequant startup loader!)
    load_kernels();
    auto ld_opt = [&](const std::string& name, MmeTemplate& dst) {
        const std::string dir = cfg_.mme_desc_dir + "/" + name + "/mme_debug";
        if (std::filesystem::exists(dir)) dst = MmeTemplate::load_dir(dir);
    };
    mme_lmhead_t1_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_lmhead_t1/mme_debug");
    mme_lmhead_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_lmhead_t4/mme_debug");
    mme_lmhead_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_lmhead_t8/mme_debug");
    ld_opt("d_lmhead_t16", mme_lmhead_t16_);
    mme_gate_t6_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_gate_t6/mme_debug");
    mme_gate_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_gate_t8/mme_debug");
    mme_gate_t16_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_gate_t16/mme_debug");
    mme_gate_t32_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_gate_t32/mme_debug");
    mme_gate_t64_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_gate_t64/mme_debug");
    if (use_hbm_bf16_dense_) {
        mme_wqb_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_wqb_full_t4/mme_debug");
        mme_wqb_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_wqb_full_t8/mme_debug");
        mme_woa_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_woa_t4/mme_debug");
        mme_woa_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_woa_t8/mme_debug");
        mme_woa_s8_t4_ = mme_woa_t4_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t8_ = mme_woa_t8_.with_cout_row_stride_mult(tp4_woa_grps());
        const uint32_t woa_g = uint32_t(tp4_woa_grps());
        mme_woa_v4b_t1_   = synth_woa_bf16_v4(1u,   woa_g, /*dual_io=*/true);
        mme_woa_v4b_t4_   = synth_woa_bf16_v4(4u,   woa_g, /*dual_io=*/true);
        mme_woa_v4b_t5_   = synth_woa_bf16_v4(5u,   woa_g, /*dual_io=*/true);
        mme_woa_v4b_t6_   = synth_woa_bf16_v4(6u,   woa_g, /*dual_io=*/true);
        mme_woa_v4b_t8_   = synth_woa_bf16_v4(8u,   woa_g, /*dual_io=*/true);
        mme_woa_v4b_t12_  = synth_woa_bf16_v4(12u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t16_  = synth_woa_bf16_v4(16u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t24_  = synth_woa_bf16_v4(24u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t40_  = synth_woa_bf16_v4(40u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t48_  = synth_woa_bf16_v4(48u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t80_  = synth_woa_bf16_v4(80u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_t96_  = synth_woa_bf16_v4(96u,  woa_g, /*dual_io=*/true);
        mme_woa_v4b_p128_ = synth_woa_bf16_v4(128u, woa_g, /*dual_io=*/true);
        mme_wob_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_wob_full_t4/mme_debug");
        mme_wob_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_wob_full_t8/mme_debug");
        mme_sh13_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_sh13_full_t4/mme_debug");
        mme_sh13_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_sh13_full_t8/mme_debug");
        mme_sh2_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_sh2_t4/mme_debug");
        mme_sh2_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_sh2_t8/mme_debug");
        mme_comp_t4_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_comp_t4/mme_debug");
        mme_comp_t8_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_comp_t8/mme_debug");
        mme_comp_bf16_t6_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_comp_bf16_t6/mme_debug");
        // Optional B_local=16 (4-card C64) decode templates
        ld_opt("d_wqa_t16",       mme_wqa_t16_);
        ld_opt("d_wkv_t16",       mme_wkv_t16_);
        ld_opt("d_wqb_full_t16",  mme_wqb_t16_);
        ld_opt("d_woa_t16",       mme_woa_t16_);
        if (mme_woa_t16_.signal_count > 0) mme_woa_s8_t16_ = mme_woa_t16_.with_cout_row_stride_mult(tp4_woa_grps());
        ld_opt("d_wob_full_t16",  mme_wob_t16_);
        ld_opt("d_sh13_full_t16", mme_sh13_t16_);
        ld_opt("d_sh2_t16",       mme_sh2_t16_);
        ld_opt("d_engwkv_t16",    mme_engwkv_t16_);
        ld_opt("d_idxqb_t16",     mme_idxqb_t16_);
        ld_opt("d_hcmix_t16",     mme_hcmix_t16_);
        ld_opt("d_comp_t16",      mme_comp_t16_);
        ld_opt("d_comp_bf16_t16", mme_comp_bf16_t16_);
        // EAT Iter 1: T=128 Direct MME Prefill templates
        mme_p_wqa_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wq_a_128/mme_debug");
        mme_p_wkv_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wkv_128/mme_debug");
        mme_p_wqb_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wq_b_128/mme_debug");
        mme_p_woa_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wo_a_128/mme_debug");
        mme_woa_s8_p128_     = mme_p_woa_128_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_p_wob_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wo_b_128/mme_debug");
        mme_p_sh13_128_      = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_sh_w13_128/mme_debug");
        mme_p_sh2_128_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_sh_w2_128/mme_debug");
        mme_p_engwkv_128_    = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_engwkv_128/mme_debug");
        mme_p_idxqb_128_     = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idxqb_128/mme_debug");
        mme_p_hcmix_128_     = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_hcmix_128/mme_debug");
        mme_p_gate_128_      = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_gate_128/mme_debug");
        mme_p_comp_128_      = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_comp_128/mme_debug");
        mme_p_comp_bf16_128_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_comp_bf16_128/mme_debug");
        mme_p_idxwk_64_      = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idxwk_64/mme_debug");
        mme_p_idxwk_128_     = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idxwk_128/mme_debug");
        mme_p_att_qk_512_256_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_att_qk_512_256/mme_debug");
        mme_p_att_pv_512_256_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_att_pv_512_256/mme_debug");
        mme_p_att_qk_512_768_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_att_qk_512_768/mme_debug");
        mme_p_att_pv_512_768_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_att_pv_512_768/mme_debug");
        mme_att_qk_64_256_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_att_qk_64_256/mme_debug");
        mme_att_pv_64_256_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_att_pv_64_256/mme_debug");
        mme_att_qk_64_640_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_att_qk_64_640/mme_debug");
        mme_att_pv_64_640_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_att_pv_64_640/mme_debug");
        ld_opt("d_att_qk_64_512", mme_att_qk_64_512_);
        ld_opt("d_att_pv_64_512", mme_att_pv_64_512_);
        // EAT Iter 3: Direct MME Indexer dot-product templates
        mme_p_idx_dot_t8_1024_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idx_dot_t8_1024/mme_debug");
        mme_p_idx_dot_t8_2048_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idx_dot_t8_2048/mme_debug");
        mme_d_idx_dot_t6_4096_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_idx_dot_t6_4096/mme_debug");
        mme_d_idx_dot_t6_8192_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_idx_dot_t6_8192/mme_debug");
        mme_d_idx_dot_t1_8192_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_idx_dot_t1_8192/mme_debug");
        // Phase 4B W2 (#3): Optional B=32 (K=3) and B=64 (K=2) F32 MME Indexer templates (safe fallback to score_f4 if absent)
        ld_opt("d_idx_dot_t3_8192", mme_d_idx_dot_t3_8192_);
        ld_opt("d_idx_dot_t2_8192", mme_d_idx_dot_t2_8192_);
        if (use_route1c_) {
            auto synth_idx_r1c = [](uint32_t tw, uint32_t tile_n, const char* name) {
                GemmParams gp{};
                gp.M = tw * uint32_t(kIdxHeads);
                gp.K = uint32_t(kIdxDim);
                gp.N = tile_n;
                gp.dtype_in = DType::F8;
                gp.dtype_out = DType::BF16;
                gp.trans_b = true;
                gp.fp8_bias_a = 7u;
                gp.fp8_bias_b = 7u;
                gp.name = name;
                return MmeTemplate::synthesize(gp);
            };
            mme_d_idx_dot_f8_bf16_t6_4096_ = synth_idx_r1c(6u, 4096u, "d_idx_dot_f8_bf16_t6_4096");
            mme_d_idx_dot_f8_bf16_t6_8192_ = synth_idx_r1c(6u, 8192u, "d_idx_dot_f8_bf16_t6_8192");
            mme_d_idx_dot_f8_bf16_t3_8192_ = synth_idx_r1c(3u, 8192u, "d_idx_dot_f8_bf16_t3_8192");
            mme_d_idx_dot_f8_bf16_t2_8192_ = synth_idx_r1c(2u, 8192u, "d_idx_dot_f8_bf16_t2_8192");
            mme_d_idx_dot_f8_bf16_t1_8192_ = synth_idx_r1c(1u, 8192u, "d_idx_dot_f8_bf16_t1_8192");
            mme_d_idx_dot_f8_bf16_t16_4096_ = synth_idx_r1c(16u, 4096u, "d_idx_dot_f8_bf16_t16_4096");
            mme_d_idx_dot_f8_bf16_t16_8192_ = synth_idx_r1c(16u, 8192u, "d_idx_dot_f8_bf16_t16_8192");
        }
        // EAT Iter 4: T=256 Direct MME Prefill templates
        mme_p_wqa_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wq_a_256/mme_debug");
        mme_p_wkv_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wkv_256/mme_debug");
        mme_p_wqb_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wq_b_256/mme_debug");
        mme_p_woa_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wo_a_256/mme_debug");
        mme_woa_s8_p256_        = mme_p_woa_256_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_p_wob_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_wo_b_256/mme_debug");
        mme_p_sh13_256_         = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_sh_w13_256/mme_debug");
        mme_p_sh2_256_          = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_sh_w2_256/mme_debug");
        mme_p_engwkv_256_       = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_engwkv_256/mme_debug");
        mme_p_idxqb_256_        = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idxqb_256/mme_debug");
        mme_p_hcmix_256_        = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_hcmix_256/mme_debug");
        mme_p_gate_256_         = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_gate_256/mme_debug");
        mme_p_comp_256_         = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_comp_256/mme_debug");
        mme_p_comp_bf16_256_    = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_comp_bf16_256/mme_debug");
        mme_p_idxwk_256_        = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idxwk_256/mme_debug");
        mme_p_idx_dot_t16_1024_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idx_dot_t16_1024/mme_debug");
        mme_p_idx_dot_t16_2048_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/p_idx_dot_t16_2048/mme_debug");
        // Optional T=512 Long-Context Direct MME Prefill templates
        ld_opt("p_wq_a_512",         mme_p_wqa_512_);
        ld_opt("p_wkv_512",          mme_p_wkv_512_);
        ld_opt("p_wq_b_512",         mme_p_wqb_512_);
        ld_opt("p_wo_a_512",         mme_p_woa_512_);
        if (mme_p_woa_512_.signal_count > 0) mme_woa_s8_p512_ = mme_p_woa_512_.with_cout_row_stride_mult(8);
        ld_opt("p_wo_b_512",         mme_p_wob_512_);
        ld_opt("p_sh_w13_512",       mme_p_sh13_512_);
        ld_opt("p_sh_w2_512",        mme_p_sh2_512_);
        ld_opt("p_engwkv_512",       mme_p_engwkv_512_);
        ld_opt("p_idxqb_512",        mme_p_idxqb_512_);
        ld_opt("p_hcmix_512",        mme_p_hcmix_512_);
        ld_opt("p_gate_512",         mme_p_gate_512_);
        // Load unsliced 100%-exact big-M templates (captured with Synapse SRAM slicer disabled; verify full desc count!)
        {
            MmeTemplate tmp;
            ld_opt("p_gate_1024", tmp);
            if (tmp.descs.size() >= 4u) mme_p_gate_1024_ = std::move(tmp);
            tmp = {};
            ld_opt("p_gate_2048", tmp);
            if (tmp.descs.size() >= 8u) mme_p_gate_2048_ = std::move(tmp);
            tmp = {};
            ld_opt("p_gate_4096", tmp);
            if (tmp.descs.size() >= 16u) mme_p_gate_4096_ = std::move(tmp);
            tmp = {};
            ld_opt("p_idx_dot_t32_4096", tmp);
            if (tmp.descs.size() >= 8u) mme_p_idx_dot_t32_4096_ = std::move(tmp);
            tmp = {};
            ld_opt("p_idx_dot_t16_8192", tmp);
            if (tmp.descs.size() >= 4u) mme_p_idx_dot_t16_8192_ = std::move(tmp);
            tmp = {};
            ld_opt("p_idx_dot_f8_t32_4096", tmp);
            if (tmp.descs.size() >= 4u) mme_p_idx_dot_f8_t32_4096_ = std::move(tmp);
            tmp = {};
            ld_opt("p_idx_dot_bf16_t16_8192", tmp);
            if (tmp.descs.size() >= 4u) mme_p_idx_dot_bf16_t16_8192_ = std::move(tmp);
            tmp = {};
            ld_opt("p_idx_dot_bf16_t16_4096", tmp);
            if (tmp.descs.size() >= 4u) mme_p_idx_dot_bf16_t16_4096_ = std::move(tmp);
            ld_opt("p_idx_dot_f8_bf16_t32_8192", mme_p_idx_dot_f8_bf16_t32_8192_);
            ld_opt("p_idx_dot_f8_bf16_t16_8192", mme_p_idx_dot_f8_bf16_t16_8192_);
            ld_opt("p_idx_dot_f8_bf16_t32_4096", mme_p_idx_dot_f8_bf16_t32_4096_);
            ld_opt("p_idx_dot_f8_bf16_t16_4096", mme_p_idx_dot_f8_bf16_t16_4096_);
            ld_opt("p_idx_dot_f8_bf16_t8_4096",  mme_p_idx_dot_f8_bf16_t8_4096_);
            if (use_pf_idx_fp8_) {
                if (!use_compact_idx_k_ || (!use_pf_stream_idx_ && cfg_.max_seq_len > 65536)) {
                    if (cfg_.rank == 0) {
                        std::printf("[dsv41][WARN] pf_idx_fp8=1 unsupported (requires compact_idx_k and stream idx above 64K); falling back to pf_idx_fp8=0\n");
                    }
                    use_pf_idx_fp8_ = false;
                } else {
                    auto synth_idx_f8_152 = [](uint32_t tw, uint32_t tile_n, const char* name) {
                        GemmParams gp{};
                        gp.M = tw * uint32_t(kIdxHeads);
                        gp.K = uint32_t(kIdxDim);
                        gp.N = tile_n;
                        gp.dtype_in = DType::F8;
                        gp.dtype_out = DType::F8_152;
                        gp.trans_a = false;
                        gp.trans_b = true;
                        gp.relu = true;
                        gp.batch = 1u;
                        // bias_a(+4) + bias_b(+4) = +8 (1/256): worst-case dot 128*240^2/256 = 28,800 <= 57,344 (0 E5M2 overflow).
                        gp.fp8_bias_a = 11u;
                        gp.fp8_bias_b = 11u;
                        gp.fp8_bias_out = 15u;
                        gp.name = name;
                        return MmeTemplate::synthesize(gp);
                    };
                    mme_p_idx_dot_f8_152_t32_8192_ = synth_idx_f8_152(32u, 8192u, "p_idx_dot_f8_152_t32_8192");
                    mme_p_idx_dot_f8_152_t16_8192_ = synth_idx_f8_152(16u, 8192u, "p_idx_dot_f8_152_t16_8192");
                    mme_p_idx_dot_f8_152_t32_4096_ = synth_idx_f8_152(32u, 4096u, "p_idx_dot_f8_152_t32_4096");
                    mme_p_idx_dot_f8_152_t16_4096_ = synth_idx_f8_152(16u, 4096u, "p_idx_dot_f8_152_t16_4096");
                    mme_p_idx_dot_f8_152_t8_4096_  = synth_idx_f8_152(8u,  4096u, "p_idx_dot_f8_152_t8_4096");
                }
            }
            ld_opt("p_hcmix_1024",     mme_p_hcmix_1024_);
            ld_opt("p_comp_1024",      mme_p_comp_1024_);
            ld_opt("p_comp_bf16_1024", mme_p_comp_bf16_1024_);
            ld_opt("p_idxwk_1024",     mme_p_idxwk_1024_);
            ld_opt("p_sh_w2_1024",     mme_p_sh_w2_1024_);
            ld_opt("p_hcmix_2048",     mme_p_hcmix_2048_);
            ld_opt("p_comp_2048",      mme_p_comp_2048_);
            ld_opt("p_comp_bf16_2048", mme_p_comp_bf16_2048_);
            ld_opt("p_idxwk_2048",     mme_p_idxwk_2048_);
            ld_opt("p_sh_w2_2048",     mme_p_sh_w2_2048_);
        }
        ld_opt("p_att_qk_512_512",   mme_p_att_qk_512_512_);
        ld_opt("p_att_pv_512_512",   mme_p_att_pv_512_512_);
        ld_opt("p_att_qk_512_1024",  mme_p_att_qk_512_1024_);
        ld_opt("p_att_pv_512_1024",  mme_p_att_pv_512_1024_);
        ld_opt("p_att_qk_1024_512",  mme_p_att_qk_1024_512_);
        ld_opt("p_att_pv_1024_512",  mme_p_att_pv_1024_512_);
        ld_opt("p_att_bgemm_qk_16_64_512", mme_p_att_bgemm_qk_16_64_512_);
        ld_opt("p_att_bgemm_pv_16_64_512", mme_p_att_bgemm_pv_16_64_512_);
        ld_opt("p_att_bgemm_qk_8_64_512",  mme_p_att_bgemm_qk_8_64_512_);
        ld_opt("p_att_bgemm_pv_8_64_512",  mme_p_att_bgemm_pv_8_64_512_);
        ld_opt("p_att_bgemm_qk_4_64_512",  mme_p_att_bgemm_qk_4_64_512_);
        ld_opt("p_att_bgemm_pv_4_64_512",  mme_p_att_bgemm_pv_4_64_512_);
        if (pf_attn_fp8_ > 0) {
            auto synth_att_f8 = [](uint32_t M, uint32_t K, uint32_t N, uint32_t batch,
                                   bool tb, DType dt_out, const char* name) {
                GemmParams gp{};
                gp.M = M; gp.K = K; gp.N = N;
                gp.dtype_in = DType::F8; gp.dtype_out = dt_out;
                gp.trans_a = false; gp.trans_b = tb;
                gp.batch = batch;
                gp.stride_a = (batch > 1u) ? int64_t(uint64_t(M) * K) : -1;
                gp.stride_b = (batch > 1u) ? int64_t(uint64_t(K) * N) : -1;
                gp.stride_c = (batch > 1u) ? int64_t(uint64_t(M) * N) : -1;
                gp.fp8_bias_a = 7; gp.fp8_bias_b = 7;
                gp.name = name;
                return MmeTemplate::synthesize(gp);
            };
            mme_p_att_qk_f8_b16_ = synth_att_f8(64u, 512u, 512u, 16u, true,  DType::F32,  "p_att_qk_f8_b16");
            mme_p_att_qk_f8_b32_ = synth_att_f8(64u, 512u, 512u, 32u, true,  DType::F32,  "p_att_qk_f8_b32");
            mme_p_att_qk_f8_win_ = synth_att_f8(512u, 512u, 256u, 1u, true,  DType::F32,  "p_att_qk_f8_win");
            if (pf_attn_fp8_ >= 2) {
                mme_p_att_pv_f8_b16_ = synth_att_f8(64u, 512u, 512u, 16u, false, DType::BF16, "p_att_pv_f8_b16");
                mme_p_att_pv_f8_b32_ = synth_att_f8(64u, 512u, 512u, 32u, false, DType::BF16, "p_att_pv_f8_b32");
                mme_p_att_pv_f8_win_ = synth_att_f8(512u, 256u, 512u, 1u, false, DType::BF16, "p_att_pv_f8_win");
            }
        }
        ld_opt("p_comp_512",         mme_p_comp_512_);
        ld_opt("p_comp_bf16_512",    mme_p_comp_bf16_512_);
        ld_opt("p_idxwk_512",        mme_p_idxwk_512_);
        ld_opt("p_idx_dot_t16_4096", mme_p_idx_dot_t16_4096_);
    }
    if (use_hbm_fp8_dense_) {
        auto ld_f8_group = [&](const char* op, DenseF8Mmes& dst) {
            const std::string pd = std::string("d_") + op + "_f8_t";
            const std::string pp = std::string("p_") + op + "_f8_";
            dst.t1   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "1/mme_debug");
            ld_opt(pd + "2",   dst.t2);
            dst.t4   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "4/mme_debug");
            dst.t6   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "6/mme_debug");
            dst.t8   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "8/mme_debug");
            dst.t12  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "12/mme_debug");
            ld_opt(pd + "16",  dst.t16);
            dst.t24  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "24/mme_debug");
            ld_opt(pd + "32",  dst.t32);
            dst.t48  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pd + "48/mme_debug");
            ld_opt(pd + "96",  dst.t96);
            ld_opt(pd + "192", dst.t192);
            dst.p128 = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pp + "128/mme_debug");
            dst.p256 = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + pp + "256/mme_debug");
            ld_opt(pp + "512", dst.p512);
            ld_opt(pp + "1024", dst.p1024);
            ld_opt(pp + "2048", dst.p2048);
        };
        ld_f8_group("wqa",    f8_wqa_);
        ld_f8_group("wkv",    f8_wkv_);
        ld_opt("p_wqkv_f8_512",  f8_wqkv_.p512);
        ld_opt("p_wqkv_f8_1024", f8_wqkv_.p1024);
        ld_opt("p_wqkv_f8_2048", f8_wqkv_.p2048);
        if (use_fp8_wqa_ && use_fp8_wkv_) {
            // Wave 1.5 R1-2: 40L in-place merged FP8 wqkv [K=5120, N=1792] (+0 B HBM, deletes 183.75 MiB f8_wqkv_arena_!).
            // Synthesize full Decode+Prefill f8_wqkv_ AND ldb=1792 strided f8_wqa_/f8_wkv_ (bias_a=7, bias_b=11).
            auto synth_f8_dense = [](uint32_t M, uint32_t N, uint32_t ldb, const char* tag) {
                GemmParams gp{};
                gp.M = M; gp.K = uint32_t(kDim); gp.N = N; gp.ldb = ldb;
                gp.dtype_in = DType::F8; gp.dtype_out = DType::BF16;
                gp.trans_a = false; gp.trans_b = false;
                gp.fp8_bias_a = 7; gp.fp8_bias_b = 11;
                gp.geometry = MmeGeometry::Auto;
                gp.name = std::string(tag) + "_m" + std::to_string(M);
                return MmeTemplate::synthesize(gp);
            };
            auto fill_f8_group = [&](DenseF8Mmes& g, uint32_t N, uint32_t ldb, const char* tag) {
                g.t1    = synth_f8_dense(1u,    N, ldb, tag);
                g.t2    = synth_f8_dense(2u,    N, ldb, tag);
                g.t4    = synth_f8_dense(4u,    N, ldb, tag);
                g.t6    = synth_f8_dense(6u,    N, ldb, tag);
                g.t8    = synth_f8_dense(8u,    N, ldb, tag);
                g.t12   = synth_f8_dense(12u,   N, ldb, tag);
                g.t16   = synth_f8_dense(16u,   N, ldb, tag);
                g.t24   = synth_f8_dense(24u,   N, ldb, tag);
                g.t32   = synth_f8_dense(32u,   N, ldb, tag);
                g.t48   = synth_f8_dense(48u,   N, ldb, tag);
                g.t96   = synth_f8_dense(96u,   N, ldb, tag);
                g.t192  = synth_f8_dense(192u,  N, ldb, tag);
                g.p128  = synth_f8_dense(128u,  N, ldb, tag);
                g.p256  = synth_f8_dense(256u,  N, ldb, tag);
                g.p512  = synth_f8_dense(512u,  N, ldb, tag);
                g.p1024 = synth_f8_dense(1024u, N, ldb, tag);
                g.p2048 = synth_f8_dense(2048u, N, ldb, tag);
            };
            constexpr uint32_t kWqkvN = uint32_t(kQLora + kHeadDim);
            fill_f8_group(f8_wqkv_, kWqkvN, kWqkvN, "f8_wqkv_inpl");
            fill_f8_group(f8_wqa_,  uint32_t(kQLora),   kWqkvN, "f8_wqa_s1792");
            fill_f8_group(f8_wkv_,  uint32_t(kHeadDim), kWqkvN, "f8_wkv_s1792");
        }
        ld_f8_group("wqb",    f8_wqb_);
        ld_f8_group("woa",    f8_woa_);
        ld_f8_group("wob",    f8_wob_);
        ld_f8_group("sh13",   f8_sh13_);
        ld_f8_group("sh2",    f8_sh2_);
        ld_f8_group("engwkv", f8_engwkv_);
        ld_f8_group("idxqb",  f8_idxqb_);
        if (use_tp4_dense_) {
            ld_f8_group("wqb_tp4",  f8_wqb_tp4_);
            ld_f8_group("wob_tp4",  f8_wob_tp4_);
            ld_f8_group("sh13_tp4", f8_sh13_tp4_);
            ld_f8_group("sh2_tp4",  f8_sh2_tp4_);
        }
        if (use_fp8_sh_hilo_ &&
            (f8_sh13_.t2.signal_count == 0 || f8_sh13_.t32.signal_count == 0 ||
             f8_sh13_.t192.signal_count == 0 || f8_sh13_.p512.signal_count == 0 ||
             (use_fp8_sh2_ && (f8_sh2_.t2.signal_count == 0 || f8_sh2_.t32.signal_count == 0 ||
                               f8_sh2_.t192.signal_count == 0 || f8_sh2_.p512.signal_count == 0)))) {
            throw std::runtime_error(
                "dsv41: fp8_shared_expert requires d_{sh13,sh2}_f8_t{2,32,192} and p_{sh13,sh2}_f8_512 MME descriptors in " +
                cfg_.mme_desc_dir);
        }
        auto check_hilo_group = [&](bool enabled, const char* name, const DenseF8Mmes& g) {
            if (enabled && use_hbm_fp8_dense_hilo_ &&
                (g.t2.signal_count == 0 || g.t32.signal_count == 0 ||
                 g.t192.signal_count == 0 || g.p512.signal_count == 0)) {
                throw std::runtime_error(
                    std::string("dsv41: fp8_rem_dense requires d_") + name +
                    "_f8_t{2,32,192} and p_" + name + "_f8_512 MME descriptors in " + cfg_.mme_desc_dir);
            }
        };
        check_hilo_group(use_fp8_wqa_,    "wqa",    f8_wqa_);
        check_hilo_group(use_fp8_wkv_,    "wkv",    f8_wkv_);
        check_hilo_group(use_fp8_engwkv_, "engwkv", f8_engwkv_);
        check_hilo_group(use_fp8_idxqb_,  "idxqb",  f8_idxqb_);
    }
    if (use_bf16_wqkv_) {
        // Phase 4A W4.8 (E8-a): synthesize all merged wqkv + strided wkv MME templates (keep mme_wqa_*/mme_wkv_*
        // loading intact: MTP/DFly2 still use them on their separate MTP weights).
        mme_wqkv_t6_          = synth_bf16_wqkv(6u);
        mme_wqkv_t12_         = synth_bf16_wqkv(12u);
        mme_wqkv_t16_         = synth_bf16_wqkv(16u);
        mme_wqkv_t24_         = synth_bf16_wqkv(24u);
        mme_wqkv_t48_         = synth_bf16_wqkv(48u);
        mme_wqkv_t96_         = synth_bf16_wqkv(96u);
        mme_p_wqkv_128_       = synth_bf16_wqkv(128u);
        mme_wqa_s1792_t6_     = synth_bf16_wqa_strided(6u,  MmeGeometry::G_4w1h, 2560u);
        mme_wqa_s1792_t12_    = synth_bf16_wqa_strided(12u, MmeGeometry::G_4w1h, 2560u);
        mme_wqa_s1792_t48_    = synth_bf16_wqa_strided(48u, MmeGeometry::G_4w1h, 2560u);
        mme_wkv_s1792_t6_     = synth_bf16_wkv_strided(6u);
        mme_wkv_s1792_t12_    = synth_bf16_wkv_strided(12u);
        mme_wkv_s1792_t48_    = synth_bf16_wkv_strided(48u);
        mme_p_wqa_s1792_128_  = synth_bf16_wqa_strided(128u);
        mme_p_wqa_s1792_256_  = synth_bf16_wqa_strided(256u);
        mme_p_wqa_s1792_512_  = synth_bf16_wqa_strided(512u);
        mme_p_wkv_s1792_128_  = synth_bf16_wkv_strided(128u);
        mme_p_wkv_s1792_256_  = synth_bf16_wkv_strided(256u);
        mme_p_wkv_s1792_512_  = synth_bf16_wkv_strided(512u);
    }
    if (use_tp4_dense_) {
        ld_opt("d_wqb_tp4_t4",   mme_wqb_tp4_t4_);
        ld_opt("d_wqb_tp4_t8",   mme_wqb_tp4_t8_);
        ld_opt("d_wqb_tp4_t16",  mme_wqb_tp4_t16_);
        ld_opt("d_wob_tp4_t4",   mme_wob_tp4_t4_);
        ld_opt("d_wob_tp4_t8",   mme_wob_tp4_t8_);
        ld_opt("d_wob_tp4_t16",  mme_wob_tp4_t16_);
        ld_opt("d_sh13_tp4_t4",  mme_sh13_tp4_t4_);
        ld_opt("d_sh13_tp4_t8",  mme_sh13_tp4_t8_);
        ld_opt("d_sh13_tp4_t16", mme_sh13_tp4_t16_);
        ld_opt("d_sh2_tp4_t1",   mme_sh2_tp4_t1_);
        ld_opt("d_sh2_tp4_t2",   mme_sh2_tp4_t2_);
        ld_opt("d_sh2_tp4_t4",   mme_sh2_tp4_t4_);
        ld_opt("d_sh2_tp4_t8",   mme_sh2_tp4_t8_);
        ld_opt("d_sh2_tp4_t16",  mme_sh2_tp4_t16_);
        ld_opt("p_sh2_tp4_128",  mme_p_sh2_tp4_128_);
        ld_opt("p_sh2_tp4_256",  mme_p_sh2_tp4_256_);
        ld_opt("p_sh2_tp4_512",  mme_p_sh2_tp4_512_);
        ld_opt("p_wqb_tp4_128",  mme_p_wqb_tp4_128_);
        ld_opt("p_wqb_tp4_256",  mme_p_wqb_tp4_256_);
        ld_opt("p_wqb_tp4_512",  mme_p_wqb_tp4_512_);
        ld_opt("p_wob_tp4_128",  mme_p_wob_tp4_128_);
        ld_opt("p_wob_tp4_256",  mme_p_wob_tp4_256_);
        ld_opt("p_wob_tp4_512",  mme_p_wob_tp4_512_);
        ld_opt("p_sh13_tp4_128", mme_p_sh13_tp4_128_);
        ld_opt("p_sh13_tp4_256", mme_p_sh13_tp4_256_);
        ld_opt("p_sh13_tp4_512", mme_p_sh13_tp4_512_);
        ld_opt("d_lmhead_tp4_t1",  mme_lmhead_tp4_t1_);
        ld_opt("d_lmhead_tp4_t4",  mme_lmhead_tp4_t4_);
        ld_opt("d_lmhead_tp4_t8",  mme_lmhead_tp4_t8_);
        ld_opt("d_lmhead_tp4_t16", mme_lmhead_tp4_t16_);
        ld_opt("d_lmhead_tp4_f8_t1",  mme_lmhead_tp4_f8_t1_);
        ld_opt("d_lmhead_tp4_f8_t4",  mme_lmhead_tp4_f8_t4_);
        ld_opt("d_lmhead_tp4_f8_t8",  mme_lmhead_tp4_f8_t8_);
        ld_opt("d_lmhead_tp4_f8_t16", mme_lmhead_tp4_f8_t16_);
        ld_opt("d_att_qk_16_256", mme_att_qk_16_256_);
        ld_opt("d_att_pv_16_256", mme_att_pv_16_256_);
        ld_opt("d_att_qk_16_640", mme_att_qk_16_640_);
        ld_opt("d_att_pv_16_640", mme_att_pv_16_640_);
        ld_opt("d_att_qk_16_512", mme_att_qk_16_512_);
        ld_opt("d_att_pv_16_512", mme_att_pv_16_512_);
        ld_opt("p_att_bgemm_qk_16_16_512", mme_p_att_bgemm_qk_16_16_512_);
        ld_opt("p_att_bgemm_pv_16_16_512", mme_p_att_bgemm_pv_16_16_512_);
    }
    {
        const bool tp4_fsdp_ok = use_tp4_dense_ && (cfg_.world_size == 4 || cfg_.world_size == 8) && !use_hbm_fp8_dense_ &&
                                 use_hbm_bf16_dense_ &&
                                 mme_p_sh13_tp4_512_.signal_count > 0 && mme_p_sh2_tp4_512_.signal_count > 0;
        const bool have_pf512 = (!use_tp4_dense_ || tp4_fsdp_ok) && use_hbm_bf16_dense_ &&
            (use_bf16_wqkv_ ? (mme_p_wqa_s1792_512_.signal_count > 0 && mme_p_wkv_s1792_512_.signal_count > 0)
                            : (mme_p_wqa_512_.signal_count > 0 && mme_p_wkv_512_.signal_count > 0)) &&
            mme_p_wqb_512_.signal_count > 0 && mme_woa_s8_p512_.signal_count > 0 &&
            mme_p_wob_512_.signal_count > 0 && mme_p_sh13_512_.signal_count > 0 &&
            mme_p_sh2_512_.signal_count > 0 && mme_p_engwkv_512_.signal_count > 0 &&
            mme_p_idxqb_512_.signal_count > 0 && mme_p_hcmix_512_.signal_count > 0 &&
            mme_p_gate_512_.signal_count > 0 && mme_p_comp_512_.signal_count > 0 &&
            mme_p_comp_bf16_512_.signal_count > 0 && mme_p_idxwk_512_.signal_count > 0 &&
            mme_p_idx_dot_t16_4096_.signal_count > 0 &&
            (!use_hbm_fp8_dense_ ||
             (f8_wqb_.p512.signal_count > 0 && f8_woa_.p512.signal_count > 0 && f8_wob_.p512.signal_count > 0));
        const bool sp_ws_ok = (cfg_.world_size == 4 || cfg_.world_size == 8);
        use_pf_paged_moe_ = true;
        const bool have_pf2048 = have_pf512 &&
            ((use_hbm_fp8_dense_ && use_pf_dense_1pass_ &&
              f8_wqa_.p2048.signal_count > 0 && f8_wkv_.p2048.signal_count > 0 &&
              f8_wqb_.p2048.signal_count > 0 && f8_woa_.p2048.signal_count > 0 &&
              f8_wob_.p2048.signal_count > 0 && f8_idxqb_.p2048.signal_count > 0 &&
              f8_sh13_.p2048.signal_count > 0 && mme_p_gate_2048_.signal_count > 0) ||
             (tp4_fsdp_ok && mme_p_gate_2048_.signal_count > 0));
        const bool allow_2048 = (cfg_.world_size == 4) && have_pf2048 && cfg_.max_prefill_tokens >= kWinCap &&
                                (cfg_.max_seq_len <= 131072 || use_pf_stream_idx_) && use_pf_paged_moe_;
        const bool allow_1024 = (cfg_.world_size == 4 || cfg_.world_size == 8) && have_pf512 && cfg_.max_prefill_tokens >= kWinCap &&
                                (cfg_.max_seq_len <= 131072 || use_pf_stream_idx_) && use_pf_paged_moe_;
        const int def_macro = allow_2048 ? 2048
                                         : (allow_1024 ? 1024
                                                       : ((sp_ws_ok && have_pf512 && cfg_.max_prefill_tokens >= kWinCap) ? 512 : 256));
        const int req_macro = env_int("G2M_PF_MACRO_T", def_macro);
        pf_macro_T_ = req_macro;
        if (pf_macro_T_ >= 2048 && have_pf2048 && sp_ws_ok && cfg_.max_prefill_tokens >= kWinCap &&
            use_pf_paged_moe_) {
            pf_macro_T_ = 2048;
        } else if (pf_macro_T_ >= 1024 && have_pf512 && sp_ws_ok && cfg_.max_prefill_tokens >= kWinCap &&
            use_pf_paged_moe_) {
            pf_macro_T_ = 1024;
        } else if (pf_macro_T_ >= 512 && have_pf512 && sp_ws_ok && cfg_.max_prefill_tokens >= kWinCap) {
            pf_macro_T_ = 512;
        } else {
            pf_macro_T_ = 256;
        }
        if (cfg_.rank == 0 && std::getenv("G2M_PF_MACRO_T") != nullptr && pf_macro_T_ != req_macro) {
            std::printf("[dsv41][WARN] G2M_PF_MACRO_T=%d clamped -> %d (have_pf2048=%d have_pf512=%d)\n",
                        req_macro, pf_macro_T_, have_pf2048 ? 1 : 0, have_pf512 ? 1 : 0);
        }
        tp4_fsdp_sp4_enabled_ = tp4_fsdp_ok && (pf_macro_T_ >= 512);
        if (cfg_.rank == 0) {
            std::printf("[dsv41] P7 prefill config: macro_T=%d (SP%d=%d) tp4_fsdp=%d sinkhorn64=%d sp4_dev_chain=%d paged_moe=%d r1_64k=%d stream_idx=%d topk1t=%d vpu_radix=%d red_fuse=%d idx_fp8=%d cand_mme=%d(>=%d) stream_mir=%d rope_half=%d rope_2d=%d pf_w2_1pass=%d sp_tail=%d split_attn=%d union=%d(Q=%d) 1cat=%d dense1p=%d(hm=0x%x,dec=%d) wqkv=%d fp8ag=%d aeng=%d route3b=%d route1c=%d\n",
                        pf_macro_T_, cfg_.world_size, pf_macro_T_ * cfg_.world_size,
                        tp4_fsdp_sp4_enabled_ ? 1 : 0,
                        use_sinkhorn_64lane_ ? 1 : 0, use_sp4_dev_chain_ ? 1 : 0,
                        use_pf_paged_moe_ ? 1 : 0, use_online_sram_idx_ ? 1 : 0,
                        use_pf_stream_idx_ ? 1 : 0, use_pf_topk_1t_ ? 1 : 0,
                        use_pf_topk_vpu_radix_ ? 1 : 0, use_pf_idx_reduce_fuse_ ? 1 : 0,
                        use_pf_idx_fp8_ ? 1 : 0,
                        use_pf_cand_mme_ ? 1 : 0, pf_cand_mme_min_pos_,
                        use_stream_idx_mirror_ ? 1 : 0, use_rope_half_ ? 1 : 0,
                        use_rope_2d_ ? 1 : 0,
                        use_pf_w2_1pass_ ? 1 : 0, use_pf_sp4_512_tail_ ? 1 : 0,
                        use_pf_split_attn_ ? 1 : 0, use_pf_union_attn_ ? 1 : 0, pf_union_q_,
                        use_pf_1cat_moe_ ? 1 : 0, use_pf_dense_1pass_ ? 1 : 0,
                        use_pf_dense_1pass_ ? (pf_hilo_mask_ & 63) : 63,
                        pf_dec_hilo_mode_,
                        use_v41f_wqkv_ ? 1 : 0, use_pf_fp8_ag_ ? 1 : 0,
                        use_pf_async_engram_ ? 1 : 0, use_route3b_ ? 1 : 0, use_route1c_ ? 1 : 0);
        }
    }
    if (use_hbm_fp8_moe_ || use_sram_fp8_moe_ || use_draft_fp8_moe_) {
        mme_moe13_fp8_t8_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t8/mme_debug");
        mme_moe13_fp8_t16_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t16/mme_debug");
        mme_moe13_fp8_t32_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t32/mme_debug");
        mme_moe13_fp8_t64_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t64/mme_debug");
        mme_moe13_fp8_t128_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t128/mme_debug");
        mme_moe13_fp8_t256_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_fp8_t256/mme_debug");
        mme_moe2_fp8_t8_    = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t8/mme_debug");
        mme_moe2_fp8_t16_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t16/mme_debug");
        mme_moe2_fp8_t32_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t32/mme_debug");
        mme_moe2_fp8_t64_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t64/mme_debug");
        mme_moe2_fp8_t128_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t128/mme_debug");
        mme_moe2_fp8_t256_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_fp8_t256/mme_debug");
    }
    if (use_moe_fp8_143_) {
        auto synth_moe_f8 = [](uint32_t M, uint32_t K, uint32_t N, const char* tag) {
            GemmParams gp{};
            gp.M = M; gp.K = K; gp.N = N;
            gp.dtype_in = DType::F8; gp.dtype_out = DType::BF16;
            gp.trans_a = false; gp.trans_b = false;
            gp.fp8_bias_a = 7; gp.fp8_bias_b = 7;
            gp.geometry = MmeGeometry::Auto;  // Wave 1.5 R1-3: exact 3-segment G_2w2h (96<M<=128 stays G_4w1h!)
            gp.name = std::string(tag) + "_m" + std::to_string(M);
            return MmeTemplate::synthesize(gp);
        };
        if (use_tp8_moe_) {
            const uint32_t F_loc = uint32_t(moe_inter_dim());  // 288
            mme_moe13_f8_t8_   = MmeTemplate::make_fp8_balanced_w13_tb(8u,   uint32_t(kDim), F_loc);
            mme_moe13_f8_t16_  = MmeTemplate::make_fp8_balanced_w13_tb(16u,  uint32_t(kDim), F_loc);
            mme_moe13_f8_t32_  = MmeTemplate::make_fp8_balanced_w13_tb(32u,  uint32_t(kDim), F_loc);
            mme_moe13_f8_t64_  = MmeTemplate::make_fp8_balanced_w13_tb(64u,  uint32_t(kDim), F_loc);
            mme_moe13_f8_t128_ = MmeTemplate::make_fp8_balanced_w13_tb(128u, uint32_t(kDim), F_loc);
            mme_moe13_f8_t256_ = MmeTemplate::make_fp8_balanced_w13_tb(256u, uint32_t(kDim), F_loc);
            mme_moe2_f8_t8_    = MmeTemplate::make_fp8_w2_4w1h(8u,   F_loc, uint32_t(kDim));
            mme_moe2_f8_t16_   = MmeTemplate::make_fp8_w2_4w1h(16u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t32_   = MmeTemplate::make_fp8_w2_4w1h(32u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t64_   = MmeTemplate::make_fp8_w2_4w1h(64u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t128_  = MmeTemplate::make_fp8_w2_4w1h(128u, F_loc, uint32_t(kDim));
            mme_moe2_f8_t256_  = MmeTemplate::make_fp8_w2_4w1h(256u, F_loc, uint32_t(kDim));
            mme_moe2_f8_t512_  = synth_moe_f8(512u, F_loc, uint32_t(kDim), "moe2_tp8_f8");
        } else if (use_tp4_moe_) {
            const uint32_t F_loc = uint32_t(moe_inter_dim());  // 576 -> 2*F_loc = 1152 interleaved
            // Wave 1.5 R1-3 (silicon-calibrated on m0): wide N=1152 keeps G_4w1h for M<=128 (zero regression),
            // and switches M=256 from hardcoded G_4w1h to G_2w2h (+35% silicon-proven win)!
            mme_moe13_f8_t8_   = MmeTemplate::make_fp8_w2_4w1h(8u,   uint32_t(kDim), 2u * F_loc);
            mme_moe13_f8_t16_  = MmeTemplate::make_fp8_w2_4w1h(16u,  uint32_t(kDim), 2u * F_loc);
            mme_moe13_f8_t32_  = MmeTemplate::make_fp8_w2_4w1h(32u,  uint32_t(kDim), 2u * F_loc);
            mme_moe13_f8_t64_  = MmeTemplate::make_fp8_w2_4w1h(64u,  uint32_t(kDim), 2u * F_loc);
            mme_moe13_f8_t128_ = MmeTemplate::make_fp8_w2_4w1h(128u, uint32_t(kDim), 2u * F_loc);
            mme_moe13_f8_t256_ = synth_moe_f8(256u, uint32_t(kDim), 2u * F_loc, "moe13_tp4_f8");
            mme_moe2_f8_t8_    = MmeTemplate::make_fp8_w2_4w1h(8u,   F_loc, uint32_t(kDim));
            mme_moe2_f8_t16_   = MmeTemplate::make_fp8_w2_4w1h(16u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t32_   = MmeTemplate::make_fp8_w2_4w1h(32u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t64_   = MmeTemplate::make_fp8_w2_4w1h(64u,  F_loc, uint32_t(kDim));
            mme_moe2_f8_t128_  = MmeTemplate::make_fp8_w2_4w1h(128u, F_loc, uint32_t(kDim));
            mme_moe2_f8_t256_  = MmeTemplate::make_fp8_w2_4w1h(256u, F_loc, uint32_t(kDim));
            mme_moe2_f8_t512_  = synth_moe_f8(512u, F_loc, uint32_t(kDim), "moe2_tp4_f8");
        } else {
            // EP8 W13 (N=4608): Synapse dumps already use G_4w1h for M<=128 and G_2w2h for M=256 (matching silicon law!).
            mme_moe13_f8_t8_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t8/mme_debug");
            mme_moe13_f8_t16_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t16/mme_debug");
            mme_moe13_f8_t32_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t32/mme_debug");
            mme_moe13_f8_t64_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t64/mme_debug");
            mme_moe13_f8_t128_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t128/mme_debug");
            mme_moe13_f8_t256_ = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe13_f8_t256/mme_debug");
            {
                MmeTemplate tmp;
                ld_opt("d_moe13_f8_t512", tmp);
                if (tmp.descs.size() == 6u) mme_moe13_f8_t512_ = std::move(tmp);
            }
            mme_moe2_f8_t8_    = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t8/mme_debug");
            mme_moe2_f8_t16_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t16/mme_debug");
            mme_moe2_f8_t32_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t32/mme_debug");
            mme_moe2_f8_t64_   = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t64/mme_debug");
            mme_moe2_f8_t128_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t128/mme_debug");
            mme_moe2_f8_t256_  = MmeTemplate::load_dir(cfg_.mme_desc_dir + "/d_moe2_f8_t256/mme_debug");
            {
                MmeTemplate tmp;
                ld_opt("d_moe2_f8_t512", tmp);
                if (tmp.descs.size() == 6u) mme_moe2_f8_t512_ = std::move(tmp);
                else mme_moe2_f8_t512_ = synth_moe_f8(512u, uint32_t(kInterDim), uint32_t(kDim), "moe2_ep_f8");
            }
        }
    }

    // 2. Upload shared weights (~10.04 GiB) + EP routed experts (streaming lossless FP8_152 on EP8, raw MXFP4 on EP4!)
    shared_w_ = std::make_unique<WeightPack>(cfg_.weight_dir + "/dsv41_shared.g2w");
    dfly2_top_k_ = cfg_.dfly2_top_k;
    dfly2_topk_head_ = 0;
    dfly2_fp8_head_ = dfly2_enabled_ && use_hbm_bf16_dense_;
    dspark_enabled_ = !dfly2_enabled_ && cfg_.enable_dspark && (env_int("G2M_DSPARK", 1) != 0) &&
                      shared_w_->has("mtp0.main_proj.w") && shared_w_->has("mtp2.markov.head");
    use_mtp_varlen_ = dspark_enabled_ && (env_int("G2M_MTP_VARLEN", 1) != 0);
    c1_t12_enabled_ = dspark_enabled_ && (env_int("G2M_C1_T12", 1) != 0);
    c1_tree_enabled_ = dspark_enabled_ && (env_int("G2M_C1_TREE", 1) != 0);
    // Phase 7 W2.2 calibrated on 1214 4-corpus x 3-temp sweep (C3_wide): beats (0.45,0.20,0.55) at T=0.0/0.7/1.0!
    c1_tree_max_p1_ = 0.65f;
    c1_tree_min_p2_ = 0.15f;
    c1_tree_min_ratio_ = 0.35f;
    mtp_conf_debug_ = false;
    {
        const char* ct_env = std::getenv("G2M_MTP_CONF_TEMP");
        mtp_conf_temp_ = MTPVarlenScheduler::parse_conf_temps((ct_env && *ct_env) ? ct_env : "1.15");
    }
    if (use_mtp_varlen_) {
        if (use_tp4_dense_) {
            // Smooth concave within-bucket marginal latency curve for TP4-Dense (4x Gaudi2).
            // Matches measured within-bucket slopes (C2 8->12 +13%, C4 18->24 +9%,
            // C8 32->48 +6%/8tok, C16 48->64 +6.7%/16tok) without cross-B fixed-overhead cliffs.
            mtp_varlen_.set_decode_perf_curve({
                {8,  25.2f},
                {12, 28.5f},
                {18, 33.2f},
                {24, 36.2f},
                {32, 39.5f},
                {40, 42.0f},
                {48, 44.5f},
                {64, 47.5f},
                {80, 50.5f},
                {96, 53.5f},
            });
        } else {
            // Post-9 P10-B2: Step-1b 50 MHz silicon-calibrated 8-card DP8xEP8 curve (replaces legacy 4-card 67..97ms).
            mtp_varlen_.set_decode_perf_curve({
                {16, 34.6f},
                {24, 41.8f},
                {32, 48.2f},
                {48, 55.6f},
                {64, 69.0f},
                {80, 77.0f},
                {96, 82.8f},
            });
        }
        mtp_varlen_.init_from_env();
    }
    draft_fp8_head_ = (dfly2_enabled_ || dspark_enabled_) && use_hbm_bf16_dense_;
    use_two_stage_lmhead_ = use_hbm_bf16_dense_;
    lmhead_k_part_ = 24;
    use_p4_fused_path_ = use_hbm_bf16_dense_;
    if (draft_fp8_head_ || use_two_stage_lmhead_) {
        ld_opt("d_lmhead_f8_t1", mme_lmhead_f8_t1_);
        ld_opt("d_lmhead_f8_t2", mme_lmhead_f8_t2_);
        ld_opt("d_lmhead_f8_t4", mme_lmhead_f8_t4_);
        ld_opt("d_lmhead_f8_t8", mme_lmhead_f8_t8_);
        ld_opt("d_lmhead_f8_t12", mme_lmhead_f8_t12_);
        ld_opt("d_lmhead_f8_t16", mme_lmhead_f8_t16_);
        ld_opt("d_lmhead_f8_t24", mme_lmhead_f8_t24_);
    }
    if (draft_fp8_head_) {
        ld_opt("d_lmhead_f8_t40", mme_lmhead_f8_t40_);
        ld_opt("d_lmhead_f8_t80", mme_lmhead_f8_t80_);
    }
    if (mme_lmhead_f8_t1_.signal_count == 0) {
        use_two_stage_lmhead_ = false;
    }
    if (dspark_enabled_ || dfly2_enabled_) load_dspark_templates();
    if (dfly2_enabled_) load_dfly2_templates();

    // Wave 1.5 R1-2 & R1-3: Synthesize merged comp_pair (N=1024), deterministic 2-slot FP32 Split-K2 (hcmix/gate),
    // and narrow/odd-tile G_2w2h overrides (after load_dspark_templates() so nothing clobbers them!).
    {
        auto synth_bf16 = [](uint32_t M, uint32_t K, uint32_t N, bool tb, DType dt_out, const char* tag) {
            GemmParams gp{};
            gp.M = M; gp.K = K; gp.N = N;
            gp.dtype_in = DType::BF16; gp.dtype_out = dt_out;
            gp.trans_a = false; gp.trans_b = tb;
            gp.geometry = MmeGeometry::Auto;
            gp.name = std::string(tag) + "_m" + std::to_string(M);
            return MmeTemplate::synthesize(gp);
        };
        // Legal joint GEMM: L2/L8/L14 comp.wkv + comp.wgate (N=1024, K=5120, trans_b=true, BF16->F32)
        mme_comp_pair_t4_    = synth_bf16(4u,    uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t6_    = synth_bf16(6u,    uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t8_    = synth_bf16(8u,    uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t12_   = synth_bf16(12u,   uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t16_   = synth_bf16(16u,   uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t24_   = synth_bf16(24u,   uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t48_   = synth_bf16(48u,   uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_comp_pair_t96_   = synth_bf16(96u,   uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_p_comp_pair_128_ = synth_bf16(128u,  uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_p_comp_pair_256_ = synth_bf16(256u,  uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_p_comp_pair_512_ = synth_bf16(512u,  uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_p_comp_pair_1024_= synth_bf16(1024u, uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");
        mme_p_comp_pair_2048_= synth_bf16(2048u, uint32_t(kDim), 1024u, true, DType::F32, "comp_pair");

        // Fallback synthesis ONLY when a narrow G_2w2h template wasn't loaded from mme_descs
        // (verified on silicon: Synapse d_gate_*, d_comp_*, d_sh13_* already carry optimal K-chunking & geometry!).
        auto ensure_bf16 = [&](MmeTemplate& dst, uint32_t M, uint32_t K, uint32_t N, bool tb, DType dt_out, const char* tag) {
            if (dst.signal_count == 0u) dst = synth_bf16(M, K, N, tb, dt_out, tag);
        };
        ensure_bf16(mme_gate_t6_,        6u,   uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t8_,        8u,   uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t16_,       16u,  uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t32_,       32u,  uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t48_,       48u,  uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t64_,       64u,  uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_gate_t96_,       96u,  uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_p_gate_128_,     128u, uint32_t(kDim), uint32_t(kNumExperts), true, DType::F32,  "gate_2w2h");
        ensure_bf16(mme_comp_t4_,        4u,   uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t6_,        6u,   uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t8_,        8u,   uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t12_,       12u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t16_,       16u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t24_,       24u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t48_,       48u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_t96_,       96u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_p_comp_128_,     128u, uint32_t(kDim), uint32_t(kHeadDim),    true, DType::F32,  "comp_2w2h");
        ensure_bf16(mme_comp_bf16_t6_,   6u,   uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_comp_bf16_t12_,  12u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_comp_bf16_t16_,  16u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_comp_bf16_t24_,  24u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_comp_bf16_t48_,  48u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_comp_bf16_t96_,  96u,  uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");
        ensure_bf16(mme_p_comp_bf16_128_,128u, uint32_t(kDim), uint32_t(kHeadDim),    true, DType::BF16, "compb_2w2h");

        // Deterministic 2-slot FP32 SRAM fused Split-K2 (ZERO AXI RMW!)
        if (cfg_.mme_splitk) {
            auto synth_sk2 = [](uint32_t M, uint32_t K, uint32_t N, const char* tag) {
                GemmParams gp{};
                gp.M = M; gp.K = K; gp.N = N;
                gp.dtype_in = DType::BF16; gp.dtype_out = DType::F32;
                gp.trans_a = false; gp.trans_b = true;
                gp.name = std::string(tag) + "_sk2_m" + std::to_string(M);
                return MmeTemplate::synthesize_split_k2(gp, dsv41_split_k2_row_stride(M, N));
            };
            mme_hcmix_sk2_t6_    = synth_sk2(6u,   4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t8_    = synth_sk2(8u,   4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t12_   = synth_sk2(12u,  4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t16_   = synth_sk2(16u,  4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t24_   = synth_sk2(24u,  4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t48_   = synth_sk2(48u,  4u * uint32_t(kDim), 24u, "hcmix");
            mme_hcmix_sk2_t96_   = synth_sk2(96u,  4u * uint32_t(kDim), 24u, "hcmix");
            mme_p_hcmix_sk2_128_ = synth_sk2(128u, 4u * uint32_t(kDim), 24u, "hcmix");

            mme_gate_sk2_t6_     = synth_sk2(6u,   uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t8_     = synth_sk2(8u,   uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t12_    = synth_sk2(12u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t16_    = synth_sk2(16u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t24_    = synth_sk2(24u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t32_    = synth_sk2(32u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t48_    = synth_sk2(48u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t64_    = synth_sk2(64u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_gate_sk2_t96_    = synth_sk2(96u,  uint32_t(kDim), uint32_t(kNumExperts), "gate");
            mme_p_gate_sk2_128_  = synth_sk2(128u, uint32_t(kDim), uint32_t(kNumExperts), "gate");
        }
    }

    if (use_tp4_dense_) {
        const uint64_t r_off = uint64_t(tp_rank_) * 32320ull;
        shared_w_->set_tensor_row_slice("head.weight", r_off, 32320ull);
        if (dspark_enabled_ && shared_w_->has("mtp2.markov.head")) {
            shared_w_->set_tensor_row_slice("mtp2.markov.head", r_off, 32320ull);
        }
        if (cfg_.rank == 0) {
            std::printf("[dsv41] TP4-Dense active (rank %d/%d, dp_groups=%d, tp_size=%d, ep=%d): 16 heads, 2 wo_a grps, sh13/2=5/5/4/4(pad6), 32320 vocab slice\n",
                        cfg_.rank, cfg_.world_size, dp_groups_, tp_size_, cfg_.world_size);
        }
    }

    UploadStats st_sh;
    if (dedup_shared_hbm_) {
        const bool keep_mtp = dspark_enabled_;
        const bool keep_eng_mxfp8 = use_mxfp8_engwkv_;
        st_sh = shared_w_->upload_filtered(dev_, syn_st_, [keep_mtp, keep_eng_mxfp8](const std::string& name) {
            if (!keep_mtp && name.rfind("mtp", 0) == 0) return false;
            if (keep_eng_mxfp8 && name.find(".engram.wkv.") != std::string::npos) return true;
            if (is_predeq_mxfp8_tensor(name)) return false;
            return true;
        });
    } else {
        st_sh = shared_w_->upload(dev_, syn_st_);
    }
    // Wave 1.5 R1-2: Verify exact HBM adjacency of L2/L8/L14 comp.wkv + comp.wgate for zero-copy N=1024 joint GEMM.
    {
        bool adj = use_hbm_bf16_dense_ && (mme_comp_pair_t6_.signal_count > 0);
        constexpr int kCompLayers[3] = {2, 8, 14};
        constexpr uint64_t kCompWBytes = uint64_t(kHeadDim) * uint64_t(kDim) * 2ull;
        for (int cl : kCompLayers) {
            const std::string wk = "l" + std::to_string(cl) + ".comp.wkv";
            const std::string wg = "l" + std::to_string(cl) + ".comp.wgate";
            if (!shared_w_->has(wk) || !shared_w_->has(wg) ||
                !shared_w_->is_in_hbm(wk) || !shared_w_->is_in_hbm(wg) ||
                shared_w_->addr(wk) + kCompWBytes != shared_w_->addr(wg)) {
                adj = false;
                break;
            }
        }
        use_comp_pair_ = adj;
    }
    if (dspark_enabled_ && shared_w_->has("mtp2.conf.proj") && shared_w_->is_in_hbm("mtp2.conf.proj")) {
        const auto& ce = shared_w_->at("mtp2.conf.proj");
        uint64_t nelems = 1;
        for (uint64_t d : ce.shape) nelems *= d;
        if (ce.dtype == DType::BF16 && nelems == uint64_t(kDim + 256)) {
            mtp2_conf_proj_addr_ = shared_w_->addr("mtp2.conf.proj");
        } else if (cfg_.rank == 0) {
            std::fprintf(stderr,
                         "[g2m] warning: ignoring mtp2.conf.proj (expected BF16 5376 elems, got dtype=%d nelems=%llu)\n",
                         int(ce.dtype), static_cast<unsigned long long>(nelems));
        }
    } else if (dspark_enabled_ && (use_mtp_varlen_ || mtp_conf_debug_) && cfg_.rank == 0) {
        std::fprintf(stderr,
                     "[g2m] warning: mtp2.conf.proj absent in %s; confidence head disabled (fallback p=1.0)\n",
                     shared_w_->path().c_str());
    }

    if (dfly2_enabled_) {
        dfly2_shared_w_ = std::make_unique<WeightPack>(cfg_.dfly2_dir + "/dfly2_shared.g2w");
        dfly2_expert_w_ = open_ep_pack(cfg_.dfly2_dir, "dfly2", cfg_.world_size, cfg_.rank);
    }
    expert_w_ = open_ep_pack(cfg_.weight_dir, "dsv41", cfg_.world_size, cfg_.rank);

    // Wave 4A Blade 3d: Optional 3L Draft TP-MME MTP MoE (0 B extra weight HBM, 0% EP straggler skew).
    if (cfg_.draft_tp_moe) {
        std::vector<std::string> mtp_ep8_paths;
        bool all_mtp_ep8 = true;
        mtp_ep8_paths.reserve(8);
        for (int s = 0; s < 8; ++s) {
            const std::string sp = cfg_.weight_dir + "/dsv41_ep8_r" + std::to_string(s) + ".g2w";
            if (!std::filesystem::exists(sp)) all_mtp_ep8 = false;
            mtp_ep8_paths.push_back(sp);
        }
        DraftTpMoePolicyInput dtm_in{};
        dtm_in.requested = cfg_.draft_tp_moe;
        dtm_in.dspark_enabled = dspark_enabled_;
        dtm_in.dfly2_enabled = dfly2_enabled_;
        dtm_in.has_mtp_moe_weights = expert_w_ && expert_w_->has("mtp0.moe.w13.w");
        dtm_in.use_moe_fp8_143 = use_moe_fp8_143_;
        dtm_in.use_hbm_bf16_dense = use_hbm_bf16_dense_;
        dtm_in.has_ep8_shards = all_mtp_ep8;
        dtm_in.world_size = cfg_.world_size;
        dtm_in.is_dp2_tp4 = is_dp2_tp4();
        dtm_in.tp_size = tp_size_;
        dtm_in.max_slots = (cfg_.max_live_slots > 0) ? cfg_.max_live_slots : cfg_.max_slots;
        dtm_in.mtp_experts = kMtpExperts;
        dtm_in.inter_dim = kInterDim;
        draft_tp_moe_layout_ = resolve_draft_tp_moe_policy(dtm_in);
        if (draft_tp_moe_layout_.active) {
            if (draft_tp_moe_layout_.use_w13_tb && k_.moe_mme_swiglu_f8_tp == 0) {
                throw std::runtime_error("dsv41: fail-closed: Blade 3d 8c w13_tb requires k_.moe_mme_swiglu_f8_tp");
            }
            use_draft_tp_moe_ = true;
            expert_w_->set_mtp_tp_moe_slice(cfg_.rank, draft_tp_moe_layout_.tp_world,
                                            std::move(mtp_ep8_paths), draft_tp_moe_layout_.pad_w13_256);
            const uint32_t mtp_f = uint32_t(draft_tp_moe_layout_.f_loc);
            if (draft_tp_moe_layout_.use_w13_tb) {
                mme_mtp_moe13_f8_t16_ = MmeTemplate::make_fp8_balanced_w13_tb(16u, uint32_t(kDim), mtp_f);
                mme_mtp_moe2_f8_t16_  = MmeTemplate::make_fp8_w2_4w1h(16u, mtp_f, uint32_t(kDim));
            } else {
                mme_mtp_moe13_f8_t16_ = MmeTemplate::make_fp8_w2_4w1h(16u, uint32_t(kDim), 2u * mtp_f);
                mme_mtp_moe2_f8_t16_  = MmeTemplate::make_fp8_w2_4w1h(16u, mtp_f, uint32_t(kDim));
            }
            if (cfg_.rank == 0) {
                std::printf("[dsv41] Wave 4A Blade 3d 3L Draft TP%d-MME MTP MoE active "
                            "(128E x F_loc=%d, w13_tb=%d, extra_hbm=%lld B, reason=%s)\n",
                            draft_tp_moe_layout_.tp_world, draft_tp_moe_layout_.f_loc,
                            draft_tp_moe_layout_.use_w13_tb ? 1 : 0,
                            static_cast<long long>(draft_tp_moe_layout_.extra_hbm_bytes_3l),
                            draft_tp_moe_layout_.reason);
            }
        } else if (cfg_.rank == 0) {
            std::printf("[dsv41] Wave 4A Blade 3d --draft-tp-moe=1 inactive (reason=%s)\n",
                        draft_tp_moe_layout_.reason);
        }
    }

    // Phase 8 W3: Full TP-MoE read-only slice across all 8 EP8 shards (replaces EPLB with 0% cross-rank skew!).
    if (use_tp_moe()) {
        std::vector<std::string> ep8_paths;
        ep8_paths.reserve(8);
        for (int s = 0; s < 8; ++s) {
            ep8_paths.push_back(cfg_.weight_dir + "/dsv41_ep8_r" + std::to_string(s) + ".g2w");
        }
        expert_w_->set_tp_moe_slice(cfg_.rank, cfg_.world_size, std::move(ep8_paths), /*pad_w13_256=*/use_tp8_moe_);
        if (cfg_.rank == 0) {
            std::printf("[dsv41] Phase 8 W3 Full TP%d-MoE active (384E x F_loc=%d, %s, 0%% skew, 0 B disk write)\n",
                        cfg_.world_size, moe_inter_dim(),
                        use_tp_w13_tb() ? "balanced W13 trans_b=true" : "interleaved NT1152 zero-transpose + batched 4e/8e SRAM PP");
        }
    } else if (cfg_.world_size == 4 || cfg_.world_size == 8) {
        const int W = cfg_.world_size;
        const int base_eloc = kNumExperts / W;
        const std::string ep_tag = (W == 4) ? "ep4" : "ep8";
        const bool want_eplb = true;
        std::string lut_path;
        if (const char* ep = std::getenv("G2M_EP4_LUT_PATH"); ep && *ep) {
            lut_path = ep;
        } else {
            const auto tools_dir = resolve_tools_dir(g2m::resolve_tpc_obj_dir(cfg_.tpc_obj_dir, "dsv41_argmax_gaudi2.o"));
            const std::string pe1 = cfg_.weight_dir + "/dsv41_" + ep_tag + "_eplb4.json";
            const std::string pe2 = (tools_dir / ("dsv41_" + ep_tag + "_eplb4.json")).string();
            const std::string p1 = cfg_.weight_dir + "/dsv41_" + ep_tag + "_placement.json";
            const std::string p2 = (tools_dir / ("dsv41_" + ep_tag + "_placement.json")).string();
            if (want_eplb && std::filesystem::exists(pe1)) lut_path = pe1;
            else if (want_eplb && std::filesystem::exists(pe2)) lut_path = pe2;
            else if (std::filesystem::exists(p1)) lut_path = p1;
            else if (std::filesystem::exists(p2)) lut_path = p2;
        }
        std::vector<std::string> ep8_paths;
        bool all_ep8_exist = true;
        for (int s = 0; s < 8; ++s) {
            const std::string sp = cfg_.weight_dir + "/dsv41_ep8_r" + std::to_string(s) + ".g2w";
            if (!std::filesystem::exists(sp)) all_ep8_exist = false;
            ep8_paths.push_back(sp);
        }
        if (!lut_path.empty() && std::filesystem::exists(lut_path) && all_ep8_exist) {
            std::ifstream lf(lut_path);
            const auto doc = nlohmann::json::parse(lf);
            const int doc_n_ranks = doc.value("n_ranks", W);
            const auto& layers = doc.at("layers");
            const int red_per_rank = doc.value("redundant_per_rank", 0);
            const int doc_eloc = doc.value("e_loc", base_eloc + red_per_rank);
            const bool is_eplb = want_eplb && (red_per_rank > 0 || doc.value("eplb_mode", std::string("")) == "pow2");
            if (doc_n_ranks == W && is_eplb && doc_eloc >= base_eloc && doc_eloc <= 128 &&
                doc_eloc == base_eloc + red_per_rank) {
                std::vector<std::vector<int>> perm(40);
                std::vector<int32_t> lut_host(40ull * kNumExperts, -1);
                bool valid = true;
                for (int l = 0; l < 40; ++l) {
                    const auto& arr = layers.at(std::to_string(l));
                    if (!arr.is_array() || int(arr.size()) != W * doc_eloc) { valid = false; break; }
                    perm[size_t(l)].resize(size_t(W * doc_eloc));
                    std::array<int, 384> rep_cnt{};
                    std::array<std::array<int, 8>, 384> exp_le{};
                    for (auto& row : exp_le) row.fill(-1);
                    for (int r = 0; r < W; ++r) {
                        for (int le = 0; le < doc_eloc; ++le) {
                            const int v = arr[size_t(r * doc_eloc + le)].get<int>();
                            if (v < 0 || v >= 384 || exp_le[size_t(v)][size_t(r)] >= 0) { valid = false; break; }
                            exp_le[size_t(v)][size_t(r)] = le;
                            ++rep_cnt[size_t(v)];
                            perm[size_t(l)][size_t(r * doc_eloc + le)] = v;
                        }
                        if (!valid) break;
                    }
                    if (!valid) break;
                    for (int orig_e = 0; orig_e < 384; ++orig_e) {
                        const int rc = rep_cnt[size_t(orig_e)];
                        if (rc != 1 && rc != 2 && rc != 4) { valid = false; break; }
                        int ord = 0;
                        for (int r = 0; r < W; ++r) {
                            const int le = exp_le[size_t(orig_e)][size_t(r)];
                            if (le >= 0) {
                                if (r == cfg_.rank) {
                                    lut_host[size_t(l) * kNumExperts + size_t(orig_e)] =
                                        (le & 0xff) | (((rc - 1) & 3) << 8) | ((ord & 3) << 12);
                                }
                                ++ord;
                            }
                        }
                    }
                    if (!valid) break;
                }
                if (valid) {
                    ep4_redundant_ = red_per_rank;
                    ep4_eplb_active_ = true;
                    ep4_eplb_decode_coalesce_max_t_ = 128;
                    ep4_eplb_decode_coalesce_min_t_ = 12;
                    expert_w_->set_ep4_permutation(cfg_.rank, std::move(ep8_paths), std::move(perm), doc_eloc, W);
                    ep4_eplb_lut_buf_[0] = std::make_unique<DeviceBuffer>(dev_, uint64_t(lut_host.size()) * 4ull);
                    ep4_eplb_lut_buf_[1] = std::make_unique<DeviceBuffer>(dev_, uint64_t(lut_host.size()) * 4ull);
                    eplb_ctrl_.init(ep4_redundant_);
                    rt_.pdma_h2d_sync(lut_host.data(), ep4_eplb_lut_buf_[0]->address(), uint32_t(lut_host.size() * 4ull));
                    rt_.pdma_h2d_sync(lut_host.data(), ep4_eplb_lut_buf_[1]->address(), uint32_t(lut_host.size() * 4ull));
                    if (cfg_.rank == 0) {
                        std::printf("[dsv41] DeepInfer EP%d EPLB+%d (e_loc=%d, pow2 replicas, decode_coalesce=%d..%d) applied from %s (bit-exact gate order)\n",
                                    W, ep4_redundant_, doc_eloc,
                                    (ep4_eplb_decode_coalesce_max_t_ > 0) ? ep4_eplb_decode_coalesce_min_t_ : 0,
                                    ep4_eplb_decode_coalesce_max_t_, lut_path.c_str());
                    }
                }
            } else if (doc_n_ranks == W) {
                std::vector<std::vector<int>> perm(40);
                bool valid = true;
                for (int l = 0; l < 40; ++l) {
                    const auto& arr = layers.at(std::to_string(l));
                    if (!arr.is_array() || arr.size() != 384) { valid = false; break; }
                    perm[size_t(l)].resize(384);
                    std::array<uint8_t, 384> seen{};
                    for (int i = 0; i < 384; ++i) {
                        const int v = arr[size_t(i)].get<int>();
                        if (v < 0 || v >= 384 || seen[size_t(v)]) { valid = false; break; }
                        seen[size_t(v)] = 1;
                        perm[size_t(l)][size_t(i)] = v;
                    }
                    if (!valid) break;
                }
                if (valid) {
                    expert_w_->set_ep4_permutation(cfg_.rank, std::move(ep8_paths), perm, base_eloc, W);
                    std::vector<uint16_t> gw_src(size_t(kNumExperts) * kDim);
                    std::vector<uint16_t> gw_dst(size_t(kNumExperts) * kDim);
                    std::vector<float> gb_src(kNumExperts);
                    std::vector<float> gb_dst(kNumExperts);
                    for (int l = 0; l < 40; ++l) {
                        const std::string lp = "l" + std::to_string(l);
                        const auto& pl = perm[size_t(l)];
                        shared_w_->read_into(lp + ".gate.w", gw_src.data());
                        for (int ne = 0; ne < kNumExperts; ++ne) {
                            std::memcpy(gw_dst.data() + size_t(ne) * kDim,
                                        gw_src.data() + size_t(pl[size_t(ne)]) * kDim,
                                        size_t(kDim) * sizeof(uint16_t));
                        }
                        rt_.pdma_h2d_sync(gw_dst.data(), shared_w_->addr(lp + ".gate.w"),
                                          uint32_t(gw_dst.size() * sizeof(uint16_t)));
                        shared_w_->read_into(lp + ".gate.bias", gb_src.data());
                        for (int ne = 0; ne < kNumExperts; ++ne) {
                            gb_dst[size_t(ne)] = gb_src[size_t(pl[size_t(ne)])];
                        }
                        rt_.pdma_h2d_sync(gb_dst.data(), shared_w_->addr(lp + ".gate.bias"),
                                          uint32_t(gb_dst.size() * sizeof(float)));
                    }
                    if (cfg_.rank == 0) {
                        std::printf("[dsv41] Static EP%d co-activation expert LUT applied from %s (40L x 384e, zero runtime overhead)\n",
                                    W, lut_path.c_str());
                    }
                }
            }
        }
    }

    // Phase 9A: Opt-in 60 KiB [40, 384] F32 VL router bias (0 B HBM when cfg_.bias_vl_path is empty!).
    if (!cfg_.bias_vl_path.empty()) {
        constexpr size_t kBiasVlBytes = 40ull * 384ull * sizeof(float);  // 61,440 B = 60 KiB
        std::ifstream bf(cfg_.bias_vl_path, std::ios::binary);
        if (!bf.is_open()) {
            throw std::runtime_error("dsv41: failed to open --bias-vl file: " + cfg_.bias_vl_path);
        }
        std::vector<float> host_bvl(40u * 384u);
        bf.read(reinterpret_cast<char*>(host_bvl.data()), std::streamsize(kBiasVlBytes));
        if (size_t(bf.gcount()) != kBiasVlBytes) {
            throw std::runtime_error("dsv41: --bias-vl file size mismatch (expected 61440 B): " + cfg_.bias_vl_path);
        }
        bias_vl_buf_ = std::make_unique<DeviceBuffer>(dev_, kBiasVlBytes);
        rt_.pdma_h2d_sync(host_bvl.data(), bias_vl_buf_->address(), uint32_t(kBiasVlBytes));
        if (cfg_.rank == 0) {
            std::printf("[dsv41] Phase 9A VL bias_vl loaded: %s (60 KiB = %zu B, 40L x 384 F32)\n",
                        cfg_.bias_vl_path.c_str(), kBiasVlBytes);
        }
    }

    // Pre-interleave FP32 hc_attn.fn / hc_ffn.fn in-place in HBM ([even64, odd64] per 128 floats)
    // so dsv41_hc_mix_proj needs 0 g2m_nat_to_eo shuffles at runtime (0 extra HBM; MME BF16 copies stay natural!).
    auto eo_pack_hc_fn = [&](WeightPack& wp, const std::string& name) {
        if (!wp.is_in_hbm(name)) return;
        const auto& t = wp.at(name);
        if (t.bytes == 0 || (t.bytes % (128u * sizeof(float))) != 0) return;
        std::vector<float> src(t.bytes / sizeof(float));
        std::vector<float> dst(src.size());
        wp.read_into(name, src.data());
        for (size_t blk = 0; blk < src.size(); blk += 128) {
            for (size_t j = 0; j < 64; ++j) {
                dst[blk + j]      = src[blk + 2 * j];
                dst[blk + 64 + j] = src[blk + 2 * j + 1];
            }
        }
        rt_.pdma_h2d_sync(dst.data(), wp.addr(name), uint32_t(t.bytes));
    };
    for (int l = 0; l < 40; ++l) {
        const std::string lp = "l" + std::to_string(l);
        eo_pack_hc_fn(*shared_w_, lp + ".hc_attn.fn");
        eo_pack_hc_fn(*shared_w_, lp + ".hc_ffn.fn");
    }
    if (dspark_enabled_ || !dedup_shared_hbm_) {
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mtp" + std::to_string(m);
            eo_pack_hc_fn(*shared_w_, mp + ".hc_attn.fn");
            eo_pack_hc_fn(*shared_w_, mp + ".hc_ffn.fn");
        }
    }

    // 3. Open read-only host Engram tables (layers 1 & 14; raw safetensors or G2EP0001, Scenario A/B)
    EngramConfig ecfg;
    ecfg.pack_path = cfg_.engram_pack_path;
    ecfg.cache_gb = cfg_.engram_cache_gb;
    ecfg.cache_share = cfg_.engram_cache_share;
    ecfg.io_engine = cfg_.engram_io_engine;
    ecfg.direct_io = cfg_.engram_direct_io;
    ecfg.io_qd = cfg_.engram_io_qd;
    ecfg.io_world_size = cfg_.world_size;
    ecfg.residency_locked[0] = cfg_.engram_residency_locked[0];
    ecfg.residency_locked[1] = cfg_.engram_residency_locked[1];
    ecfg.shared_caches[0] = cfg_.engram_shared_caches[0];
    ecfg.shared_caches[1] = cfg_.engram_shared_caches[1];
    engram_ = std::make_unique<EngramTable>(cfg_.engram_meta_path, cfg_.ckpt_dir, ecfg);

    // 4. Upload optional DFly2 fixed weights, RoPE tables, and fixed pre-dequantized weights FIRST
    //    so AdaptiveHbmBudgetSolver observes exact live HBM free headroom before committing KV/offload/R_dec/hbmL!
    comp_hist_.resize(size_t(std::max(1, cfg_.max_slots)));
    slot_kv_seq_len_.assign(size_t(std::max(1, cfg_.max_slots)), 0);
    dfly_last_tok_.assign(size_t(std::max(1, cfg_.max_slots)), 0);
    if (dfly2_enabled_) {
        const auto st_df = dfly2_shared_w_->upload(dev_, syn_st_);
        for (int m = 0; m < 3; ++m) {
            const std::string dp = "dfly" + std::to_string(m);
            eo_pack_hc_fn(*dfly2_shared_w_, dp + ".hc_attn.fn");
            eo_pack_hc_fn(*dfly2_shared_w_, dp + ".hc_ffn.fn");
        }
        if (!use_hbm_fp8_moe_ && !use_draft_fp8_moe_) {
            const auto st_dfe = dfly2_expert_w_->upload(dev_, syn_st_);
            if (cfg_.rank == 0) {
                std::printf("[dsv41] DFly2-B6 uploaded: shared %.2f GiB (%.1f GiB/s) + ep%d %.2f GiB (top_k=%d)\n",
                            st_df.gib, st_df.gib_per_s(), cfg_.world_size, st_dfe.gib, dfly2_top_k_);
            }
        } else if (cfg_.rank == 0) {
            std::printf("[dsv41] DFly2-B6 shared uploaded %.2f GiB (%.1f GiB/s, top_k=%d); streamed EP%d MXFP4 -> FP8_152\n",
                        st_df.gib, st_df.gib_per_s(), dfly2_top_k_, cfg_.world_size);
        }
    }
    const int kv_r1_cap = std::max(4096, ((cfg_.max_seq_len + 4 + 4095) & ~4095));
    rope_.init(dev_, syn_st_, std::max(cfg_.max_seq_len + 16, kv_r1_cap), use_rope_half_, use_rope_2d_);
    const double t0_predeq = now_ms();
    init_predequant_fixed_weights();

    // 5. Phase 5 Wave 1.2: AdaptiveHbmBudgetSolver (0 new G2M_* env vars, exact live HBM budget)
    {
        const auto di_pre = dev_.info();
        uint64_t free_bytes_pre_kv = di_pre.free_bytes;
        uint64_t total_bytes_pre_kv = di_pre.total_bytes;
        if (comm_ != nullptr && comm_->coord() != nullptr && cfg_.world_size > 1 &&
            cfg_.world_size <= kMaxRanks) {
            const uint64_t local_mem[2] = {free_bytes_pre_kv, total_bytes_pre_kv};
            uint64_t all_mem[kMaxRanks][2]{};
            comm_->coord()->oob_allgather(cfg_.rank, local_mem, all_mem, sizeof(local_mem));
            for (int r = 0; r < cfg_.world_size; ++r) {
                free_bytes_pre_kv = std::min(free_bytes_pre_kv, all_mem[r][0]);
                total_bytes_pre_kv = std::min(total_bytes_pre_kv, all_mem[r][1]);
            }
        }
        const uint32_t e_loc = uint32_t(ep_local_experts());
        const uint64_t F_loc = uint64_t(moe_inter_dim());
        const uint64_t w13_cols_st = use_tp8_moe_ ? align_up(2ull * F_loc) : (2ull * F_loc);
        const uint64_t layer_w13_bytes = uint64_t(e_loc) * (2ull * F_loc) * uint64_t(kDim);
        const uint64_t layer_w2_bytes = uint64_t(e_loc) * uint64_t(kDim) * F_loc;
        const uint64_t fp8_layer_bytes = align_up(layer_w13_bytes) + align_up(layer_w2_bytes);
        const uint64_t st_w13_w = align_up(uint64_t(e_loc) * w13_cols_st * (kDim / 2));
        const uint64_t st_w13_s = align_up(uint64_t(e_loc) * w13_cols_st * (kDim / 32));
        const uint64_t st_w2_w  = align_up(uint64_t(e_loc) * kDim * (F_loc / 2));
        const uint64_t st_w2_s  = align_up(uint64_t(e_loc) * kDim * (F_loc / 32));
        const uint64_t mxfp4_layer_bytes = st_w13_w + st_w13_s + st_w2_w + st_w2_s;

        uint64_t mtp_mxfp4_bytes = 0ull;
        if (dspark_enabled_ && !use_hbm_fp8_moe_ && !use_draft_fp8_moe_ && !use_draft_tp_moe_ && expert_w_) {
            const uint32_t mtp_eloc = uint32_t(128 / cfg_.world_size);
            const uint64_t mtp_w13_w = align_up(uint64_t(mtp_eloc) * (2 * kInterDim) * (kDim / 2));
            const uint64_t mtp_w13_s = align_up(uint64_t(mtp_eloc) * (2 * kInterDim) * (kDim / 32));
            const uint64_t mtp_w2_w  = align_up(uint64_t(mtp_eloc) * kDim * (kInterDim / 2));
            const uint64_t mtp_w2_s  = align_up(uint64_t(mtp_eloc) * kDim * (kInterDim / 32));
            mtp_mxfp4_bytes = 3ull * (mtp_w13_w + mtp_w13_s + mtp_w2_w + mtp_w2_s);
            if (expert_w_->has("mtp0.moe.w13.w") &&
                k_.mxfp4_chan_scale != 0 && k_.mxfp4_vmoe_f8_up != 0 && k_.mxfp4_vmoe_f8_dn != 0) {
                const uint64_t b13_c = align_up(uint64_t(2 * kInterDim) * mtp_eloc);
                const uint64_t b13_s = align_up(uint64_t(2 * kInterDim) * mtp_eloc * 2ull);
                const uint64_t b2_c  = align_up(uint64_t(kDim) * mtp_eloc);
                const uint64_t b2_s  = align_up(uint64_t(kDim) * mtp_eloc * 2ull);
                mtp_mxfp4_bytes += 3ull * (b13_c + b13_s + b2_c + b2_s);
            }
        }
        const uint64_t rope_bytes =
            (rope_.cos_win ? rope_.cos_win->size() : 0) +
            (rope_.sin_win ? rope_.sin_win->size() : 0) +
            (rope_.cos_cmp ? rope_.cos_cmp->size() : 0) +
            (rope_.sin_cmp ? rope_.sin_cmp->size() : 0);
        const uint64_t allocated_fixed =
            (shared_w_ ? shared_w_->arena().size() : 0) +
            (shared_bf16_arena_ ? shared_bf16_arena_->size() : 0) +
            (dense_f8_scale_arena_ ? dense_f8_scale_arena_->size() : 0) +
            (moe_f8_scale_arena_ ? moe_f8_scale_arena_->size() : 0) +
            (mtp_bf16_arena_ ? mtp_bf16_arena_->size() : 0) +
            (mtp_fp8_arena_ ? mtp_fp8_arena_->size() : 0) +
            (mtp_moe_f8_scale_arena_ ? mtp_moe_f8_scale_arena_->size() : 0) +
            (fp8_head_buf_ ? fp8_head_buf_->size() : 0) +
            (ep4_eplb_lut_buf_[0] ? (ep4_eplb_lut_buf_[0]->size() + (ep4_eplb_lut_buf_[1] ? ep4_eplb_lut_buf_[1]->size() : 0ull)) : 0ull) +
            (bias_vl_buf_ ? bias_vl_buf_->size() : 0) +
            (dfly2_enabled_ && dfly2_shared_w_ ? dfly2_shared_w_->arena().size() : 0) +
            (dfly2_enabled_ && !use_hbm_fp8_moe_ && !use_draft_fp8_moe_ && dfly2_expert_w_ ? dfly2_expert_w_->arena().size() : 0) +
            rope_bytes;

        int explicit_hbm_l = -1;
        const char* hl_env = std::getenv("G2M_HBM_FP8_LAYERS");
        if (hl_env && *hl_env) {
            const int req_hl = std::atoi(hl_env);
            explicit_hbm_l = std::clamp(req_hl, 0, 40);
            if (cfg_.rank == 0 && explicit_hbm_l != req_hl) {
                std::printf("[dsv41][WARN] G2M_HBM_FP8_LAYERS=%d clamped -> %d\n", req_hl, explicit_hbm_l);
            }
        }

        const bool sm_unpaged = use_index_mirror_ && use_pf_stream_idx_ &&
                                ((cfg_.max_seq_len > 525312) || (cfg_.max_seq_len >= 131072 && cfg_.max_slots > 1));
        const bool sm_paged = sm_unpaged || (use_index_mirror_ && use_pf_stream_idx_ && cfg_.max_seq_len >= 131072);

        uint64_t base_moe_f8_scale_bytes = 0ull;
        if ((use_sram_fp8_moe_ || use_hbm_fp8_moe_) && use_moe_fp8_143_) {
            const uint64_t e_all_40 = 40ull * uint64_t(e_loc);
            const uint64_t b13_code  = (2ull * F_loc) * e_all_40;
            const uint64_t b13_scale = (2ull * F_loc) * e_all_40 * 2ull;
            const uint64_t b2_code   = uint64_t(kDim) * e_all_40;
            const uint64_t b2_scale  = uint64_t(kDim) * e_all_40 * 2ull;
            base_moe_f8_scale_bytes =
                align_up(b13_code) + align_up(b13_scale) + align_up(b2_code) + align_up(b2_scale);
        }

        AdaptiveHbmBudgetInput sin{};
        sin.total_bytes = total_bytes_pre_kv;
        sin.free_bytes_pre_kv = free_bytes_pre_kv;
        sin.allocated_fixed_bytes = allocated_fixed;
        sin.future_fixed_bytes = mtp_mxfp4_bytes + base_moe_f8_scale_bytes;
        sin.scratch_bytes_unpaged = calc_scratch_bytes(/*paged_idx=*/false, sm_unpaged);
        sin.scratch_bytes_paged = calc_scratch_bytes(/*paged_idx=*/true, sm_paged);
        sin.mxfp4_layer_bytes = mxfp4_layer_bytes;
        sin.fp8_layer_bytes = fp8_layer_bytes;
        sin.world_size = cfg_.world_size;
        sin.max_seq_len = cfg_.max_seq_len;
        sin.max_slots = cfg_.max_slots;
        sin.use_hbm_fp8_moe = use_hbm_fp8_moe_;
        sin.use_sram_fp8_moe = use_sram_fp8_moe_;
        sin.compact_cmp = use_compact_kv_;
        sin.compact_idx = use_compact_idx_k_;
        sin.index_mirror = use_index_mirror_;
        sin.compact_win = use_compact_win_;
        sin.pf_stream_idx = use_pf_stream_idx_;
        sin.dfly2_enabled = dfly2_enabled_;
        sin.explicit_host_offload = explicit_host_offload;
        sin.explicit_kv_paged = cfg_.kv_paged;
        sin.explicit_host_kv_hbm_rows = cfg_.host_kv_hbm_rows;
        sin.explicit_hbm_fp8_layers = explicit_hbm_l;
        sin.enable_rdec_surplus = cfg_.rdec_surplus;
        if (use_tp4_moe_ && explicit_hbm_l < 0) {
            // Phase 8 W3.2: Eliminate L4..L6 MXFP4 vMoE orphans on 4c <=128K interactive serving (0 touch on 4c 1M!).
            sin.h_floor_rec = 7;
        }

        AdaptiveHbmBudgetDecision dec = solve_adaptive_hbm_budget(sin);
        if (use_tp4_moe_ && pf_macro_T_ >= 2048 && use_sram_fp8_moe_ && use_pf_paged_moe_ && !dec.kv_paged) {
            constexpr uint64_t kTp4FlatCands[3] = {61440ull, 32768ull, 30720ull};
            uint64_t chosen_tp4_flat = 18432ull;
            for (uint64_t cand_rows : kTp4FlatCands) {
                tp4_flat_min_rows_ = cand_rows;
                AdaptiveHbmBudgetInput sin_c = sin;
                sin_c.scratch_bytes_unpaged = calc_scratch_bytes(/*paged_idx=*/false, sm_unpaged);
                sin_c.scratch_bytes_paged = calc_scratch_bytes(/*paged_idx=*/true, sm_paged);
                tp4_flat_min_rows_ = 18432ull;
                try {
                    const AdaptiveHbmBudgetDecision dec_c = solve_adaptive_hbm_budget(sin_c);
                    // Account for flat_hbm_dyn_set_ +512 KiB HBM code expansion when HBM FP8 layers are active.
                    const uint64_t extra_dyn_hbm = (dec_c.hbm_fp8_layers > 0) ? (512ull << 10) : 0ull;
                    if (can_upgrade_tp4_flat_rows(dec, dec_c, sin_c, extra_dyn_hbm)) {
                        dec = dec_c;
                        chosen_tp4_flat = cand_rows;
                        break;
                    }
                } catch (const std::runtime_error&) {
                    // Candidate exceeds pinned/explicit HBM constraints; fall through to smaller candidate / base 18432.
                }
            }
            tp4_flat_min_rows_ = chosen_tp4_flat;
        }
        use_host_kv_offload_ = dec.host_offload;
        use_kv_paged_ = dec.kv_paged;
        host_kv_hbm_rows_ = dec.host_kv_hbm_rows;
        use_stream_idx_mirror_ = dec.stream_idx_mirror;
        rdec_surplus_applied_ = dec.rdec_surplus_applied;
        stream_mir_unbound_ = dec.stream_mir_unbound;
        hbm_fp8_layers_ = dec.hbm_fp8_layers;
        validate_dfly2_offload_compat(dfly2_enabled_, use_host_kv_offload_);

        // Phase 9C-3: 48+8 Identity-Primary + Online Augmenting-Path Dynamic Hot Replicas (8c Track B ONLY!).
        // Strictly disabled on 4c Track C (world_size!=8 -> +0 B exact!) and Track A (DP2xTP4).
        if (ep8_dyn_replicas_eligible(cfg_.world_size, use_tp4_dense_, use_tp_moe(), use_hbm_fp8_moe_,
                                      use_moe_fp8_143_, hbm_fp8_layers_, ep4_eplb_active_,
                                      comm_ != nullptr && comm_->coord() != nullptr, cfg_.ep8_dyn_replicas)) {
            const uint64_t one_rep_40l =
                ep8_dyn_rep_bytes_per_slot_40l(uint64_t(kDim), uint64_t(kInterDim), use_moe_fp8_143_);
            constexpr uint64_t kSafetyReserve = 1932735283ull;  // 1.80 GiB strict safety reserve (covers 0.91 GiB init staging!)
            const int want_r = ep8_dyn_replicas_target(dec.est_free_bytes, one_rep_40l, cfg_.ep8_dyn_replicas, kSafetyReserve);
            if (want_r > 0) {
                ep4_redundant_ = want_r;
                ep4_eplb_active_ = true;
                ep8_dyn_rep_active_ = true;
                ep8_dyn_rep_slots_ = want_r;
                eplb_ctrl_.init(want_r);
                ep8_dyn_lut_host_.assign(40ull * kNumExperts, -1);
                for (int r = 0; r < 8; ++r) {
                    for (int l = 0; l < 40; ++l) {
                        ep8_dyn_slot_ge_[size_t(r)][size_t(l)].fill(-1);
                        for (int le = 0; le < 48; ++le) {
                            ep8_dyn_slot_ge_[size_t(r)][size_t(l)][size_t(le)] = int16_t(r * 48 + le);
                        }
                    }
                }
                for (int l = 0; l < 40; ++l) {
                    ep8_dyn_win_cnt_[size_t(l)].fill(0u);
                    ep8_dyn_ema_[size_t(l)].fill(0.0f);
                    for (int ge = 0; ge < 384; ++ge) {
                        const int hr = ge / 48;
                        ep8_dyn_owner_[size_t(l)][size_t(ge)] = int8_t(hr);
                        ep8_dyn_split_peer_[size_t(l)][size_t(ge)] = -1;
                        if (hr == cfg_.rank) {
                            ep8_dyn_lut_host_[size_t(l) * kNumExperts + size_t(ge)] = (ge % 48) & 0xff;
                        }
                    }
                }
                ep8_dyn_owner_staging_ = ep8_dyn_owner_;
                ep8_dyn_split_peer_staging_ = ep8_dyn_split_peer_;
                ep8_dyn_slot_ge_staging_ = ep8_dyn_slot_ge_;
                ep8_dyn_lut_prev_ = ep8_dyn_lut_host_;
                ep8_dyn_owner_prev_ = ep8_dyn_owner_;
                ep8_dyn_split_peer_prev_ = ep8_dyn_split_peer_;
                ep8_dyn_has_prev_snapshot_ = true;
                eplb_last_synced_ns_ = 0ull;
                ep4_eplb_lut_buf_[0] = std::make_unique<DeviceBuffer>(dev_, uint64_t(ep8_dyn_lut_host_.size()) * 4ull);
                ep4_eplb_lut_buf_[1] = std::make_unique<DeviceBuffer>(dev_, uint64_t(ep8_dyn_lut_host_.size()) * 4ull);
                rt_.pdma_h2d_sync(ep8_dyn_lut_host_.data(), ep4_eplb_lut_buf_[0]->address(),
                                  uint32_t(ep8_dyn_lut_host_.size() * 4ull));
                rt_.pdma_h2d_sync(ep8_dyn_lut_host_.data(), ep4_eplb_lut_buf_[1]->address(),
                                  uint32_t(ep8_dyn_lut_host_.size() * 4ull));
                if (cfg_.rank == 0) {
                    const auto part = eplb_ctrl_.partition();
                    std::printf("[dsv41] Phase 9C-3 EP8 48+%d Identity-Primary Dynamic Hot Replicas enabled "
                                "(e_loc=%d, A=%d, S=%d, moe143=%d, trickle=%d, +%.2f GiB HBM, est_post_rep_free=%.2f GiB, C<=8 strict identity freeze)\n",
                                want_r, 48 + want_r, part.active_replicas, part.staging_replicas,
                                use_moe_fp8_143_ ? 1 : 0, eplb_trickle_enabled() ? 1 : 0,
                                double(uint64_t(want_r) * one_rep_40l) / double(1ull << 30),
                                double(dec.est_free_bytes - uint64_t(want_r) * one_rep_40l) / double(1ull << 30));
                    if (cfg_.eplb_trickle && !eplb_trickle_enabled()) {
                        std::printf("[dsv41][WARN] --eplb-trickle 1 ignored (Fail-Closed: R=%d has S=%d staging slots)\n",
                                    want_r, part.staging_replicas);
                    }
                }
            }
        }

        const int min_default_rows = kVerifyBlockK * kIdxTopK;  // K_max * 512 = 3072
        if (use_host_kv_offload_ && cfg_.host_kv_hbm_rows == 0 && host_kv_hbm_rows_ < min_default_rows) {
            throw std::runtime_error("dsv41: default R_dec=" + std::to_string(host_kv_hbm_rows_) +
                                     " < K_max*512=" + std::to_string(min_default_rows));
        }
        if (use_host_kv_offload_ && cfg_.host_kv_hbm_rows != 0 && host_kv_hbm_rows_ < min_default_rows && cfg_.rank == 0) {
            std::printf("[dsv41][WARN] diagnostic --host-kv-hbm-rows=%d < K_max*512=%d "
                        "(eviction stress mode; unique-row overflow remains fail-closed)\n",
                        host_kv_hbm_rows_, min_default_rows);
        }
        if (cfg_.rank == 0) {
            std::printf("[dsv41][AUDIT] adaptive_hbm_solver: offload=%d paged=%d R_dec=%d hbmL=%d/40 "
                        "tp4_flat=%llu est_kv_gib=%.4f est_pool_frames=%d est_free_gib=%.4f driver_used=%.2f MiB "
                        "(max_seq=%d slots=%d reason=%s)\n",
                        use_host_kv_offload_ ? 1 : 0, use_kv_paged_ ? 1 : 0, host_kv_hbm_rows_,
                        hbm_fp8_layers_, static_cast<unsigned long long>(tp4_flat_min_rows_),
                        double(dec.est_kv_total_bytes) / double(1ull << 30),
                        dec.est_pool_frames,
                        double(dec.est_free_bytes) / double(1ull << 30),
                        double(dec.driver_used_bytes) / double(1ull << 20),
                        cfg_.max_seq_len, cfg_.max_slots, dec.reason.c_str());
        }
    }

    // Wave 2A/3A (R1-4 & R1-5 + WHT-32): Resolve symmetric 40-layer WHT-64/32 W2 mask and 40L Dense HiLo masks via SSOT
    // right after hbm_fp8_layers_ is finalized and BEFORE init_scratch() / init_promoted_ep_weights().
    {
        const WhtCliSelection wht_cli = resolve_moe_w2_wht_cli(cfg_.moe_w2_wht64, cfg_.moe_w2_wht32);
        if (!wht_cli.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --moe-w2-wht64/--moe-w2-wht32 configuration: ") +
                                        wht_cli.reason);
        }
        const Wht64Scope wht_scope = parse_wht64_scope(cfg_.moe_w2_wht64_scope);
        const uint64_t keep_mask = parse_layer_mask40(cfg_.moe_w2_wht64_hilo_keep);
        const Wht64MaskResult wr = resolve_moe_w2_wht_mask(
            wht_cli.rot, wht_scope, hbm_fp8_layers_, use_moe_fp8_143_, moe_inter_dim(), keep_mask);
        if (!wr.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --moe-w2-wht configuration: ") + wr.reason);
        }
        const bool any_wht_sram = dsv41_any_wht_sram_layers(hbm_fp8_layers_, wr.mask);
        const Wht64RuntimeSupportResult wrt = validate_wht_flat_prefill_support(
            wr.rot, wr.mask != 0ull, use_pf_paged_moe_, use_hbm_fp8_moe_, use_sram_fp8_moe_,
            use_tp4_moe_, use_tp8_moe_, use_tp_w13_tb(), ep_local_experts(), any_wht_sram);
        if (!wrt.valid) {
            throw std::invalid_argument(std::string("dsv41: invalid --moe-w2-wht runtime topology: ") + wrt.reason);
        }
        layer_wht_rot_ = (wr.mask != 0ull) ? wr.rot : WhtRotBlockSize::None;
        layer_wht64_mask_ = wr.mask;
        pf_wht64_mask_ = wr.mask;
        dec_wht64_mask_ = wr.mask;
        validate_wht_pf_dec_symmetry(layer_wht_rot_, pf_wht64_mask_, layer_wht_rot_, dec_wht64_mask_);

        const auto pf_dm = resolve_dense_layer_hilo_masks(pf_hilo_mask_, cfg_.dense_hilo_layers);
        const auto dec_dm = pf_dm;
        validate_dense_pf_dec_symmetry(pf_dm, dec_dm);
        layer_hilo_mask_ = pf_dm;
        use_sym_dense_hilo_ = use_hbm_fp8_dense_ && (!cfg_.dense_hilo_layers.empty() || ((pf_hilo_mask_ & 63) != 15));
        uint8_t dm_or = 0u, dm_and = 63u;
        for (int l = 0; l < 40; ++l) {
            const uint8_t m = static_cast<uint8_t>(layer_hilo_mask_[size_t(l)] & 63u);
            dm_or |= m;
            dm_and &= m;
        }
        dense_hilo_union_mask_ = dm_or;
        dense_hilo_var_bits_ = static_cast<uint8_t>(dm_or ^ dm_and);
        if (use_fp8_sh2_ && use_sym_dense_hilo_ && ((dense_hilo_var_bits_ & kDenseHiloBitSh13) != 0u)) {
            throw std::invalid_argument(
                "dsv41: fail-closed (G2-BUG-16): per-layer sh13 HiLo is unsupported with FP8 shared.w2");
        }

        if (cfg_.rank == 0 && (layer_wht64_mask_ != 0ull || use_sym_dense_hilo_ || !cfg_.sq_calib_path.empty() || cfg_.epilogue_f8_fuse)) {
            std::printf("[dsv41] Wave 2A/3A quant resolved: moe_w2_wht_rot=%d moe_w2_wht64=%d moe_w2_wht32=%d scope=%s mask=%s (%d/40L, hbm=%d sram=%d) "
                        "dense_hilo=%s(sym=%d,union=0x%02x,var=0x%02x) pf_idx_zsurv=%d epilogue_f8_fuse=%d sq_calib=%s\n",
                        wht_rot_block_size_int(layer_wht_rot_),
                        cfg_.moe_w2_wht64 ? 1 : 0, cfg_.moe_w2_wht32 ? 1 : 0, wht64_scope_name(wht_scope),
                        format_layer_mask40_hex(layer_wht64_mask_).c_str(), wr.layer_count,
                        any_wht64_hbm() ? 1 : 0, any_wht64_sram() ? 1 : 0,
                        summarize_dense_layer_hilo_masks(layer_hilo_mask_).c_str(),
                        use_sym_dense_hilo_ ? 1 : 0, unsigned(dense_hilo_union_mask_), unsigned(dense_hilo_var_bits_),
                        cfg_.pf_idx_zero_survivor ? 1 : 0, cfg_.epilogue_f8_fuse ? 1 : 0,
                        cfg_.sq_calib_path.empty() ? "none" : cfg_.sq_calib_path.c_str());
        }
    }

    // 6. Init scratch, KV cache, host offload, promoted FP8 EP layers, remaining MXFP4 EP layers, and paged pool!
    init_scratch();
    kv_.init(dev_, syn_st_, cfg_.max_seq_len, cfg_.max_slots, use_compact_kv_,
             use_host_kv_offload_ ? host_kv_hbm_rows_ : 0,
             use_compact_idx_k_, use_index_mirror_, use_compact_win_, use_stream_idx_mirror_,
             use_kv_paged_);
    kv_.set_zero_kernel(k_.zero_u8);
    if (!kv_.paged_idx && kv_.has_prefill_stage()) {
        const int need_r2 = std::max(16384, (pf_macro_T_ * cfg_.world_size) / 2);
        const int need_r1 = std::max(16384, pf_macro_T_ * cfg_.world_size);
        if (kv_.stage_cmp_cap(0) < need_r2 || kv_.stage_cmp_cap(3) < need_r1) {
            throw std::runtime_error(
                "dsv41: PrefillStage cap too small (r2=" + std::to_string(kv_.stage_cmp_cap(0)) +
                " need>=" + std::to_string(need_r2) + ", r1=" + std::to_string(kv_.stage_cmp_cap(3)) +
                " need>=" + std::to_string(need_r1) + ")");
        }
    }
    if (use_pf_idx_fp8_ && kv_.stream_idx_mirror) {
        sc_.ik_f8 = kv_.idx_mirror(0);
        sc_.ik_kscale = sc_.ik_f8 + 65536ull * kIdxDim;
    }
    idx_mirror_slot_ = kv_.index_mirror ? 0 : -1;
    host_kv_.init(dev_, rt_, kv_);
    if (cfg_.host_kv_private_budget_bytes > 0) {
        host_kv_.set_private_budget_bytes(cfg_.host_kv_private_budget_bytes);
    }
    if (cfg_.rank == 0 && host_kv_.enabled()) {
        std::printf("[dsv41] host_kv_offload ready: zc_pdma=%d zc_cidx=%d numa_workers=%d stage=16MiB cidx=8MiB priv_budget=%.2fGiB thp_prealloc=%d(%.0fMiB)\n",
                    host_kv_.zero_copy_pdma_enabled() ? 1 : 0,
                    host_kv_.zero_copy_cidx_enabled() ? 1 : 0,
                    host_kv_.worker_thread_count(),
                    double(host_kv_.host_private_budget_bytes()) / double(1ull << 30),
                    host_kv_.hugepage_prealloc_active() ? 1 : 0,
                    double(host_kv_.prealloc_planned_bytes()) / double(1ull << 20));
    }

    init_promoted_ep_weights(t0_predeq);
    verify_hbm_layout_invariants();

    if (hbm_fp8_layers_ < 40) {
        UploadStats st_ep;
        const bool keep_mtp_ep = dspark_enabled_ && !use_draft_fp8_moe_ && !use_draft_tp_moe_;
        const int promote_n = hbm_fp8_layers_;
        auto keep_expert = [keep_mtp_ep, promote_n](const std::string& name) {
            if (!keep_mtp_ep && name.rfind("mtp", 0) == 0) return false;
            if (promote_n > 0 && name.size() > 2 && name[0] == 'l' && name[1] >= '0' && name[1] <= '9') {
                const size_t dot = name.find('.');
                if (dot != std::string::npos) {
                    const int layer = std::atoi(name.substr(1, dot - 1).c_str());
                    if (layer < promote_n) return false;
                }
            }
            return true;
        };
        if (!keep_mtp_ep || use_sram_fp8_moe_ || promote_n > 0) {
            st_ep = expert_w_->upload_filtered(
                dev_, syn_st_, keep_expert, 256ull << 20, /*group_expert_layers=*/use_sram_fp8_moe_);
        } else {
            st_ep = expert_w_->upload(dev_, syn_st_);
        }
        for (int l = promote_n; l < 40; ++l) {
            const std::string lp = "l" + std::to_string(l);
            mxfp4_w13_w_addr_[l] = expert_w_->addr(lp + ".moe.w13.w");
            mxfp4_w13_s_addr_[l] = expert_w_->addr(lp + ".moe.w13.s");
            mxfp4_w2_w_addr_[l]  = expert_w_->addr(lp + ".moe.w2.w");
            mxfp4_w2_s_addr_[l]  = expert_w_->addr(lp + ".moe.w2.s");
        }
        if (use_sram_fp8_moe_) {
            const uint64_t e_loc = uint64_t(ep_local_experts());
            const uint64_t F_loc = uint64_t(moe_inter_dim());
            const uint64_t s13w = e_loc * (2ull * F_loc) * uint64_t(kDim / 2);
            const uint64_t s13s = e_loc * (2ull * F_loc) * uint64_t(kDim / 32);
            const uint64_t s2w  = e_loc * uint64_t(kDim) * (F_loc / 2ull);
            const uint64_t s2s  = e_loc * uint64_t(kDim) * (F_loc / 32ull);
            for (int l = promote_n + 1; l < 40; ++l) {
                const uint64_t rel = uint64_t(l - promote_n);
                if (mxfp4_w13_w_addr_[l] != mxfp4_w13_w_addr_[promote_n] + rel * s13w ||
                    mxfp4_w13_s_addr_[l] != mxfp4_w13_s_addr_[promote_n] + rel * s13s ||
                    mxfp4_w2_w_addr_[l]  != mxfp4_w2_w_addr_[promote_n]  + rel * s2w ||
                    mxfp4_w2_s_addr_[l]  != mxfp4_w2_s_addr_[promote_n]  + rel * s2s) {
                    throw std::runtime_error("dsv41: grouped MXFP4 expert arena non-contiguous at layer " + std::to_string(l));
                }
            }
        if (use_sram_fp8_moe_ && use_moe_fp8_143_) {
            const uint64_t e_all_sram = uint64_t(40 - promote_n) * e_loc;
            if (e_all_sram > 0) {
                const uint32_t w13_ng = uint32_t((2ull * F_loc + 255ull) / 256ull);
                DirectPlan pl_cs(rt_);
                SobTracker sob_cs;
                DirectTpcTensor t_cs13[4] = {
                    t3(mxfp4_w13_w_addr_[promote_n], DType::U8, uint32_t(2ull * F_loc), kDim / 2, uint32_t(e_all_sram)),
                    t3(mxfp4_w13_s_addr_[promote_n], DType::U8, uint32_t(2ull * F_loc), kDim / 32, uint32_t(e_all_sram)),
                    t2(w13_c_code_addr_[promote_n], DType::U8, uint32_t(2ull * F_loc), uint32_t(e_all_sram)),
                    t2(w13_c_scale_addr_[promote_n], DType::BF16, uint32_t(2ull * F_loc), uint32_t(e_all_sram)),
                };
                sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs13, {}, w13_ng * uint32_t(e_all_sram), /*is_final=*/false);
                DirectTpcTensor t_cs2[4] = {
                    t3(mxfp4_w2_w_addr_[promote_n], DType::U8, kDim, uint32_t(F_loc / 2ull), uint32_t(e_all_sram)),
                    t3(mxfp4_w2_s_addr_[promote_n], DType::U8, kDim, uint32_t(F_loc / 32ull), uint32_t(e_all_sram)),
                    t2(w2_c_code_addr_[promote_n], DType::U8, kDim, uint32_t(e_all_sram)),
                    t2(w2_c_scale_addr_[promote_n], DType::BF16, kDim, uint32_t(e_all_sram)),
                };
                sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs2, {}, 20u * uint32_t(e_all_sram), /*is_final=*/true);
                pl_cs.prepare();
                const double cs_us = pl_cs.run();
                if (cfg_.rank == 0) {
                    std::printf("[dsv41] moe_fp8_143=1 (%.1f MiB per-channel E8M0 scales extracted for %d SRAM layers in %.2f ms)\n",
                                double(moe_f8_scale_arena_->size()) / double(1ull << 20), 40 - promote_n, cs_us * 1e-3);
                }
            }
            if (any_wht64_sram()) {
                // Wave 2A R1-4 (all40 scope): pre-extract exact WHT-64 rotated w2_c_code + w2_c_scale
                // for SRAM layers using reusable SRAM scratch (+0 B HBM; runtime uses KS=3 rot=1 bit17=0!).
                const double t_sw0 = now_ms();
                const uint64_t sb = align4k_u(rt_.sram_base());
                const uint64_t sram_end = rt_.sram_base() + rt_.sram_usable();
                const uint64_t sram_avail = (sb < sram_end) ? (sram_end - sb) : 0ull;
                const uint64_t slot_b = align_up(uint64_t(kDim) * F_loc);
                if (sram_avail < slot_b) {
                    throw std::runtime_error("dsv41: insufficient usable SRAM for WHT-64 startup pre-extraction");
                }
                const uint32_t n_slots = std::max<uint32_t>(1u, std::min<uint32_t>(8u, uint32_t(sram_avail / slot_b)));
                int n_sram_wht = 0;
                for (int l = promote_n; l < 40; ++l) {
                    if (!layer_uses_wht64(l)) continue;
                    ++n_sram_wht;
                    for (uint32_t e0 = 0; e0 < uint32_t(e_loc); e0 += n_slots) {
                        const uint32_t e1 = std::min<uint32_t>(uint32_t(e_loc), e0 + n_slots);
                        DirectPlan pl(rt_);
                        for (uint32_t e = e0; e < e1; ++e) {
                            const int32_t slot_i = -int32_t(e + 1);
                            const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(
                                1u, layer_wht_rot_, /*write_cscale=*/true, slot_i);
                            DirectTpcTensor t2_[5] = {
                                t3(mxfp4_w2_w_addr_[l], DType::U8, kDim, uint32_t(F_loc / 2ull), uint32_t(e_loc)),
                                t3(mxfp4_w2_s_addr_[l], DType::U8, kDim, uint32_t(F_loc / 32ull), uint32_t(e_loc)),
                                t2(w2_c_code_addr_[l], DType::U8, kDim, uint32_t(e_loc)),
                                t2(w2_c_scale_addr_[l], DType::BF16, kDim, uint32_t(e_loc)),
                                t2(sb + uint64_t(e - e0) * slot_b, DType::U8, kDim, uint32_t(F_loc)),
                            };
                            const uint32_t s2_[3] = {0u, uint32_t(slot_i), ks2};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        }
                        pl.prepare();
                        pl.run();
                    }
                }
                if (cfg_.rank == 0) {
                    std::printf("[dsv41] moe_w2_wht64 SRAM startup c_code/c_scale pre-extraction: %d layers (%llu e/L) in %.1f ms (+0 B HBM)\n",
                                n_sram_wht, static_cast<unsigned long long>(e_loc), now_ms() - t_sw0);
                }
            }
        }
        }
        if (keep_mtp_ep && expert_w_->is_in_hbm("mtp0.moe.w13.w") &&
            k_.mxfp4_chan_scale != 0 && k_.mxfp4_vmoe_f8_up != 0 && k_.mxfp4_vmoe_f8_dn != 0) {
            const uint32_t mtp_eloc = uint32_t(128 / cfg_.world_size);
            const uint64_t b13_c = align_up(uint64_t(2 * kInterDim) * mtp_eloc);
            const uint64_t b13_s = align_up(uint64_t(2 * kInterDim) * mtp_eloc * 2ull);
            const uint64_t b2_c  = align_up(uint64_t(kDim) * mtp_eloc);
            const uint64_t b2_s  = align_up(uint64_t(kDim) * mtp_eloc * 2ull);
            const uint64_t per_m = b13_c + b13_s + b2_c + b2_s;
            mtp_moe_f8_scale_arena_ = std::make_unique<DeviceBuffer>(dev_, per_m * 3ull);
            const uint64_t mbase = mtp_moe_f8_scale_arena_->address();
            DirectPlan pl_mcs(rt_);
            SobTracker sob_mcs;
            for (int m = 0; m < 3; ++m) {
                const std::string mp = "mtp" + std::to_string(m);
                uint64_t p = mbase + uint64_t(m) * per_m;
                mtp_w13_c_code_addr_[m]  = p; p += b13_c;
                mtp_w13_c_scale_addr_[m] = p; p += b13_s;
                mtp_w2_c_code_addr_[m]   = p; p += b2_c;
                mtp_w2_c_scale_addr_[m]  = p;
                DirectTpcTensor t_cs13[4] = {
                    t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, mtp_eloc),
                    t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, mtp_eloc),
                    t2(mtp_w13_c_code_addr_[m], DType::U8, 2 * kInterDim, mtp_eloc),
                    t2(mtp_w13_c_scale_addr_[m], DType::BF16, 2 * kInterDim, mtp_eloc),
                };
                sob_mcs.add_tpc(pl_mcs, k_.mxfp4_chan_scale, t_cs13, {}, 18u * mtp_eloc, /*is_final=*/false);
                DirectTpcTensor t_cs2[4] = {
                    t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, mtp_eloc),
                    t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, mtp_eloc),
                    t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, mtp_eloc),
                    t2(mtp_w2_c_scale_addr_[m], DType::BF16, kDim, mtp_eloc),
                };
                sob_mcs.add_tpc(pl_mcs, k_.mxfp4_chan_scale, t_cs2, {}, 20u * mtp_eloc, /*is_final=*/(m == 2));
            }
            pl_mcs.prepare();
            const double mcs_us = pl_mcs.run();
            use_mtp_mxfp4_f8_ = true;
            if (cfg_.rank == 0) {
                std::printf("[dsv41] mtp_mxfp4_f8=1 (%.2f MiB per-channel E8M0 scales extracted for 3L MTP in %.2f ms)\n",
                            double(mtp_moe_f8_scale_arena_->size()) / double(1ull << 20), mcs_us * 1e-3);
            }
        }
        if (cfg_.rank == 0) {
            std::printf("[dsv41] weights uploaded: shared %.2f GiB (%.1f GiB/s, dedup=%d) + ep%d %.2f GiB (%.1f GiB/s, sram_moe=%d, hbm_fp8_layers=%d/40, draft_fp8=%d)\n",
                        st_sh.gib, st_sh.gib_per_s(), dedup_shared_hbm_ ? 1 : 0,
                        cfg_.world_size, st_ep.gib, st_ep.gib_per_s(),
                        use_sram_fp8_moe_ ? 1 : 0, hbm_fp8_layers_, use_draft_fp8_moe_ ? 1 : 0);
        }
    } else if (cfg_.rank == 0) {
        std::printf("[dsv41] shared uploaded %.2f GiB (%.1f GiB/s, dedup=%d); streamed EP%d MXFP4 -> %s (40/40) + BF16 dense\n",
                    st_sh.gib, st_sh.gib_per_s(), dedup_shared_hbm_ ? 1 : 0, cfg_.world_size,
                    use_moe_fp8_143_ ? "per-channel FP8_143_PC" : "lossless FP8_152");
    }

    // Phase 4A W3: Allocate unified 544 KiB IdxPagePool from remaining HBM above 1.53 GiB floor
    // (guarantees D2 hard floor free >= 1.50 GiB and single-bank 32-bit AGU ceiling <= 3,855 frames).
    if (use_route1c_ && !kv_.paged_idx) {
        if (cfg_.rank == 0) {
            std::printf("[dsv41][WARN] route1c=1 requires paged_idx=1; falling back to route1c=0\n");
        }
        use_route1c_ = false;
    }
    if (kv_.paged_idx) {
        const auto di_pre_pool = dev_.info();
        constexpr uint64_t kPoolFreeFloor = 1568ull << 20;  // 1.53125 GiB (> 1.50 GiB D2 hard floor)
        const uint64_t pt_est = 4ull * align_up(uint64_t(std::max(1, kv_.max_slots)) *
                                                uint64_t(KvGeometry::kMaxPages) * 4ull);
        const uint64_t avail = (di_pre_pool.free_bytes > kPoolFreeFloor + pt_est)
                                   ? (di_pre_pool.free_bytes - kPoolFreeFloor - pt_est)
                                   : 0ull;
        const bool need_dummy_sink = (dp_groups_ > 1);
        int max_avail_frames = calc_r1c_paged_pool_frames(
            di_pre_pool.free_bytes, pt_est, use_route1c_, /*reserve_dummy_sink=*/false, kPoolFreeFloor);
        if (cfg_.world_size > 1 && comm_ && comm_->coord()) {
            // Ensure identical paged idx_pool byte size across all ranks (required for symmetric SP4
            // and collective RDMA buffer registration).
            int32_t my_nf = static_cast<int32_t>(max_avail_frames);
            int32_t all_nf[kMaxRanks]{};
            comm_->coord()->oob_allgather(cfg_.rank, &my_nf, all_nf, sizeof(int32_t));
            for (int r = 0; r < cfg_.world_size; ++r) {
                if (all_nf[r] < max_avail_frames) max_avail_frames = all_nf[r];
            }
        }
        int num_frames = max_avail_frames;
        if (cfg_.kv_pool_max_frames > 0 && cfg_.kv_pool_max_frames < max_avail_frames) {
            num_frames = cfg_.kv_pool_max_frames;
        } else if (need_dummy_sink && num_frames > 1) {
            // Reserve 1 physical frame inside `avail` so the dedicated multi-DP dummy_sink_frame
            // never exceeds the D2 1.53 GiB free-HBM floor or 3,855 single-bank AGU ceiling.
            --num_frames;
        }
        const int min_frames = KvGeometry::pages_for_tokens(std::min(cfg_.max_seq_len, 16384));
        if (num_frames < min_frames) {
            throw std::runtime_error(
                "dsv41: insufficient HBM for paged idx_k pool (avail=" +
                std::to_string(avail >> 20) + " MiB, frames=" + std::to_string(num_frames) +
                ", min=" + std::to_string(min_frames) + ", route1c=" + std::to_string(use_route1c_ ? 1 : 0) + ")");
        }
        kv_.init_paged_pool(dev_, syn_st_, num_frames, /*reserve_dummy_sink=*/need_dummy_sink);
        if (use_route1c_) {
            const uint64_t r1c_bytes = uint64_t(num_frames + 1) * kR1cFrameB;
            r1c_pool_ = std::make_unique<DeviceBuffer>(dev_, r1c_bytes);
            r1c_pool_frames_ = num_frames;
            r1c_dummy_page_ = r1c_pool_->address() + uint64_t(num_frames) * kR1cFrameB;
            r1c_cache_.init(num_frames);
            std::vector<uint8_t> zeros(size_t(kR1cFrameB), 0u);
            rt_.pdma_h2d_sync(zeros.data(), r1c_dummy_page_, uint32_t(kR1cFrameB));
            if (cfg_.rank == 0) {
                std::printf("[dsv41][AUDIT] route1c_sidecar_pool: frames=%d (+1 dummy), 132 B/row (%.2f GiB), post_free=%.4f GiB\n",
                            r1c_pool_frames_, double(r1c_bytes) / double(1ull << 30),
                            double(dev_.info().free_bytes) / double(1ull << 30));
            }
        }
        if (kv_.has_prefill_stage()) {
            const int need_r2 = std::max(16384, (pf_macro_T_ * cfg_.world_size) / 2);
            const int need_r1 = std::max(16384, pf_macro_T_ * cfg_.world_size);
            if (kv_.stage_cmp_cap(0) < need_r2 || kv_.stage_cmp_cap(3) < need_r1) {
                throw std::runtime_error(
                    "dsv41: paged PrefillStage cap too small (r2=" + std::to_string(kv_.stage_cmp_cap(0)) +
                    " need>=" + std::to_string(need_r2) + ", r1=" + std::to_string(kv_.stage_cmp_cap(3)) +
                    " need>=" + std::to_string(need_r1) + ")");
            }
        }
        if (cfg_.rank == 0) {
            const auto di_post = dev_.info();
            std::printf("[dsv41][AUDIT] paged_idx_pool: frames=%d (%.2f MiB, pt=%.1f KiB, max_single_bank=%d) "
                        "stage_max_seq=%d solo=%d free_post=%.4f GiB\n",
                        kv_.idx_pool.total_frames(),
                        double(kv_.idx_pool.pool_bytes()) / double(1ull << 20),
                        double(kv_.idx_pool.pt_bytes()) / 1024.0,
                        KvGeometry::kMaxSingleBankFrames,
                        kv_.stage_max_seq, kv_.has_solo_region() ? 1 : 0,
                        double(di_post.free_bytes) / double(1ull << 30));
        }
    }

    {
        const auto di = dev_.info();
        const uint64_t rope_bytes =
            (rope_.cos_win ? rope_.cos_win->size() : 0ull) +
            (rope_.sin_win ? rope_.sin_win->size() : 0ull) +
            (rope_.cos_cmp ? rope_.cos_cmp->size() : 0ull) +
            (rope_.sin_cmp ? rope_.sin_cmp->size() : 0ull);
        const uint64_t weights_b =
            (shared_w_ ? shared_w_->arena_bytes() : 0ull) +
            (expert_w_ ? expert_w_->arena_bytes() : 0ull) +
            (dfly2_shared_w_ ? dfly2_shared_w_->arena_bytes() : 0ull) +
            (dfly2_expert_w_ ? dfly2_expert_w_->arena_bytes() : 0ull) +
            (shared_bf16_arena_ ? shared_bf16_arena_->size() : 0ull) +
            (dense_f8_scale_arena_ ? dense_f8_scale_arena_->size() : 0ull) +
            (expert_fp8_arena_ ? expert_fp8_arena_->size() : 0ull) +
            (mtp_bf16_arena_ ? mtp_bf16_arena_->size() : 0ull) +
            (mtp_fp8_arena_ ? mtp_fp8_arena_->size() : 0ull) +
            (fp8_head_buf_ ? fp8_head_buf_->size() : 0ull) +
            (moe_f8_scale_arena_ ? moe_f8_scale_arena_->size() : 0ull) +
            (mtp_moe_f8_scale_arena_ ? mtp_moe_f8_scale_arena_->size() : 0ull) +
            (ep4_eplb_lut_buf_[0] ? (ep4_eplb_lut_buf_[0]->size() + (ep4_eplb_lut_buf_[1] ? ep4_eplb_lut_buf_[1]->size() : 0ull)) : 0ull) +
            (r1c_pool_ ? r1c_pool_->size() : 0ull) +
            (bias_vl_buf_ ? bias_vl_buf_->size() : 0ull) +
            rope_bytes;
        const uint64_t kv_fix_b = kv_.arena ? kv_.arena->size() : 0ull;
        const uint64_t kv_pool_b = kv_.paged_idx ? (kv_.idx_pool.pool_bytes() + kv_.idx_pool.pt_bytes()) : 0ull;
        const uint64_t scratch_b = sc_.arena ? sc_.arena->size() : 0ull;
        hbm_post_init_snap_.synapse_total_bytes = di.total_bytes;
        hbm_post_init_snap_.synapse_free_bytes = di.free_bytes;
        hbm_post_init_snap_.weights_bytes = weights_b;
        hbm_post_init_snap_.kv_fix_bytes = kv_fix_b;
        hbm_post_init_snap_.kv_pool_bytes = kv_pool_b;
        hbm_post_init_snap_.kv_frame_bytes = KvGeometry::kFrameB;
        hbm_post_init_snap_.scratch_bytes = scratch_b;
        hbm_post_init_snap_.code_pool_used_bytes = rt_.code_pool_used_bytes();
        hbm_post_init_snap_.code_pool_cap_bytes = CodePoolHysteresis::kHardLimitB;

        if (cfg_.rank == 0) {
            const uint64_t kv_total_b = kv_fix_b + kv_pool_b;
            std::printf("[dsv41] KV+RoPE ready: max_seq_len=%d slots=%d compact_kv=%d host_offload=%d(dec=%d/%d,stage=%d/%d,solo=%d) paged_idx=%d(frames=%d) KV=%.2f GiB | HBM free=%.2f/%.2f GiB\n",
                        cfg_.max_seq_len, cfg_.max_slots, kv_.compact_cmp ? 1 : 0,
                        kv_.host_offload ? 1 : 0, kv_.hbm_cmp_r2, kv_.hbm_cmp_r1,
                        kv_.stage_cmp_r2, kv_.stage_cmp_r1, kv_.solo_cmp_rows,
                        kv_.paged_idx ? 1 : 0, kv_.paged_idx ? kv_.idx_pool.total_frames() : 0,
                        double(kv_total_b) / double(1ull << 30),
                        double(di.free_bytes) / double(1ull << 30),
                        double(di.total_bytes) / double(1ull << 30));
            std::printf("[dsv41][AUDIT] hbm_post_init: total=%.4f GiB free=%.4f GiB used=%.4f GiB | weights=%.2f MiB kv=%.2f MiB (fix=%.2f MiB, pool=%.2f MiB, stream_mir=%d, paged=%d) scratch=%.2f MiB hbmL=%d/40 draft_fp8=%d\n",
                        double(di.total_bytes) / double(1ull << 30),
                        double(di.free_bytes) / double(1ull << 30),
                        double(di.total_bytes - di.free_bytes) / double(1ull << 30),
                        double(weights_b) / double(1ull << 20),
                        double(kv_total_b) / double(1ull << 20),
                        double(kv_fix_b) / double(1ull << 20),
                        kv_.paged_idx ? double(kv_.idx_pool.pool_bytes()) / double(1ull << 20) : 0.0,
                        kv_.stream_idx_mirror ? 1 : 0, kv_.paged_idx ? 1 : 0,
                        double(scratch_b) / double(1ull << 20),
                        hbm_fp8_layers_, use_draft_fp8_moe_ ? 1 : 0);
        }
    }

    if (!cfg_.kv_trace_path.empty()) {
        kv_trace_.open(cfg_.kv_trace_path, cfg_.rank, cfg_.world_size, ep_local_experts(),
                       uint16_t(std::clamp(cfg_.max_slots, 1, 65535)),
                       uint32_t(std::max(1, cfg_.max_seq_len)),
                       /*write_kv_file=*/(cfg_.rank == 0));
        if (cfg_.rank == 0) {
            std::printf("[dsv41] G2MKVT v1 kv_trace enabled -> %s (+ per-rank 4B MoE routing histogram .r<rank>.moe_hist.json)\n",
                        cfg_.kv_trace_path.c_str());
        }
    }

    if (cfg_.profile_device_tick) {
        rt_.enable_device_tick_profiler(pf_tbo_enabled_ ? 65536u : 32768u);
    }

    // Phase 9B: On 8-card >=32K configs, eagerly pre-build PF cand-block MME indexer (~0.79 MiB code_pool, +0 B HBM)
    // so the first >=32K active prefill slice never incurs a one-time +135 ms CPU ECB compile spike under Gate 9 SLA!
    if (cfg_.world_size == 8 && use_pf_cand_mme_ && cfg_.max_seq_len >= pf_cand_mme_min_pos_ &&
        mme_d_idx_dot_t1_8192_.signal_count > 0 && !dfly2_enabled_) {
        ensure_pf_cand_mme_plans();
    }

    // 7. Standalone T=1 C1 decode plans are built lazily on first decode_step / profile_c1_breakdown
    //    so DSpark serving avoids spending ~7.8 MiB of code_pool on unused C1 fallback plans.
    register_comm_buffers();
    if (cfg_.world_size > 1 && comm_) {
        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, 64, hcclBfloat16, hcclSum);
        comm_->synchronize();
    }
    if (cfg_.rank == 0) {
        std::printf("[dsv41] comm_backend=%s tier=%d hw_chain=%d registered_bufs=%zu\n",
                    comm_backend_name(),
                    comm_ ? comm_->tier() : 0,
                    (comm_ && comm_->hw_chain_supported()) ? 1 : 0,
                    registered_comm_bufs_.size());
    }
}

void Dsv41Engine::register_comm_buffers() {
    // Vendor RDMA memory registration for every arena handed to a communicator (0 B HBM, no-op on HCL).
    auto reg_one = [this](EpCommunicator* c, const DeviceBuffer* buf) {
        if (!c || !buf) return;
        const uint64_t addr = buf->address();
        const uint64_t bytes = buf->size();
        if (addr == 0 || bytes == 0) return;
        c->register_buffer(addr, static_cast<size_t>(bytes));
        registered_comm_bufs_.push_back({c, addr});
    };
    if (cfg_.world_size > 1 && bias_vl_buf_ && !vl_mask_buf_) {
        // Pre-allocate the 96 KiB VL mask buffer symmetrically on all ranks so collective
        // RDMA registration covers DP VL-mask all_gather without lazy OOB fallbacks.
        vl_mask_buf_ = std::make_unique<DeviceBuffer>(dev_, 24576ull * sizeof(int32_t));
    }
    if (cfg_.world_size > 1 && comm_) {
        comm_->attach_direct_runtime(&rt_);
        reg_one(comm_, sc_.arena.get());
        if (pf_tbo_enabled_ && tbo_arena_) {
            // Wave 3B-P2 Zero-RTR pre-registration for dedicated union-external TBO arena
            // (covers ag_send_f8[0/1] + MB1 x_glob/y_moe_glob/y_moe_sum across Lane 0 & Lane 1).
            reg_one(comm_, tbo_arena_.get());
        }
        reg_one(comm_, kv_.arena.get());
        if (kv_.idx_pool.active()) reg_one(comm_, &kv_.idx_pool.buffer());
        reg_one(comm_, shared_bf16_arena_.get());
        reg_one(comm_, expert_fp8_arena_.get());
        reg_one(comm_, moe_f8_scale_arena_.get());
        reg_one(comm_, vl_mask_buf_.get());
    }
    if (tp_comm_) {
        tp_comm_->attach_direct_runtime(&rt_);
        reg_one(tp_comm_, sc_.arena.get());
        reg_one(tp_comm_, shared_bf16_arena_.get());
    }
    if (dp_comm_) {
        dp_comm_->attach_direct_runtime(&rt_);
        reg_one(dp_comm_, sc_.arena.get());
        reg_one(dp_comm_, vl_mask_buf_.get());
    }
}

Dsv41Engine::~Dsv41Engine() {
    try { drain_c1_engram_prelaunch(); } catch (...) {}
    drain_pf_lookahead();
    drain_c1_commit();
    if (comm_) {
        try { comm_->attach_direct_runtime(nullptr); } catch (...) {}
    }
    if (tp_comm_) {
        try { tp_comm_->attach_direct_runtime(nullptr); } catch (...) {}
    }
    if (dp_comm_) {
        try { dp_comm_->attach_direct_runtime(nullptr); } catch (...) {}
    }
    for (auto it = registered_comm_bufs_.rbegin(); it != registered_comm_bufs_.rend(); ++it) {
        try {
            it->first->unregister_buffer(it->second);
        } catch (...) {
        }
    }
    registered_comm_bufs_.clear();
    if (kv_trace_.enabled()) {
        if (cfg_.rank == 0) {
            std::printf("[dsv41] kv_trace closing: %llu records written -> %s\n",
                        static_cast<unsigned long long>(kv_trace_.record_count()),
                        cfg_.kv_trace_path.c_str());
        }
        kv_trace_.close();
    }
    if (cfg_.rank == 0 && host_kv_.enabled() && (host_kv_.stats().remap_calls > 0 || host_kv_.stats().ingest_rows > 0) && !host_kv_stats_printed_) {
        print_host_kv_stats_v2("shutdown");
    }
}

void Dsv41Engine::flush_kv_trace() {
    if (kv_trace_.enabled()) {
        kv_trace_.flush_moe_histogram();
    }
}

void Dsv41Engine::print_host_kv_stats_v2(const char* tag) const {
    if (!host_kv_.enabled()) return;
    host_kv_stats_printed_ = true;
    const auto s1 = host_kv_.stats();
    const auto s2 = host_kv_.stats_v2();
    const double tot_ms = double(s2.total_remap_5stage_us()) * 1e-3;
    std::printf("[dsv41][HostKvStatsV2 %s] remaps=%llu ovf=%llu upg=%llu ingest_rows=%llu (%.2f ms) "
                "pcie_maps=%llu (2m=%llu 4k=%llu %.2f ms) | "
                "5-stage=%.2f ms (d2h_cidx=%.2f, lk_evict=%.2f, gather=%.2f, pdma_h2d=%.2f, h2d_remap=%.2f)\n",
                tag ? tag : "summary",
                static_cast<unsigned long long>(s1.remap_calls),
                static_cast<unsigned long long>(s2.subbatch_overflow_count),
                static_cast<unsigned long long>(s2.stage_upgrades),
                static_cast<unsigned long long>(s1.ingest_rows),
                double(s2.ingest_d2h_us) * 1e-3,
                static_cast<unsigned long long>(s2.pcie_map_calls),
                static_cast<unsigned long long>(s2.pcie_map_2m_hits),
                static_cast<unsigned long long>(s2.pcie_map_4k_fallbacks),
                double(s2.pcie_map_us) * 1e-3,
                tot_ms,
                double(s2.d2h_cidx_us) * 1e-3,
                double(s2.cpu_lookup_evict_us) * 1e-3,
                double(s2.cpu_gather_us) * 1e-3,
                double(s2.pdma_h2d_kv_us) * 1e-3,
                double(s2.h2d_cidx_remap_us) * 1e-3);
    for (int lg = 0; lg < HostKvStatsV2::kNumLayerGroups; ++lg) {
        const auto& bl = s2.by_layer[size_t(lg)];
        if (bl.remap_calls == 0) continue;
        std::printf("  [HostKvStatsV2 L%02d src=%d] calls=%llu uniq_hit=%llu uniq_miss=%llu uniq_hit_rate=%.2f%% h2d_kv=%.2f MiB\n",
                    HostKvStatsV2::kLayerIds[lg], HostKvStatsV2::kLayerSrcs[lg],
                    static_cast<unsigned long long>(bl.remap_calls),
                    static_cast<unsigned long long>(bl.unique_hits),
                    static_cast<unsigned long long>(bl.unique_misses),
                    100.0 * bl.unique_hit_rate(),
                    double(bl.h2d_kv_bytes) / double(1ull << 20));
    }
}

void Dsv41Engine::trace_emit_c_idxs(uint32_t step_id, uint8_t phase, int layer_id, int kv_owner, int ratio,
                                    const int32_t* tok_slots, const int32_t* tok_pos, int T,
                                    bool from_host_kv_cache, bool capture_cand_blocks,
                                    const int32_t* committed_slots,
                                    const int32_t* committed_lrows, int num_committed,
                                    const uint8_t* tok_active) {
    if (!kv_trace_.kv_file_open() || T <= 0) return;
    const int32_t* cidx_ptr = nullptr;
    const size_t need = size_t(T) * size_t(kIdxTopK);
    if (from_host_kv_cache && host_kv_.last_logical_cidxs().size() >= need) {
        cidx_ptr = host_kv_.last_logical_cidxs().data();
    } else {
        trace_cidx_tmp_.resize(need);
        rt_.pdma_d2h_sync(sc_.c_idxs, trace_cidx_tmp_.data(), uint32_t(need * sizeof(int32_t)));
        cidx_ptr = trace_cidx_tmp_.data();
    }
    const int32_t* cand_ptr = nullptr;
    uint16_t n_cand = 0;
    if (capture_cand_blocks && layer_id == 20) {
        const size_t cneed = size_t(T) * 2048u;
        trace_cand_tmp_.resize(cneed);
        rt_.pdma_d2h_sync(sc_.cand_blocks, trace_cand_tmp_.data(), uint32_t(cneed * sizeof(int32_t)));
        cand_ptr = trace_cand_tmp_.data();
        n_cand = 2048u;
    }
    if (tok_active != nullptr) {
        int n_act = 0;
        for (int ti = 0; ti < T; ++ti) {
            if (tok_active[ti]) ++n_act;
        }
        if (n_act == 0) return;
        if (n_act < T) {
            std::vector<int32_t> act_slots(static_cast<size_t>(n_act));
            std::vector<int32_t> act_pos(static_cast<size_t>(n_act));
            std::vector<int32_t> act_cidx(static_cast<size_t>(n_act) * static_cast<size_t>(kIdxTopK));
            std::vector<int32_t> act_cand;
            if (cand_ptr != nullptr && n_cand > 0) {
                act_cand.resize(size_t(n_act) * size_t(n_cand));
            }
            int out = 0;
            for (int ti = 0; ti < T; ++ti) {
                if (!tok_active[ti]) continue;
                act_slots[size_t(out)] = tok_slots[ti];
                act_pos[size_t(out)] = tok_pos[ti];
                std::memcpy(act_cidx.data() + size_t(out) * size_t(kIdxTopK),
                            cidx_ptr + size_t(ti) * size_t(kIdxTopK),
                            size_t(kIdxTopK) * sizeof(int32_t));
                if (!act_cand.empty()) {
                    std::memcpy(act_cand.data() + size_t(out) * size_t(n_cand),
                                cand_ptr + size_t(ti) * size_t(n_cand),
                                size_t(n_cand) * sizeof(int32_t));
                }
                ++out;
            }
            kv_trace_.write_record(step_id, phase, uint8_t(layer_id), uint8_t(kv_owner), uint8_t(ratio),
                                   act_slots.data(), act_pos.data(), uint16_t(n_act), act_cidx.data(),
                                   committed_slots, committed_lrows, uint16_t(std::max(0, num_committed)),
                                   act_cand.empty() ? nullptr : act_cand.data(), n_cand, /*cand_scores=*/nullptr);
            return;
        }
    }
    kv_trace_.write_record(step_id, phase, uint8_t(layer_id), uint8_t(kv_owner), uint8_t(ratio),
                           tok_slots, tok_pos, uint16_t(T), cidx_ptr,
                           committed_slots, committed_lrows, uint16_t(std::max(0, num_committed)),
                           cand_ptr, n_cand, /*cand_scores=*/nullptr);
}

void Dsv41Engine::ensure_vl_kernels_and_mask() {
    const std::string tpc_dir = g2m::resolve_tpc_obj_dir(cfg_.tpc_obj_dir, "dsv41_argmax_gaudi2.o");
    if (!k_.route_gate_vl) {
        k_.route_gate_vl = rt_.load_tpc_elf(tpc_dir + "/dsv41_route_gate_vl_gaudi2.o");
    }
    if (ep4_eplb_active_ && !k_.route_gate_eplb_vl) {
        k_.route_gate_eplb_vl = rt_.load_tpc_elf(tpc_dir + "/dsv41_route_gate_eplb_vl_gaudi2.o");
    }
    if (!vl_mask_buf_) {
        // 24576 i32 entries = 96 KiB (first 16384 for global/local mask up to 8c*2048, upper 8192 non-overlapping staging for DP AG).
        vl_mask_buf_ = std::make_unique<DeviceBuffer>(dev_, 24576ull * sizeof(int32_t));
    }
}

void Dsv41Engine::apply_vl_embed_overwrite(int start_pos, int T) {
    if (!active_vl_spans_ || active_vl_spans_->empty() || T <= 0) return;
    constexpr int kBlkToks = 256;
    std::vector<uint16_t> stage;
    for (const VlSpan& sp : *active_vl_spans_) {
        if (!sp.bf16_data || sp.n_tokens <= 0) continue;
        const int lo = std::max(start_pos, int(sp.start_pos));
        const int hi = std::min(start_pos + T, int(sp.start_pos + sp.n_tokens));
        if (lo >= hi) continue;
        for (int cur = lo; cur < hi; cur += kBlkToks) {
            const int n_blk = std::min(kBlkToks, hi - cur);
            stage.resize(size_t(n_blk) * 4u * size_t(kDim));
            for (int i = 0; i < n_blk; ++i) {
                const uint16_t* src = sp.bf16_data + size_t((cur + i) - sp.start_pos) * size_t(kDim);
                uint16_t* dst = stage.data() + size_t(i) * 4u * size_t(kDim);
                for (int hc = 0; hc < 4; ++hc) {
                    std::memcpy(dst + size_t(hc) * size_t(kDim), src, size_t(kDim) * sizeof(uint16_t));
                }
            }
            const uint64_t dev_dst = sc_.h + uint64_t(cur - start_pos) * 4ull * uint64_t(kDim) * 2ull;
            rt_.pdma_h2d_sync(stage.data(), dev_dst, size_t(n_blk) * 4u * size_t(kDim) * 2u);
        }
    }
}

bool Dsv41Engine::prepare_chunk_vl_mask(const int32_t* token_ids, int start_pos, int T,
                                        bool global_sp4, bool dp_need_ag, bool sp4_local_consensus) {
    if (!bias_vl_buf_ || T <= 0) return false;
    auto pos_is_vl = [&](int pos) -> bool {
        if (!active_vl_spans_) return false;
        for (const VlSpan& sp : *active_vl_spans_) {
            if (pos >= sp.start_pos && pos < sp.start_pos + sp.n_tokens) return true;
        }
        return false;
    };

    if (global_sp4) {
        const int UG = cfg_.world_size * T;
        if (UG > 16384) throw std::runtime_error("dsv41: vl_mask global_sp4 UG exceeds 16384 capacity");
        const int pos0 = start_pos - cfg_.rank * T;
        bool any = false;
        std::vector<int32_t> mask(size_t(UG), 0);
        for (int g = 0; g < UG; ++g) {
            if (pos_is_vl(pos0 + g)) {
                mask[size_t(g)] = 1;
                any = true;
            }
        }
        if (token_ids) {
            for (int t = 0; t < T; ++t) {
                if (token_ids[t] == EngramTable::kImageTokenId) {
                    mask[size_t(cfg_.rank * T + t)] = 1;
                    any = true;
                }
            }
        }
        if (!any) return false;
        ensure_vl_kernels_and_mask();
        rt_.pdma_h2d_sync(mask.data(), vl_mask_buf_->address(), size_t(UG) * sizeof(int32_t));
        return true;
    }

    std::vector<int32_t> mask(size_t(T), 0);
    bool any = false;
    for (int t = 0; t < T; ++t) {
        const bool is_img = (token_ids && token_ids[t] == EngramTable::kImageTokenId) || pos_is_vl(start_pos + t);
        if (is_img) {
            mask[size_t(t)] = 1;
            any = true;
        }
    }
    if (dp_need_ag && comm_ && cfg_.world_size > 1) {
        // Non-fp8-AG independent DP path: gather local mask across active DP peers so every rank routes identically.
        // Under hybrid DP2xTP4 (T_glob = dp_groups_ * T = 2*T), gather via dp_comm_ instead of 8-rank comm_!
        const bool use_dp_sub = is_dp2_tp4() && (dp_comm_ != nullptr);
        const int n_grp = use_dp_sub ? dp_groups_ : cfg_.world_size;
        if (T > 8192 || n_grp * T > 16384) {
            throw std::runtime_error("dsv41: vl_mask dp_need_ag exceeds buffer capacity");
        }
        ensure_vl_kernels_and_mask();
        const uint64_t loc_dst = vl_mask_buf_->address() + 16384ull * sizeof(int32_t);
        rt_.pdma_h2d_sync(mask.data(), loc_dst, size_t(T) * sizeof(int32_t));
        EpCommunicator* c = use_dp_sub ? dp_comm_ : comm_;
        c->all_gather(loc_dst, vl_mask_buf_->address(), size_t(T) * 2u, hcclBfloat16);
        c->synchronize();
        return true;
    }
    if (sp4_local_consensus && !any && active_vl_spans_) {
        // SP4/SP8 local pre-AG route: keep all ranks in lockstep on moe_pre_ag_vl whenever ANY rank's slice
        // in the macro-chunk overlaps a VL span (avoids cross-rank lazy plan build / code_pool asymmetry).
        const int UG = cfg_.world_size * T;
        const int pos0 = start_pos - cfg_.rank * T;
        for (int g = 0; g < UG; ++g) {
            if (pos_is_vl(pos0 + g)) {
                any = true;
                break;
            }
        }
    }
    if (!any) return false;
    if (T > 16384) throw std::runtime_error("dsv41: vl_mask local T exceeds 16384 capacity");
    ensure_vl_kernels_and_mask();
    rt_.pdma_h2d_sync(mask.data(), vl_mask_buf_->address(), size_t(T) * sizeof(int32_t));
    return true;
}

int Dsv41Engine::dp_bucket_index(int B_local) {
    if (B_local == 1) return 0;
    if (B_local == 2) return 1;
    if (B_local == 4) return 2;
    if (B_local == 8) return 3;
    if (B_local == 16 || B_local == 32) return 4;
    if (B_local == 64) return 5;
    throw std::invalid_argument("dsv41: B_local must be 1, 2, 4, 8, 16, 32, or 64");
}

void Dsv41Engine::load_kernels() {
    const std::string tpc_dir = g2m::resolve_tpc_obj_dir(cfg_.tpc_obj_dir, "dsv41_argmax_gaudi2.o");
    const bool sram_pool_on = rt_.sram_code_pool_stats().enabled;
    auto is_decode_hot_kernel = [](std::string_view name) noexcept -> bool {
        // Active 4c C1 / TP4-EP4 Decode + Prefill unified hot set (~2.4 MiB <= 2.5 MiB SRAM code pool,
        // 256 B aligned) to prevent mixed SRAM/HBM 32-bit HI-window I-cache flushes (Pitfall #41) in BOTH regimes.
        // Excludes DFly2, legacy BF16/FP8-152/vmoe kernels, and unused fallback variants.
        static constexpr std::string_view kHot[] = {
            // --- Shared / Decode hot kernels ---
            "dsv41_embed_init_gaudi2",
            "dsv41_engram_gate_gaudi2",
            "dsv41_hc_mix_proj_gaudi2",
            "dsv41_hc_mix_proj_bf16_gaudi2",
            "dsv41_hc_sinkhorn_pre_norm_gaudi2",
            "dsv41_hc_sinkhorn_only_gaudi2",
            "dsv41_hc_post_gaudi2",
            "dsv41_mega_mhc_f8_gaudi2",
            "dsv41_mega_mhc_s24_gaudi2",
            "dsv41_rmsnorm_gaudi2",
            "dsv41_final_norm_gaudi2",
            "dsv41_final_norm_f8_gaudi2",
            "dsv41_q_rescale_rope_gaudi2",
            "dsv41_rope_64_gaudi2",
            "dsv41_kv_commit_gaudi2",
            "dsv41_kv_commit_f4_gaudi2",
            "dsv41_kv_norm_rope_commit_gaudi2",
            "dsv41_compressor_gaudi2",
            "dsv41_indexer_score_f4_gaudi2",
            "dsv41_indexer_mme_reduce_paged_gaudi2",
            "dsv41_indexer_mme_reduce_bf16_gaudi2",
            "dsv41_indexer_pack_cand_k_f4_gaudi2",
            "dsv41_idx_unpack_page_sram_gaudi2",
            "dsv41_idx_gather_iq_gaudi2",
            "dsv41_idx_page_scatter_gaudi2",
            "dsv41_indexer_topk_gaudi2",
            "dsv41_indexer_bmax128_filter_gaudi2",
            "dsv41_indexer_topk_p1_gaudi2",
            "dsv41_mme_attn_pack_kv_f4_gaudi2",
            "dsv41_mme_attn_pack_kv_f4_p1_gaudi2",
            "dsv41_c1_attn_short_4k_gaudi2",
            "dsv41_mme_attn_softmax_gaudi2",
            "dsv41_mme_attn_softmax_split_gaudi2",
            "dsv41_o_invrope_tr_gaudi2",
            "dsv41_o_invrope_add_tr_gaudi2",
            "dsv41_o_invrope_add_tr_sc_gaudi2",
            "dsv41_wob_rescale_bf16_gaudi2",
            "dsv41_route_gate_gaudi2",
            "dsv41_route_gate_eplb_gaudi2",
            "dsv41_route_pkt_f8_gaudi2",
            "dsv41_route_pkt_f8_eplb_gaudi2",
            "dsv41_moe_route_pack_gaudi2",
            "dsv41_moe_gather_sram_f8_gaudi2",
            "dsv41_c1_zb_gather_qman_gaudi2",
            "dsv41_c1_moe_pack_gaudi2",
            "dsv41_zb_moe_pack_gaudi2",
            "dsv41_mxfp4_deq_f8_143_gaudi2",
            "dsv41_mxfp4_deq2_f8_143_gaudi2",
            "dsv41_moe_sram_swiglu_f8_gaudi2",
            "dsv41_moe_mme_swiglu_f8_gaudi2",
            "dsv41_moe_mme_reduce_f8_gaudi2",
            "dsv41_moe_mme_reduce_f8_ovf_gaudi2",
            "dsv41_sh_swiglu_f8_gaudi2",
            "dsv41_bf16_to_f8_dyn_gaudi2",
            "dsv41_bf16_to_f8_hilo_gaudi2",
            "dsv41_bf16_swiglu_gaudi2",
            "dsv41_h_mean4_gaudi2",
            "dsv41_markov_embed_gaudi2",
            "dsv41_markov_add_argmax_gaudi2",
            "dsv41_markov_sample_top192_gaudi2",
            "dsv41_conf_head_gaudi2",
            "dsv41_tree_topk_reduce_gaudi2",
            "dsv41_tree_build_gaudi2",
            "dsv41_tree_build_batch_gaudi2",
            "dsv41_lmhead_topk_cand_gaudi2",
            "dsv41_lmhead_rescore_gaudi2",
            "dsv41_argmax_gaudi2",
            "dsv41_comp_rollback_gaudi2",
            "dsv41_kv_row_copy_gaudi2",
            // --- Prefill pf256/pf48/SP8 hot kernels (eliminates SRAM<->HBM HI flips in prefill!) ---
            "dsv41_indexer_topk_pf0_gaudi2",
            "dsv41_indexer_topk_pf1_gaudi2",
            "dsv41_indexer_topk_pf2_gaudi2",
            "dsv41_moe_gather_flat_f8_gaudi2",
            "dsv41_moe_swiglu_flat_f8_gaudi2",
            "dsv41_moe_reduce_flat_f8_gaudi2",
            "dsv41_mme_attn_pack_kv_f8_gaudi2",
            "dsv41_mme_attn_softmax_split_f8_gaudi2",
            "dsv41_mme_attn_softmax_split_qsc_gaudi2",
            "dsv41_idx_unpack_f4_f8_gaudi2",
            "dsv41_idx_unpack_f4_gaudi2",
            "dsv41_iq_to_f8_gaudi2",
            "dsv41_indexer_mme_reduce_f8_bf16_gaudi2",
            "dsv41_indexer_mme_reduce_f8_r1c_gaudi2",
            "dsv41_indexer_mme_reduce_shared_gaudi2",
            "dsv41_o_invrope_add_f8_gaudi2",
            "dsv41_rmsnorm_rescale_f8_gaudi2",
            "dsv41_kv_norm_rope_commit_f8_gaudi2",
            "dsv41_engram_gate_f8_gaudi2",
            "dsv41_iq_rescale_rope_gaudi2",
            "dsv41_hc_pre_norm_s64_gaudi2",
            "dsv41_sinkhorn_64lane_gaudi2",
        };
        for (std::string_view k : kHot) {
            if (name == k) return true;
        }
        return false;
    };
    auto ld = [&](const char* name) -> uint64_t {
        return rt_.load_tpc_elf(tpc_dir + "/" + name + ".o",
                                sram_pool_on && is_decode_hot_kernel(name));
    };
    k_.mxfp8_gemv = ld("dsv41_mxfp8_gemv_gaudi2");
    k_.mxfp8_gemv_sk = ld("dsv41_mxfp8_gemv_sk_gaudi2");
    k_.mxfp8_gemm_b = ld("dsv41_mxfp8_gemm_b_gaudi2");
    k_.mxfp8_swiglu = ld("dsv41_mxfp8_swiglu_gaudi2");
    k_.mxfp8_swiglu_b = ld("dsv41_mxfp8_swiglu_b_gaudi2");
    k_.mxfp8_deq = ld("dsv41_mxfp8_deq_bf16_gaudi2");
    k_.mxfp8_deq_f8_pc = ld("dsv41_mxfp8_deq_f8_pc_gaudi2");
    k_.mxfp8_deq_f8_pc_sq = ld("dsv41_mxfp8_deq_f8_pc_sq_gaudi2");
    k_.bf16_to_f8 = ld("dsv41_bf16_to_f8_gaudi2");
    k_.bf16_to_f8_hilo = ld("dsv41_bf16_to_f8_hilo_gaudi2");
    k_.f8_col_gemm = ld("dsv41_f8_col_gemm_gaudi2");
    k_.q_rescale_rope = ld("dsv41_q_rescale_rope_gaudi2");
    k_.woa_rescale_quant = ld("dsv41_woa_rescale_quant_gaudi2");
    k_.hc_post_f8 = ld("dsv41_hc_post_f8_gaudi2");
    k_.mega_mhc_f8 = ld("dsv41_mega_mhc_f8_gaudi2");
    k_.mega_mhc_s24 = ld("dsv41_mega_mhc_s24_gaudi2");
    k_.wob_rescale_bf16 = ld("dsv41_wob_rescale_bf16_gaudi2");
    k_.tp4_unpack_wqb = ld("dsv41_tp4_unpack_wqb_gaudi2");
    k_.mxfp4_deq_fp8 = ld("dsv41_mxfp4_deq_fp8_gaudi2");
    k_.mxfp4_deq2_fp8 = ld("dsv41_mxfp4_deq2_fp8_gaudi2");
    k_.mxfp4_chan_scale = ld("dsv41_mxfp4_chan_scale_gaudi2");
    k_.mxfp4_deq_f8_143 = ld("dsv41_mxfp4_deq_f8_143_gaudi2");
    k_.mxfp4_deq2_f8_143 = ld("dsv41_mxfp4_deq2_f8_143_gaudi2");
    k_.mxfp4_deq_tp4_batched_f8_143 = ld("dsv41_mxfp4_deq_tp4_batched_f8_143_gaudi2");
    k_.fp8_deinterleave_t = ld("dsv41_fp8_deinterleave_t_gaudi2");
    k_.bf16_to_f8_dyn = ld("dsv41_bf16_to_f8_dyn_gaudi2");
    k_.route_pkt_f8 = ld("dsv41_route_pkt_f8_gaudi2");
    k_.moe_gather_sram_f8 = ld("dsv41_moe_gather_sram_f8_gaudi2");
    k_.c1_zb_gather_qman = ld("dsv41_c1_zb_gather_qman_gaudi2");
    k_.moe_sram_swiglu_f8 = ld("dsv41_moe_sram_swiglu_f8_gaudi2");
    k_.moe_mme_swiglu_f8 = ld(use_tp_w13_tb() ? "dsv41_moe_mme_swiglu_f8_tp_gaudi2" : "dsv41_moe_mme_swiglu_f8_gaudi2");
    // NOTE: load_kernels() runs BEFORE resolve_draft_tp_moe_policy(), so preload the [HBM] TP SwiGLU
    // variant whenever --draft-tp-moe 1 is requested on world_size==8 (F_loc=288 requires w13_tb!).
    k_.moe_mme_swiglu_f8_tp = use_tp_w13_tb()
                                  ? k_.moe_mme_swiglu_f8
                                  : ((cfg_.draft_tp_moe && cfg_.world_size == 8)
                                         ? ld("dsv41_moe_mme_swiglu_f8_tp_gaudi2")
                                         : 0ull);
    k_.moe_mme_reduce_f8 = ld("dsv41_moe_mme_reduce_f8_gaudi2");
    k_.bf16_swiglu = ld("dsv41_bf16_swiglu_gaudi2");
    k_.bf16_col_gemm = ld("dsv41_bf16_col_gemm_gaudi2");
    k_.sk_rmsnorm = ld("dsv41_sk_rmsnorm_gaudi2");
    k_.bf16_gemm4 = ld("dsv41_bf16_gemm4_gaudi2");
    k_.moe_plan = ld("dsv41_moe_plan_gaudi2");
    k_.mxfp4_moe_up = ld("dsv41_mxfp4_moe_up_gaudi2");
    k_.mxfp4_moe_dn = ld("dsv41_mxfp4_moe_dn_gaudi2");
    k_.mxfp4_vmoe_up = ld("dsv41_mxfp4_vmoe_up_gaudi2");
    k_.mxfp4_vmoe_dn = ld("dsv41_mxfp4_vmoe_dn_gaudi2");
    k_.mxfp4_vmoe_f8_up = ld("dsv41_mxfp4_vmoe_f8_up_gaudi2");
    k_.mxfp4_vmoe_f8_dn = ld("dsv41_mxfp4_vmoe_f8_dn_gaudi2");
    k_.h8_moe_up = ld("dsv41_h8_moe_up_gaudi2");
    k_.h8_moe_dn = ld("dsv41_h8_moe_dn_gaudi2");
    k_.h8_vmoe_up = ld("dsv41_h8_vmoe_up_gaudi2");
    k_.h8_vmoe_dn = ld("dsv41_h8_vmoe_dn_gaudi2");
    k_.f8_moe_up = ld("dsv41_f8_moe_up_gaudi2");
    k_.f8_moe_up_tp = ld("dsv41_f8_moe_up_tp_gaudi2");
    k_.f8_moe_dn = ld("dsv41_f8_moe_dn_gaudi2");
    k_.f8_vmoe_up = ld("dsv41_f8_vmoe_up_gaudi2");
    k_.f8_vmoe_dn = ld("dsv41_f8_vmoe_dn_gaudi2");
    k_.f8_vmoe_f8_up = ld("dsv41_f8_vmoe_f8_up_gaudi2");
    k_.f8_vmoe_f8_dn = ld("dsv41_f8_vmoe_f8_dn_gaudi2");
    k_.bf16_to_h8 = ld("dsv41_bf16_to_h8_gaudi2");
    k_.moe_mme_gather = ld("dsv41_moe_mme_gather_gaudi2");
    k_.moe_route_pack = ld("dsv41_moe_route_pack_gaudi2");
    k_.route_pkt = ld("dsv41_route_pkt_gaudi2");
    k_.moe_gather_sram = ld("dsv41_moe_gather_sram_gaudi2");
    k_.moe_mme_swiglu = ld("dsv41_moe_mme_swiglu_gaudi2");
    k_.moe_sram_swiglu = ld("dsv41_moe_sram_swiglu_gaudi2");
    k_.moe_mme_reduce = ld("dsv41_moe_mme_reduce_gaudi2");
    k_.moe_mme_reduce_slice = ld("dsv41_moe_mme_reduce_slice_gaudi2");
    // Phase 4A W4.8: only the FP8-dense path still uses woa_transpose (-64 KiB bin_pool when BF16 dense).
    if (use_hbm_fp8_dense_) k_.woa_transpose = ld("dsv41_woa_transpose_gaudi2");
    k_.moe_reduce = ld("dsv41_moe_reduce_gaudi2");
    k_.c1_moe_pack = ld("dsv41_c1_moe_pack_gaudi2");
    k_.zb_moe_pack = ld("dsv41_zb_moe_pack_gaudi2");
    k_.c1_sram_tp4_pack = ld("dsv41_c1_sram_tp4_pack_gaudi2");
    k_.moe_mme_reduce_f8_ovf = ld("dsv41_moe_mme_reduce_f8_ovf_gaudi2");
    k_.embed_init = ld("dsv41_embed_init_gaudi2");
    k_.engram_gate = ld("dsv41_engram_gate_gaudi2");
    k_.hc_mix_proj = ld("dsv41_hc_mix_proj_gaudi2");
    k_.hc_mix_proj_bf16 = ld("dsv41_hc_mix_proj_bf16_gaudi2");
    k_.hc_sinkhorn_pre_norm = ld("dsv41_hc_sinkhorn_pre_norm_gaudi2");
    k_.hc_post = ld("dsv41_hc_post_gaudi2");
    k_.bf16_gemv_f32 = ld("dsv41_bf16_gemv_gaudi2");
    k_.bf16_gemv_bf16 = ld("dsv41_bf16_gemv_bf16_gaudi2");
    k_.route_gate = ld("dsv41_route_gate_gaudi2");
    k_.route_gate_eplb = ld("dsv41_route_gate_eplb_gaudi2");
    k_.route_pkt_f8_eplb = ld("dsv41_route_pkt_f8_eplb_gaudi2");
    k_.rmsnorm = ld("dsv41_rmsnorm_gaudi2");
    k_.rope_64 = ld("dsv41_rope_64_gaudi2");
    k_.kv_commit = ld("dsv41_kv_commit_gaudi2");
    k_.kv_commit_f4 = ld("dsv41_kv_commit_f4_gaudi2");
    k_.compressor = ld("dsv41_compressor_gaudi2");
    k_.indexer_score = ld("dsv41_indexer_score_gaudi2");
    k_.indexer_score_f4 = ld("dsv41_indexer_score_f4_gaudi2");
    k_.indexer_mme_reduce = ld("dsv41_indexer_mme_reduce_gaudi2");
    k_.indexer_mme_reduce_paged = ld("dsv41_indexer_mme_reduce_paged_gaudi2");
    k_.indexer_mme_reduce_bf16 = ld("dsv41_indexer_mme_reduce_bf16_gaudi2");
    if (use_pf_idx_fp8_ || use_route1c_) {
        k_.indexer_mme_reduce_f8_bf16 = ld("dsv41_indexer_mme_reduce_f8_bf16_gaudi2");
        if (use_route1c_) k_.indexer_mme_reduce_f8_r1c = ld("dsv41_indexer_mme_reduce_f8_r1c_gaudi2");
        if (use_pf_idx_fp8_) k_.indexer_mme_reduce_f8_152_sqz = ld("dsv41_indexer_mme_reduce_f8_152_sqz_gaudi2");
        k_.iq_to_f8 = ld("dsv41_iq_to_f8_gaudi2");
    }
    k_.indexer_pack_cand_k = ld("dsv41_indexer_pack_cand_k_gaudi2");
    k_.indexer_pack_cand_k_f4 = ld("dsv41_indexer_pack_cand_k_f4_gaudi2");
    if (use_route1c_) {
        k_.indexer_pack_cand_k_f4_f8 = ld("dsv41_indexer_pack_cand_k_f4_f8_gaudi2");
    }
    k_.idx_unpack_f4 = ld("dsv41_idx_unpack_f4_gaudi2");
    if (use_pf_idx_fp8_ || use_route1c_) {
        k_.idx_unpack_f4_f8 = ld("dsv41_idx_unpack_f4_f8_gaudi2");
    }
    k_.idx_unpack_page_sram = ld("dsv41_idx_unpack_page_sram_gaudi2");
    k_.idx_gather_iq = ld("dsv41_idx_gather_iq_gaudi2");
    k_.indexer_mme_reduce_shared = ld("dsv41_indexer_mme_reduce_shared_gaudi2");
    k_.idx_page_scatter = ld("dsv41_idx_page_scatter_gaudi2");
    if (use_compact_win_) {
        k_.win_unpack_f8 = ld("dsv41_win_unpack_f8_gaudi2");
    }
    k_.indexer_topk_p1 = ld("dsv41_indexer_topk_p1_gaudi2");
    k_.indexer_bmax128_filter = ld("dsv41_indexer_bmax128_filter_gaudi2");
    k_.indexer_topk = ld("dsv41_indexer_topk_gaudi2");
    k_.indexer_topk_pf0 = ld("dsv41_indexer_topk_pf0_gaudi2");
    k_.indexer_topk_pf1 = ld("dsv41_indexer_topk_pf1_gaudi2");
    k_.indexer_topk_pf2 = ld("dsv41_indexer_topk_pf2_gaudi2");
    k_.csa2_attn = ld("dsv41_csa2_attn_gaudi2");
    k_.csa2_attn_f4 = ld("dsv41_csa2_attn_f4_gaudi2");
    k_.csa2_attn_h4 = ld("dsv41_csa2_attn_h4_gaudi2");
    k_.csa2_attn_h4_f4 = ld("dsv41_csa2_attn_h4_f4_gaudi2");
    k_.mme_attn_pack_kv = ld("dsv41_mme_attn_pack_kv_gaudi2");
    k_.mme_attn_pack_kv_f4 = ld("dsv41_mme_attn_pack_kv_f4_gaudi2");
    k_.mme_attn_pack_kv_f4_p1 = ld("dsv41_mme_attn_pack_kv_f4_p1_gaudi2");
    k_.mme_attn_pack_kv_f8 = ld("dsv41_mme_attn_pack_kv_f8_gaudi2");
    if (cfg_.c1_attn_short_4k) {
        k_.c1_attn_short_4k = ld("dsv41_c1_attn_short_4k_gaudi2");
    }
    if (use_compact_win_) {
        k_.csa2_attn_swa = ld("dsv41_csa2_attn_swa_gaudi2");
        k_.csa2_attn_h4_swa = ld("dsv41_csa2_attn_h4_swa_gaudi2");
        k_.mme_attn_pack_kv_swa = ld("dsv41_mme_attn_pack_kv_swa_gaudi2");
    }
    k_.mme_attn_softmax = ld("dsv41_mme_attn_softmax_gaudi2");
    k_.mme_attn_softmax_split = ld("dsv41_mme_attn_softmax_split_gaudi2");
    k_.mme_attn_softmax_split_f8 = ld("dsv41_mme_attn_softmax_split_f8_gaudi2");
    k_.mme_attn_softmax_split_qsc = ld("dsv41_mme_attn_softmax_split_qsc_gaudi2");
    k_.o_invrope_tr = ld("dsv41_o_invrope_tr_gaudi2");
    k_.o_invrope_add_tr = ld("dsv41_o_invrope_add_tr_gaudi2");
    k_.o_invrope_add_tr_sc = ld("dsv41_o_invrope_add_tr_sc_gaudi2");
    k_.o_invrope_add_f8 = ld("dsv41_o_invrope_add_f8_gaudi2");
    k_.h_mean4 = ld("dsv41_h_mean4_gaudi2");
    k_.dspark_attn = ld("dsv41_dspark_attn_gaudi2");
    k_.markov_embed = ld("dsv41_markov_embed_gaudi2");
    k_.markov_add_argmax = ld("dsv41_markov_add_argmax_gaudi2");
    k_.markov_sample_top192 = ld("dsv41_markov_sample_top192_gaudi2");
    {
        const std::string conf_p = tpc_dir + "/dsv41_conf_head_gaudi2.o";
        if (std::filesystem::exists(conf_p)) {
            k_.conf_head = rt_.load_tpc_elf(conf_p, sram_pool_on);
        } else if (dspark_enabled_ && (use_mtp_varlen_ || mtp_conf_debug_) && cfg_.rank == 0) {
            std::fprintf(stderr,
                         "[g2m] warning: %s absent; confidence head disabled (fallback p=1.0)\n",
                         conf_p.c_str());
        }
    }
    k_.comp_rollback = ld("dsv41_comp_rollback_gaudi2");
    k_.kv_row_copy = ld("dsv41_kv_row_copy_gaudi2");
    k_.tree_topk_reduce = ld("dsv41_tree_topk_reduce_gaudi2");
    k_.tree_build = ld("dsv41_tree_build_gaudi2");
    k_.tree_build_batch = ld("dsv41_tree_build_batch_gaudi2");
    k_.final_norm = ld("dsv41_final_norm_gaudi2");
    k_.argmax = ld("dsv41_argmax_gaudi2");
    k_.final_norm_f8 = ld("dsv41_final_norm_f8_gaudi2");
    k_.lmhead_topk_cand = ld("dsv41_lmhead_topk_cand_gaudi2");
    k_.lmhead_rescore = ld("dsv41_lmhead_rescore_gaudi2");
    k_.rmsnorm_f8_hilo = ld("dsv41_rmsnorm_f8_hilo_gaudi2");
    k_.o_invrope_f8_hilo = ld("dsv41_o_invrope_f8_hilo_gaudi2");
    k_.kv_norm_rope_commit = ld("dsv41_kv_norm_rope_commit_gaudi2");
    k_.hc_sinkhorn_only = ld("dsv41_hc_sinkhorn_only_gaudi2");
    k_.sh_swiglu_f8 = ld("dsv41_sh_swiglu_f8_gaudi2");
    k_.final_norm_f8_hilo = ld("dsv41_final_norm_f8_hilo_gaudi2");
    k_.rmsnorm_rescale_f8 = ld("dsv41_rmsnorm_rescale_f8_gaudi2");
    k_.kv_norm_rope_commit_f8 = ld("dsv41_kv_norm_rope_commit_f8_gaudi2");
    if (use_compact_win_) {
        k_.kv_norm_rope_commit_swa = ld("dsv41_kv_norm_rope_commit_swa_gaudi2");
        k_.kv_norm_rope_commit_f8_swa = ld("dsv41_kv_norm_rope_commit_f8_swa_gaudi2");
    }
    k_.engram_gate_f8 = ld("dsv41_engram_gate_f8_gaudi2");
    k_.iq_rescale_rope = ld("dsv41_iq_rescale_rope_gaudi2");
    k_.hc_pre_norm_s64 = ld("dsv41_hc_pre_norm_s64_gaudi2");
    k_.sinkhorn_64lane = ld("dsv41_sinkhorn_64lane_gaudi2");
    // Phase 5: AngelSlim DFly2-B6 Direct TPC kernels (load dfly2-only ELFs only when dfly2_enabled_)
    if (dfly2_enabled_) {
        k_.dfly_mtp_prep = ld("dsv41_dfly_mtp_prep_gaudi2");
        k_.dfly_embed_fuse = ld("dsv41_dfly_embed_fuse_gaudi2");
        k_.dfly_pack_kv = ld("dsv41_dfly_pack_kv_gaudi2");
        k_.dfly_pack_kv_f4 = ld("dsv41_dfly_pack_kv_f4_gaudi2");
        k_.dfly_pack_kv_swa = ld("dsv41_dfly_pack_kv_swa_gaudi2");
        k_.dfly_softmax = ld("dsv41_dfly_softmax_gaudi2");
        k_.dfly_embed_norm = ld("dsv41_dfly_embed_norm_gaudi2");
        k_.dfly_hc_fuse = ld("dsv41_dfly_hc_fuse_gaudi2");
        k_.dfly_blk_attn = ld("dsv41_dfly_blk_attn_invrope_gaudi2");
        k_.dfly_topk_cand = ld("dsv41_dfly_topk_cand_gaudi2");
    }
    k_.dfly_add3 = ld("dsv41_dfly_add3_gaudi2");
    k_.dfly_save_state = ld("dsv41_dfly_save_state_gaudi2");
    k_.dfly_cand_lmhead = ld("dsv41_dfly_cand_lmhead_gaudi2");
    k_.moe_gather_flat_f8 = ld("dsv41_moe_gather_flat_f8_gaudi2");
    k_.moe_swiglu_flat_f8 = ld(use_tp_w13_tb() ? "dsv41_moe_swiglu_flat_f8_tp_gaudi2" : "dsv41_moe_swiglu_flat_f8_gaudi2");
    k_.moe_reduce_flat_f8 = ld("dsv41_moe_reduce_flat_f8_gaudi2");
    k_.moe_swiglu_flat_h8 = ld("dsv41_moe_swiglu_flat_h8_gaudi2");
    k_.moe_reduce_flat_h8 = ld("dsv41_moe_reduce_flat_h8_gaudi2");
    k_.zero_u8 = ld("dsv41_zero_u8_gaudi2");
    if (use_pf_union_attn_) {
        k_.attn_union_build = ld("dsv41_attn_union_build_gaudi2");
        k_.attn_union_pack_kv_f4 = ld("dsv41_attn_union_pack_kv_f4_gaudi2");
        k_.attn_union_sm = ld("dsv41_attn_union_sm_gaudi2");
        k_.attn_union_acc = ld("dsv41_attn_union_acc_gaudi2");
    }
}

void Dsv41Engine::init_predequant_fixed_weights() {
    // 1. Pre-dequantize heavy MXFP8 dense projections:
    //    Big 3 (wq_b, wo_a, wo_b) + P6-2a (sh13) + P6-2b (wq_a, wkv, engram.wkv, idx.wq_b) use Tight PoT FP8_143 (bias_b=11).
    if (use_hbm_bf16_dense_) {
        const uint64_t d_elem      = use_hbm_fp8_dense_     ? 1ull : 2ull;
        const uint64_t sh13_elem   = use_fp8_shared_expert_ ? 1ull : 2ull;
        const uint64_t sh2_elem    = use_fp8_sh2_           ? 1ull : 2ull;
        const uint64_t wqa_elem    = use_fp8_wqa_           ? 1ull : 2ull;
        const uint64_t wkv_elem    = use_fp8_wkv_           ? 1ull : 2ull;
        const uint64_t engwkv_elem = use_fp8_engwkv_        ? 1ull : 2ull;
        const uint64_t idxqb_elem  = use_fp8_idxqb_         ? 1ull : 2ull;
        const uint64_t kWqbN = uint64_t(use_tp4_dense_ ? 8192 : 32768);
        const uint64_t kWoaG = uint64_t(tp4_woa_grps());
        const uint64_t kWobK = uint64_t(use_tp4_dense_ ? 2048 : 8192);
        const uint64_t kSh13N = uint64_t(tp4_sh_w13_dim());
        const uint64_t kSh2K = uint64_t(tp4_sh_inter());
        const uint64_t kWqaBytes = uint64_t(kQLora) * kDim * wqa_elem;
        const uint64_t kWkvBytes = uint64_t(kHeadDim) * kDim * wkv_elem;
        const uint64_t kWqbBytes = kWqbN * kQLora * d_elem;
        const uint64_t kWoaGrpBytes = uint64_t(kOLora) * 4096 * d_elem;
        const uint64_t kWoaBytes = kWoaGrpBytes * kWoaG;
        const uint64_t kWobBytes = uint64_t(kDim) * kWobK * d_elem;
        const uint64_t kSh13Bytes = kSh13N * kDim * sh13_elem;
        const uint64_t kSh2Bytes = uint64_t(kDim) * kSh2K * sh2_elem;
        const uint64_t kEngWkvBytes = use_mxfp8_engwkv_ ? 0ull : (uint64_t(25600) * 6144 * engwkv_elem);
        const uint64_t kIdxQbBytes = uint64_t(4096) * kQLora * idxqb_elem;
        constexpr uint64_t kHcFnBytes = uint64_t(24) * (4 * kDim) * 2;        // 960 KiB   (BF16 hc_fn for Direct MME!)
        const uint64_t per_layer = align_up(kWqaBytes) + align_up(kWkvBytes) + align_up(kWqbBytes) +
                                   align_up(kWoaBytes) + align_up(kWobBytes) + align_up(kSh13Bytes) + align_up(kSh2Bytes) +
                                   align_up(kHcFnBytes) * 2ull;
        const uint64_t total_sh_bf16 = per_layer * 40ull + align_up(kEngWkvBytes) * 2ull + align_up(kIdxQbBytes) * 8ull;
        shared_bf16_arena_ = std::make_unique<DeviceBuffer>(dev_, total_sh_bf16);
        const bool use_f8_wqkv_inplace = use_fp8_wqa_ && use_fp8_wkv_;
        constexpr uint64_t kWqkvN = uint64_t(kQLora + kHeadDim);  // 1792
        if (use_hbm_fp8_dense_) {
            const uint64_t sc_wqb    = align_up(kWqbN * 4ull);
            const uint64_t sc_woa    = align_up(uint64_t(kOLora) * kWoaG * 4ull);
            const uint64_t sc_wob    = align_up(uint64_t(kDim) * 4ull);
            const uint64_t sc_sh13   = use_fp8_shared_expert_ ? align_up(kSh13N * 4ull) : 0ull;
            const uint64_t sc_sh2    = use_fp8_sh2_           ? align_up(uint64_t(kDim) * 4ull) : 0ull;
            const uint64_t sc_wqa    = use_fp8_wqa_           ? align_up(uint64_t(kQLora) * 4ull) : 0ull;
            const uint64_t sc_wkv    = use_fp8_wkv_           ? align_up(uint64_t(kHeadDim) * 4ull) : 0ull;
            const uint64_t sc_engwkv = use_fp8_engwkv_        ? align_up(uint64_t(25600) * 4ull) : 0ull;
            const uint64_t sc_idxqb  = use_fp8_idxqb_         ? align_up(uint64_t(4096) * 4ull) : 0ull;
            const uint64_t sc_per_l  = sc_wqb + sc_woa + sc_wob + sc_sh13 + sc_sh2 + sc_wqa + sc_wkv;
            const uint64_t sc_total  = sc_per_l * 40ull + sc_engwkv * 2ull + sc_idxqb * 8ull;
            dense_f8_scale_arena_ = std::make_unique<DeviceBuffer>(dev_, sc_total);
            const uint64_t sc_base = dense_f8_scale_arena_->address();
            uint64_t sc_extra = sc_base + sc_per_l * 40ull;
            if (use_fp8_engwkv_) {
                f8_engwkv_scale_addr_[0] = sc_extra; sc_extra += sc_engwkv;
                f8_engwkv_scale_addr_[1] = sc_extra; sc_extra += sc_engwkv;
            }
            for (int l = 0; l < 40; ++l) {
                uint64_t sp = sc_base + uint64_t(l) * sc_per_l;
                f8_wqb_scale_addr_[l] = sp; sp += sc_wqb;
                f8_woa_scale_addr_[l] = sp; sp += sc_woa;
                f8_wob_scale_addr_[l] = sp; sp += sc_wob;
                if (use_fp8_shared_expert_) {
                    f8_sh13_scale_addr_[l] = sp; sp += sc_sh13;
                }
                if (use_fp8_sh2_) {
                    f8_sh2_scale_addr_[l] = sp; sp += sc_sh2;
                }
                if (use_fp8_wqa_) {
                    f8_wqa_scale_addr_[l] = sp; sp += sc_wqa;
                }
                if (use_fp8_wkv_) {
                    f8_wkv_scale_addr_[l] = sp; sp += sc_wkv;
                }
                if (use_fp8_idxqb_ && Dsv41KvCache::is_index_source(l)) {
                    f8_idxqb_scale_addr_[l] = sc_extra;
                    sc_extra += sc_idxqb;
                }
            }
        }
        const uint64_t base = shared_bf16_arena_->address();
        uint64_t extra_p = base + per_layer * 40ull;
        bf16_engwkv_addr_[0] = (!use_mxfp8_engwkv_ && kEngWkvBytes > 0) ? extra_p : 0ull;
        extra_p += align_up(kEngWkvBytes);
        bf16_engwkv_addr_[1] = (!use_mxfp8_engwkv_ && kEngWkvBytes > 0) ? extra_p : 0ull;
        extra_p += align_up(kEngWkvBytes);

        std::vector<float> hc_f32(24ull * 4 * kDim);
        std::vector<uint16_t> hc_bf16(24ull * 4 * kDim);
        auto upload_hc_bf16 = [&](const std::string& tname, uint64_t dst_addr) {
            shared_w_->read_into(tname, hc_f32.data());
            for (size_t i = 0; i < hc_f32.size(); ++i) hc_bf16[i] = to_bf16(hc_f32[i]);
            rt_.pdma_h2d_sync(hc_bf16.data(), dst_addr, uint32_t(kHcFnBytes));
        };

        // Wave 2A (R1-5): Optional SmoothQuant startup static folding (--sq-calib JSON).
        // Fail-closed validation + SHA-256 into effective_manifest.sq_calib_sha256; strictly forbids shared.w2 / W3 / moe_w2!
        struct SqLayerScales {
            std::vector<float> wqkv;  // 5120 -> fold 1/s into attn_norm, s into wq_a, wkv, comp.wkv, comp.wgate
            std::vector<float> wqb;   // 1280 -> fold 1/s into attn.q_norm, s into wq_b, idx.wq_b
            std::vector<float> wob;   // 8192 -> fold 1/s into f8_woa_scale_addr_, s into wo_b
        };
        std::array<SqLayerScales, 40> sq_layers{};
        int sq_mode = 0;  // 0=PoT (lossless MXFP8 mantissa), 1=continuous
        bool sq_active = false;
        std::unique_ptr<DeviceBuffer> sq_dev_buf;
        if (!cfg_.sq_calib_path.empty()) {
            if (!use_hbm_fp8_dense_) {
                if (cfg_.rank == 0) {
                    std::printf("[dsv41][WARN] --sq-calib ignored on BF16 Dense topology (only applies to FP8 Dense DP4/DP8)\n");
                }
            } else {
                std::ifstream sqf(cfg_.sq_calib_path, std::ios::binary);
                if (!sqf) throw std::runtime_error("dsv41: cannot open --sq-calib file: " + cfg_.sq_calib_path);
                const std::string raw((std::istreambuf_iterator<char>(sqf)), std::istreambuf_iterator<char>());
                uint8_t dig[32]{};
                radix_sha256(raw.data(), raw.size(), dig);
                static const char kHex[] = "0123456789abcdef";
                sq_calib_sha256_.resize(64);
                for (int i = 0; i < 32; ++i) {
                    sq_calib_sha256_[size_t(i * 2)]     = kHex[(dig[i] >> 4) & 0xf];
                    sq_calib_sha256_[size_t(i * 2 + 1)] = kHex[dig[i] & 0xf];
                }
                const auto j = nlohmann::json::parse(raw);
                if (j.value("format", "") != "g2m-sq-calib-1") {
                    throw std::invalid_argument("dsv41: --sq-calib invalid format (expected g2m-sq-calib-1)");
                }
                const std::string mode_s = j.value("mode", "pot");
                if (mode_s == "pot") sq_mode = 0;
                else if (mode_s == "continuous") sq_mode = 1;
                else throw std::invalid_argument("dsv41: --sq-calib invalid mode '" + mode_s + "' (expected pot|continuous)");

                auto load_vec = [&](const nlohmann::json& arr, size_t expect_n, const std::string& label) -> std::vector<float> {
                    if (!arr.is_array() || arr.size() != expect_n) {
                        throw std::invalid_argument("dsv41: --sq-calib " + label + " length mismatch (expected " +
                                                    std::to_string(expect_n) + ")");
                    }
                    std::vector<float> out(expect_n);
                    for (size_t i = 0; i < expect_n; ++i) {
                        const double v = arr[i].get<double>();
                        if (!std::isfinite(v) || v < 1e-4 || v > 1e4) {
                            throw std::invalid_argument("dsv41: --sq-calib " + label + "[" + std::to_string(i) +
                                                        "] out of safe bounds [1e-4, 1e4]");
                        }
                        out[i] = float(v);
                    }
                    return out;
                };
                int n_folds = 0;
                if (j.contains("layers") && j["layers"].is_object()) {
                    for (const auto& [lkey, lobj] : j["layers"].items()) {
                        const int li = std::stoi(lkey);
                        if (li < 0 || li >= 40) {
                            throw std::invalid_argument("dsv41: --sq-calib layer index out of range 0..39: " + lkey);
                        }
                        for (const auto& [opk, opv] : lobj.items()) {
                            if (opk == "wqkv") {
                                sq_layers[size_t(li)].wqkv = load_vec(opv, size_t(kDim), "l" + lkey + ".wqkv");
                                ++n_folds;
                            } else if (opk == "wq_b" || opk == "wqb") {
                                sq_layers[size_t(li)].wqb = load_vec(opv, size_t(kQLora), "l" + lkey + ".wq_b");
                                ++n_folds;
                            } else if (opk == "wo_b" || opk == "wob") {
                                sq_layers[size_t(li)].wob = load_vec(opv, 8192u, "l" + lkey + ".wo_b");
                                ++n_folds;
                            } else {
                                throw std::invalid_argument(
                                    "dsv41: fail-closed: --sq-calib forbids unsupported/unsafe op '" + opk +
                                    "' (allowed: wqkv, wq_b, wo_b; shared.w2/W3/moe_w2 strictly forbidden)");
                            }
                        }
                    }
                }
                sq_active = (n_folds > 0);
                if (sq_active) {
                    sq_dev_buf = std::make_unique<DeviceBuffer>(dev_, 65536ull);  // 64 KiB temp staging (freed post-init)
                }
                if (cfg_.rank == 0) {
                    std::printf("[dsv41] SmoothQuant startup fold loaded: %d op-layers (mode=%s, sha256=%.16s...)\n",
                                n_folds, mode_s.c_str(), sq_calib_sha256_.c_str());
                }
            }
        }
        auto sq_bf16_to_f32 = [](uint16_t b) noexcept -> float {
            const uint32_t u = uint32_t(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        auto fold_bf16_1d_inv = [&](const std::string& tname, const std::vector<float>& s) {
            std::vector<uint16_t> buf(s.size());
            shared_w_->read_into(tname, buf.data());
            for (size_t i = 0; i < s.size(); ++i) {
                buf[i] = to_bf16(sq_bf16_to_f32(buf[i]) / s[i]);
            }
            rt_.pdma_h2d_sync(buf.data(), shared_w_->addr(tname), uint32_t(buf.size() * 2ull));
        };
        auto fold_bf16_2d_cols = [&](const std::string& tname, size_t rows, const std::vector<float>& s) {
            const size_t K = s.size();
            std::vector<uint16_t> buf(rows * K);
            shared_w_->read_into(tname, buf.data());
            for (size_t r = 0; r < rows; ++r) {
                uint16_t* row = buf.data() + r * K;
                for (size_t k = 0; k < K; ++k) {
                    row[k] = to_bf16(sq_bf16_to_f32(row[k]) * s[k]);
                }
            }
            rt_.pdma_h2d_sync(buf.data(), shared_w_->addr(tname), uint32_t(buf.size() * 2ull));
        };

        // When dedup_shared_hbm_ is enabled, stream MXFP8 dense tensors through a reusable ~180 MiB staging buffer
        // so we never keep a duplicate 6.57 GiB MXFP8 dense copy resident in HBM!
        std::unique_ptr<DeviceBuffer> dense_st_dev;
        std::unique_ptr<HostBuffer> dense_st_host;
        constexpr uint64_t kDenseStCap = 180ull << 20;  // max single layer tensor pair: engram.wkv (150 + 4.7 MiB)
        if (dedup_shared_hbm_) {
            dense_st_dev = std::make_unique<DeviceBuffer>(dev_, kDenseStCap);
            dense_st_host = std::make_unique<HostBuffer>(dev_, kDenseStCap);
        }

        static constexpr uint32_t kShBeg[4] = {0u, 5u, 10u, 14u};
        static constexpr uint32_t kShVal[4] = {5u, 5u, 4u, 4u};
        const uint32_t tp4_r = use_tp4_dense_ ? uint32_t(tp_rank_) : 0u;
        const uint32_t sh_beg = use_tp4_dense_ ? kShBeg[tp4_r & 3u] : 0u;
        const uint32_t sh_val = use_tp4_dense_ ? kShVal[tp4_r & 3u] : 0u;

        for (int l = 0; l < 40; ++l) {
            const std::string lp = "l" + std::to_string(l);
            const auto& sql = sq_layers[size_t(l)];
            uint64_t p = base + uint64_t(l) * per_layer;
            if (use_bf16_wqkv_ || use_f8_wqkv_inplace) {
                // Phase 4A W4.8 (E8-a) + Wave 1.5 R1-2: in-place [K=5120, N=1792] BF16 or FP8 merge (+0 B HBM;
                // deletes 183.75 MiB f8_wqkv_arena_!). wkv offset = 1280 * elem_bytes (128B aligned in both FP8 & BF16).
                const uint64_t elem_b = use_f8_wqkv_inplace ? 1ull : 2ull;
                if (align_up(kWqaBytes) + align_up(kWkvBytes) != uint64_t(kQLora + kHeadDim) * kDim * elem_b ||
                    (uint64_t(kQLora) * elem_b) % 128ull != 0ull) {
                    throw std::runtime_error("dsv41: wqkv in-place merge layout invariant violated");
                }
                bf16_wqa_addr_[l] = p;
                if (use_f8_wqkv_inplace) f8_wqkv_addr_[l] = p;
                bf16_wkv_addr_[l] = p + uint64_t(kQLora) * elem_b;
                p += align_up(kWqaBytes) + align_up(kWkvBytes);
            } else {
                bf16_wqa_addr_[l] = p;  p += align_up(kWqaBytes);
                bf16_wkv_addr_[l] = p;  p += align_up(kWkvBytes);
            }
            bf16_wqb_addr_[l] = p;  p += align_up(kWqbBytes);
            bf16_woa_addr_[l] = p;  p += align_up(kWoaBytes);
            bf16_wob_addr_[l] = p;  p += align_up(kWobBytes);
            bf16_sh13_addr_[l] = p; p += align_up(kSh13Bytes);
            bf16_sh2_addr_[l] = p;  p += align_up(kSh2Bytes);
            bf16_hc_attn_fn_[l] = p; p += align_up(kHcFnBytes);
            bf16_hc_ffn_fn_[l] = p;
            upload_hc_bf16(lp + ".hc_attn.fn", bf16_hc_attn_fn_[l]);
            upload_hc_bf16(lp + ".hc_ffn.fn", bf16_hc_ffn_fn_[l]);
            if (Dsv41KvCache::is_index_source(l)) {
                bf16_idxqb_addr_[l] = extra_p;
                extra_p += align_up(kIdxQbBytes);
            }

            if (dedup_shared_hbm_) {
                auto stream_deq = [&](const std::string& w_name, const std::string& s_name,
                                      uint64_t dst_addr, uint64_t sc_dst_addr,
                                      uint32_t N_src, uint32_t K_src, uint32_t G_src,
                                      uint32_t N_dst, uint32_t K_dst, uint32_t g_beg, uint32_t G_dst,
                                      uint32_t ks, bool is_fp8,
                                      uint32_t n_off_blks = 0u, uint32_t kb_off = 0u,
                                      uint32_t valid_n_blks = 0u, uint32_t valid_kb = 0u,
                                      uint32_t merge_stride = 0u,
                                      const std::vector<float>* sq_vec = nullptr) {
                    const uint64_t wb = shared_w_->at(w_name).bytes;
                    const uint64_t sb = shared_w_->at(s_name).bytes;
                    const uint64_t s_off = align_up(wb);
                    if (s_off + sb > kDenseStCap) throw std::runtime_error("dsv41: dense staging overflow: " + w_name);
                    shared_w_->read_into(w_name, dense_st_host->data());
                    shared_w_->read_into(s_name, static_cast<char*>(dense_st_host->data()) + s_off);
                    syn_st_.upload(*dense_st_host, 0, *dense_st_dev, 0, s_off + sb);
                    syn_st_.synchronize();
                    const bool use_sq = is_fp8 && sq_vec != nullptr && !sq_vec->empty();
                    if (use_sq) {
                        rt_.pdma_h2d_sync(sq_vec->data(), sq_dev_buf->address(), uint32_t(sq_vec->size() * 4ull));
                    }
                    const uint64_t wa = dense_st_dev->address();
                    const uint64_t sa = wa + s_off;
                    DirectPlan pl(rt_);
                    const uint64_t grp_dst_stride = uint64_t(N_dst) * K_dst * (is_fp8 ? 1ull : 2ull);
                    for (uint32_t gr = 0; gr < G_dst; ++gr) {
                        const uint32_t w_gr = g_beg + gr;
                        if (use_sq) {
                            DirectTpcTensor ts[5] = {
                                t3(wa, DType::U8, N_src, K_src, G_src),
                                t3(sa, DType::U8, N_src, K_src / 32, G_src),
                                t2(dst_addr + uint64_t(gr) * grp_dst_stride, DType::U8, N_dst, K_dst),
                                t1(sc_dst_addr + uint64_t(gr) * uint64_t(N_dst) * 4ull, DType::F32, N_dst),
                                t1(sq_dev_buf->address(), DType::F32, K_src),
                            };
                            if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                            const uint32_t srfs[7] = {w_gr, 4u, n_off_blks, kb_off, valid_n_blks, valid_kb, uint32_t(sq_mode)};
                            pl.add_tpc_grid(k_.mxfp8_deq_f8_pc_sq, ts, srfs, {N_dst / 256u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        } else if (is_fp8) {
                            DirectTpcTensor ts[4] = {
                                t3(wa, DType::U8, N_src, K_src, G_src),
                                t3(sa, DType::U8, N_src, K_src / 32, G_src),
                                t2(dst_addr + uint64_t(gr) * grp_dst_stride, DType::U8, N_dst, K_dst),
                                t1(sc_dst_addr + uint64_t(gr) * uint64_t(N_dst) * 4ull, DType::F32, N_dst),
                            };
                            if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                            const uint32_t srfs[6] = {w_gr, 4u, n_off_blks, kb_off, valid_n_blks, valid_kb};
                            pl.add_tpc_grid(k_.mxfp8_deq_f8_pc, ts, srfs, {N_dst / 256u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        } else {
                            DirectTpcTensor ts[3] = {
                                t3(wa, DType::U8, N_src, K_src, G_src),
                                t3(sa, DType::U8, N_src, K_src / 32, G_src),
                                t2(dst_addr + uint64_t(gr) * grp_dst_stride, DType::BF16, N_dst, K_dst),
                            };
                            // Phase 4A W4.8 (E8-a): strided in-place merge into the [K=5120, N=1792] BF16 arena.
                            if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                            const uint32_t srfs[6] = {n_off_blks * 256u, w_gr, ks, kb_off, valid_n_blks, valid_kb};
                            pl.add_tpc_grid(k_.mxfp8_deq, ts, srfs, {(N_dst / 256u) * ks, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        }
                    }
                    pl.prepare();
                    pl.run();
                };
                const uint32_t wqkv_stride = (use_f8_wqkv_inplace || use_bf16_wqkv_) ? uint32_t(kWqkvN) : 0u;
                const auto* sq_qkv = sql.wqkv.empty() ? nullptr : &sql.wqkv;
                const auto* sq_wqb = sql.wqb.empty()  ? nullptr : &sql.wqb;
                const auto* sq_wob = sql.wob.empty()  ? nullptr : &sql.wob;
                stream_deq(lp + ".attn.wq_a.w", lp + ".attn.wq_a.s", bf16_wqa_addr_[l], f8_wqa_scale_addr_[l],
                           kQLora, kDim, 1, kQLora, kDim, 0, 1, 4, use_fp8_wqa_, 0, 0, 0, 0, wqkv_stride, sq_qkv);
                stream_deq(lp + ".attn.wkv.w", lp + ".attn.wkv.s", bf16_wkv_addr_[l], f8_wkv_scale_addr_[l],
                           kHeadDim, kDim, 1, kHeadDim, kDim, 0, 1, 8, use_fp8_wkv_, 0, 0, 0, 0, wqkv_stride, sq_qkv);
                stream_deq(lp + ".attn.wq_b.w", lp + ".attn.wq_b.s", bf16_wqb_addr_[l], f8_wqb_scale_addr_[l],
                           32768, kQLora, 1, uint32_t(kWqbN), kQLora, 0, 1, 1, use_hbm_fp8_dense_,
                           use_tp4_dense_ ? (tp4_r * 32u) : 0u, 0u, 0u, 0u, 0u, sq_wqb);
                stream_deq(lp + ".attn.wo_a.w", lp + ".attn.wo_a.s", bf16_woa_addr_[l], f8_woa_scale_addr_[l],
                           kOLora, 4096, kOGroups, kOLora, 4096, use_tp4_dense_ ? (tp4_r * 2u) : 0u, uint32_t(kWoaG),
                           6, use_hbm_fp8_dense_);
                stream_deq(lp + ".attn.wo_b.w", lp + ".attn.wo_b.s", bf16_wob_addr_[l], f8_wob_scale_addr_[l],
                           kDim, 8192, 1, kDim, uint32_t(kWobK), 0, 1, 2, use_hbm_fp8_dense_,
                           0u, use_tp4_dense_ ? (tp4_r * 64u) : 0u, 0u, 0u, 0u, sq_wob);
                stream_deq(lp + ".shared.w13.w", lp + ".shared.w13.s", bf16_sh13_addr_[l], f8_sh13_scale_addr_[l],
                           2 * kInterDim, kDim, 1, uint32_t(kSh13N), kDim, 0, 1, 2, use_fp8_shared_expert_,
                           sh_beg, 0u, sh_val, 0u);
                stream_deq(lp + ".shared.w2.w", lp + ".shared.w2.s", bf16_sh2_addr_[l], f8_sh2_scale_addr_[l],
                           kDim, kInterDim, 1, kDim, uint32_t(kSh2K), 0, 1, 2, use_fp8_sh2_,
                           0u, sh_beg * 4u, 0u, sh_val * 4u);
                if ((l == 1 || l == 14) && !use_mxfp8_engwkv_) {
                    const int eng_i = (l == 1) ? 0 : 1;
                    stream_deq(lp + ".engram.wkv.w", lp + ".engram.wkv.s",
                               bf16_engwkv_addr_[eng_i], f8_engwkv_scale_addr_[eng_i],
                               25600, 6144, 1, 25600, 6144, 0, 1, 1, use_fp8_engwkv_);
                }
                if (bf16_idxqb_addr_[l] != 0) {
                    stream_deq(lp + ".idx.wq_b.w", lp + ".idx.wq_b.s", bf16_idxqb_addr_[l], f8_idxqb_scale_addr_[l],
                               4096, kQLora, 1, 4096, kQLora, 0, 1, 1, use_fp8_idxqb_, 0u, 0u, 0u, 0u, 0u, sq_wqb);
                }
            } else {
                auto run_single_sq = [&](uint64_t w_addr, uint64_t s_addr, uint64_t dst_addr, uint64_t sc_dst_addr,
                                         uint32_t N_src, uint32_t K_src, uint32_t G_src,
                                         uint32_t N_dst, uint32_t K_dst, uint32_t w_gr,
                                         uint32_t n_off_blks, uint32_t kb_off,
                                         uint32_t merge_stride, const std::vector<float>& sq_vec) {
                    rt_.pdma_h2d_sync(sq_vec.data(), sq_dev_buf->address(), uint32_t(sq_vec.size() * 4ull));
                    DirectPlan pls(rt_);
                    DirectTpcTensor ts[5] = {
                        t3(w_addr, DType::U8, N_src, K_src, G_src),
                        t3(s_addr, DType::U8, N_src, K_src / 32, G_src),
                        t2(dst_addr, DType::U8, N_dst, K_dst),
                        t1(sc_dst_addr, DType::F32, N_dst),
                        t1(sq_dev_buf->address(), DType::F32, K_src),
                    };
                    if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                    const uint32_t srfs[7] = {w_gr, 4u, n_off_blks, kb_off, 0u, 0u, uint32_t(sq_mode)};
                    pls.add_tpc_grid(k_.mxfp8_deq_f8_pc_sq, ts, srfs, {N_dst / 256u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    pls.prepare();
                    pls.run();
                };
                DirectPlan pl(rt_);
                // All outputs are completely disjoint HBM regions -> run back-to-back with zero SOB overhead!
                auto emit_d = [&](uint64_t w_addr, uint64_t s_addr, uint64_t dst_addr, uint64_t sc_dst_addr,
                                  uint32_t N_src, uint32_t K_src, uint32_t G_src,
                                  uint32_t N_dst, uint32_t K_dst, uint32_t w_gr, uint32_t ks, bool is_fp8,
                                  uint32_t n_off_blks = 0u, uint32_t kb_off = 0u,
                                  uint32_t valid_n_blks = 0u, uint32_t valid_kb = 0u,
                                  uint32_t merge_stride = 0u) {
                    if (is_fp8) {
                        DirectTpcTensor ts[4] = {
                            t3(w_addr, DType::U8, N_src, K_src, G_src),
                            t3(s_addr, DType::U8, N_src, K_src / 32, G_src),
                            t2(dst_addr, DType::U8, N_dst, K_dst),
                            t1(sc_dst_addr, DType::F32, N_dst),
                        };
                        if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                        const uint32_t srfs[6] = {w_gr, 4u, n_off_blks, kb_off, valid_n_blks, valid_kb};
                        pl.add_tpc_grid(k_.mxfp8_deq_f8_pc, ts, srfs, {N_dst / 256u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    } else {
                        DirectTpcTensor ts[3] = {
                            t3(w_addr, DType::U8, N_src, K_src, G_src),
                            t3(s_addr, DType::U8, N_src, K_src / 32, G_src),
                            t2(dst_addr, DType::BF16, N_dst, K_dst),
                        };
                        // Phase 4A W4.8 (E8-a): strided in-place merge into the [K=5120, N=1792] BF16 arena.
                        if (merge_stride != 0u) ts[2].strides[1] = merge_stride;
                        const uint32_t srfs[6] = {n_off_blks * 256u, w_gr, ks, kb_off, valid_n_blks, valid_kb};
                        pl.add_tpc_grid(k_.mxfp8_deq, ts, srfs, {(N_dst / 256u) * ks, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                };
                const uint32_t wqkv_stride = (use_f8_wqkv_inplace || use_bf16_wqkv_) ? uint32_t(kWqkvN) : 0u;
                if (!sql.wqkv.empty() && use_fp8_wqa_) {
                    run_single_sq(shared_w_->addr(lp + ".attn.wq_a.w"), shared_w_->addr(lp + ".attn.wq_a.s"),
                                  bf16_wqa_addr_[l], f8_wqa_scale_addr_[l], kQLora, kDim, 1, kQLora, kDim, 0, 0, 0, wqkv_stride, sql.wqkv);
                } else {
                    emit_d(shared_w_->addr(lp + ".attn.wq_a.w"), shared_w_->addr(lp + ".attn.wq_a.s"),
                           bf16_wqa_addr_[l], f8_wqa_scale_addr_[l], kQLora, kDim, 1, kQLora, kDim, 0, 4, use_fp8_wqa_,
                           0, 0, 0, 0, wqkv_stride);
                }
                if (!sql.wqkv.empty() && use_fp8_wkv_) {
                    run_single_sq(shared_w_->addr(lp + ".attn.wkv.w"), shared_w_->addr(lp + ".attn.wkv.s"),
                                  bf16_wkv_addr_[l], f8_wkv_scale_addr_[l], kHeadDim, kDim, 1, kHeadDim, kDim, 0, 0, 0, wqkv_stride, sql.wqkv);
                } else {
                    emit_d(shared_w_->addr(lp + ".attn.wkv.w"), shared_w_->addr(lp + ".attn.wkv.s"),
                           bf16_wkv_addr_[l], f8_wkv_scale_addr_[l], kHeadDim, kDim, 1, kHeadDim, kDim, 0, 8, use_fp8_wkv_,
                           0, 0, 0, 0, wqkv_stride);
                }
                if (!sql.wqb.empty() && use_hbm_fp8_dense_) {
                    run_single_sq(shared_w_->addr(lp + ".attn.wq_b.w"), shared_w_->addr(lp + ".attn.wq_b.s"),
                                  bf16_wqb_addr_[l], f8_wqb_scale_addr_[l], 32768, kQLora, 1, uint32_t(kWqbN), kQLora, 0,
                                  use_tp4_dense_ ? (tp4_r * 32u) : 0u, 0, 0, sql.wqb);
                } else {
                    emit_d(shared_w_->addr(lp + ".attn.wq_b.w"), shared_w_->addr(lp + ".attn.wq_b.s"),
                           bf16_wqb_addr_[l], f8_wqb_scale_addr_[l], 32768, kQLora, 1, uint32_t(kWqbN), kQLora, 0, 1,
                           use_hbm_fp8_dense_, use_tp4_dense_ ? (tp4_r * 32u) : 0u);
                }
                const uint32_t woa_g_beg = use_tp4_dense_ ? (tp4_r * 2u) : 0u;
                for (uint32_t gr = 0; gr < uint32_t(kWoaG); ++gr) {
                    emit_d(shared_w_->addr(lp + ".attn.wo_a.w"), shared_w_->addr(lp + ".attn.wo_a.s"),
                           bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpBytes,
                           f8_woa_scale_addr_[l] + uint64_t(gr) * uint64_t(kOLora) * 4ull,
                           kOLora, 4096, kOGroups, kOLora, 4096, woa_g_beg + gr, 6, use_hbm_fp8_dense_);
                }
                if (!sql.wob.empty() && use_hbm_fp8_dense_) {
                    run_single_sq(shared_w_->addr(lp + ".attn.wo_b.w"), shared_w_->addr(lp + ".attn.wo_b.s"),
                                  bf16_wob_addr_[l], f8_wob_scale_addr_[l], kDim, 8192, 1, kDim, uint32_t(kWobK), 0,
                                  0u, use_tp4_dense_ ? (tp4_r * 64u) : 0u, 0, sql.wob);
                } else {
                    emit_d(shared_w_->addr(lp + ".attn.wo_b.w"), shared_w_->addr(lp + ".attn.wo_b.s"),
                           bf16_wob_addr_[l], f8_wob_scale_addr_[l], kDim, 8192, 1, kDim, uint32_t(kWobK), 0, 2,
                           use_hbm_fp8_dense_, 0u, use_tp4_dense_ ? (tp4_r * 64u) : 0u);
                }
                emit_d(shared_w_->addr(lp + ".shared.w13.w"), shared_w_->addr(lp + ".shared.w13.s"),
                       bf16_sh13_addr_[l], f8_sh13_scale_addr_[l], 2 * kInterDim, kDim, 1, uint32_t(kSh13N), kDim, 0, 2,
                       use_fp8_shared_expert_, sh_beg, 0u, sh_val, 0u);
                emit_d(shared_w_->addr(lp + ".shared.w2.w"), shared_w_->addr(lp + ".shared.w2.s"),
                       bf16_sh2_addr_[l], f8_sh2_scale_addr_[l], kDim, kInterDim, 1, kDim, uint32_t(kSh2K), 0, 2,
                       use_fp8_sh2_, 0u, sh_beg * 4u, 0u, sh_val * 4u);
                if ((l == 1 || l == 14) && !use_mxfp8_engwkv_) {
                    const int eng_i = (l == 1) ? 0 : 1;
                    emit_d(shared_w_->addr(lp + ".engram.wkv.w"), shared_w_->addr(lp + ".engram.wkv.s"),
                           bf16_engwkv_addr_[eng_i], f8_engwkv_scale_addr_[eng_i], 25600, 6144, 1, 25600, 6144, 0, 1,
                           use_fp8_engwkv_);
                }
                if (bf16_idxqb_addr_[l] != 0) {
                    if (!sql.wqb.empty() && use_fp8_idxqb_) {
                        run_single_sq(shared_w_->addr(lp + ".idx.wq_b.w"), shared_w_->addr(lp + ".idx.wq_b.s"),
                                      bf16_idxqb_addr_[l], f8_idxqb_scale_addr_[l], 4096, kQLora, 1, 4096, kQLora, 0,
                                      0, 0, 0, sql.wqb);
                    } else {
                        emit_d(shared_w_->addr(lp + ".idx.wq_b.w"), shared_w_->addr(lp + ".idx.wq_b.s"),
                               bf16_idxqb_addr_[l], f8_idxqb_scale_addr_[l], 4096, kQLora, 1, 4096, kQLora, 0, 1,
                               use_fp8_idxqb_);
                    }
                }
                pl.prepare();
                pl.run();
            }

            // Apply exact paired inverse SmoothQuant folds to upstream norms / compressor / wo_a scale in HBM!
            if (sq_active) {
                if (!sql.wqkv.empty()) {
                    fold_bf16_1d_inv(lp + ".attn_norm", sql.wqkv);
                    if (shared_w_->has(lp + ".comp.wkv")) {
                        fold_bf16_2d_cols(lp + ".comp.wkv", size_t(kHeadDim), sql.wqkv);
                    }
                    if (shared_w_->has(lp + ".comp.wgate")) {
                        fold_bf16_2d_cols(lp + ".comp.wgate", size_t(kHeadDim), sql.wqkv);
                    }
                    if (shared_w_->has(lp + ".idx.wproj")) {
                        fold_bf16_2d_cols(lp + ".idx.wproj", size_t(kIdxHeads), sql.wqkv);
                    }
                }
                if (!sql.wqb.empty()) {
                    fold_bf16_1d_inv(lp + ".attn.q_norm", sql.wqb);
                }
                if (!sql.wob.empty() && !use_tp4_dense_) {
                    // f8_woa_scale_addr_[l] is [8 groups x 1024 cols], 128-col pre-interleaved [even 64, odd 64].
                    std::vector<float> woa_sc(size_t(kOGroups) * size_t(kOLora));
                    rt_.pdma_d2h_sync(f8_woa_scale_addr_[l], woa_sc.data(), uint32_t(woa_sc.size() * 4ull));
                    for (size_t gr = 0; gr < size_t(kOGroups); ++gr) {
                        for (size_t col = 0; col < size_t(kOLora); ++col) {
                            const size_t blk = col >> 7;
                            const size_t loc = col & 127u;
                            const size_t inter = (blk << 7) + ((loc & 1u) ? 64u : 0u) + (loc >> 1);
                            woa_sc[gr * size_t(kOLora) + inter] /= sql.wob[gr * size_t(kOLora) + col];
                        }
                    }
                    rt_.pdma_h2d_sync(woa_sc.data(), f8_woa_scale_addr_[l], uint32_t(woa_sc.size() * 4ull));
                }
            }
        }
    }

    // 2. Pre-dequantize DSpark MTP dense (BF16)
    if (dspark_enabled_ && use_hbm_bf16_dense_) {
        constexpr uint64_t kMainProjBytes = uint64_t(15360) * kDim * 2;       // 150.0 MiB (BF16)
        const uint64_t kWqbN = uint64_t(use_tp4_dense_ ? 8192 : 32768);
        const uint64_t kWoaG = uint64_t(tp4_woa_grps());
        const uint64_t kWobK = uint64_t(use_tp4_dense_ ? 2048 : 8192);
        const uint64_t kSh13N = uint64_t(tp4_sh_w13_dim());
        const uint64_t kSh2K = uint64_t(tp4_sh_inter());
        const uint64_t kWqaBytes = uint64_t(kQLora) * kDim * 2ull;
        constexpr uint64_t kWkvBytes = uint64_t(kHeadDim) * kDim * 2;
        const uint64_t kWqbBytes = kWqbN * kQLora * 2ull;
        const uint64_t kWoaGrpBytes = uint64_t(kOLora) * 4096 * 2ull;
        const uint64_t kWoaBytes = kWoaGrpBytes * kWoaG;
        const uint64_t kWobBytes = uint64_t(kDim) * kWobK * 2ull;
        const uint64_t kSh13Bytes = kSh13N * kDim * 2ull;
        const uint64_t kSh2Bytes = uint64_t(kDim) * kSh2K * 2ull;
        constexpr uint64_t kHcFnBytes = uint64_t(24) * (4 * kDim) * 2;        // 960 KiB
        const uint64_t per_m = align_up(kWqaBytes) + align_up(kWkvBytes) + align_up(kWqbBytes) +
                               align_up(kWoaBytes) + align_up(kWobBytes) + align_up(kSh13Bytes) + align_up(kSh2Bytes) +
                               align_up(kHcFnBytes) * 2ull;
        mtp_bf16_arena_ = std::make_unique<DeviceBuffer>(dev_, align_up(kMainProjBytes) + per_m * 3ull);
        const uint64_t base = mtp_bf16_arena_->address();
        bf16_mtp_mainproj_addr_ = base;
        uint64_t cur = base + align_up(kMainProjBytes);

        std::vector<float> m_hc_f32(24ull * 4 * kDim);
        std::vector<uint16_t> m_hc_bf16(24ull * 4 * kDim);
        auto upload_mhc_bf16 = [&](const std::string& tname, uint64_t dst_addr) {
            shared_w_->read_into(tname, m_hc_f32.data());
            for (size_t i = 0; i < m_hc_f32.size(); ++i) m_hc_bf16[i] = to_bf16(m_hc_f32[i]);
            rt_.pdma_h2d_sync(m_hc_bf16.data(), dst_addr, uint32_t(kHcFnBytes));
        };

        std::unique_ptr<DeviceBuffer> mtp_st_dev;
        std::unique_ptr<HostBuffer> mtp_st_host;
        constexpr uint64_t kMtpStCap = 96ull << 20;  // max: main_proj (75 + 2.4 MiB)
        if (dedup_shared_hbm_) {
            mtp_st_dev = std::make_unique<DeviceBuffer>(dev_, kMtpStCap);
            mtp_st_host = std::make_unique<HostBuffer>(dev_, kMtpStCap);
        }
        auto stream_deq_mtp = [&](const std::string& w_name, const std::string& s_name,
                                  uint64_t dst_addr,
                                  uint32_t N_src, uint32_t K_src, uint32_t G_src,
                                  uint32_t N_dst, uint32_t K_dst, uint32_t g_beg, uint32_t G_dst,
                                  uint32_t ks,
                                  uint32_t n_off_blks = 0u, uint32_t kb_off = 0u,
                                  uint32_t valid_n_blks = 0u, uint32_t valid_kb = 0u) {
            const uint64_t wb = shared_w_->at(w_name).bytes;
            const uint64_t sb = shared_w_->at(s_name).bytes;
            const uint64_t s_off = align_up(wb);
            shared_w_->read_into(w_name, mtp_st_host->data());
            shared_w_->read_into(s_name, static_cast<char*>(mtp_st_host->data()) + s_off);
            syn_st_.upload(*mtp_st_host, 0, *mtp_st_dev, 0, s_off + sb);
            syn_st_.synchronize();
            const uint64_t wa = mtp_st_dev->address();
            const uint64_t sa = wa + s_off;
            DirectPlan pl(rt_);
            const uint64_t grp_dst_stride = uint64_t(N_dst) * K_dst * 2ull;
            for (uint32_t gr = 0; gr < G_dst; ++gr) {
                const uint32_t w_gr = g_beg + gr;
                DirectTpcTensor ts[3] = {
                    t3(wa, DType::U8, N_src, K_src, G_src),
                    t3(sa, DType::U8, N_src, K_src / 32, G_src),
                    t2(dst_addr + uint64_t(gr) * grp_dst_stride, DType::BF16, N_dst, K_dst),
                };
                const uint32_t srfs[6] = {n_off_blks * 256u, w_gr, ks, kb_off, valid_n_blks, valid_kb};
                pl.add_tpc_grid(k_.mxfp8_deq, ts, srfs, {(N_dst / 256u) * ks, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            }
            pl.prepare();
            pl.run();
        };

        // Dequantize mtp0.main_proj [15360 -> 5120]
        if (dedup_shared_hbm_) {
            stream_deq_mtp("mtp0.main_proj.w", "mtp0.main_proj.s", bf16_mtp_mainproj_addr_,
                           kDim, 15360, 1, kDim, 15360, 0, 1, 2);
        } else {
            DirectPlan pl(rt_);
            DirectTpcTensor ts[3] = {
                t3(shared_w_->addr("mtp0.main_proj.w"), DType::U8, kDim, 15360, 1),
                t3(shared_w_->addr("mtp0.main_proj.s"), DType::U8, kDim, 15360 / 32, 1),
                t2(bf16_mtp_mainproj_addr_, DType::BF16, kDim, 15360),
            };
            const uint32_t srfs[6] = {0u, 0u, 2u, 0u, 0u, 0u};
            pl.add_tpc_grid(k_.mxfp8_deq, ts, srfs, {(kDim / 256u) * 2u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            pl.prepare();
            pl.run();
        }
        static constexpr uint32_t kMtpShBeg[4] = {0u, 5u, 10u, 14u};
        static constexpr uint32_t kMtpShVal[4] = {5u, 5u, 4u, 4u};
        const uint32_t mtp_r = use_tp4_dense_ ? uint32_t(tp_rank_) : 0u;
        const uint32_t mtp_sh_beg = use_tp4_dense_ ? kMtpShBeg[mtp_r & 3u] : 0u;
        const uint32_t mtp_sh_val = use_tp4_dense_ ? kMtpShVal[mtp_r & 3u] : 0u;
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mtp" + std::to_string(m);
            uint64_t p = cur + uint64_t(m) * per_m;
            bf16_mtp_wqa_addr_[m] = p;  p += align_up(kWqaBytes);
            bf16_mtp_wkv_addr_[m] = p;  p += align_up(kWkvBytes);
            bf16_mtp_wqb_addr_[m] = p;  p += align_up(kWqbBytes);
            bf16_mtp_woa_addr_[m] = p;  p += align_up(kWoaBytes);
            bf16_mtp_wob_addr_[m] = p;  p += align_up(kWobBytes);
            bf16_mtp_sh13_addr_[m] = p; p += align_up(kSh13Bytes);
            bf16_mtp_sh2_addr_[m] = p;  p += align_up(kSh2Bytes);
            bf16_mtp_hc_attn_fn_[m] = p; p += align_up(kHcFnBytes);
            bf16_mtp_hc_ffn_fn_[m] = p;
            upload_mhc_bf16(mp + ".hc_attn.fn", bf16_mtp_hc_attn_fn_[m]);
            upload_mhc_bf16(mp + ".hc_ffn.fn", bf16_mtp_hc_ffn_fn_[m]);

            if (dedup_shared_hbm_) {
                stream_deq_mtp(mp + ".attn.wq_a.w", mp + ".attn.wq_a.s", bf16_mtp_wqa_addr_[m],
                               kQLora, kDim, 1, kQLora, kDim, 0, 1, 4);
                stream_deq_mtp(mp + ".attn.wkv.w", mp + ".attn.wkv.s", bf16_mtp_wkv_addr_[m],
                               kHeadDim, kDim, 1, kHeadDim, kDim, 0, 1, 8);
                stream_deq_mtp(mp + ".attn.wq_b.w", mp + ".attn.wq_b.s", bf16_mtp_wqb_addr_[m],
                               32768, kQLora, 1, uint32_t(kWqbN), kQLora, 0, 1, 1,
                               use_tp4_dense_ ? (mtp_r * 32u) : 0u);
                stream_deq_mtp(mp + ".attn.wo_a.w", mp + ".attn.wo_a.s", bf16_mtp_woa_addr_[m],
                               kOLora, 4096, kOGroups, kOLora, 4096, use_tp4_dense_ ? (mtp_r * 2u) : 0u, uint32_t(kWoaG),
                               6);
                stream_deq_mtp(mp + ".attn.wo_b.w", mp + ".attn.wo_b.s", bf16_mtp_wob_addr_[m],
                               kDim, 8192, 1, kDim, uint32_t(kWobK), 0, 1, 2,
                               0u, use_tp4_dense_ ? (mtp_r * 64u) : 0u);
                stream_deq_mtp(mp + ".shared.w13.w", mp + ".shared.w13.s", bf16_mtp_sh13_addr_[m],
                               2 * kInterDim, kDim, 1, uint32_t(kSh13N), kDim, 0, 1, 2,
                               mtp_sh_beg, 0u, mtp_sh_val, 0u);
                stream_deq_mtp(mp + ".shared.w2.w", mp + ".shared.w2.s", bf16_mtp_sh2_addr_[m],
                               kDim, kInterDim, 1, kDim, uint32_t(kSh2K), 0, 1, 2,
                               0u, mtp_sh_beg * 4u, 0u, mtp_sh_val * 4u);
            } else {
                DirectPlan pl(rt_);
                auto emit_d = [&](uint64_t w_addr, uint64_t s_addr, uint64_t dst_addr,
                                  uint32_t N_src, uint32_t K_src, uint32_t G_src,
                                  uint32_t N_dst, uint32_t K_dst, uint32_t w_gr, uint32_t ks,
                                  uint32_t n_off_blks = 0u, uint32_t kb_off = 0u,
                                  uint32_t valid_n_blks = 0u, uint32_t valid_kb = 0u) {
                    DirectTpcTensor ts[3] = {
                        t3(w_addr, DType::U8, N_src, K_src, G_src),
                        t3(s_addr, DType::U8, N_src, K_src / 32, G_src),
                        t2(dst_addr, DType::BF16, N_dst, K_dst),
                    };
                    const uint32_t srfs[6] = {n_off_blks * 256u, w_gr, ks, kb_off, valid_n_blks, valid_kb};
                    pl.add_tpc_grid(k_.mxfp8_deq, ts, srfs, {(N_dst / 256u) * ks, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                };
                emit_d(shared_w_->addr(mp + ".attn.wq_a.w"), shared_w_->addr(mp + ".attn.wq_a.s"),
                       bf16_mtp_wqa_addr_[m], kQLora, kDim, 1, kQLora, kDim, 0, 4);
                emit_d(shared_w_->addr(mp + ".attn.wkv.w"), shared_w_->addr(mp + ".attn.wkv.s"),
                       bf16_mtp_wkv_addr_[m], kHeadDim, kDim, 1, kHeadDim, kDim, 0, 8);
                emit_d(shared_w_->addr(mp + ".attn.wq_b.w"), shared_w_->addr(mp + ".attn.wq_b.s"),
                       bf16_mtp_wqb_addr_[m], 32768, kQLora, 1, uint32_t(kWqbN), kQLora, 0, 1,
                       use_tp4_dense_ ? (mtp_r * 32u) : 0u);
                const uint32_t woa_g_beg = use_tp4_dense_ ? (mtp_r * 2u) : 0u;
                for (uint32_t gr = 0; gr < uint32_t(kWoaG); ++gr) {
                    emit_d(shared_w_->addr(mp + ".attn.wo_a.w"), shared_w_->addr(mp + ".attn.wo_a.s"),
                           bf16_mtp_woa_addr_[m] + uint64_t(gr) * kWoaGrpBytes,
                           kOLora, 4096, kOGroups, kOLora, 4096, woa_g_beg + gr, 6);
                }
                emit_d(shared_w_->addr(mp + ".attn.wo_b.w"), shared_w_->addr(mp + ".attn.wo_b.s"),
                       bf16_mtp_wob_addr_[m], kDim, 8192, 1, kDim, uint32_t(kWobK), 0, 2,
                       0u, use_tp4_dense_ ? (mtp_r * 64u) : 0u);
                emit_d(shared_w_->addr(mp + ".shared.w13.w"), shared_w_->addr(mp + ".shared.w13.s"),
                       bf16_mtp_sh13_addr_[m], 2 * kInterDim, kDim, 1, uint32_t(kSh13N), kDim, 0, 2,
                       mtp_sh_beg, 0u, mtp_sh_val, 0u);
                emit_d(shared_w_->addr(mp + ".shared.w2.w"), shared_w_->addr(mp + ".shared.w2.s"),
                       bf16_mtp_sh2_addr_[m], kDim, kInterDim, 1, kDim, uint32_t(kSh2K), 0, 2,
                       0u, mtp_sh_beg * 4u, 0u, mtp_sh_val * 4u);
                pl.prepare();
                pl.run();
            }
        }
    }
    // 3. Stream DFly2-B6 or DSpark MTP routed experts -> lossless FP8_152 (1.58 GiB on EP8, 3.16 GiB on EP4)!
    WeightPack* draft_ep_pack = dfly2_enabled_ ? dfly2_expert_w_.get()
                                               : (dspark_enabled_ ? expert_w_.get() : nullptr);
    const std::string draft_ep_pfx = dfly2_enabled_ ? "dfly" : "mtp";
    if (draft_ep_pack && use_draft_tp_moe_ && draft_ep_pack->has("mtp0.moe.w13.w")) {
        // Wave 4A Blade 3d: 3L Draft TP4/TP8-MME MTP MoE -> FP8_143 + per-channel BF16 scales (0 B extra weight HBM!).
        const uint32_t e_all = uint32_t(kMtpExperts);  // 128
        const uint32_t F_loc = uint32_t(draft_tp_moe_layout_.f_loc);  // 576 (4c TP4) or 288 (8c TP8/DP2xTP4)
        const bool use_tb = draft_tp_moe_layout_.use_w13_tb;
        const uint32_t w13_cols_st = draft_tp_moe_layout_.pad_w13_256
                                         ? uint32_t(align_up(2ull * F_loc))
                                         : (2u * F_loc);
        const uint64_t w13_exp_bytes = uint64_t(2u * F_loc) * uint64_t(kDim);
        const uint64_t w2_exp_bytes  = uint64_t(kDim) * uint64_t(F_loc);
        const uint64_t l_w13 = uint64_t(e_all) * w13_exp_bytes;
        const uint64_t l_w2  = uint64_t(e_all) * w2_exp_bytes;
        const uint64_t per_m = align_up(l_w13) + align_up(l_w2);
        mtp_fp8_arena_ = std::make_unique<DeviceBuffer>(dev_, per_m * 3ull);
        const uint64_t base = mtp_fp8_arena_->address();

        // Contiguous 3-layer per-channel scale tables matching moe_mme_swiglu_f8 / moe_mme_reduce_f8 [dim, 3*128] layout!
        const uint64_t e_all_3 = 3ull * uint64_t(e_all);
        const uint64_t b13_c = align_up(uint64_t(2u * F_loc) * e_all_3);
        const uint64_t b13_s = align_up(uint64_t(2u * F_loc) * e_all_3 * 2ull);
        const uint64_t b2_c  = align_up(uint64_t(kDim) * e_all_3);
        const uint64_t b2_s  = align_up(uint64_t(kDim) * e_all_3 * 2ull);
        mtp_moe_f8_scale_arena_ = std::make_unique<DeviceBuffer>(dev_, b13_c + b13_s + b2_c + b2_s);
        const uint64_t sbase = mtp_moe_f8_scale_arena_->address();
        const uint64_t w13_c_base = sbase;
        const uint64_t w13_s_base = w13_c_base + b13_c;
        const uint64_t w2_c_base  = w13_s_base + b13_s;
        const uint64_t w2_s_base  = w2_c_base  + b2_c;

        const uint64_t st_w13_w = align_up(uint64_t(e_all) * w13_cols_st * (kDim / 2));
        const uint64_t st_w13_s = align_up(uint64_t(e_all) * w13_cols_st * (kDim / 32));
        const uint64_t st_w2_w  = align_up(uint64_t(e_all) * kDim * (F_loc / 2));
        const uint64_t st_w2_s  = align_up(uint64_t(e_all) * kDim * (F_loc / 32));
        const uint64_t st_cs13_c = use_tb ? align_up(uint64_t(w13_cols_st) * e_all) : 0ull;
        const uint64_t st_cs13_s = use_tb ? align_up(uint64_t(w13_cols_st) * e_all * 2ull) : 0ull;
        DeviceBuffer st_dev(dev_, st_w13_w + st_w13_s + st_w2_w + st_w2_s + st_cs13_c + st_cs13_s);
        DeviceBuffer dummy_meta(dev_, 256);
        syn_st_.zero(dummy_meta, 0, dummy_meta.size());
        syn_st_.synchronize();
        HostBuffer st_host(dev_, std::max(st_w13_w, st_w2_w));
        const uint64_t d_w13_w  = st_dev.address();
        const uint64_t d_w13_s  = d_w13_w + st_w13_w;
        const uint64_t d_w2_w   = d_w13_s + st_w13_s;
        const uint64_t d_w2_s   = d_w2_w  + st_w2_w;
        const uint64_t d_cs13_c = d_w2_s  + st_w2_s;
        const uint64_t d_cs13_s = d_cs13_c + st_cs13_c;
        auto upload_one = [&](const std::string& tname, uint64_t dst_off) {
            const uint64_t n = draft_ep_pack->at(tname).bytes;
            draft_ep_pack->read_into(tname, st_host.data());
            syn_st_.upload(st_host, 0, st_dev, dst_off, n);
            syn_st_.synchronize();
        };
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mtp" + std::to_string(m);
            fp8_mtp_w13_addr_[m] = base + uint64_t(m) * per_m;
            fp8_mtp_w2_addr_[m]  = fp8_mtp_w13_addr_[m] + align_up(l_w13);
            mtp_w13_c_code_addr_[m]  = w13_c_base + uint64_t(m) * uint64_t(e_all) * uint64_t(2u * F_loc);
            mtp_w13_c_scale_addr_[m] = w13_s_base + uint64_t(m) * uint64_t(e_all) * uint64_t(2u * F_loc) * 2ull;
            mtp_w2_c_code_addr_[m]   = w2_c_base  + uint64_t(m) * uint64_t(e_all) * uint64_t(kDim);
            mtp_w2_c_scale_addr_[m]  = w2_s_base  + uint64_t(m) * uint64_t(e_all) * uint64_t(kDim) * 2ull;
            upload_one(mp + ".moe.w13.w", 0);
            upload_one(mp + ".moe.w13.s", st_w13_w);
            upload_one(mp + ".moe.w2.w",  st_w13_w + st_w13_s);
            upload_one(mp + ".moe.w2.s",  st_w13_w + st_w13_s + st_w2_w);

            {
                DirectPlan pl_cs(rt_);
                SobTracker sob_cs;
                DirectTpcTensor t_cs13[4] = {
                    t3(d_w13_w, DType::U8, w13_cols_st, kDim / 2, e_all),
                    t3(d_w13_s, DType::U8, w13_cols_st, kDim / 32, e_all),
                    t2(use_tb ? d_cs13_c : mtp_w13_c_code_addr_[m], DType::U8, w13_cols_st, e_all),
                    t2(use_tb ? d_cs13_s : mtp_w13_c_scale_addr_[m], DType::BF16, w13_cols_st, e_all),
                };
                sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs13, {}, ((w13_cols_st + 255u) / 256u) * e_all, /*is_final=*/false);
                DirectTpcTensor t_cs2[4] = {
                    t3(d_w2_w, DType::U8, kDim, F_loc / 2, e_all),
                    t3(d_w2_s, DType::U8, kDim, F_loc / 32, e_all),
                    t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, e_all),
                    t2(mtp_w2_c_scale_addr_[m], DType::BF16, kDim, e_all),
                };
                sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs2, {}, 20u * e_all, /*is_final=*/true);
                pl_cs.prepare();
                pl_cs.run();
            }

            if (use_tb) {
                const uint64_t sb = align4k_u(rt_.sram_base());
                const uint64_t sram_slot_b = align_up(uint64_t(w13_cols_st) * uint64_t(kDim));
                const uint32_t n_slots = (w13_cols_st <= 768u) ? 8u : 4u;
                const uint32_t n_blk13 = w13_cols_st / 256u;
                const uint32_t ks13 = (n_blk13 <= 3u) ? 8u : 4u;
                const uint32_t dt_grid = (F_loc / 32u) * (uint32_t(kDim) / 64u);
                for (uint32_t e0 = 0; e0 < e_all; e0 += n_slots) {
                    const uint32_t e1 = std::min(e_all, e0 + n_slots);
                    DirectPlan pl(rt_);
                    SobTracker sob;
                    const int s_deq = sob.next_sob++;
                    uint32_t c_deq = 0u;
                    for (uint32_t e = e0; e < e1; ++e) {
                        const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                        const uint64_t s_addr = sb + uint64_t(e - e0) * sram_slot_b;
                        DirectTpcTensor t13[5] = {
                            t3(d_w13_w, DType::U8, w13_cols_st, kDim / 2, e_all),
                            t3(d_w13_s, DType::U8, w13_cols_st, kDim / 32, e_all),
                            t2(d_cs13_c, DType::U8, w13_cols_st, e_all),
                            t1(dummy_meta.address(), DType::I32, 64),
                            t2(s_addr, DType::U8, w13_cols_st, kDim),
                        };
                        const uint32_t s13[3] = {0u, slot_arg, ks13};
                        c_deq += sob.add_tpc_into(pl, k_.mxfp4_deq_f8_143, t13, s13, n_blk13 * ks13, -1, 0u, s_deq);
                    }
                    for (uint32_t e = e0; e < e1; ++e) {
                        const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                        const uint64_t s_addr = sb + uint64_t(e - e0) * sram_slot_b;
                        DirectTpcTensor t_dt[4] = {
                            t2(s_addr, DType::U8, w13_cols_st, kDim),
                            t2(fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_exp_bytes, DType::I32, kDim / 4, 2u * F_loc),
                            t2(d_cs13_s, DType::BF16, w13_cols_st, e_all),
                            t2(mtp_w13_c_scale_addr_[m], DType::BF16, 2u * F_loc, e_all),
                        };
                        const uint32_t s_dt[2] = {F_loc, e};
                        pl.add_tpc_grid(k_.fp8_deinterleave_t, t_dt, s_dt, {dt_grid, 1, 1, 1, 1},
                                        0, 24, s_deq, c_deq, -1);

                        DirectTpcTensor t2_[5] = {
                            t3(d_w2_w, DType::U8, kDim, F_loc / 2, e_all),
                            t3(d_w2_s, DType::U8, kDim, F_loc / 32, e_all),
                            t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, e_all),
                            t1(dummy_meta.address(), DType::I32, 64),
                            t2(fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                        };
                        const uint32_t s2_[3] = {0u, slot_arg, 3u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u * 3u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                    pl.prepare();
                    pl.run();
                }
            } else {
                const uint32_t n_blk13 = (2u * F_loc + 255u) / 256u;  // 5 for 1152
                for (uint32_t e0 = 0; e0 < e_all; e0 += 16) {
                    const uint32_t e1 = std::min(e_all, e0 + 16);
                    DirectPlan pl(rt_);
                    for (uint32_t e = e0; e < e1; ++e) {
                        const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                        DirectTpcTensor t13[5] = {
                            t3(d_w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                            t3(d_w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                            t2(mtp_w13_c_code_addr_[m], DType::U8, 2u * F_loc, e_all),
                            t1(dummy_meta.address(), DType::I32, 64),
                            t2(fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_exp_bytes, DType::U8, 2u * F_loc, kDim),
                        };
                        const uint32_t s13[3] = {0u, slot_arg, 4u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t13, s13, {n_blk13 * 4u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);

                        DirectTpcTensor t2_[5] = {
                            t3(d_w2_w, DType::U8, kDim, F_loc / 2, e_all),
                            t3(d_w2_s, DType::U8, kDim, F_loc / 32, e_all),
                            t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, e_all),
                            t1(dummy_meta.address(), DType::I32, 64),
                            t2(fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                        };
                        const uint32_t s2_[3] = {0u, slot_arg, 3u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u * 3u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                    pl.prepare();
                    pl.run();
                }
            }
        }
    } else if (draft_ep_pack && (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && draft_ep_pack->has(draft_ep_pfx + "0.moe.w13.w")) {
        const uint32_t mtp_eloc = uint32_t(128 / cfg_.world_size);  // 16 on EP8, 32 on EP4
        const uint64_t w13_exp_bytes = uint64_t(2 * kInterDim) * kDim;
        const uint64_t w2_exp_bytes = uint64_t(kDim) * kInterDim;
        const uint64_t l_w13 = uint64_t(mtp_eloc) * w13_exp_bytes;
        const uint64_t l_w2 = uint64_t(mtp_eloc) * w2_exp_bytes;
        const uint64_t per_m = align_up(l_w13) + align_up(l_w2);
        mtp_fp8_arena_ = std::make_unique<DeviceBuffer>(dev_, per_m * 3ull);
        const uint64_t base = mtp_fp8_arena_->address();

        const uint64_t st_w13_w = align_up(uint64_t(mtp_eloc) * (2 * kInterDim) * (kDim / 2));
        const uint64_t st_w13_s = align_up(uint64_t(mtp_eloc) * (2 * kInterDim) * (kDim / 32));
        const uint64_t st_w2_w  = align_up(uint64_t(mtp_eloc) * kDim * (kInterDim / 2));
        const uint64_t st_w2_s  = align_up(uint64_t(mtp_eloc) * kDim * (kInterDim / 32));
        DeviceBuffer st_dev(dev_, st_w13_w + st_w13_s + st_w2_w + st_w2_s);
        DeviceBuffer dummy_meta(dev_, 256);
        syn_st_.zero(dummy_meta, 0, dummy_meta.size());
        syn_st_.synchronize();
        HostBuffer st_host(dev_, st_w13_w);
        const uint64_t d_w13_w = st_dev.address();
        const uint64_t d_w13_s = d_w13_w + st_w13_w;
        const uint64_t d_w2_w  = d_w13_s + st_w13_s;
        const uint64_t d_w2_s  = d_w2_w  + st_w2_w;
        auto upload_one = [&](const std::string& tname, uint64_t dst_off) {
            const uint64_t n = draft_ep_pack->at(tname).bytes;
            draft_ep_pack->read_into(tname, st_host.data());
            syn_st_.upload(st_host, 0, st_dev, dst_off, n);
            syn_st_.synchronize();
        };
        for (int m = 0; m < 3; ++m) {
            const std::string mp = draft_ep_pfx + std::to_string(m);
            fp8_mtp_w13_addr_[m] = base + uint64_t(m) * per_m;
            fp8_mtp_w2_addr_[m] = fp8_mtp_w13_addr_[m] + align_up(l_w13);
            upload_one(mp + ".moe.w13.w", 0);
            upload_one(mp + ".moe.w13.s", st_w13_w);
            upload_one(mp + ".moe.w2.w",  st_w13_w + st_w13_s);
            upload_one(mp + ".moe.w2.s",  st_w13_w + st_w13_s + st_w2_w);
            DirectPlan pl(rt_);
            for (uint32_t e = 0; e < mtp_eloc; ++e) {
                const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                DirectTpcTensor t13[4] = {
                    t3(d_w13_w, DType::U8, 2 * kInterDim, kDim / 2, mtp_eloc),
                    t3(d_w13_s, DType::U8, 2 * kInterDim, kDim / 32, mtp_eloc),
                    t1(dummy_meta.address(), DType::I32, 64),
                    t2(fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_exp_bytes, DType::U8, 2 * kInterDim, kDim),
                };
                const uint32_t s13[4] = {0u, slot_arg, 4u, 113u};
                pl.add_tpc_grid(k_.mxfp4_deq_fp8, t13, s13, {18u * 4u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);

                DirectTpcTensor t2_[4] = {
                    t3(d_w2_w, DType::U8, kDim, kInterDim / 2, mtp_eloc),
                    t3(d_w2_s, DType::U8, kDim, kInterDim / 32, mtp_eloc),
                    t1(dummy_meta.address(), DType::I32, 64),
                    t2(fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, kInterDim),
                };
                const uint32_t s2_[4] = {0u, slot_arg, 6u, 113u};
                pl.add_tpc_grid(k_.mxfp4_deq_fp8, t2_, s2_, {20u * 6u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            }
            pl.prepare();
            pl.run();
        }
    }

    // 4. Pre-quantize head.weight [tp4_vocab, 5120] BF16 -> scaled x32 FP8_143 (0.62 GiB DP4 / 0.16 GiB TP4)
    if (dfly2_fp8_head_ || draft_fp8_head_ || use_two_stage_lmhead_) {
        const uint32_t V_loc = uint32_t(tp4_vocab());
        const uint64_t nbytes = uint64_t(V_loc) * uint64_t(kDim);
        fp8_head_buf_ = std::make_unique<DeviceBuffer>(dev_, nbytes);
        fp8_head_addr_ = fp8_head_buf_->address();
        DeviceBuffer dummy_row(dev_, uint64_t(kDim) * 2ull);
        syn_st_.zero(dummy_row, 0, dummy_row.size());
        syn_st_.synchronize();
        DirectPlan pl(rt_);
        DirectTpcTensor t_q[4] = {
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t2(dummy_row.address(), DType::BF16, kDim, 1),
            t2(dummy_row.address(), DType::BF16, kDim, 1),
            t2(fp8_head_addr_, DType::U8, kDim, V_loc),
        };
        const uint32_t s_q[3] = {0u, 2u /*mode=2*/, f32_bits(32.0f)};
        pl.add_tpc_grid(k_.dfly_add3, t_q, s_q, {V_loc, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl.prepare();
        pl.run();
        if (use_two_stage_lmhead_ && cfg_.lmhead_bounded_cert) {
            const auto w_bf16_raw = shared_w_->read("head.weight");
            if (w_bf16_raw.size() != nbytes * 2ull) {
                throw std::runtime_error("dsv41: head.weight byte size mismatch in BoundedW8A8 calibration");
            }
            std::vector<uint8_t> w_fp8(static_cast<size_t>(nbytes));
            constexpr uint64_t kChunk = 4ull << 20;
            for (uint64_t off = 0; off < nbytes; off += kChunk) {
                const uint64_t take = std::min(kChunk, nbytes - off);
                rt_.pdma_d2h_sync(fp8_head_addr_ + off, w_fp8.data() + off, size_t(take));
            }
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_bf16_raw.data());
            double max_w_l2 = 0.0;
            double max_e_l2 = 0.0;
            bool bad_w = false;
            for (uint32_t r = 0; r < V_loc && !bad_w; ++r) {
                const uint64_t roff = uint64_t(r) * uint64_t(kDim);
                double ws = 0.0, es = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    const float wf = from_bf16(wb[roff + uint64_t(d)]);
                    const uint8_t code = w_fp8[roff + uint64_t(d)];
                    if ((code & 0x78u) == 0x78u) {
                        bad_w = true;
                        break;
                    }
                    const float wq = from_fp8_143(code) * (1.0f / 32.0f);
                    if (!std::isfinite(wf) || !std::isfinite(wq)) {
                        bad_w = true;
                        break;
                    }
                    const double dw = double(wf) - double(wq);
                    ws += double(wf) * double(wf);
                    es += dw * dw;
                }
                if (!bad_w) {
                    const double wl = std::sqrt(ws);
                    const double el = std::sqrt(es);
                    if (wl > max_w_l2) max_w_l2 = wl;
                    if (el > max_e_l2) max_e_l2 = el;
                }
            }
            if (bad_w || !std::isfinite(max_w_l2) || !std::isfinite(max_e_l2)) {
                lmhead_w_max_l2_ = kBoundedW8A8FailClosedErr;
                lmhead_w_err_max_l2_ = kBoundedW8A8FailClosedErr;
            } else {
                // Round upward slightly so F32 device accumulation cannot understate the L2 bound.
                lmhead_w_max_l2_ = static_cast<float>(max_w_l2 * 1.0001 + 1.0e-6);
                lmhead_w_err_max_l2_ = static_cast<float>(max_e_l2 * 1.0001 + 1.0e-6);
            }
            if (cfg_.rank == 0) {
                std::printf("[dsv41] BoundedW8A8 head.weight rank0 stats: V_loc=%u w_max_l2=%.5f w_err_max_l2=%.5f bad=%d\n",
                            V_loc, lmhead_w_max_l2_, lmhead_w_err_max_l2_, bad_w ? 1 : 0);
            }
        }
    }
}

void Dsv41Engine::verify_hbm_layout_invariants() const {
    HbmMoeLayoutCheckInput in{};
    in.num_layers = 40;
    in.e_loc = uint32_t(ep_local_experts());
    in.f_loc = uint64_t(moe_inter_dim());
    in.k_dim = uint64_t(kDim);
    in.check_scale_arena = ((use_sram_fp8_moe_ || use_hbm_fp8_moe_) && use_moe_fp8_143_);
    if (moe_f8_scale_arena_) {
        in.scale_arena_base = moe_f8_scale_arena_->address();
        in.scale_arena_size = moe_f8_scale_arena_->size();
    }
    in.w13_c_code_base = w13_c_code_base_;
    in.w13_c_scale_base = w13_c_scale_base_;
    in.w2_c_code_base = w2_c_code_base_;
    in.w2_c_scale_base = w2_c_scale_base_;
    in.w13_c_code_addr = w13_c_code_addr_;
    in.w13_c_scale_addr = w13_c_scale_addr_;
    in.w2_c_code_addr = w2_c_code_addr_;
    in.w2_c_scale_addr = w2_c_scale_addr_;
    in.hbm_fp8_layers = hbm_fp8_layers_;
    if (expert_fp8_arena_) {
        in.fp8_arena_base = expert_fp8_arena_->address();
        in.fp8_arena_size = expert_fp8_arena_->size();
    }
    in.fp8_w13_addr = fp8_w13_addr_;
    in.fp8_w2_addr = fp8_w2_addr_;
    verify_hbm_moe_layout_invariants(in);
}

void Dsv41Engine::init_promoted_ep_weights(double t0) {
    // P0-4: Allocate moe_f8_scale_arena_ AFTER ep4_redundant_ is finalized so all 40 layers use
    // the exact final e_loc = ep_local_experts() stride (prevents 3.125 MiB OOB read / 80 KiB OOB RDMA write!).
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const uint32_t src_e_loc = ep8_dyn_rep_active_ ? uint32_t(kNumExperts / cfg_.world_size) : e_loc;
    const uint32_t F_loc = uint32_t(moe_inter_dim());
    if ((use_sram_fp8_moe_ || use_hbm_fp8_moe_) && use_moe_fp8_143_) {
        const uint64_t e_all_40 = 40ull * uint64_t(e_loc);
        const uint64_t b13_code  = (2ull * uint64_t(F_loc)) * e_all_40;
        const uint64_t b13_scale = (2ull * uint64_t(F_loc)) * e_all_40 * 2ull;
        const uint64_t b2_code   = uint64_t(kDim) * e_all_40;
        const uint64_t b2_scale  = uint64_t(kDim) * e_all_40 * 2ull;
        moe_f8_scale_arena_ = std::make_unique<DeviceBuffer>(
            dev_, align_up(b13_code) + align_up(b13_scale) + align_up(b2_code) + align_up(b2_scale));
        w13_c_code_base_  = moe_f8_scale_arena_->address();
        w13_c_scale_base_ = w13_c_code_base_  + align_up(b13_code);
        w2_c_code_base_   = w13_c_scale_base_ + align_up(b13_scale);
        w2_c_scale_base_  = w2_c_code_base_   + align_up(b2_code);
        for (int l = 0; l < 40; ++l) {
            const uint64_t rel_e = uint64_t(l) * uint64_t(e_loc);
            w13_c_code_addr_[l]  = w13_c_code_base_  + rel_e * (2ull * uint64_t(F_loc));
            w13_c_scale_addr_[l] = w13_c_scale_base_ + rel_e * (2ull * uint64_t(F_loc)) * 2ull;
            w2_c_code_addr_[l]   = w2_c_code_base_   + rel_e * uint64_t(kDim);
            w2_c_scale_addr_[l]  = w2_c_scale_base_  + rel_e * uint64_t(kDim) * 2ull;
        }
    }

    // 5. Promote solved target layers [0..hbm_fp8_layers_-1] -> lossless FP8!
    const uint32_t w13_cols_st = use_tp_w13_tb() ? uint32_t(align_up(2ull * F_loc)) : uint32_t(2u * F_loc);
    const uint64_t w13_exp_bytes = uint64_t(2u * F_loc) * kDim;
    const uint64_t w2_exp_bytes = uint64_t(kDim) * F_loc;
    const uint64_t layer_w13_bytes = uint64_t(e_loc) * w13_exp_bytes;
    const uint64_t layer_w2_bytes = uint64_t(e_loc) * w2_exp_bytes;
    const uint64_t fp8_layer_bytes = align_up(layer_w13_bytes) + align_up(layer_w2_bytes);
    const uint64_t st_w13_w = align_up(uint64_t(src_e_loc) * w13_cols_st * (kDim / 2));
    const uint64_t st_w13_s = align_up(uint64_t(src_e_loc) * w13_cols_st * (kDim / 32));
    const uint64_t st_w2_w  = align_up(uint64_t(src_e_loc) * kDim * (F_loc / 2));
    const uint64_t st_w2_s  = align_up(uint64_t(src_e_loc) * kDim * (F_loc / 32));
    const uint64_t st_cs13_c = use_tp_w13_tb() ? align_up(uint64_t(src_e_loc) * w13_cols_st) : 0ull;
    const uint64_t st_cs13_s = use_tp_w13_tb() ? align_up(uint64_t(src_e_loc) * w13_cols_st * 2ull) : 0ull;
    const uint64_t mxfp4_layer_bytes = st_w13_w + st_w13_s + st_w2_w + st_w2_s + st_cs13_c + st_cs13_s;

    if (hbm_fp8_layers_ > 0) {
        expert_fp8_arena_ = std::make_unique<DeviceBuffer>(dev_, fp8_layer_bytes * uint64_t(hbm_fp8_layers_));
        const uint64_t base = expert_fp8_arena_->address();

        // Reusable 1-layer MXFP4 staging buffer (~915 MiB / ~1.10 GiB, freed at scope exit BEFORE remaining EP upload!)
        DeviceBuffer st_dev(dev_, mxfp4_layer_bytes);
        HostBuffer st_host(dev_, st_w13_w);

        const uint64_t d_w13_w   = st_dev.address();
        const uint64_t d_w13_s   = d_w13_w + st_w13_w;
        const uint64_t d_w2_w    = d_w13_s + st_w13_s;
        const uint64_t d_w2_s    = d_w2_w  + st_w2_w;
        const uint64_t d_cs13_c  = d_w2_s  + st_w2_s;
        const uint64_t d_cs13_s  = d_cs13_c + st_cs13_c;

        auto upload_one = [&](const std::string& tname, uint64_t dst_off) {
            const uint64_t n = expert_w_->at(tname).bytes;
            expert_w_->read_into(tname, st_host.data());
            syn_st_.upload(st_host, 0, st_dev, dst_off, n);
            syn_st_.synchronize();
        };

        for (int l = 0; l < hbm_fp8_layers_; ++l) {
            const std::string lp = "l" + std::to_string(l);
            fp8_w13_addr_[l] = base + uint64_t(l) * fp8_layer_bytes;
            fp8_w2_addr_[l] = fp8_w13_addr_[l] + align_up(layer_w13_bytes);

            upload_one(lp + ".moe.w13.w", 0);
            upload_one(lp + ".moe.w13.s", st_w13_w);
            upload_one(lp + ".moe.w2.w",  st_w13_w + st_w13_s);
            upload_one(lp + ".moe.w2.s",  st_w13_w + st_w13_s + st_w2_w);

            if (use_moe_fp8_143_) {
                const bool wht_l = layer_uses_wht64(l);
                DirectPlan pl_cs(rt_);
                SobTracker sob_cs;
                // Staging dims + grids span only the uploaded src_e_loc experts (48 on ep8 dyn replicas:
                // e_loc = 48+R); output tables keep e_loc stride (slots [48..48+R-1] filled via P2P later).
                DirectTpcTensor t_cs13[4] = {
                    t3(d_w13_w, DType::U8, w13_cols_st, kDim / 2, src_e_loc),
                    t3(d_w13_s, DType::U8, w13_cols_st, kDim / 32, src_e_loc),
                    t2(use_tp_w13_tb() ? d_cs13_c : w13_c_code_addr_[l], DType::U8, w13_cols_st, e_loc),
                    t2(use_tp_w13_tb() ? d_cs13_s : w13_c_scale_addr_[l], DType::BF16, w13_cols_st, e_loc),
                };
                sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs13, {}, ((w13_cols_st + 255u) / 256u) * src_e_loc, /*is_final=*/wht_l);
                if (!wht_l) {
                    DirectTpcTensor t_cs2[4] = {
                        t3(d_w2_w, DType::U8, kDim, F_loc / 2, src_e_loc),
                        t3(d_w2_s, DType::U8, kDim, F_loc / 32, src_e_loc),
                        t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                        t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                    };
                    sob_cs.add_tpc(pl_cs, k_.mxfp4_chan_scale, t_cs2, {}, 20u * src_e_loc, /*is_final=*/true);
                }
                pl_cs.prepare();
                pl_cs.run();
            }

            if (use_tp_w13_tb() && use_moe_fp8_143_) {
                // Phase 8 W3: Dequant MXFP4 w13 -> SRAM temp -> deinterleave+transpose -> HBM [K=5120, 2*F_loc]
                // + dequant MXFP4 w2 -> HBM [5120, F_loc] directly (0 B extra HBM!).
                const uint64_t sb = align4k_u(rt_.sram_base());
                const uint64_t sram_slot_b = align_up(uint64_t(w13_cols_st) * uint64_t(kDim));
                const uint32_t n_slots = (w13_cols_st <= 768u) ? 8u : 4u;
                const uint32_t n_blk13 = w13_cols_st / 256u;
                const uint32_t ks13 = (n_blk13 <= 3u) ? 8u : 4u;
                const uint32_t dt_grid = (F_loc / 32u) * (uint32_t(kDim) / 64u);
                for (uint32_t e0 = 0; e0 < e_loc; e0 += n_slots) {
                    const uint32_t e1 = std::min(e_loc, e0 + n_slots);
                    DirectPlan pl(rt_);
                    SobTracker sob;
                    const int s_deq = sob.next_sob++;
                    uint32_t c_deq = 0u;
                    for (uint32_t e = e0; e < e1; ++e) {
                        const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                        const uint64_t s_addr = sb + uint64_t(e - e0) * sram_slot_b;
                        DirectTpcTensor t13[5] = {
                            t3(d_w13_w, DType::U8, w13_cols_st, kDim / 2, e_loc),
                            t3(d_w13_s, DType::U8, w13_cols_st, kDim / 32, e_loc),
                            t2(d_cs13_c, DType::U8, w13_cols_st, e_loc),
                            t1(sc_.moe_meta, DType::I32, 64),
                            t2(s_addr, DType::U8, w13_cols_st, kDim),
                        };
                        const uint32_t s13[3] = {0u, slot_arg, ks13};
                        c_deq += sob.add_tpc_into(pl, k_.mxfp4_deq_f8_143, t13, s13, n_blk13 * ks13, -1, 0u, s_deq);
                    }
                    for (uint32_t e = e0; e < e1; ++e) {
                        const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                        const uint64_t s_addr = sb + uint64_t(e - e0) * sram_slot_b;
                        DirectTpcTensor t_dt[4] = {
                            t2(s_addr, DType::U8, w13_cols_st, kDim),
                            t2(fp8_w13_addr_[l] + uint64_t(e) * w13_exp_bytes, DType::I32, kDim / 4, 2u * F_loc),
                            t2(d_cs13_s, DType::BF16, w13_cols_st, e_loc),
                            t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                        };
                        const uint32_t s_dt[2] = {F_loc, e};
                        pl.add_tpc_grid(k_.fp8_deinterleave_t, t_dt, s_dt, {dt_grid, 1, 1, 1, 1},
                                        0, 24, s_deq, c_deq, -1);

                        if (layer_uses_wht64(l)) {
                            const int32_t slot_i = -int32_t(e + 1);
                            const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(
                                1u, layer_wht_rot_, /*write_cscale=*/true, slot_i);
                            DirectTpcTensor t2_[5] = {
                                t3(d_w2_w, DType::U8, kDim, F_loc / 2, e_loc),
                                t3(d_w2_s, DType::U8, kDim, F_loc / 32, e_loc),
                                t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                                t2(fp8_w2_addr_[l] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                            };
                            const uint32_t s2_[3] = {0u, slot_arg, ks2};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        } else {
                            DirectTpcTensor t2_[5] = {
                                t3(d_w2_w, DType::U8, kDim, F_loc / 2, e_loc),
                                t3(d_w2_s, DType::U8, kDim, F_loc / 32, e_loc),
                                t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                                t1(sc_.moe_meta, DType::I32, 64),
                                t2(fp8_w2_addr_[l] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                            };
                            const uint32_t s2_[3] = {0u, slot_arg, 3u};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u * 3u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        }
                    }
                    pl.prepare();
                    pl.run();
                }
            } else {
            // Convert all src_e_loc experts w13 + w2 -> lossless FP8_143 (when use_moe_fp8_143_) or FP8_152 (e_sub=113) in chunks of 16
            for (uint32_t e0 = 0; e0 < src_e_loc; e0 += 16) {
                const uint32_t e1 = std::min(src_e_loc, e0 + 16);
                DirectPlan pl(rt_);
                for (uint32_t e = e0; e < e1; ++e) {
                    const uint32_t slot_arg = uint32_t(-int32_t(e + 1));
                    if (use_moe_fp8_143_) {
                        const uint32_t w13_ng = (2u * F_loc + 255u) / 256u;
                        DirectTpcTensor t13[5] = {
                            t3(d_w13_w, DType::U8, 2u * F_loc, kDim / 2, src_e_loc),
                            t3(d_w13_s, DType::U8, 2u * F_loc, kDim / 32, src_e_loc),
                            t2(w13_c_code_addr_[l], DType::U8, 2u * F_loc, e_loc),
                            t1(sc_.moe_meta, DType::I32, 64),
                            t2(fp8_w13_addr_[l] + uint64_t(e) * w13_exp_bytes, DType::U8, 2u * F_loc, kDim),
                        };
                        const uint32_t s13[3] = {0u, slot_arg, 4u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t13, s13, {w13_ng * 4u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);

                        const bool wht_l = layer_uses_wht64(l);
                        if (wht_l) {
                            const int32_t slot_i = -int32_t(e + 1);
                            const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(
                                1u, layer_wht_rot_, /*write_cscale=*/true, slot_i);
                            DirectTpcTensor t2_[5] = {
                                t3(d_w2_w, DType::U8, kDim, F_loc / 2, src_e_loc),
                                t3(d_w2_s, DType::U8, kDim, F_loc / 32, src_e_loc),
                                t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                                t2(fp8_w2_addr_[l] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                            };
                            const uint32_t s2_[3] = {0u, slot_arg, ks2};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        } else {
                            DirectTpcTensor t2_[5] = {
                                t3(d_w2_w, DType::U8, kDim, F_loc / 2, src_e_loc),
                                t3(d_w2_s, DType::U8, kDim, F_loc / 32, src_e_loc),
                                t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                                t1(sc_.moe_meta, DType::I32, 64),
                                t2(fp8_w2_addr_[l] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, F_loc),
                            };
                            const uint32_t s2_[3] = {0u, slot_arg, 6u};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, t2_, s2_, {20u * 6u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        }
                    } else {
                        DirectTpcTensor t13[4] = {
                            t3(d_w13_w, DType::U8, 2 * kInterDim, kDim / 2, src_e_loc),
                            t3(d_w13_s, DType::U8, 2 * kInterDim, kDim / 32, src_e_loc),
                            t1(sc_.moe_meta, DType::I32, 64),
                            t2(fp8_w13_addr_[l] + uint64_t(e) * w13_exp_bytes, DType::U8, 2 * kInterDim, kDim),
                        };
                        const uint32_t s13[4] = {0u, slot_arg, 4u, 113u};
                        pl.add_tpc_grid(k_.mxfp4_deq_fp8, t13, s13, {18u * 4u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);

                        DirectTpcTensor t2_[4] = {
                            t3(d_w2_w, DType::U8, kDim, kInterDim / 2, src_e_loc),
                            t3(d_w2_s, DType::U8, kDim, kInterDim / 32, src_e_loc),
                            t1(sc_.moe_meta, DType::I32, 64),
                            t2(fp8_w2_addr_[l] + uint64_t(e) * w2_exp_bytes, DType::U8, kDim, kInterDim),
                        };
                        const uint32_t s2_[4] = {0u, slot_arg, 6u, 113u};
                        pl.add_tpc_grid(k_.mxfp4_deq_fp8, t2_, s2_, {20u * 6u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                }
                pl.prepare();
                pl.run();
            }
            }
        }
    }

    // 0. Populate flat per-layer weight address cache (zero string hash probes during prefill/runtime!)
    for (int l = 0; l < 40; ++l) {
        const std::string lp = "l" + std::to_string(l);
        auto& la = laddr_[l];
        la.hc_attn_fn    = shared_w_->addr(lp + ".hc_attn.fn");
        la.hc_attn_scale = shared_w_->addr(lp + ".hc_attn.scale");
        la.hc_attn_base  = shared_w_->addr(lp + ".hc_attn.base");
        la.attn_norm     = shared_w_->addr(lp + ".attn_norm");
        la.q_norm        = shared_w_->addr(lp + ".attn.q_norm");
        la.kv_norm       = shared_w_->addr(lp + ".attn.kv_norm");
        la.attn_sink_full = shared_w_->addr(lp + ".attn.sink");
        la.attn_sink      = attn_sink_addr(la.attn_sink_full);
        if (sc_.cur_attn_sink != 0) {
            rt_.pdma_d2h_sync(la.attn_sink_full, host_attn_sink_full_[l], kNumHeads * sizeof(float));
        }
        la.hc_ffn_fn     = shared_w_->addr(lp + ".hc_ffn.fn");
        la.hc_ffn_scale  = shared_w_->addr(lp + ".hc_ffn.scale");
        la.hc_ffn_base   = shared_w_->addr(lp + ".hc_ffn.base");
        la.ffn_norm      = shared_w_->addr(lp + ".ffn_norm");
        la.gate_w        = shared_w_->addr(lp + ".gate.w");
        la.gate_bias     = shared_w_->addr(lp + ".gate.bias");
        if (l == 1 || l == 14) la.engram_qk_w = shared_w_->addr(lp + ".engram.qk_w");
        if (Dsv41KvCache::kv_src_slot(l) >= 0) {
            la.comp_wkv   = shared_w_->addr(lp + ".comp.wkv");
            if (Dsv41KvCache::compress_ratio(l) == 2) la.comp_wgate = shared_w_->addr(lp + ".comp.wgate");
            la.comp_norm  = shared_w_->addr(lp + ".comp.norm");
            la.idx_wk     = shared_w_->addr(lp + ".idx.wk");
            la.idx_k_norm = shared_w_->addr(lp + ".idx.k_norm");
        }
        if (Dsv41KvCache::is_index_source(l)) {
            la.idx_wproj = shared_w_->addr(lp + ".idx.wproj");
        }
    }

    if (cfg_.rank == 0 && (use_hbm_bf16_dense_ || hbm_fp8_layers_ > 0 || use_draft_fp8_moe_)) {
        std::printf("[dsv41] pre-dequant ready in %.2f s (%s%s dense=%.2f+%.2f GiB(mtp=%s), fp8_sh=%d(sh2=%d,hilo=%d), fp8_rem=%d/%d/%d/%d, %s MoE=%.2f[%dL]+%.2f GiB, FP8_143 head=%.2f GiB, two_stage_lmhead=%d(k=%d), p4_fused=%d, drafter=%s, moe_mme_min_tg=%d)\n",
                    (now_ms() - t0) * 1e-3,
                    use_tp4_dense_ ? "TP4+" : "",
                    use_hbm_fp8_dense_ ? (use_hbm_fp8_dense_hilo_ ? "FP8_143_HILO" : "FP8_143") : "BF16",
                    shared_bf16_arena_ ? double(shared_bf16_arena_->size()) / double(1ull << 30) : 0.0,
                    mtp_bf16_arena_ ? double(mtp_bf16_arena_->size()) / double(1ull << 30) : 0.0,
                    "BF16",
                    use_fp8_shared_expert_ ? 1 : 0, use_fp8_sh2_ ? 1 : 0, use_fp8_sh_hilo_ ? 1 : 0,
                    use_fp8_wqa_ ? 1 : 0, use_fp8_wkv_ ? 1 : 0, use_fp8_engwkv_ ? 1 : 0, use_fp8_idxqb_ ? 1 : 0,
                    use_moe_fp8_143_ ? "FP8_143_PC" : "FP8_152",
                    expert_fp8_arena_ ? double(expert_fp8_arena_->size()) / double(1ull << 30) : 0.0,
                    hbm_fp8_layers_,
                    mtp_fp8_arena_ ? double(mtp_fp8_arena_->size()) / double(1ull << 30) : 0.0,
                    fp8_head_buf_ ? double(fp8_head_buf_->size()) / double(1ull << 30) : 0.0,
                    use_two_stage_lmhead_ ? 1 : 0, lmhead_k_part_,
                    use_p4_fused_path_ ? 1 : 0,
                    drafter_name(),
                    moe_mme_min_tg_);
    }
}

void Dsv41Engine::set_c1_chain_commit_for_test(bool en) {
    drain_c1_commit();
    if (use_c1_chain_commit_ == en) return;
    if (dspark_c1_.built) {
        throw std::logic_error("dsv41: set_c1_chain_commit_for_test must be called before prepare_dspark_c1()");
    }
    use_c1_chain_commit_ = en;
}

void Dsv41Engine::pdma_h2d_for_test(uint64_t dev_addr, const void* host, uint32_t bytes) {
    rt_.pdma_h2d_sync(host, dev_addr, bytes);
}

uint64_t Dsv41Engine::synapse_free_bytes_for_test() const {
    return dev_.info().free_bytes;
}

uint64_t Dsv41Engine::init_scratch_impl(bool dry_run, bool paged_idx, bool stream_idx_mirror) {
    const int cap_ver_t = cap_verify_tokens(cfg_.max_slots);
    const uint64_t T_macro = uint64_t(std::max<int>(kWinCap, pf_macro_T_));
    const uint64_t T_nonsp4 = uint64_t(std::max<int>({128, cfg_.max_prefill_tokens, cap_ver_t}));
    const uint64_t T = uint64_t(std::max<int>({128, cfg_.max_prefill_tokens, pf_macro_T_, cap_ver_t}));
    const uint64_t TG = uint64_t(std::max<int>(
        cfg_.max_prefill_tokens, dp_groups_ * std::max<int>(cap_ver_t, is_dp2_tp4() ? kWinCap : 0)));
    const uint64_t TG_dp = (use_tp4_dense_ && !tp4_fsdp_sp4_enabled_)
                               ? std::max<uint64_t>(T, TG)
                               : std::max<uint64_t>(TG, uint64_t(cfg_.world_size) * T_macro);
    const bool flat_fp8_ag_active = use_pf_fp8_ag_ && !tp4_fsdp_sp4_enabled_ && use_pf_paged_moe_ &&
                                    ((!use_hbm_fp8_moe_ && use_sram_fp8_moe_ && use_moe_fp8_143_) ||
                                     (use_hbm_fp8_moe_ && (ep_local_experts() >= 48 && ep_local_experts() <= 64)));
    const uint64_t TG_xg8 = flat_fp8_ag_active ? std::max<uint64_t>(TG, uint64_t(cfg_.world_size) * T_nonsp4) : TG_dp;
    const uint64_t S = uint64_t(std::max<int>(48, cap_ver_t));
    const uint64_t max_cmp = std::max<uint64_t>(4096ull, (uint64_t(cfg_.max_seq_len + 4) + 4095ull) & ~4095ull);
    const uint64_t max_bmax = (((max_cmp + 7ull) >> 3) + 63ull) & ~63ull;

    uint64_t off = 0;
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        off = align_up(off);
        const uint64_t cur = off;
        off += bytes;
        return cur;
    };

    const uint64_t o_tok = alloc(T * 4);
    const uint64_t pos_bytes = std::max<uint64_t>({1024ull, T * 4ull, S * 4ull});
    const uint64_t o_pos = alloc(pos_bytes);
    // P0-1 zero-HBM-delta tail slice for tree_pos_buf (i32[256] = 1024 B, 256B-aligned, disjoint from pos_buf[0..255]).
    const uint64_t o_tree_pos = (pos_bytes >= 2048ull)
                                    ? (o_pos + ((pos_bytes - 1024ull) & ~255ull))
                                    : alloc(1024ull);
    if (o_tree_pos < o_pos + 1024ull || (o_tree_pos & 255ull) != 0ull) {
        throw std::runtime_error("dsv41: init_scratch o_tree_pos alignment/isolation invariant violated");
    }
    const uint64_t o_ptail = alloc(256);
    const uint64_t o_h = alloc(T * 4 * kDim * 2);
    const uint64_t o_pma = alloc(T * 4 * 4);
    const uint64_t o_pmb = alloc(T * 4 * 4);
    const uint64_t o_hcm = alloc(T * 32 * 4);
    const uint64_t o_hcp = alloc(T * 4 * 4);
    const uint64_t o_hcc = alloc(T * 16 * 4);
    const uint64_t o_xn = alloc(T * kDim * 2);
    const uint64_t h_mult = use_hbm_fp8_dense_hilo_ ? 2ull : 1ull;
    const uint64_t sh_hm = use_fp8_sh_hilo_ ? 2ull : 1ull;
    const uint64_t xq_hm = (use_fp8_sh_hilo_ || ((use_fp8_wqa_ || use_fp8_wkv_) && use_hbm_fp8_dense_hilo_)) ? 2ull : 1ull;
    const uint64_t qr_hm = (use_fp8_wqa_ && use_hbm_fp8_dense_hilo_) ? 2ull : 1ull;
    const uint64_t kvc_hm = (use_fp8_wkv_ && use_hbm_fp8_dense_hilo_) ? 2ull : 1ull;
    const uint64_t iq_hm = (use_fp8_idxqb_ && use_hbm_fp8_dense_hilo_) ? 2ull : 1ull;
    auto T_hm = [&](uint64_t m) -> uint64_t {
        return (m > 1ull && use_pf_dense_1pass_) ? std::max<uint64_t>(T, m * uint64_t(kWinCap)) : (m * T);
    };
    const int hm_eff = use_pf_dense_1pass_ ? int(dense_hilo_union_mask_ & 63u) : 63;
    const uint64_t eng_pf_hm  = (use_fp8_engwkv_ && use_hbm_fp8_dense_hilo_ && (hm_eff & 1)) ? 2ull : 1ull;
    const uint64_t wqkv_pf_hm = (use_hbm_fp8_dense_hilo_ && (hm_eff & 2)) ? 2ull : 1ull;
    const uint64_t wqb_pf_hm  = (use_hbm_fp8_dense_hilo_ && (hm_eff & 4)) ? 2ull : 1ull;
    const uint64_t woa_pf_hm  = (use_hbm_fp8_dense_hilo_ && (hm_eff & 8)) ? 2ull : 1ull;
    const uint64_t wob_pf_hm  = (use_hbm_fp8_dense_hilo_ && (hm_eff & 16)) ? 2ull : 1ull;
    const uint64_t sh_pf_hm   = (use_fp8_sh_hilo_ && (hm_eff & 32)) ? 2ull : 1ull;
    const uint64_t sh2_hm     = (use_fp8_sh2_ && use_fp8_sh_hilo_) ? 2ull : 1ull;
    const uint64_t sh2_pf_hm  = (use_fp8_sh2_ && use_fp8_sh_hilo_ && (hm_eff & 32)) ? 2ull : 1ull;
    const uint64_t T_idx = std::min<uint64_t>(T, 1024ull);
    const uint64_t o_xf8 = alloc(std::max<uint64_t>({T_hm(xq_hm), wqkv_pf_hm * T, sh_pf_hm * T}) * kDim);
    const uint64_t H_loc = uint64_t(tp4_heads());
    const uint64_t G_loc = uint64_t(tp4_woa_grps());
    const uint64_t H_pf = tp4_fsdp_sp4_enabled_ ? uint64_t(kNumHeads) : H_loc;
    const uint64_t G_pf = tp4_fsdp_sp4_enabled_ ? uint64_t(kOGroups) : G_loc;
    const uint64_t Sh_in = uint64_t(tp4_sh_inter());
    const uint64_t Sh_w13 = uint64_t(tp4_sh_w13_dim());
    const uint64_t V_loc = uint64_t(tp4_vocab());
    const uint64_t o_saf8 = alloc(std::max<uint64_t>(T_hm(sh_hm), sh_pf_hm * T) * Sh_in);
    const uint64_t o_xg = alloc(flat_fp8_ag_active
                                    ? std::max<uint64_t>({TG * kDim * 2ull,
                                                          uint64_t(cfg_.world_size) * T_nonsp4 * kDim * 2ull,
                                                          TG_dp * 5376ull})
                                    : (TG_dp * kDim * 2ull));
    const uint64_t o_el1 = alloc(T * 6144 * 2);
    const uint64_t o_el14 = alloc(T * 6144 * 2);
    const uint64_t o_qr = alloc(std::max<uint64_t>(T_hm(qr_hm), (use_fp8_wqa_ ? wqkv_pf_hm : 1ull) * T) * kQLora * 2);
    const uint64_t o_qrp = alloc(T_nonsp4 * 4 * kQLora * 4);
    const uint64_t o_kvc = alloc(std::max<uint64_t>(T_hm(kvc_hm), (use_fp8_wkv_ ? wqkv_pf_hm : 1ull) * T) * kHeadDim * 2);
    const uint64_t o_kvp = alloc(T_nonsp4 * 8 * kHeadDim * 4);
    const uint64_t o_ckv = alloc(T * kHeadDim * 4);
    const uint64_t o_csc = alloc(T * kHeadDim * 4);
    const uint64_t o_lat = alloc(T * kHeadDim * 2);
    const uint64_t o_ikn = alloc(T * kIdxDim * 2);
    const uint64_t o_iw = alloc(T * kIdxHeads * 4);
    const uint64_t max_cmp_r2 = std::max<uint64_t>(4096ull, ((uint64_t((cfg_.max_seq_len + 1) / 2 + 4) + 4095ull) & ~4095ull));
    const uint64_t max_bmax_r2 = (((max_cmp_r2 + 7ull) >> 3) + 63ull) & ~63ull;
    const uint64_t o_cb = alloc(T * 2048ull * 4);
    const uint64_t o_cc = alloc(T * 64ull * 4);
    const uint64_t o_ci = alloc(T * kIdxTopK * 4);
    const uint64_t o_gl = alloc(TG_dp * kNumExperts * 4);
    const uint64_t o_il = alloc(TG_dp * kTopK * 4);
    const uint64_t o_ig = alloc(TG_dp * kTopK * 4);
    const uint64_t o_tw = alloc(TG_dp * kTopK * 4);
    const uint32_t grp_cap = (cfg_.world_size == 8 && use_hbm_fp8_moe_)
        ? uint32_t(((std::max<uint64_t>(384ull, uint64_t(ep_local_experts()) + (TG_dp * kTopK) / 4ull) + 63ull) & ~63ull))
        : 384u;
    if (!dry_run) moe_grp_cap_ = grp_cap;
    const uint64_t o_mgrp = alloc(uint64_t(grp_cap) * 4 * 4);
    const uint64_t o_mmeta = alloc((use_tp_moe() ? 3072ull : 1024ull) * 4);
    const uint64_t o_ma = alloc(TG * kTopK * kInterDim * 2);
    const uint64_t o_ymgrp = alloc(TG * kTopK * kDim * 2);
    const uint64_t moe_out_elem = (use_hcl_fp32_ || is_dp2_tp4()) ? 4ull : 2ull;
    const uint64_t o_ymg = alloc(TG_dp * kDim * moe_out_elem);
    const uint64_t o_ymp = alloc(T_nonsp4 * kDim * moe_out_elem);
    const uint64_t o_yms = alloc(std::max<uint64_t>(T, is_dp2_tp4() ? TG : 0ull) * kDim * moe_out_elem);
    const uint64_t ag_min_t = (use_tp4_dense_ && !is_dp2_tp4()) ? 128ull : 96ull;
    const uint64_t ymag_rows = uint64_t(std::max(1, cfg_.world_size)) *
                               (is_dp2_tp4() ? (3ull * std::max<uint64_t>(96ull, S)) : std::max<uint64_t>(ag_min_t, S));
    const uint64_t o_ymag = alloc(ymag_rows * kDim * (is_dp2_tp4() ? 2ull : moe_out_elem));
    const uint64_t o_sha = alloc(T * Sh_in * 2);
    const uint64_t o_hn = alloc(T_nonsp4 * kDim * 2);
    const uint64_t o_amv = alloc(S * 24 * 64 * 4);
    const uint64_t o_ami = alloc(S * 24 * 64 * 4);
    const uint64_t E_loc = uint64_t(ep_local_experts());
    const uint64_t E_mtp_loc = uint64_t(128 / cfg_.world_size);
    uint64_t moe_rows = use_hbm_fp8_moe_
                            ? std::max<uint64_t>(E_loc * 256ull, E_mtp_loc * 256ull)
                            : (use_sram_fp8_moe_
                                   ? std::max<uint64_t>(E_loc * uint64_t(sram_moe_max_mcap_), E_mtp_loc * 256ull)
                                   : (use_draft_fp8_moe_ ? (E_mtp_loc * 256ull) : 64ull));
    uint64_t y13_rows = use_hbm_fp8_moe_
                            ? moe_rows
                            : (use_sram_fp8_moe_
                                   ? ((cfg_.max_slots > 1) ? moe_rows
                                                           : std::max<uint64_t>(std::max<uint64_t>(48ull, (E_loc + 1ull) / 2ull) * uint64_t(sram_moe_max_mcap_), E_mtp_loc * 256ull))
                                   : moe_rows);
    const bool pf_flat_w2_hilo_alloc = any_w2_hilo_any(/*is_prefill=*/true);
    if (pf_macro_T_ >= 2048 && use_sram_fp8_moe_ && use_pf_paged_moe_) {
        const uint64_t min_flat_rows = use_tp4_moe_ ? tp4_flat_min_rows_ : 18432ull;
        moe_rows = std::max<uint64_t>(moe_rows, pf_flat_w2_hilo_alloc ? (2ull * min_flat_rows) : min_flat_rows);
        y13_rows = std::max<uint64_t>(y13_rows, min_flat_rows);
    }
    // Phase 9B W9B.1: Zero-overflow flat_moe rows on 8c SP8=8192 (0 B net on Track B via BrA union; +10.5 MiB on Track A!).
    if (cfg_.world_size == 8 && use_hbm_fp8_moe_ && use_pf_paged_moe_ && pf_macro_T_ >= 1024) {
        if (!use_tp_moe() && !use_moe_fp8_143_) {
            moe_rows = std::max<uint64_t>(moe_rows, 21504ull);
            y13_rows = std::max<uint64_t>(y13_rows, moe_rows);
        } else if (!use_tp_moe() && use_moe_fp8_143_) {
            constexpr uint64_t kEp8F8143FlatCap = 21504ull;
            moe_rows = std::max<uint64_t>(moe_rows, pf_flat_w2_hilo_alloc ? (2ull * kEp8F8143FlatCap) : kEp8F8143FlatCap);
            y13_rows = std::max<uint64_t>(y13_rows, kEp8F8143FlatCap);
        } else if (use_tp8_moe_ && use_moe_fp8_143_) {
            constexpr uint64_t kTp8FlatCap = 61440ull;  // >= SP8=8192 padded hits (0-overflow flat_moe); keep y13/in >= E_loc*256 for B8..B64 w13_hilo!
            moe_rows = std::max<uint64_t>(moe_rows, pf_flat_w2_hilo_alloc ? (2ull * kTp8FlatCap) : kTp8FlatCap);
            y13_rows = std::max<uint64_t>(y13_rows, kTp8FlatCap);
        }
    }
    const bool hbm_tp8_hilo_half = (cfg_.world_size == 8 && use_hbm_fp8_moe_ &&
                                    (use_tp8_moe_ || !use_tp_moe()) &&
                                    use_moe_fp8_143_ && pf_flat_w2_hilo_alloc && pf_macro_T_ >= 1024);
    const uint64_t flat_in_rows = std::max<uint64_t>(
        ((use_sram_fp8_moe_ || hbm_tp8_hilo_half) && pf_flat_w2_hilo_alloc) ? (moe_rows / 2ull) : moe_rows,
        std::max<uint64_t>(use_hbm_fp8_moe_ ? (E_loc * 256ull) : (E_loc * uint64_t(sram_moe_max_mcap_)),
                           E_mtp_loc * 256ull));
    const uint64_t meta_rows = use_hbm_fp8_moe_ ? std::max<uint64_t>(E_loc * 256ull, flat_in_rows) : flat_in_rows;
    const uint64_t MS = uint64_t(std::max(8, cfg_.max_slots));
    const uint64_t o_xg8 = alloc(TG_xg8 * kDim);
    // Phase-disjoint scratch union (~800 MiB reclaimed, zero-hazard):
    //   Branch A (pre-MoE): o_q (=o_ekv) followed by max(Indexer[o_isc,o_cbm,o_tkv,o_tki,o_tkc], PostAttn[o_af8,o_opg]).
    //   Branch B (flat MoE, strictly after post_attn + AllGather(act_f8->x_glob)): o_mxe..o_meas.
    auto alloc_at = [&](uint64_t& cur_off, uint64_t bytes) -> uint64_t {
        cur_off = align_up(cur_off);
        const uint64_t cur = cur_off;
        cur_off += bytes;
        return cur;
    };
    const uint64_t u_base = align_up(off);
    uint64_t u_a = u_base;
    const uint64_t o_q = alloc_at(u_a, std::max<uint64_t>({
        T_hm(h_mult) * H_pf * kHeadDim * 2ull,
        wqb_pf_hm * T * H_pf * kHeadDim * 2ull,
        eng_pf_hm * T * 25600ull * 2ull,
    }));
    const uint64_t o_ekv = o_q;
    // Both Shared Expert output (o_so) AND intermediate (o_shy) stay live across Routed MoE (Branch B)
    // in dspark_verify_batch (dl.shared_up -> bk.moe_gather + dyn_moe_exec -> dl.shared_dn -> post_moe),
    // so Branch B (u_b) MUST start strictly after u_c (o_so + o_shy).
    uint64_t u_so = u_base;
    const uint64_t o_so  = alloc_at(u_so, std::max<uint64_t>(T_hm(sh2_hm), sh2_pf_hm * T) * kDim * 2);
    uint64_t u_c = u_so;
    const uint64_t o_shy = alloc_at(u_c, std::max<uint64_t>(T_hm(sh_hm), sh_pf_hm * T) * Sh_w13 * 2);
    uint64_t u_lg = u_base;
    const uint64_t o_lg  = alloc_at(u_lg, S * V_loc * 4);
    const uint64_t o_tp4_lf = use_tp4_dense_ ? alloc_at(u_lg, S * uint64_t(kVocab) * 4) : 0ull;
    u_a = std::max<uint64_t>({u_a, u_c, u_lg});
    const bool stream_cap = calc_idx_stream_cap(use_pf_stream_idx_, max_cmp);
    const uint64_t isc_stride_eff = stream_cap ? 65536ull : max_cmp;
    const uint64_t bmax_stride_eff = stream_cap ? 24640ull : max_bmax;
    const uint64_t dp_t_cap = uint64_t(std::max(6, cap_ver_t));
    uint64_t u_a1 = align_up(u_a);
    // W7.5 Route 3B: DP buckets append an 8256-float bmax128 tail to each idx_scores row (0 B when route3b=0).
    const uint64_t max_cmp_dp_w = use_route3b_ ? (max_cmp + 8256ull) : max_cmp;
    const uint64_t o_isc_elems =
        stream_cap
            ? std::max<uint64_t>(T_idx * isc_stride_eff, dp_t_cap * max_cmp_dp_w)
            : std::max<uint64_t>({uint64_t(kWinCap) * max_cmp, T_idx * max_cmp_r2,
                                  use_route3b_ ? (dp_t_cap * max_cmp_dp_w) : 0ull});
    const uint64_t o_cbm_elems =
        stream_cap
            ? std::max<uint64_t>(T_idx * bmax_stride_eff, dp_t_cap * max_bmax)
            : std::max<uint64_t>(uint64_t(kWinCap) * max_bmax, T_idx * max_bmax_r2);
    const uint64_t o_isc = alloc_at(u_a1, o_isc_elems * 4ull);
    const uint64_t o_cbm = alloc_at(u_a1, o_cbm_elems * 4ull);
    const uint64_t o_tkv = alloc_at(u_a1, T_idx * 24ull * 512ull * 4);
    const uint64_t o_tki = alloc_at(u_a1, T_idx * 24ull * 512ull * 4);
    const uint64_t o_tkc = alloc_at(u_a1, T_idx * 24ull * 64ull * 4);
    const uint64_t o_stkv = alloc_at(u_a1, T * uint64_t(kIdxTopK) * 4ull);
    const uint64_t o_stcv = alloc_at(u_a1, T * 2048ull * 4ull);
    const uint64_t af8_bytes = std::max<uint64_t>(T_hm(h_mult), woa_pf_hm * T) * 32768ull;
    uint64_t u_a2 = align_up(u_a);
    const uint64_t o_af8 = alloc_at(u_a2, af8_bytes);
    const uint64_t o_opg = alloc_at(u_a2, std::max<uint64_t>(T_hm(h_mult), woa_pf_hm * T) * G_pf * kOLora * 2);
    const uint64_t ao_rows = std::max<uint64_t>({T_hm(h_mult), wob_pf_hm * T, uint64_t(std::max(1, cfg_.world_size)) * std::max<uint64_t>(ag_min_t, S)});
    const uint64_t o_ao  = alloc_at(u_a2, ao_rows * kDim * 2);
    // Attention outputs (o_o, o_og, o_op) are strictly Phase-A2 (post-Indexer, pre-MoE),
    // disjoint from o_q/o_so/o_shy/o_af8/o_opg/o_ao, and dead before Routed MoE (u_b) begins (~168 MiB saved!).
    const uint64_t o_o   = alloc_at(u_a2, T_nonsp4 * H_loc * kHeadDim * 2);
    const uint64_t o_og  = alloc_at(u_a2, ((use_hbm_fp8_dense_ && !use_pf_union_attn_) ? T_nonsp4 : T) * H_pf * kHeadDim * 2);
    const uint64_t o_op  = alloc_at(u_a2, (use_hbm_fp8_dense_ ? T_nonsp4 : T) * G_pf * kOLora * 2);
    // Guarantee o_iq starts strictly after o_af8 so idx_prep(act_f8 -> iq) never aliases act_f8!
    u_a1 = std::max(u_a1, align_up(o_af8 + af8_bytes));
    const uint64_t o_iq  = alloc_at(u_a1, std::max<uint64_t>(T_hm(iq_hm), (use_fp8_idxqb_ ? wqb_pf_hm : 1ull) * T) * kIdxHeads * kIdxDim * 2);
    const bool need_iq_f8 = use_pf_idx_fp8_ || use_route1c_;
    const uint64_t o_iq_f8  = need_iq_f8 ? alloc_at(u_a1, T * kIdxHeads * kIdxDim) : 0ull;
    const uint64_t o_iw_eff = need_iq_f8 ? alloc_at(u_a1, T * kIdxHeads * 4ull) : 0ull;
    const bool will_stream_mir = use_compact_idx_k_ && use_index_mirror_ && stream_idx_mirror;
    const uint64_t o_ik_f8  = (use_pf_idx_fp8_ && !will_stream_mir)
                                  ? alloc_at(u_a1, 65536ull * kIdxDim + 65536ull * 4ull)
                                  : 0ull;
    const uint64_t u_end_a = std::max(u_a1, u_a2);

    uint64_t u_b = align_up(u_c);
    const uint64_t F_loc = uint64_t(moe_inter_dim());
    const uint64_t o_mxe  = alloc_at(u_b, flat_in_rows * kDim);
    const uint64_t o_my13 = alloc_at(u_b, std::max<uint64_t>(y13_rows * (2ull * F_loc) * 2ull,
                                                             E_mtp_loc * 256ull * (2ull * kInterDim) * 2ull));
    const uint64_t o_mae  = alloc_at(u_b, std::max<uint64_t>(moe_rows * F_loc,
                                                             E_mtp_loc * 256ull * uint64_t(kInterDim)));
    const uint64_t o_my2  = alloc_at(u_b, moe_rows * kDim * 2);
    const uint64_t metw_elems = std::max<uint64_t>(meta_rows * (use_pf_paged_moe_ ? 64ull : 1ull),
                                                   use_tp4_moe_ ? (E_loc * 256ull) : 0ull);
    const uint64_t o_metw = alloc_at(u_b, metw_elems * 4);
    const uint64_t o_mesx = alloc_at(u_b, metw_elems * 4);
    const uint64_t o_meas = alloc_at(u_b, std::max<uint64_t>(meta_rows, use_tp4_moe_ ? (E_loc * 256ull) : 0ull) * 64ull * 4);
    const uint64_t u_union_end = std::max(u_end_a, u_b);
    const uint64_t o_pf_kv_f8 = align_up(u_a2);
    const uint64_t pf_kv_f8_bytes = (u_union_end > o_pf_kv_f8) ? (u_union_end - o_pf_kv_f8) : 0ull;
    const uint64_t o_pf_kv_f8_persist = align_up(std::max(u_a2, u_b));
    const uint64_t pf_kv_f8_persist_bytes =
        (u_union_end > o_pf_kv_f8_persist) ? (u_union_end - o_pf_kv_f8_persist) : 0ull;
    off = u_union_end;

    const uint64_t o_mec = alloc(E_loc * 64ull * 4);
    const uint64_t o_mrc = alloc(24ull * (use_tp_moe() ? 384ull : 128ull) * 4);
    const uint64_t o_mtem = alloc(TG_dp * kTopK * 64ull * 4);
    const uint64_t o_mxs  = alloc(TG_dp * 64ull * 4);
    const uint64_t o_dxs  = alloc(8ull * T * 64ull * 4);
    const uint64_t o_dxsb = alloc(T * 64ull * 4);
    const uint64_t o_shxs = alloc(T * 64ull * 4);
    const uint64_t o_shas = alloc(std::max<uint64_t>(T, 96ull) * 64ull * 4);
    const uint64_t o_tact = alloc(512ull);
    const uint64_t o_mh = alloc(T_nonsp4 * 15360ull * 2);
    const uint64_t o_mx = alloc(T_nonsp4 * kDim * 2);
    const uint64_t o_dkv = alloc(S * kHeadDim * 2);
    const uint64_t MS_mk = (cfg_.world_size == 8 && !use_tp4_dense_) ? std::max<uint64_t>(16ull, MS) : MS;
    const uint64_t o_mprev = alloc(std::max<uint64_t>(256, MS_mk * 4));
    const uint64_t o_me = alloc(MS_mk * 256 * 2);
    const uint64_t o_mb = alloc(MS_mk * V_loc * 4);
    const uint64_t o_mconf = alloc(std::max<uint64_t>(256, 5ull * MS * 64ull * 4ull));
    const uint64_t o_npos = alloc(std::max<uint64_t>(256, MS * 4));
    const uint64_t o_comm = alloc(std::max<uint64_t>(256, MS * 4));
    const uint64_t o_cpos = alloc(256);
    const uint64_t o_cnpos = alloc(256);
    const uint64_t o_ccnt = alloc(256);
    const uint64_t S_comp_sv = (S <= 48ull) ? 48ull : ((S <= 96ull) ? 96ull : std::max<uint64_t>(S, 128ull));
    uint64_t o_ckv_sv[3], o_csc_sv[3];
    for (int s = 0; s < 3; ++s) {
        o_ckv_sv[s] = alloc(S_comp_sv * kHeadDim * 4);
        o_csc_sv[s] = alloc(S_comp_sv * kHeadDim * 4);
    }
    // Phase 5 DFly2-B6 persistent state + correction scratch (only allocate full DFly2 buffers when enabled)
    const uint64_t o_df_ph  = dfly2_enabled_ ? alloc(MS * kDim * 2) : 0ull;
    const uint64_t o_df_ci  = dfly2_enabled_ ? alloc(3ull * MS * kIdxTopK * 4) : 0ull;
    const uint64_t o_df_tci = dfly2_enabled_ ? alloc(3ull * S * kIdxTopK * 4) : 0ull;
    const uint64_t o_df_ehi = dfly2_enabled_ ? alloc(MS * 10240ull * 2) : 0ull;
    const uint64_t o_df_eho = dfly2_enabled_ ? alloc(MS * kDim * 2) : 0ull;
    const uint64_t o_df_dh  = dfly2_enabled_ ? alloc(S * kDim * 2) : 0ull;
    const uint64_t o_df_hch = dfly2_enabled_ ? alloc(S * 12096ull * 2) : 0ull;
    const uint64_t o_df_hce = dfly2_enabled_ ? alloc(MS * 12096ull * 2) : 0ull;
    const uint64_t o_df_hca = dfly2_enabled_ ? alloc(MS * kDim * 2) : 0ull;
    const uint64_t o_df_hcm = dfly2_enabled_ ? alloc(MS * kDim * 2) : 0ull;
    const uint64_t o_df_bgg = dfly2_enabled_ ? alloc(MS * 64ull * 4) : 0ull;
    const uint64_t o_df_pt  = dfly2_enabled_ ? alloc(std::max<uint64_t>(256, MS * 4)) : 0ull;
    const uint64_t o_df_en  = dfly2_enabled_ ? alloc(MS * kDim * 2) : 0ull;
    const uint64_t o_df_hc  = alloc(std::max<uint64_t>(MS * kDim * 2, S * kDim));
    const uint64_t o_df_cid = alloc(std::max<uint64_t>(MS * 5ull * 512ull, S * 24ull * 64ull) * 4ull);
    const uint64_t o_df_ot  = alloc(std::max<uint64_t>(256, MS * 6ull * 4));
    const uint64_t o_dsto_p = alloc(256ull);
    const uint64_t o_dsto   = alloc((cfg_.world_size == 8 && !use_tp4_dense_) ? 32768ull : 8192ull);
    const uint64_t o_sp4_kv = alloc((uint64_t(kWinSize) + uint64_t(std::max(4, cfg_.world_size)) * T_macro) * kHeadDim * 2ull);
    const uint64_t o_sp4_cs = alloc(T_macro * kHeadDim * 2ull);
    const uint64_t o_sp4_csc = alloc(T_macro * 32ull);
    const uint64_t o_sp4_is = alloc(T_macro * kIdxDim * 2ull);
    const uint64_t o_sp4_iss = alloc(T_macro * 4ull);
    const uint64_t o_sp4_ig = paged_idx ? alloc(uint64_t(KvGeometry::kFrameB)) : 0ull;
    const uint64_t u_bmax = std::max<uint64_t>(16ull, T / 16ull);
    const uint64_t o_ukeys = alloc(use_pf_union_attn_ ? (u_bmax * 12288ull * 4ull) : 256ull);
    const uint64_t o_ubmask = alloc(use_pf_union_attn_ ? (u_bmax * 24ull * 256ull * 4ull) : 256ull);
    const uint64_t o_ucnt = alloc(use_pf_union_attn_ ? (u_bmax * 64ull * 4ull) : 256ull);
    const uint64_t o_aop     = use_tp4_dense_ ? alloc(std::max<uint64_t>({T_nonsp4, T_hm(h_mult), 192ull}) * kDim * 2ull) : 0ull;
    const uint64_t o_tp4_agp = alloc(use_tp4_dense_ ? (S * 64ull * 4ull) : (64ull * 4ull));
    const uint64_t o_tp4_agr = use_tp4_dense_ ? alloc(4ull * S * 64ull * 4ull) : 0ull;
    const uint64_t o_tp4_agv = use_tp4_dense_ ? alloc(4ull * S * 24ull * 64ull * 4ull) : 0ull;
    const uint64_t o_tp4_agi = use_tp4_dense_ ? alloc(4ull * S * 24ull * 64ull * 4ull) : 0ull;
    const uint64_t o_tp4_mkp = use_tp4_dense_ ? alloc(64ull * 6ull * 4ull) : 0ull;
    const uint64_t o_tp4_mka = use_tp4_dense_ ? alloc(64ull * 24ull * 4ull + 256ull) : 0ull;
    const uint64_t o_sp4_wqb = tp4_fsdp_sp4_enabled_ ? alloc(32768ull * kQLora * 2ull) : 0ull;
    const uint64_t o_sp4_woa = tp4_fsdp_sp4_enabled_ ? alloc(uint64_t(kOGroups) * 4096ull * kOLora * 2ull) : 0ull;
    const uint64_t o_sp4_wob = tp4_fsdp_sp4_enabled_ ? alloc(8192ull * kDim * 2ull) : 0ull;
    const bool alloc_p1_dedicated = !tp4_fsdp_sp4_enabled_ && use_compact_kv_ && !dfly2_enabled_ && dspark_enabled_;
    const uint32_t p1_ded_t = alloc_p1_dedicated ? uint32_t(std::min<int>(128, std::max<int>(6, cap_ver_t))) : 0u;
    const uint64_t o_p1_cmp = alloc_p1_dedicated ? alloc(uint64_t(p1_ded_t) * 512ull * kHeadDim * 2ull) : 0ull;
    const uint64_t o_cur_sink = (cfg_.world_size == 8) ? alloc(256ull) : 0ull;
#ifdef DSV41_EXP_PF_KV_F8_DED_MB
    constexpr int kPfKvF8DedCompileOverrideMb = static_cast<int>(DSV41_EXP_PF_KV_F8_DED_MB);
    static_assert(kPfKvF8DedCompileOverrideMb >= kPfKvF8DedOverrideMinMb &&
                      kPfKvF8DedCompileOverrideMb <= kPfKvF8DedOverrideMaxMb,
                  "DSV41_EXP_PF_KV_F8_DED_MB must be in [16, 512] MiB");
#else
    constexpr int kPfKvF8DedCompileOverrideMb = -1;
#endif
    const PfKvF8DedDecision pf_kv_f8_ded = resolve_pf_kv_f8_ded_bytes({
        pf_attn_fp8_,
        use_compact_kv_,
        cfg_.world_size,
        cfg_.max_slots,
        cfg_.max_seq_len,
        kPfKvF8DedCompileOverrideMb,
        uint64_t(kHeadDim)});
    if (!pf_kv_f8_ded.valid) {
        throw std::invalid_argument(std::string("dsv41: invalid pf_kv_f8_ded configuration: ") + pf_kv_f8_ded.reason);
    }
    const bool alloc_pf_kv_f8_ded = pf_kv_f8_ded.alloc_dedicated;
    const uint64_t pf_kv_f8_ded_bytes = pf_kv_f8_ded.bytes;
    const uint64_t o_pf_kv_f8_persist_ded = alloc_pf_kv_f8_ded ? alloc(pf_kv_f8_ded_bytes) : 0ull;

    // Wave 3B-P2: Compute dedicated union-external TBO boundary arena size ONLY when pf_tbo_enabled_ == true
    // (strictly +0 B when --pf-tbo 0!). Accounted in dry_run so solve_adaptive_hbm_budget() sees exact bytes.
    uint64_t tbo_off = 0ull;
    auto tbo_alloc = [&](uint64_t bytes) -> uint64_t {
        tbo_off = align_up(tbo_off);
        const uint64_t cur = tbo_off;
        tbo_off += bytes;
        return cur;
    };
    const uint64_t tbo_ag_bytes    = pf_tbo_enabled_ ? (T * 5376ull) : 0ull;
    const uint64_t tbo_h_bytes     = pf_tbo_enabled_ ? (T * 4ull * kDim * 2ull) : 0ull;
    const uint64_t tbo_pma_bytes   = pf_tbo_enabled_ ? (T * 4ull * 4ull) : 0ull;
    const uint64_t tbo_xn_bytes    = pf_tbo_enabled_ ? (T * kDim * 2ull) : 0ull;
    const uint64_t tbo_hcp_bytes   = pf_tbo_enabled_ ? (T * 4ull * 4ull) : 0ull;
    const uint64_t tbo_hcc_bytes   = pf_tbo_enabled_ ? (T * 16ull * 4ull) : 0ull;
    const uint64_t tbo_xf8_bytes   = pf_tbo_enabled_ ? (std::max<uint64_t>({T_hm(xq_hm), wqkv_pf_hm * T, sh_pf_hm * T}) * kDim) : 0ull;
    const uint64_t tbo_shxs_bytes  = pf_tbo_enabled_ ? (T * 64ull * 4ull) : 0ull;
    const uint64_t tbo_xg_bytes    = pf_tbo_enabled_ ? (flat_fp8_ag_active
                                        ? std::max<uint64_t>({TG * kDim * 2ull,
                                                              uint64_t(cfg_.world_size) * T_nonsp4 * kDim * 2ull,
                                                              TG_dp * 5376ull})
                                        : (TG_dp * kDim * 2ull)) : 0ull;
    const uint64_t tbo_ymg_bytes   = pf_tbo_enabled_ ? (TG_dp * kDim * moe_out_elem) : 0ull;
    const uint64_t tbo_yms_bytes   = pf_tbo_enabled_ ? (T * kDim * moe_out_elem) : 0ull;
    const uint64_t tbo_shy_bytes   = pf_tbo_enabled_ ? (std::max<uint64_t>(T_hm(sh_hm), sh_pf_hm * T) * Sh_w13 * 2ull) : 0ull;
    const uint64_t tbo_sha_bytes   = pf_tbo_enabled_ ? (T * Sh_in * 2ull) : 0ull;
    const uint64_t tbo_saf8_bytes  = pf_tbo_enabled_ ? (std::max<uint64_t>(T_hm(sh_hm), sh_pf_hm * T) * Sh_in) : 0ull;
    const uint64_t tbo_shas_bytes  = pf_tbo_enabled_ ? (T * 64ull * 4ull) : 0ull;
    const uint64_t tbo_so_bytes    = pf_tbo_enabled_ ? (std::max<uint64_t>(T_hm(sh2_hm), sh2_pf_hm * T) * kDim * 2ull) : 0ull;
    const uint64_t tbo_el_bytes    = pf_tbo_enabled_ ? (T * 6144ull * 2ull) : 0ull;
    const uint64_t tbo_cidxs_bytes = pf_tbo_enabled_ ? (T * kIdxTopK * 4ull) : 0ull;
    const uint64_t o_tbo_ag0  = pf_tbo_enabled_ ? tbo_alloc(tbo_ag_bytes) : 0ull;
    const uint64_t o_tbo_ag1  = pf_tbo_enabled_ ? tbo_alloc(tbo_ag_bytes) : 0ull;
    const uint64_t o_tbo_h    = pf_tbo_enabled_ ? tbo_alloc(tbo_h_bytes) : 0ull;
    const uint64_t o_tbo_pma  = pf_tbo_enabled_ ? tbo_alloc(tbo_pma_bytes) : 0ull;
    const uint64_t o_tbo_xn   = pf_tbo_enabled_ ? tbo_alloc(tbo_xn_bytes) : 0ull;
    const uint64_t o_tbo_hcp  = pf_tbo_enabled_ ? tbo_alloc(tbo_hcp_bytes) : 0ull;
    const uint64_t o_tbo_hcc  = pf_tbo_enabled_ ? tbo_alloc(tbo_hcc_bytes) : 0ull;
    const uint64_t o_tbo_xf8  = pf_tbo_enabled_ ? tbo_alloc(tbo_xf8_bytes) : 0ull;
    const uint64_t o_tbo_shxs = pf_tbo_enabled_ ? tbo_alloc(tbo_shxs_bytes) : 0ull;
    const uint64_t o_tbo_xg   = pf_tbo_enabled_ ? tbo_alloc(tbo_xg_bytes) : 0ull;
    const uint64_t o_tbo_ymg  = pf_tbo_enabled_ ? tbo_alloc(tbo_ymg_bytes) : 0ull;
    const uint64_t o_tbo_yms  = pf_tbo_enabled_ ? tbo_alloc(tbo_yms_bytes) : 0ull;
    const uint64_t o_tbo_shy  = pf_tbo_enabled_ ? tbo_alloc(tbo_shy_bytes) : 0ull;
    const uint64_t o_tbo_sha  = pf_tbo_enabled_ ? tbo_alloc(tbo_sha_bytes) : 0ull;
    const uint64_t o_tbo_saf8 = pf_tbo_enabled_ ? tbo_alloc(tbo_saf8_bytes) : 0ull;
    const uint64_t o_tbo_shas = pf_tbo_enabled_ ? tbo_alloc(tbo_shas_bytes) : 0ull;
    const uint64_t o_tbo_so   = pf_tbo_enabled_ ? tbo_alloc(tbo_so_bytes) : 0ull;
    const uint64_t o_tbo_el1  = pf_tbo_enabled_ ? tbo_alloc(tbo_el_bytes) : 0ull;
    const uint64_t o_tbo_el14 = pf_tbo_enabled_ ? tbo_alloc(tbo_el_bytes) : 0ull;
    const uint64_t o_tbo_cidxs = pf_tbo_enabled_ ? tbo_alloc(tbo_cidxs_bytes) : 0ull;
    tbo_off = pf_tbo_enabled_ ? align_up(tbo_off) : 0ull;

    off = align_up(off);
    if (dry_run) return off + tbo_off;
    // Phase 4A W5a/W5b (Constant-T + TP4 AllGather bounds): runtime invariants on dp_t_cap / S / o_ymag / o_ao.
    const uint64_t ag_need_rows = uint64_t(std::max(1, cfg_.world_size)) * uint64_t(tp4_ag_max_t());
    if (S < uint64_t(cap_ver_t) || dp_t_cap < uint64_t(std::max(6, cap_ver_t)) || T < S ||
        ymag_rows < ag_need_rows || ao_rows < ag_need_rows) {
        throw std::runtime_error("dsv41: init_scratch invariant violated (T=" + std::to_string(T) +
                                 ", S=" + std::to_string(S) + ", dp_t_cap=" + std::to_string(dp_t_cap) +
                                 ", ymag_rows=" + std::to_string(ymag_rows) +
                                 ", ao_rows=" + std::to_string(ao_rows) +
                                 ", ag_need=" + std::to_string(ag_need_rows) + ")");
    }
    if (cfg_.rank == 0) {
        const uint64_t union_end = std::max(u_end_a, u_b);
        std::printf("[dsv41][AUDIT] init_scratch: total=%llu B (%.2f MiB) | pre_union=%.2f MiB | BrA=%.2f MiB (a1=%.2f, a2=%.2f) | BrB=%.2f MiB | post_union=%.2f MiB | T=%llu S=%llu dp_t_cap=%llu max_seq=%d slots=%d\n",
                    static_cast<unsigned long long>(off),
                    double(off) / double(1ull << 20),
                    double(u_base) / double(1ull << 20),
                    double(u_end_a - u_base) / double(1ull << 20),
                    double(u_a1 - u_base) / double(1ull << 20),
                    double(u_a2 - u_base) / double(1ull << 20),
                    double(u_b - u_base) / double(1ull << 20),
                    double(off - union_end) / double(1ull << 20),
                    static_cast<unsigned long long>(T),
                    static_cast<unsigned long long>(S),
                    static_cast<unsigned long long>(dp_t_cap),
                    cfg_.max_seq_len, cfg_.max_slots);
    }
    sc_.arena = std::make_unique<DeviceBuffer>(dev_, off);
    syn_st_.zero(*sc_.arena, 0, sc_.arena->size());
    syn_st_.synchronize();
    const uint64_t B = sc_.arena->address();
    ephemeral_union_base_ = B + u_base;
    ephemeral_union_len_ = std::max(u_end_a, u_b) - u_base;
    sc_.tok_ids = B + o_tok;
    sc_.pos_buf = B + o_pos;
    sc_.tree_pos_buf = B + o_tree_pos;
    sc_.pos_tail_buf = B + o_ptail;
    sc_.h = B + o_h;
    sc_.pre_mix_a = B + o_pma;
    sc_.pre_mix_b = B + o_pmb;
    sc_.hc_mixes = B + o_hcm;
    sc_.hc_post = B + o_hcp;
    sc_.hc_comb = B + o_hcc;
    sc_.x_norm = B + o_xn;
    sc_.act_f8 = B + o_af8;
    sc_.x_ffn_f8 = B + o_xf8;
    if (use_bf16_wqkv_) {
        // Phase 4A W4.8 (E8-a): merged wqkv [1792, UT] BF16 output lives in pre_union sc_.x_ffn_f8
        // (128B-aligned base + +2560 B wkv sub-block, and 1792*2 = 3584 B <= 5120 B = kDim per token).
        if ((sc_.x_ffn_f8 & 127ull) != 0ull ||
            ((sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull) & 127ull) != 0ull ||
            uint64_t(kQLora + kHeadDim) * 2ull > uint64_t(kDim)) {
            throw std::runtime_error("dsv41: init_scratch bf16_wqkv scratch invariant violated");
        }
    }
    sc_.sh_act_f8 = B + o_saf8;
    sc_.x_glob = B + o_xg;
    sc_.engram_emb_l1 = B + o_el1;
    sc_.engram_emb_l14 = B + o_el14;
    sc_.engram_kv = B + o_ekv;
    sc_.qr = B + o_qr;
    sc_.qr_part = B + o_qrp;
    sc_.q = B + o_q;
    sc_.kv_cur = B + o_kvc;
    sc_.kv_part = B + o_kvp;
    sc_.ckv_f32 = B + o_ckv;
    sc_.csc_f32 = B + o_csc;
    sc_.latent = B + o_lat;
    sc_.iq = B + o_iq;
    sc_.iq_f8 = (use_pf_idx_fp8_ || use_route1c_) ? (B + o_iq_f8) : 0ull;
    sc_.ik_new = B + o_ikn;
    sc_.iw = B + o_iw;
    sc_.iw_eff = (use_pf_idx_fp8_ || use_route1c_) ? (B + o_iw_eff) : 0ull;
    sc_.ik_f8 = (use_pf_idx_fp8_ && !will_stream_mir) ? (B + o_ik_f8) : 0ull;
    sc_.ik_kscale = (use_pf_idx_fp8_ && !will_stream_mir) ? (sc_.ik_f8 + 65536ull * kIdxDim) : 0ull;
    sc_.idx_stream_cap = stream_cap;
    sc_.idx_scores_elems = o_isc_elems;
    sc_.cand_bmax_elems = o_cbm_elems;
    sc_.idx_scores_stride = uint32_t(isc_stride_eff);
    sc_.cand_bmax_stride = uint32_t(bmax_stride_eff);
    sc_.idx_scores_stride_dp = uint32_t(max_cmp_dp_w);
    sc_.cand_bmax_stride_dp = uint32_t(max_bmax);
    sc_.idx_scores = B + o_isc;
    sc_.cand_blocks = B + o_cb;
    sc_.cand_cnt = B + o_cc;
    sc_.cand_bmax = B + o_cbm;
    sc_.topk_tmp_val = B + o_tkv;
    sc_.topk_tmp_idx = B + o_tki;
    sc_.topk_tmp_cnt = B + o_tkc;
    sc_.stream_topk_val = B + o_stkv;
    sc_.stream_cand_val = B + o_stcv;
    sc_.c_idxs = B + o_ci;
    sc_.o = B + o_o;
    sc_.o_grp = B + o_og;
    sc_.o_proj_grp = B + o_opg;
    sc_.o_proj = B + o_op;
    sc_.attn_out = B + o_ao;
    sc_.gate_logits = B + o_gl;
    sc_.idx_local = B + o_il;
    sc_.idx_glob = B + o_ig;
    sc_.top_w = B + o_tw;
    sc_.moe_grp = B + o_mgrp;
    sc_.moe_meta = B + o_mmeta;
    sc_.moe_act = B + o_ma;
    sc_.y_moe_grp = B + o_ymgrp;
    sc_.y_moe_glob = B + o_ymg;
    sc_.y_moe_part = B + o_ymp;
    sc_.y_moe_sum = B + o_yms;
    sc_.y_moe_ag = B + o_ymag;
    sc_.sh_y = B + o_shy;
    sc_.sh_act = B + o_sha;
    sc_.s_out = B + o_so;
    sc_.h_norm = B + o_hn;
    sc_.logits = B + o_lg;
    sc_.argmax_val = B + o_amv;
    sc_.argmax_idx = B + o_ami;
    sc_.argmax_max_slots = int(S);
    sc_.x_glob_fp8 = B + o_xg8;
    sc_.moe_x_exp = B + o_mxe;
    sc_.moe_y_w13 = B + o_my13;
    sc_.moe_act_exp = B + o_mae;
    sc_.moe_y_w2 = B + o_my2;
    sc_.moe_y_w2_rows = moe_rows;
    sc_.moe_exp_cnt = B + o_mec;
    sc_.moe_route_cnt = B + o_mrc;
    sc_.moe_exp_tw = B + o_metw;
    sc_.moe_tok_em = B + o_mtem;
    sc_.moe_x_scale = B + o_mxs;
    sc_.moe_exp_sx = B + o_mesx;
    sc_.moe_exp_as = B + o_meas;
    sc_.dense_x_scale = B + o_dxs;
    sc_.dense_x_scale_b = B + o_dxsb;
    sc_.sh_x_scale = B + o_shxs;
    sc_.sh_act_scale = B + o_shas;
    sc_.tok_active = B + o_tact;
    {
        static const int32_t kOnes128[128] = {
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        };
        rt_.pdma_h2d_sync(kOnes128, sc_.tok_active, sizeof(kOnes128));
    }
    sc_.main_hidden = B + o_mh;
    sc_.main_x = B + o_mx;
    sc_.draft_kv = B + o_dkv;
    sc_.markov_prev = B + o_mprev;
    sc_.markov_emb = B + o_me;
    sc_.markov_bias = B + o_mb;
    sc_.mtp_conf = B + o_mconf;
    sc_.next_pos_buf = B + o_npos;
    sc_.committed_buf = B + o_comm;
    sc_.commit_pos_buf = B + o_cpos;
    sc_.commit_next_pos_buf = B + o_cnpos;
    sc_.commit_cnt_buf = B + o_ccnt;
    for (int s = 0; s < 3; ++s) {
        sc_.comp_ckv_save[s] = B + o_ckv_sv[s];
        sc_.comp_csc_save[s] = B + o_csc_sv[s];
    }
    sc_.dfly_prev_h = B + o_df_ph;
    sc_.dfly_c_idxs = B + o_df_ci;
    sc_.dfly_tmp_cidx = B + o_df_tci;
    sc_.dfly_eh_in = B + o_df_ehi;
    sc_.dfly_eh_out = B + o_df_eho;
    sc_.dfly_draft_h = B + o_df_dh;
    sc_.dfly_hc_h = B + o_df_hch;
    sc_.dfly_hc_e = B + o_df_hce;
    sc_.dfly_hc_act = B + o_df_hca;
    sc_.dfly_hc_mlp = B + o_df_hcm;
    sc_.dfly_bg_gate = B + o_df_bgg;
    sc_.dfly_prev_tok = B + o_df_pt;
    sc_.dfly_enorm = B + o_df_en;
    sc_.dfly_h_corr = B + o_df_hc;
    // W4.9 Landmine #1 & Escape-PF: alias prefill-only per-token active masks onto dfly_h_corr (+0 B HBM!).
    // dfly_h_corr is >= 30,720 B (even at MS=1, S=6) and is NEVER touched during prefill.
    sc_.pf_tok_active_loc = sc_.dfly_h_corr;
    sc_.pf_tok_active_glob = sc_.dfly_h_corr + 8192ull;
    sc_.dfly_cand_ids = B + o_df_cid;
    sc_.dfly_out_toks = B + o_df_ot;
    sc_.draft_stoch_params = B + o_dsto_p;
    sc_.draft_stoch_out = B + o_dsto;
    sc_.sp4_kv_glob = B + o_sp4_kv;
    sc_.sp4_cmp_send = B + o_sp4_cs;
    sc_.sp4_cmp_sc_send = B + o_sp4_csc;
    sc_.sp4_idx_send = B + o_sp4_is;
    sc_.sp4_idx_sc_send = B + o_sp4_iss;
    sc_.sp4_idx_gather = paged_idx ? (B + o_sp4_ig) : 0ull;
    const bool pf_flat_w2_hilo = any_w2_hilo_any(/*is_prefill=*/true);
    const bool flat_w2_hilo_cap = (use_sram_fp8_moe_ || (use_hbm_fp8_moe_ && use_moe_fp8_143_)) && pf_flat_w2_hilo;
    sc_.moe_flat_max_rows = uint32_t(flat_w2_hilo_cap ? (moe_rows / 2ull) : moe_rows);
    sc_.moe_flat_max_rows_1p = uint32_t(std::min({moe_rows, y13_rows, flat_in_rows, meta_rows}));
    sc_.moe_flat_y13_rows = uint32_t(y13_rows);
    sc_.moe_y_w2_bytes = moe_rows * kDim * 2ull;
    sc_.u_keys = B + o_ukeys;
    sc_.u_bmask = B + o_ubmask;
    sc_.u_cnt = B + o_ucnt;
    sc_.attn_out_part = use_tp4_dense_ ? (B + o_aop) : 0ull;
    sc_.tp4_ag_part = B + o_tp4_agp;
    sc_.tp4_ag_recv = use_tp4_dense_ ? (B + o_tp4_agr) : 0ull;
    sc_.tp4_ag_val = use_tp4_dense_ ? (B + o_tp4_agv) : 0ull;
    sc_.tp4_ag_idx = use_tp4_dense_ ? (B + o_tp4_agi) : 0ull;
    sc_.tp4_mk_part = use_tp4_dense_ ? (B + o_tp4_mkp) : 0ull;
    sc_.tp4_mk_ag = use_tp4_dense_ ? (B + o_tp4_mka) : 0ull;
    sc_.tp4_logits_full = use_tp4_dense_ ? (B + o_tp4_lf) : 0ull;
    sc_.sp4_w_wqb = tp4_fsdp_sp4_enabled_ ? (B + o_sp4_wqb) : 0ull;
    sc_.sp4_w_woa = tp4_fsdp_sp4_enabled_ ? (B + o_sp4_woa) : 0ull;
    sc_.sp4_w_wob = tp4_fsdp_sp4_enabled_ ? (B + o_sp4_wob) : 0ull;
    if (tp4_fsdp_sp4_enabled_) {
        sc_.p1_cmp_bf16 = sc_.sp4_w_woa;
        sc_.p1_cmp_bf16_max_t = 128u;
    } else if (alloc_p1_dedicated) {
        sc_.p1_cmp_bf16 = B + o_p1_cmp;
        sc_.p1_cmp_bf16_max_t = p1_ded_t;
    } else {
        sc_.p1_cmp_bf16 = 0ull;
        sc_.p1_cmp_bf16_max_t = 0u;
    }
    // Pre-unpacked FP8_143 cmp_kv scratch windows.
    //   pf_cmp_kv_f8: +0 B dead union tail [align_up(u_a2) .. u_union_end), single-layer valid up to ~1M tokens.
    //   pf_cmp_kv_f8_persist: dedicated 64 MiB (<=256K, 116,508 rows) or 256 MiB (>256K, 466,033 rows, survives
    //                         Indexer+MoE -> 4 unpacks/40L!) on 8c or <=4-slot configs; +0 B dead union tail
    //                         [align_up(max(u_a2, u_b)) .. u_union_end) on tight 4c serving (max_slots >= 5).
    sc_.pf_cmp_kv_f8_cap_rows = pf_kv_f8_bytes / uint64_t(kHeadDim);
    sc_.pf_cmp_kv_f8 = (sc_.pf_cmp_kv_f8_cap_rows > 0ull) ? (B + o_pf_kv_f8) : 0ull;
    if (alloc_pf_kv_f8_ded) {
        sc_.pf_cmp_kv_f8_persist_rows = pf_kv_f8_ded.persist_rows;
        sc_.pf_cmp_kv_f8_persist = B + o_pf_kv_f8_persist_ded;
        sc_.pf_cmp_kv_f8_persist_dedicated = true;
    } else {
        sc_.pf_cmp_kv_f8_persist_rows = pf_kv_f8_persist_bytes / uint64_t(kHeadDim);
        sc_.pf_cmp_kv_f8_persist = (sc_.pf_cmp_kv_f8_persist_rows > 0ull) ? (B + o_pf_kv_f8_persist) : 0ull;
        sc_.pf_cmp_kv_f8_persist_dedicated = false;
    }
    sc_.cur_attn_sink = (cfg_.world_size == 8) ? (B + o_cur_sink) : 0ull;

    if (pf_tbo_enabled_) {
        tbo_arena_ = std::make_unique<DeviceBuffer>(dev_, tbo_off);
        syn_st_.zero(*tbo_arena_, 0, tbo_arena_->size());
        syn_st_.synchronize();
        const uint64_t TB = tbo_arena_->address();
        ag_send_f8_[0] = TB + o_tbo_ag0;
        ag_send_f8_[1] = TB + o_tbo_ag1;
        ag_send_f8_bytes_ = tbo_ag_bytes;
        sc_mb1_.h             = TB + o_tbo_h;
        sc_mb1_.pre_mix_a     = TB + o_tbo_pma;
        sc_mb1_.x_norm        = TB + o_tbo_xn;
        sc_mb1_.hc_post       = TB + o_tbo_hcp;
        sc_mb1_.hc_comb       = TB + o_tbo_hcc;
        sc_mb1_.x_ffn_f8      = TB + o_tbo_xf8;
        sc_mb1_.sh_x_scale    = TB + o_tbo_shxs;
        sc_mb1_.x_glob        = TB + o_tbo_xg;
        sc_mb1_.y_moe_glob    = TB + o_tbo_ymg;
        sc_mb1_.y_moe_sum     = TB + o_tbo_yms;
        sc_mb1_.sh_y          = TB + o_tbo_shy;
        sc_mb1_.sh_act        = TB + o_tbo_sha;
        sc_mb1_.sh_act_f8     = TB + o_tbo_saf8;
        sc_mb1_.sh_act_scale  = TB + o_tbo_shas;
        sc_mb1_.s_out         = TB + o_tbo_so;
        sc_mb1_.engram_emb_l1 = TB + o_tbo_el1;
        sc_mb1_.engram_emb_l14 = TB + o_tbo_el14;
        sc_mb1_.c_idxs         = TB + o_tbo_cidxs;
        // Fail-Closed anti-union-aliasing & MB0/MB1 disjointness audit (G2-BUG-72 / Blueprint §3.2)
        TboBoundaryLayout lay{};
        lay.union_base       = ephemeral_union_base_;
        lay.union_len        = ephemeral_union_len_;
        lay.ag_send_f8[0]    = {"ag_send_f8[0]", ag_send_f8_[0], tbo_ag_bytes};
        lay.ag_send_f8[1]    = {"ag_send_f8[1]", ag_send_f8_[1], tbo_ag_bytes};
        lay.mb0_h            = {"mb0_h", sc_.h, tbo_h_bytes};
        lay.mb1_h            = {"mb1_h", sc_mb1_.h, tbo_h_bytes};
        lay.mb0_pre_mix_a    = {"mb0_pma", sc_.pre_mix_a, tbo_pma_bytes};
        lay.mb1_pre_mix_a    = {"mb1_pma", sc_mb1_.pre_mix_a, tbo_pma_bytes};
        lay.mb0_x_norm       = {"mb0_xn", sc_.x_norm, tbo_xn_bytes};
        lay.mb1_x_norm       = {"mb1_xn", sc_mb1_.x_norm, tbo_xn_bytes};
        lay.mb0_hc_post      = {"mb0_hcp", sc_.hc_post, tbo_hcp_bytes};
        lay.mb1_hc_post      = {"mb1_hcp", sc_mb1_.hc_post, tbo_hcp_bytes};
        lay.mb0_hc_comb      = {"mb0_hcc", sc_.hc_comb, tbo_hcc_bytes};
        lay.mb1_hc_comb      = {"mb1_hcc", sc_mb1_.hc_comb, tbo_hcc_bytes};
        lay.mb0_x_ffn_f8     = {"mb0_xf8", sc_.x_ffn_f8, tbo_xf8_bytes};
        lay.mb1_x_ffn_f8     = {"mb1_xf8", sc_mb1_.x_ffn_f8, tbo_xf8_bytes};
        lay.mb0_sh_x_scale   = {"mb0_shxs", sc_.sh_x_scale, tbo_shxs_bytes};
        lay.mb1_sh_x_scale   = {"mb1_shxs", sc_mb1_.sh_x_scale, tbo_shxs_bytes};
        lay.mb0_x_glob       = {"mb0_xg", sc_.x_glob, tbo_xg_bytes};
        lay.mb1_x_glob       = {"mb1_xg", sc_mb1_.x_glob, tbo_xg_bytes};
        lay.mb0_y_moe_glob   = {"mb0_ymg", sc_.y_moe_glob, tbo_ymg_bytes};
        lay.mb1_y_moe_glob   = {"mb1_ymg", sc_mb1_.y_moe_glob, tbo_ymg_bytes};
        lay.mb0_y_moe_sum    = {"mb0_yms", sc_.y_moe_sum, tbo_yms_bytes};
        lay.mb1_y_moe_sum    = {"mb1_yms", sc_mb1_.y_moe_sum, tbo_yms_bytes};
        lay.mb0_sh_y         = {"mb0_shy", sc_.sh_y, tbo_shy_bytes};
        lay.mb1_sh_y         = {"mb1_shy", sc_mb1_.sh_y, tbo_shy_bytes};
        lay.mb0_sh_act       = {"mb0_sha", sc_.sh_act, tbo_sha_bytes};
        lay.mb1_sh_act       = {"mb1_sha", sc_mb1_.sh_act, tbo_sha_bytes};
        lay.mb0_sh_act_f8    = {"mb0_saf8", sc_.sh_act_f8, tbo_saf8_bytes};
        lay.mb1_sh_act_f8    = {"mb1_saf8", sc_mb1_.sh_act_f8, tbo_saf8_bytes};
        lay.mb0_sh_act_scale = {"mb0_shas", sc_.sh_act_scale, tbo_shas_bytes};
        lay.mb1_sh_act_scale = {"mb1_shas", sc_mb1_.sh_act_scale, tbo_shas_bytes};
        lay.mb0_s_out        = {"mb0_so", sc_.s_out, tbo_so_bytes};
        lay.mb1_s_out        = {"mb1_so", sc_mb1_.s_out, tbo_so_bytes};
        lay.mb0_c_idxs       = {"mb0_cidxs", sc_.c_idxs, tbo_cidxs_bytes};
        lay.mb1_c_idxs       = {"mb1_cidxs", sc_mb1_.c_idxs, tbo_cidxs_bytes};
        const TboBoundaryAuditResult audit = validate_tbo_boundary_layout(lay);
        if (!audit.ok) {
            throw std::logic_error(std::string("dsv41: TBO boundary layout audit failed: ") + audit.reason);
        }
        h_engram_l1_mb1_ = std::make_unique<HostBuffer>(dev_, T * 6144 * 2);
        h_engram_l14_mb1_ = std::make_unique<HostBuffer>(dev_, T * 6144 * 2);
        if (cfg_.rank == 0) {
            std::printf("[dsv41][AUDIT] init_scratch TBO arena: %.2f MiB (ag_send_f8[0/1] + sc_mb1_, union-external audit PASS)\n",
                        double(tbo_off) / double(1ull << 20));
        }
    } else {
        tbo_arena_.reset();
        sc_mb1_ = TboMbBoundaryBufs{};
        ag_send_f8_[0] = 0;
        ag_send_f8_[1] = 0;
        ag_send_f8_bytes_ = 0;
    }

    drain_c1_engram_prelaunch();
    h_engram_l1_ = std::make_unique<HostBuffer>(dev_, T * 6144 * 2);
    h_engram_l1_next_ = std::make_unique<HostBuffer>(dev_, T * 6144 * 2);
    h_engram_l14_ = std::make_unique<HostBuffer>(dev_, T * 6144 * 2);
    h_small_ = std::make_unique<HostBuffer>(dev_, uint64_t(kVocab) * 4 + 4096);
    return off + tbo_off;
}

void Dsv41Engine::drain_c1_commit() {
    if (c1_deferred_d2h_credits_ > 0u) {
        rt_.wait_host_credits(c1_deferred_d2h_credits_);
        c1_deferred_d2h_credits_ = 0u;
    }
    if (!c1_commit_pending_) return;
    rt_.drain_fence63_sync();
    c1_commit_pending_ = false;
}

void Dsv41Engine::drain_pf_lookahead() {
    if (pf_lookahead_.fut_l1.valid()) {
        pf_lookahead_.fut_l1.get();
    }
    pf_lookahead_.ready_pos = -1;
    pf_lookahead_.ready_len = 0;
    pf_lookahead_.next_chunk_pos = -1;
    pf_lookahead_.next_chunk_len = 0;
    pf_lookahead_.buf_idx = 0;
    pf_lookahead_slot_ = -1;
}

void Dsv41Engine::reset() {
    drain_c1_engram_prelaunch();
    drain_c1_commit();
    drain_pf_lookahead();
    c1_deferred_ingest_pending_ = false;
    c6_journal_.active = false;
    for (auto& ch : comp_hist_) ch.clear();
    c1_g1_hist_.clear();
    c1_g1_prev_pos_ = -1;
    c1_g1_prev3_[0] = c1_g1_prev3_[1] = c1_g1_prev3_[2] = -1;
    std::fill(slot_kv_seq_len_.begin(), slot_kv_seq_len_.end(), 0);
    host_kv_.reset(&kv_);
    kv_.reset(dev_, syn_st_, &rt_);
    idx_mirror_slot_ = kv_.index_mirror ? 0 : -1;
}

void Dsv41Engine::reset_slot(int slot) {
    if (slot == 0) drain_c1_engram_prelaunch();
    drain_c1_commit();
    drain_pf_lookahead();
    if (slot == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active && c6_journal_.slot == slot) {
        c6_journal_.active = false;
        ++c6_journal_.rounds_rolled_back;
    }
    if (slot < 0 || slot >= int(comp_hist_.size())) return;
    comp_hist_[size_t(slot)].clear();
    if (slot < int(slot_kv_seq_len_.size())) slot_kv_seq_len_[size_t(slot)] = 0;
    host_kv_.reset_slot(slot, &kv_);
    kv_.reset_slot(dev_, syn_st_, slot, &rt_);
    if (kv_.index_mirror && idx_mirror_slot_ == slot) idx_mirror_slot_ = -1;
    if (kv_trace_.kv_file_open()) {
        kv_trace_.write_slot_event(kKvTracePhaseSlotReset, slot);
    }
}

void Dsv41Engine::truncate_slot_for_resume(int slot, int start_off) {
    if (slot == 0) drain_c1_engram_prelaunch();
    drain_c1_commit();
    drain_pf_lookahead();
    if (slot < 0 || slot >= int(comp_hist_.size())) return;
    const int clamped = std::max(0, start_off);
    const int old_len = std::max(slot_kv_seq_len(slot), int(comp_hist_[size_t(slot)].size()));
    if (slot == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active && c6_journal_.slot == slot) {
        c6_journal_.active = false;
        ++c6_journal_.rounds_rolled_back;
    }
    if (kv_.index_mirror && idx_mirror_slot_ == slot) {
        idx_mirror_slot_ = -1;
    }
    // P0-8: Invalidate Route 1C sidecar pages [start_off/ratio .. old_len/ratio) so LazyPark
    // partial-prefix reuse never serves stale FP8 index keys from the previous request.
    if (use_route1c_ && r1c_pool_ && kv_.paged_idx) {
        r1c_cache_.invalidate_from_token_truncate(kv_.idx_pool.allocator(), slot, clamped, old_len);
    }
    if (host_kv_.enabled()) {
        host_kv_.truncate_slot_valid_len(slot, clamped);
    }
    if (int(comp_hist_[size_t(slot)].size()) > clamped) {
        comp_hist_[size_t(slot)].resize(size_t(clamped));
    }
    set_slot_kv_seq_len(slot, clamped);
}

bool Dsv41Engine::kv_reserve(int slot, int total_tokens) {
    if (!kv_.paged_idx) return true;
    return kv_.idx_pool.reserve(slot, total_tokens);
}

bool Dsv41Engine::ensure_idx_mapped(int slot, int exact_tokens, int lookahead) {
    if (!kv_.paged_idx || exact_tokens <= 0) return true;
    if (slot >= 0 && slot == dummy_sink_slot_ && kv_.idx_pool.has_sink_frame()) {
        return kv_.idx_pool.map_slot_to_sink_for_tokens(rt_, slot, exact_tokens);
    }
    const int la = (lookahead > 0) ? lookahead : 0;
    if (kv_.idx_pool.try_ensure_mapped_for_tokens(rt_, syn_st_, slot, exact_tokens + la)) {
        return true;
    }
    if (la > 0 && kv_.idx_pool.try_ensure_mapped_for_tokens(rt_, syn_st_, slot, exact_tokens)) {
        return true;
    }
    if (host_kv_.enabled()) {
        if (host_kv_.solo_owner_slot() >= 0) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.solo_owner_slot(), KvHbmRegion::Decode);
            if (kv_.idx_pool.try_ensure_mapped_for_tokens(rt_, syn_st_, slot, exact_tokens)) {
                return true;
            }
        }
        if (host_kv_.stage_owner_slot() >= 0 && host_kv_.stage_owner_slot() != slot) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.stage_owner_slot(), KvHbmRegion::Decode);
            if (kv_.idx_pool.try_ensure_mapped_for_tokens(rt_, syn_st_, slot, exact_tokens)) {
                return true;
            }
        }
    }
    return false;
}

void Dsv41Engine::kv_release(int slot) {
    drain_c1_commit();
    drain_pf_lookahead();
    if (slot == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active && c6_journal_.slot == slot) {
        c6_journal_.active = false;
        ++c6_journal_.rounds_rolled_back;
    }
    if (slot < 0 || slot >= kv_.max_slots) return;
    if (slot < int(comp_hist_.size())) {
        auto& ch = comp_hist_[size_t(slot)];
        ch.clear();
        if (ch.capacity() > 65536u) {
            ch.shrink_to_fit();
        }
    }
    if (slot < int(slot_kv_seq_len_.size())) {
        slot_kv_seq_len_[size_t(slot)] = 0;
    }
    if (host_kv_.enabled()) {
        host_kv_.detach_shared_blocks(slot);
        host_kv_.reset_slot(slot, &kv_);
    }
    if (kv_.paged_idx) {
        kv_.idx_pool.release(rt_, syn_st_, slot);
    }
    if (kv_.index_mirror && idx_mirror_slot_ == slot) {
        idx_mirror_slot_ = -1;
    }
}

void Dsv41Engine::kv_release_keep_reservation(int slot) {
    const int saved_res = (kv_.paged_idx && slot >= 0 && slot < kv_.max_slots)
                              ? kv_.idx_pool.allocator().reserved_pages_of(slot)
                              : 0;
    kv_release(slot);
    if (kv_.paged_idx && saved_res > 0) {
        (void)kv_.idx_pool.allocator_mut().reserve_pages(slot, saved_res);
    }
}

int Dsv41Engine::kv_release_freed_admission_pages(int slot) const noexcept {
    if (!kv_.paged_idx || slot < 0 || slot >= kv_.max_slots) return 0;
    return kv_.idx_pool.allocator().freed_admission_pages_on_release(slot);
}

void Dsv41Engine::detach_host_kv_shared_blocks(int slot) {
    if (host_kv_.enabled()) {
        host_kv_.detach_shared_blocks(slot);
    }
}

void Dsv41Engine::get_engram_prev3(int slot, int pos, int32_t out_prev3[3]) const {
    out_prev3[0] = out_prev3[1] = out_prev3[2] = -1;
    if (slot < 0 || slot >= int(comp_hist_.size()) || pos <= 0) return;
    const auto& hist = comp_hist_[size_t(slot)];
    for (int i = 0; i < 3; ++i) {
        const int p = pos - 3 + i;
        if (p >= 0 && p < int(hist.size())) out_prev3[i] = hist[size_t(p)];
    }
}

void Dsv41Engine::set_c1_g1_engram_prev(int pos, const int32_t prev3[3]) {
    c1_g1_prev_pos_ = pos;
    for (int i = 0; i < 3; ++i) c1_g1_prev3_[i] = prev3 ? prev3[i] : -1;
}

KvBudgetInfo Dsv41Engine::kv_budget() const {
    KvBudgetInfo info;
    info.paged_idx = kv_.paged_idx;
    info.stage_max_seq = kv_.stage_max_seq;
    info.host_private_bytes = host_kv_.enabled() ? host_kv_.host_private_bytes() : 0ull;
    info.host_private_budget_bytes = host_kv_.enabled() ? host_kv_.host_private_budget_bytes() : 0ull;
    if (kv_.paged_idx) {
        const auto st = kv_.idx_pool.stats();
        info.total_frames = st.total_frames;
        info.free_frames = st.free_frames;
        info.admission_free_pages = kv_.idx_pool.admission_free_pages();
        info.used_idx_frames = st.used_idx_frames;
        info.solo_frames = st.solo_frames;
        info.stage_frames = st.stage_frames;
        info.reserved_pages = st.reserved_pages;
        info.low_watermark = st.low_watermark;
        info.total_evac_moves = st.total_evac_moves;
        info.stage_borrows = st.stage_borrows;
        info.stage_borrow_denials = st.stage_borrow_denials;
        info.shared_page_refs = st.shared_page_refs;
        info.cow_shares = st.cow_shares;
        info.cow_splits = st.cow_splits;
    }
    return info;
}

void Dsv41Engine::kv_move_slot(int a, int b, bool discard_b) {
    drain_c1_commit();
    drain_pf_lookahead();
    if (a == b) return;
    if (a < 0 || a >= kv_.max_slots || b < 0 || b >= kv_.max_slots) {
        throw std::out_of_range("dsv41: kv_move_slot out of range");
    }
    if (a == 0 || b == 0) c1_deferred_ingest_pending_ = false;
    if (c6_journal_.active) {
        if (discard_b && c6_journal_.slot == b) {
            c6_journal_.active = false;
            ++c6_journal_.rounds_rolled_back;
        } else if (c6_journal_.slot == a || c6_journal_.slot == b) {
            c6_journal_.slot = (c6_journal_.slot == a) ? b : a;
        }
    }
    // Demote both slots to Decode region first so all resident compressed KV lives in fixed per-slot Decode buffers
    // and any high-end SoloRegion/PrefillStage lease is cleanly released before swapping!
    if (host_kv_.enabled()) {
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, a, KvHbmRegion::Decode);
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, b, KvHbmRegion::Decode);
    }
    // 1. Fixed per-slot SWA windows (40L) + MTP windows (3L) + compressor state (3L) + Decode cmp_kv (4L)
    //    Collected and submitted via batched synMemCopyAsyncMultiple (1 sync for discard_b, 3 syncs for full swap;
    //    replaces ~291 serialized synStreamSynchronize calls -> ~75 ms down to <1 ms!).
    std::vector<uint64_t> src_a, dst_b, sz_v;
    src_a.reserve(128);
    dst_b.reserve(128);
    sz_v.reserve(128);
    uint64_t total_copy_bytes = 0ull;
    auto push_pair = [&](uint64_t addr_a, uint64_t addr_b, uint64_t bytes) {
        if (bytes == 0ull || addr_a == addr_b) return;
        src_a.push_back(addr_a);
        dst_b.push_back(addr_b);
        sz_v.push_back(bytes);
        total_copy_bytes += bytes;
    };
    const uint64_t win_b = kv_.win_slot_bytes();
    const uint64_t win_sc_b = kv_.win_sc_slot_bytes();
    for (int l = 0; l < Dsv41KvCache::kNumLayers; ++l) {
        push_pair(kv_.win_addr(l, a), kv_.win_addr(l, b), win_b);
        if (kv_.compact_win) {
            push_pair(kv_.win_sc_addr(l, a), kv_.win_sc_addr(l, b), win_sc_b);
        }
    }
    const uint64_t mtp_b = kv_.mtp_win_slot_bytes();
    for (int m = 0; m < Dsv41KvCache::kNumMtpLayers; ++m) {
        push_pair(kv_.mtp_win_addr(m, a), kv_.mtp_win_addr(m, b), mtp_b);
    }
    const uint64_t st_b = kv_.comp_state_slot_bytes();
    for (int s = 0; s < 3; ++s) {
        push_pair(kv_.comp_kv_addr(s, a), kv_.comp_kv_addr(s, b), st_b);
        push_pair(kv_.comp_sc_addr(s, a), kv_.comp_sc_addr(s, b), st_b);
    }
    for (int s = 0; s < 4; ++s) {
        push_pair(kv_.cmp_addr(s, a), kv_.cmp_addr(s, b), kv_.cmp_slot_bytes(s));
        if (kv_.compact_cmp) {
            push_pair(kv_.cmp_sc_addr(s, a), kv_.cmp_sc_addr(s, b), kv_.cmp_sc_slot_bytes(s));
        }
        if (!kv_.paged_idx) {
            push_pair(kv_.idx_addr(s, a), kv_.idx_addr(s, b), kv_.idx_slot_bytes(s));
            if (kv_.compact_idx) {
                push_pair(kv_.idx_sc_addr(s, a), kv_.idx_sc_addr(s, b), kv_.idx_sc_slot_bytes(s));
            }
        }
    }
    if (!src_a.empty()) {
        if (discard_b) {
            // One-way handoff (dummy_slot -> empty dst_slot): 1 batched D2D ioctl + 1 sync!
            syn_st_.copy_d2d_multi(src_a.data(), dst_b.data(), sz_v.data(), src_a.size());
        } else if (total_copy_bytes <= sc_.arena->size()) {
            // Full bidirectional swap using sc_.arena as disjoint staging: 3 batched D2D ioctls!
            std::vector<uint64_t> tmp_addrs(src_a.size());
            uint64_t cur = sc_.arena->address();
            for (size_t i = 0; i < src_a.size(); ++i) {
                tmp_addrs[i] = cur;
                cur += sz_v[i];
            }
            syn_st_.copy_d2d_multi(src_a.data(), tmp_addrs.data(), sz_v.data(), src_a.size());
            syn_st_.copy_d2d_multi(dst_b.data(), src_a.data(), sz_v.data(), src_a.size());
            syn_st_.copy_d2d_multi(tmp_addrs.data(), dst_b.data(), sz_v.data(), src_a.size());
        } else {
            const uint64_t kv_base = kv_.arena->address();
            const uint64_t tmp_cap = sc_.arena->size();
            for (size_t i = 0; i < src_a.size(); ++i) {
                const uint64_t off_a = src_a[i] - kv_base;
                const uint64_t off_b = dst_b[i] - kv_base;
                uint64_t done = 0ull;
                while (done < sz_v[i]) {
                    const uint64_t chunk = std::min<uint64_t>(sz_v[i] - done, tmp_cap);
                    syn_st_.copy(*kv_.arena, off_a + done, *sc_.arena, 0ull, chunk);
                    syn_st_.copy(*kv_.arena, off_b + done, *kv_.arena, off_a + done, chunk);
                    syn_st_.copy(*sc_.arena, 0ull, *kv_.arena, off_b + done, chunk);
                    done += chunk;
                }
            }
        }
    }
    // 2. O(1) idx_pt row swap (0 HBM idx_k bytes copied!)
    if (kv_.paged_idx) {
        kv_.idx_pool.swap_slots(rt_, a, b);
    }
    // 3. O(1) HostKvOffloadStore handle swap (0 Host RAM bytes copied!)
    if (host_kv_.enabled()) {
        host_kv_.swap_slots(a, b);
    }
    // 4. Per-slot host metadata & mirror tag (ICD-1 §4 item 6: invalidate mirror on any moved slot)
    std::swap(comp_hist_[size_t(a)], comp_hist_[size_t(b)]);
    if (a < int(slot_kv_seq_len_.size()) && b < int(slot_kv_seq_len_.size())) {
        std::swap(slot_kv_seq_len_[size_t(a)], slot_kv_seq_len_[size_t(b)]);
        if (discard_b) slot_kv_seq_len_[size_t(a)] = 0;
    }
    std::swap(dfly_last_tok_[size_t(a)], dfly_last_tok_[size_t(b)]);
    if (kv_.index_mirror && (idx_mirror_slot_ == a || idx_mirror_slot_ == b)) {
        idx_mirror_slot_ = -1;
    }
}

void Dsv41Engine::ensure_idx_unpack_plan() {
    if (idx_unpack_seg_[0] || !kv_.index_mirror) return;
    const uint32_t cap_out = uint32_t(kv_.idx_mirror_cap);
    for (int bi = 0; bi < 4; ++bi) {
        idx_unpack_seg_[bi] = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor ts[5] = {
            t_idx_data_quad(kv_, 3, 0, 1u),
            t_idx_sc_quad(kv_, 3, 0, 1u),
            t2(kv_.idx_mirror(3), DType::BF16, kIdxDim, cap_out),
            t1(sc_.pos_buf, DType::I32, 1u),
            t_idx_pt(kv_, 3, sc_.pos_buf),
        };
        const int tt[5] = {kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 1, 2, -1, kv_.paged_idx ? 3 : -1};
        const uint32_t srf[4] = {0u, 4u, 0x201u, kv_.paged_idx ? 0u : kSlotFoldLegacy};
        const int st[4] = {0, 1, 2, kv_.paged_idx ? 3 : -1};
        idx_unpack_seg_[bi]->add_tpc_grid(k_.idx_unpack_f4, ts, srf, {24u, 1, 1, 1, 1},
                                          0, 24, -1, 0, -1, 0xa, tt, 0, st);
        if (rt_.device_tick_enabled()) idx_unpack_seg_[bi]->set_prof_tag("idx_unpack_s" + std::to_string(bi));
        idx_unpack_seg_[bi]->prepare();
    }
}

void Dsv41Engine::ensure_idx_unpack_f8_plan() {
    if (idx_unpack_f8_seg_ || !use_pf_idx_fp8_ || !kv_.compact_idx) return;
    idx_unpack_f8_seg_ = std::make_unique<DirectPlan>(rt_);
    DirectTpcTensor ts[6] = {
        t_idx_data_quad(kv_, 3, 0, 1u),
        t_idx_sc_quad(kv_, 3, 0, 1u),
        t2(sc_.ik_f8, DType::U8, 256u, 32768u),
        t1(sc_.ik_kscale, DType::F32, 65536u),
        t1(sc_.pos_buf, DType::I32, 1u),
        t_idx_pt(kv_, 3, sc_.pos_buf),
    };
    const int tt[6] = {kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 1, -1, -1, -1, kv_.paged_idx ? 3 : -1};
    const uint32_t srf[4] = {0u, 4u, 0x301u, kv_.paged_idx ? 0u : kSlotFoldLegacy};
    const int st[4] = {0, 1, 2, kv_.paged_idx ? 3 : -1};
    idx_unpack_f8_seg_->add_tpc_grid(k_.idx_unpack_f4_f8, ts, srf, {24u, 1, 1, 1, 1},
                                     0, 24, -1, 0, -1, 0xa, tt, 0, st);
    idx_unpack_f8_seg_->prepare();
}

void Dsv41Engine::ensure_idx_page_scatter_plan() {
    if (idx_page_scatter_pl_ || !kv_.paged_idx) return;
    idx_page_scatter_pl_ = std::make_unique<DirectPlan>(rt_);
    DirectTpcTensor ts[5] = {
        t2(sc_.sp4_idx_gather, DType::U8, 64u, 8192u),
        t2(sc_.sp4_idx_gather + uint64_t(KvGeometry::kPageDataB), DType::U8, 4u, 8192u),
        t_idx_data_commit(kv_, 3, 0, 1u),
        t_idx_sc_commit(kv_, 3, 0, 1u),
        t_idx_pt(kv_, 3, sc_.pos_buf),
    };
    const int tt[5] = {-1, -1, -1, -1, 0};
    const uint32_t srf[3] = {0u, 0u, 0u};
    const int st[3] = {0, 1, 2};
    idx_page_scatter_pl_->add_tpc_grid(k_.idx_page_scatter, ts, srf, {24u, 1, 1, 1, 1},
                                       0, 24, -1, 0, -1, 0xa, tt, 0, st);
    idx_page_scatter_pl_->prepare();
}

void Dsv41Engine::patch_idx_page_scatter(int s, int slot, int row0, int n_rows) {
    ensure_idx_page_scatter_plan();
    idx_page_scatter_pl_->patch_addr(0, kv_.idx_pool.pt_dev_addr(s));
    idx_page_scatter_pl_->patch_srf(0, uint32_t(row0));
    idx_page_scatter_pl_->patch_srf(1, uint32_t(n_rows));
    idx_page_scatter_pl_->patch_srf(2, uint32_t(slot));
}

void Dsv41Engine::patch_idx_unpack_f8_seg(int s, int slot, int row_start, int count, int ratio) {
    ensure_idx_unpack_f8_plan();
    const int cap = kv_.cmp_logical_cap(s);
    const int r0 = std::max(0, row_start) & ~3;
    const int r1 = std::min(cap, row_start + count);
    const int n = std::max(0, r1 - r0);
    if (kv_.paged_idx) {
        idx_unpack_f8_seg_->patch_addr(3, kv_.idx_pool.pt_dev_addr(s));
        idx_unpack_f8_seg_->patch_srf(3, uint32_t(slot));
    } else {
        idx_unpack_f8_seg_->patch_addr(0, kv_.idx_addr(s, slot));
        idx_unpack_f8_seg_->patch_addr(1, kv_.idx_sc_addr(s, slot));
    }
    idx_unpack_f8_seg_->patch_srf(0, uint32_t(r0 >> 2));
    idx_unpack_f8_seg_->patch_srf(1, uint32_t(n));
    idx_unpack_f8_seg_->patch_srf(2, uint32_t((ratio & 0xff) | 0x300));
}

void Dsv41Engine::ensure_pf_cand_mme_plans() {
    if (idx_cand_mme_t8_[0] || mme_d_idx_dot_t1_8192_.signal_count == 0) return;
    ensure_code_pool_headroom(1024ull << 10, -1, nullptr, -1, /*allow_pf=*/false);
    const uint64_t k_sz = align_up(16384ull * kIdxDim * 2ull);  // 4.0 MiB / ping-pong K slot
    const uint64_t d_sz = align_up(32ull * 8192ull * 4ull);     // 1.0 MiB / 8192-key half
    const uint64_t s_k0 = align_up(rt_.sram_base());
    const uint64_t s_k1 = align_up(s_k0 + k_sz);
    const uint64_t s_k[2] = {s_k0, s_k1};
    uint64_t sp = align_up(s_k1 + k_sz);
    uint64_t s_d[8][2];
    for (int t = 0; t < 8; ++t) {
        s_d[t][0] = sp;
        sp += d_sz;
        s_d[t][1] = sp;
        sp += d_sz;
    }
    const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
    const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;
    for (int slot = 0; slot < 4; ++slot) {
        idx_cand_mme_t8_[slot] = std::make_unique<DirectPlan>(rt_);
        auto& pl = *idx_cand_mme_t8_[slot];
        SobTracker sob;
        const int s_pk[2] = {sob.next_sob++, sob.next_sob++};
        const int s_md[2] = {sob.next_sob++, sob.next_sob++};
        uint32_t acc_pk[2] = {0u, 0u};
        uint32_t acc_md[2] = {0u, 0u};
        const int st_pk[3] = {-1, -1, 0};
        const int st_pk_v2[4] = {-1, -1, 0, kv_.paged_idx ? 1 : -1};
        for (int t = 0; t < 8; ++t) {
            const int b = t & 1;
            const int b_fence = (b == 0) ? 3 : 2;  // isolate ping/pong SOB monitors onto disjoint HW fences!
            const int w_pk = (t < 2) ? -1 : s_md[b];
            const uint32_t wt_pk = (t < 2) ? 0u : acc_md[b];
            const uint32_t spk[3] = {uint32_t(t), 1u, 1u /*(t_off<<8)|1*/};
            const uint32_t spk_v2[4] = {uint32_t(t), 1u, 1u /*(t_off<<8)|1*/,
                                        kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            uint32_t c_pk = 0u;
            if (kv_.compact_idx) {
                DirectTpcTensor tpk[7] = {
                    t_idx_data_quad(kv_, 3, 0, 1u),
                    t_idx_sc_quad(kv_, 3, 0, 1u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, 1024u),
                    t2(sc_.cand_cnt, DType::I32, 64u, 1024u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                const int tt_pk[7] = {kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 1,
                                      10, 11, 12, -1, kv_.paged_idx ? 14 : -1};
                c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, w_pk, wt_pk,
                                        s_pk[b], 24, tt_pk, st_pk_v2, (w_pk >= 0) ? b_fence : -1);
            } else {
                DirectTpcTensor tpk[5] = {
                    t3(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, uint32_t(kv_.max_cmp_r1), 1u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, 1024u),
                    t2(sc_.cand_cnt, DType::I32, 64u, 1024u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                };
                const int tt_pk[5] = {0, 10, 11, 12, -1};
                c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k, tpk, spk, 24u, w_pk, wt_pk,
                                        s_pk[b], 24, tt_pk, st_pk, (w_pk >= 0) ? b_fence : -1);
            }
            acc_pk[b] += c_pk;

            const uint64_t iq_t = sc_.iq + uint64_t(t) * iq_tok_bytes;
            const std::array<int, 4> pt_m = {2 + t, -1, -1, -1};
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b], s_d[t][0], 0, s_pk[b], acc_pk[b], s_md[b], pt_m, b_fence);
            // Final half of token 7 waits on s_md[0] (fence 3, strictly after t=6 already consumed s_pk[0]==96!)
            // so s_md[1] completion guarantees ALL 8 tokens finished without aliasing t=7 Half 0's s_pk[1] (fence 2)!
            const int w_h1 = (t == 7) ? s_md[0] : -1;
            const uint32_t wt_h1 = (t == 7) ? acc_md[0] : 0u;
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b] + 8192ull * kIdxDim * 2ull, s_d[t][1], 0,
                       w_h1, wt_h1, s_md[b], pt_m, (t == 7) ? 3 : -1);
            acc_md[b] += 2u * cm;
        }
        DirectTpcTensor tr[5] = {
            t3(s_d[0][0], DType::F32, 8192u, kIdxHeads, 16u),
            t2(sc_.iw, DType::F32, kIdxHeads, 1024u),
            t1(sc_.pos_buf, DType::I32, 1u),
            t2(sc_.cand_cnt, DType::I32, 64u, 1024u),
            t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, 1024u),
        };
        const int tt_r[5] = {-1, 13, 12, 11, -1};
        const uint32_t sr[5] = {0u, 0u, 1u, 1u /*(t_off<<8)|1*/, 2u /*is_pruned=2 fused 8-tok launch*/};
        const int st_r[5] = {-1, -1, -1, 0, -1};
        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u * 16u, s_md[1], acc_md[1], -1, 24, tt_r, st_r, 2);
        pl.prepare();
    }
    if (cfg_.rank == 0) {
        std::printf("[dsv41] PF cand-block MME indexer ready (4x8tok, >=%d): code_pool=%.1f MiB\n",
                    pf_cand_mme_min_pos_, double(rt_.code_pool_used_bytes()) / double(1ull << 20));
    }
}

bool Dsv41Engine::dp_mme_idx_supported(int B_local) const {
    if (B_local < 2 ||
        !resolve_dp_mme_idx_enabled(use_hbm_bf16_dense_, rt_.sram_usable(), kv_.compact_idx,
                                    use_route1c_
                                        ? (mme_d_idx_dot_f8_bf16_t1_8192_.signal_count != 0 &&
                                           k_.indexer_mme_reduce_f8_r1c != 0 && r1c_pool_ != nullptr)
                                        : (mme_d_idx_dot_t1_8192_.signal_count != 0))) {
        return false;
    }
    if (use_route1c_) {
        if (B_local == 64) return mme_d_idx_dot_f8_bf16_t2_8192_.signal_count > 0;
        if (B_local == 16 || B_local == 32) {
            return mme_d_idx_dot_f8_bf16_t6_8192_.signal_count > 0 &&
                   mme_d_idx_dot_f8_bf16_t3_8192_.signal_count > 0;
        }
        return mme_d_idx_dot_f8_bf16_t6_8192_.signal_count > 0;
    }
    if (B_local == 64) {
        return mme_d_idx_dot_t2_8192_.signal_count > 0;
    }
    if (B_local == 16 || B_local == 32) {
        return mme_d_idx_dot_t6_8192_.signal_count > 0 && mme_d_idx_dot_t3_8192_.signal_count > 0;
    }
    return mme_d_idx_dot_t6_8192_.signal_count > 0;
}

bool Dsv41Engine::dp_shared_idx_supported() const {
    return kv_.paged_idx && kv_.compact_idx &&
           mme_p_idx_dot_t16_8192_.signal_count > 0 &&
           k_.idx_gather_iq != 0 && k_.indexer_mme_reduce_shared != 0 &&
           rt_.sram_usable() >= (37ull << 20);
}

void Dsv41Engine::ensure_dp_shared_idx_plans(int keep_bi) {
    if (idx_mme_dp_sh_multi_ && idx_mme_dp_sh_reuse_) return;
    if (!dp_shared_idx_supported()) return;

    ensure_code_pool_headroom(800ull << 10, keep_bi, nullptr, 3, /*allow_pf=*/false);
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    // Phase 6 W2.1 (Topic 2A): Double-buffered 36.25 MiB SRAM layout (<= 45.5 MiB):
    //   s_k[0..1]:  2x 2.00 MiB  BF16 [128, 8192]
    //   s_d[0..1]:  2x 16.00 MiB F32  [8192, 32, 16]
    //   s_iq[0..1]: 2x 128 KiB   BF16 [128, 32, 16]
    constexpr int kSegTiles = 8;
    constexpr uint32_t kTW = 16u;
    const uint64_t k_sz  = align_up(8192ull * kIdxDim * 2ull);
    const uint64_t d_sz  = align_up(uint64_t(kTW) * kIdxHeads * 8192ull * 4ull);
    const uint64_t iq_sz = align_up(uint64_t(kTW) * kIdxHeads * kIdxDim * 2ull);
    const uint64_t s_k[2]  = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
    const uint64_t s_d[2]  = {align_up(s_k[1] + k_sz),   align_up(align_up(s_k[1] + k_sz) + d_sz)};
    const uint64_t s_iq[2] = {align_up(s_d[1] + d_sz),   align_up(align_up(s_d[1] + d_sz) + iq_sz)};
    const uint32_t dp_t_dim = uint32_t(std::max<int>(12, cap_verify_tokens(cfg_.max_slots)));
    const uint32_t dp_pos_dim = std::max<uint32_t>((cfg_.world_size == 8 && !use_tp4_dense_) ? 256u : 64u, dp_t_dim);
    const uint32_t cm = mme_p_idx_dot_t16_8192_.signal_count;
    const uint32_t red_grid = 128u * kTW;  // 2048

    // Plan A: 1..8 distinct shared pages, each with <=16 tokens (1 round/page, 3-stage double-buffered).
    // Tags: addr 8=idx_pt; srf 0..7=k_base[ti], 8..15=slot_tok[ti], 16=ratio, 17=flags,
    //       20..27=rep_slot_ratio[ti], 32+4*ti+(0..3)=tmap0..3[ti].
    {
        idx_mme_dp_sh_multi_ = std::make_unique<DirectPlan>(rt_);
        auto& pl = *idx_mme_dp_sh_multi_;
        SobTracker sob;
        int s_m_in[kSegTiles], s_m_out[kSegTiles];
        for (int ti = 0; ti < kSegTiles; ++ti) {
            s_m_in[ti] = sob.next_sob++;
            s_m_out[ti] = sob.next_sob++;
        }
        auto emit_unpack_gather = [&](int ti) {
            const int buf = ti & 1;
            pl.set_opt_id(ti);
            DirectTpcTensor tu[5] = {
                t_idx_data_quad(kv_, 3, 0, 1u),
                t_idx_sc_quad(kv_, 3, 0, 1u),
                t2(s_k[buf], DType::BF16, kIdxDim, 8192u),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttu[5] = {-1, -1, -1, kTagPosBuf, 8};
            const uint32_t su[4] = {uint32_t(ti * 8192), 0u, 1u /*k_cnt=0, ratio=1*/, 1u /*force_full_page*/};
            const int stu[4] = {ti, 8 + ti, 16, -1};
            sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s_m_in[ti], 24, ttu, stu);

            DirectTpcTensor tg[2] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, dp_t_dim),
                t3(s_iq[buf], DType::BF16, kIdxDim, kIdxHeads, kTW),
            };
            const uint32_t sg[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
            const int stg[4] = {32 + 4 * ti + 0, 32 + 4 * ti + 1, 32 + 4 * ti + 2, 32 + 4 * ti + 3};
            sob.add_tpc_into(pl, k_.idx_gather_iq, tg, sg, 64u, -1, 0u, s_m_in[ti], 24, {}, stg);
        };
        auto emit_mme = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            pl.set_opt_id(ti);
            const uint32_t wt = (ti < 2) ? 48u : 72u;
            pl.add_mme(mme_p_idx_dot_t16_8192_, s_iq[buf], s_k[buf], s_d[buf], 0,
                       s_m_in[ti], wt, s_m_out[ti], {-1, -1, -1, -1}, b_fence);
        };
        auto emit_reduce = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            DirectTpcTensor tr[5] = {
                t3(s_d[buf], DType::F32, 8192u, kIdxHeads, kTW),
                t2(sc_.iw, DType::F32, kIdxHeads, dp_t_dim),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, dp_t_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttr[5] = {-1, -1, kTagPosBuf, -1, 8};
            const uint32_t sr[7] = {
                uint32_t(ti * 8192), 1u, 0u,
                0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
            };
            const int str[7] = {ti, 20 + ti, 17, 32 + 4 * ti + 0, 32 + 4 * ti + 1, 32 + 4 * ti + 2, 32 + 4 * ti + 3};
            if (ti < kSegTiles - 2) {
                pl.set_opt_id(kSegTiles + ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ti], cm, s_m_in[ti + 2], 24, ttr, str, b_fence);
                pl.set_opt_id(2 * kSegTiles + ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
            } else {
                pl.set_opt_id(ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
            }
        };
        emit_unpack_gather(0); emit_mme(0);
        emit_unpack_gather(1); emit_mme(1);
        for (int ti = 2; ti < kSegTiles; ++ti) {
            emit_reduce(ti - 2);
            emit_unpack_gather(ti);
            emit_mme(ti);
        }
        emit_reduce(kSegTiles - 2);
        emit_reduce(kSegTiles - 1);
        pl.set_opt_id(-1);
        if (rt_.device_tick_enabled()) pl.set_prof_tag("dp_idx_sh_multi");
        pl.prepare();
    }

    // Plan B: 1 shared page unpacked ONCE into s_k[0], then 2..8 rounds (<=128 tokens)
    // of double-buffered (G_iq -> p_idx_dot_t16_8192 -> R(16)) reusing resident s_k[0]!
    // Tags: addr 8=idx_pt; srf 0=k_base, 1=slot_tok, 2=ratio, 3=rep_slot_ratio, 4=flags,
    //       32+4*ri+(0..3)=tmap0..3[ri].
    {
        idx_mme_dp_sh_reuse_ = std::make_unique<DirectPlan>(rt_);
        auto& pl = *idx_mme_dp_sh_reuse_;
        SobTracker sob;
        int s_m_in[kSegTiles], s_m_out[kSegTiles];
        for (int ri = 0; ri < kSegTiles; ++ri) {
            s_m_in[ri] = sob.next_sob++;
            s_m_out[ri] = sob.next_sob++;
        }
        // Single unconditional full-page unpack into s_k[0] (always enabled, signals s_m_in[0] +24).
        {
            pl.set_opt_id(-1);
            DirectTpcTensor tu[5] = {
                t_idx_data_quad(kv_, 3, 0, 1u),
                t_idx_sc_quad(kv_, 3, 0, 1u),
                t2(s_k[0], DType::BF16, kIdxDim, 8192u),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttu[5] = {-1, -1, -1, kTagPosBuf, 8};
            const uint32_t su[4] = {0u, 0u, 1u /*k_cnt=0, ratio=1*/, 1u /*force_full_page*/};
            const int stu[4] = {0, 1, 2, -1};
            sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s_m_in[0], 24, ttu, stu);
        }
        auto emit_gather = [&](int ri) {
            const int buf = ri & 1;
            pl.set_opt_id(ri);
            DirectTpcTensor tg[2] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, dp_t_dim),
                t3(s_iq[buf], DType::BF16, kIdxDim, kIdxHeads, kTW),
            };
            const uint32_t sg[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
            const int stg[4] = {32 + 4 * ri + 0, 32 + 4 * ri + 1, 32 + 4 * ri + 2, 32 + 4 * ri + 3};
            sob.add_tpc_into(pl, k_.idx_gather_iq, tg, sg, 64u, -1, 0u, s_m_in[ri], 24, {}, stg);
        };
        auto emit_mme = [&](int ri) {
            const int buf = ri & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            pl.set_opt_id(ri);
            // ri==0 waits 48 (U_once + G[0]); ri==1 waits 24 (G[1]; U_once already fenced by M[0] on MME FIFO);
            // ri>=2 waits 48 (R[ri-2] + G[ri]). All rounds reuse resident s_k[0]!
            const uint32_t wt = (ri == 1) ? 24u : 48u;
            pl.add_mme(mme_p_idx_dot_t16_8192_, s_iq[buf], s_k[0], s_d[buf], 0,
                       s_m_in[ri], wt, s_m_out[ri], {-1, -1, -1, -1}, b_fence);
        };
        auto emit_reduce = [&](int ri) {
            const int buf = ri & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            DirectTpcTensor tr[5] = {
                t3(s_d[buf], DType::F32, 8192u, kIdxHeads, kTW),
                t2(sc_.iw, DType::F32, kIdxHeads, dp_t_dim),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, dp_t_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttr[5] = {-1, -1, kTagPosBuf, -1, 8};
            const uint32_t sr[7] = {
                0u, 1u, 0u,
                0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
            };
            const int str[7] = {0, 3, 4, 32 + 4 * ri + 0, 32 + 4 * ri + 1, 32 + 4 * ri + 2, 32 + 4 * ri + 3};
            if (ri < kSegTiles - 2) {
                pl.set_opt_id(kSegTiles + ri);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ri], cm, s_m_in[ri + 2], 24, ttr, str, b_fence);
                pl.set_opt_id(2 * kSegTiles + ri);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ri], cm, -1, 24, ttr, str, b_fence);
            } else {
                pl.set_opt_id(ri);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_shared, tr, sr, red_grid,
                                 s_m_out[ri], cm, -1, 24, ttr, str, b_fence);
            }
        };
        emit_gather(0); emit_mme(0);
        emit_gather(1); emit_mme(1);
        for (int ri = 2; ri < kSegTiles; ++ri) {
            emit_reduce(ri - 2);
            emit_gather(ri);
            emit_mme(ri);
        }
        emit_reduce(kSegTiles - 2);
        emit_reduce(kSegTiles - 1);
        pl.set_opt_id(-1);
        if (rt_.device_tick_enabled()) pl.set_prof_tag("dp_idx_sh_reuse");
        pl.prepare();
    }

    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][CODE_POOL] dp_shared_idx_2A (multi + reuse) delta=+%.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    double(cp_after - cp_before) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}

void Dsv41Engine::ensure_dp_mme_idx_plans(int k_ver, int keep_bi) {
    const int k_idx = dp_mme_idx_k_index(k_ver);
    if (k_idx < 0 || idx_mme_dp_seg_[k_idx][0]) return;
    // K=4 reuses t6_8192 into 6-slice s_d and reduces only the first 4 slices (sc_.iq/iq_f8 >= 128 rows).
    const MmeTemplate* tmpl = use_route1c_
                                  ? ((k_idx == 0 || k_idx == 4) ? &mme_d_idx_dot_f8_bf16_t6_8192_
                                     : ((k_idx == 1) ? &mme_d_idx_dot_f8_bf16_t3_8192_
                                     : ((k_idx == 2) ? &mme_d_idx_dot_f8_bf16_t2_8192_ : &mme_d_idx_dot_f8_bf16_t1_8192_)))
                                  : ((k_idx == 0 || k_idx == 4) ? &mme_d_idx_dot_t6_8192_
                                     : ((k_idx == 1) ? &mme_d_idx_dot_t3_8192_
                                     : ((k_idx == 2) ? &mme_d_idx_dot_t2_8192_ : &mme_d_idx_dot_t1_8192_)));
    if (tmpl->signal_count == 0 || !kv_.compact_idx || rt_.sram_usable() < (45ull << 20)) return;
    if (use_route1c_ && (k_.indexer_mme_reduce_f8_r1c == 0 || !r1c_pool_)) return;

    // Keep wide 80-tile (3.03 MiB) double-buffered plans only for baseline K=6 on 8c Track B;
    // dynamic lower-K segments (K in {3,2,1,4}) use compact 16-tile (660 KiB) 2-plan ping-pong (-2.35 MiB/K!).
    const bool wide_dp_seg = (cfg_.world_size == 8) && !use_tp4_dense_ && (k_idx == 0);
    const int kFlexTiles = wide_dp_seg ? 16 : 8;
    const int kFullTiles = wide_dp_seg ? 32 : 8;
    const int kNumPlans = wide_dp_seg ? 3 : 2;
    dp_idx_seg_flex_tiles_[k_idx] = kFlexTiles;
    dp_idx_seg_full_tiles_[k_idx] = kFullTiles;

    ensure_code_pool_headroom(wide_dp_seg ? (3600ull << 10) : (672ull << 10), keep_bi, nullptr, 3, /*allow_pf=*/false,
                              /*keep_k_idx=*/k_idx);
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    // 3-Stage Ping-Pong SRAM layout (MXFP4) or 2-Stage BF16-dots SRAM layout (Route 1C, zero unpack!).
    const int k_mme = (k_ver == 4) ? 6 : k_ver;
    const uint64_t k_sz = use_route1c_ ? 0ull : align_up(8192ull * kIdxDim * 2ull);
    const uint64_t d_elem = use_route1c_ ? 2ull : 4ull;
    const uint64_t d_sz = align_up(uint64_t(k_mme) * kIdxHeads * 8192ull * d_elem);
    const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
    const uint64_t s_d_base = use_route1c_ ? align_up(rt_.sram_base()) : align_up(s_k[1] + k_sz);
    const uint64_t s_d[2] = {s_d_base, align_up(s_d_base + d_sz)};
    const uint32_t dp_t_dim = uint32_t(std::max<int>(12, cap_verify_tokens(cfg_.max_slots)));
    const uint32_t dp_pos_dim = std::max<uint32_t>((cfg_.world_size == 8 && !use_tp4_dense_) ? 256u : 64u, dp_t_dim);
    const uint32_t cm = tmpl->signal_count;
    // W7.5 Route 3B / Route 1C: reduce_f8_r1c always uses 64*TW (128 keys/item); reduce_paged uses 64*TW iff r3b_dp.
    const bool r3b_dp = use_route3b_ && (sc_.idx_scores_stride_dp > 8256u);
    const uint32_t red_grid = (use_route1c_ || r3b_dp ? 64u : 128u) * uint32_t(k_ver);

    // Patch tags:
    //   MXFP4: addr 0..31 = M[ti] A; addr 32..63 = ik_f4[ti], addr 64..95 = ik_sc[ti] (unpaged); addr 96 = idx_pt (paged);
    //   Route 1C: addr 0..31 = M[ti] A (iq_f8); addr 32..63 = r1c_f8[phys]; addr 64..95 = r1c_ksc[phys]; addr 96 = idx_pt;
    //   srf 0..31 = k_base[ti]; srf 32..63 = slot_tok[ti]=(slot_b<<16)|t_base;
    //   srf 64 = ratio_k=(K<<8)|ratio; srf 65 = ratio; srf 66 = flags.
    for (int bi = 0; bi < kNumPlans; ++bi) {
        const bool flex = (bi == 0);
        const int n_tiles = flex ? kFlexTiles : kFullTiles;
        idx_mme_dp_seg_[k_idx][bi] = std::make_unique<DirectPlan>(rt_);
        auto& pl = *idx_mme_dp_seg_[k_idx][bi];
        SobTracker sob;
        int s_m_in[32], s_m_out[32], s_r_done[32];
        for (int ti = 0; ti < n_tiles; ++ti) {
            s_m_in[ti] = sob.next_sob++;
            s_m_out[ti] = sob.next_sob++;
            s_r_done[ti] = use_route1c_ ? sob.next_sob++ : -1;
        }

        if (use_route1c_) {
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int buf = ti & 1;
                const int b_fence = (buf == 0) ? 3 : 2;
                if (flex) pl.set_opt_id(ti);
                const int wait_s = (ti < 2) ? -1 : s_r_done[ti - 2];
                const uint32_t wait_c = (ti < 2) ? 0u : 24u;
                pl.add_mme(*tmpl, sc_.iq_f8, r1c_dummy_page_, s_d[buf], 0,
                           wait_s, wait_c, s_m_out[ti], {ti, 32 + ti, -1, -1}, b_fence);
                DirectTpcTensor tr[6] = {
                    t3(s_d[buf], DType::BF16, 8192u, kIdxHeads, uint32_t(k_ver)),
                    t2(sc_.iw_eff, DType::F32, kIdxHeads, dp_t_dim),
                    t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                    t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, dp_t_dim),
                    t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                const int ttr[6] = {-1, -1, kTagPosBuf, -1, 64 + ti, kv_.paged_idx ? 96 : -1};
                const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, r3b_dp ? 0x200u : 0u};
                const int str[4] = {32 + ti, ti, 65, 66};
                if (ti < n_tiles - 2) {
                    if (flex) pl.set_opt_id(n_tiles + ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, red_grid,
                                     s_m_out[ti], cm, s_r_done[ti], 24, ttr, str, b_fence);
                    if (flex) {
                        pl.set_opt_id(2 * n_tiles + ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, red_grid,
                                         s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
                    }
                } else {
                    if (flex) pl.set_opt_id(ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, red_grid,
                                     s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
                }
            }
        } else {
        auto emit_unpack = [&](int ti) {
            const int buf = ti & 1;
            if (flex) pl.set_opt_id(ti);
            DirectTpcTensor tu[5] = {
                t_idx_data_quad(kv_, 3, 0, 1u),
                t_idx_sc_quad(kv_, 3, 0, 1u),
                t2(s_k[buf], DType::BF16, kIdxDim, 8192u),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttu[5] = {
                kv_.paged_idx ? -1 : (32 + ti),
                kv_.paged_idx ? -1 : (64 + ti),
                -1,
                kTagPosBuf,
                kv_.paged_idx ? 96 : -1,
            };
            const uint32_t su[4] = {uint32_t(ti * 8192), 0u, (uint32_t(k_ver) << 8) | 1u, 0u};
            const int stu[4] = {ti, 32 + ti, 64, -1};
            // On TPC FIFO, for ti>=2, R[ti-2] already fenced on s_m_out[ti-2] >= cm right before U[ti],
            // so M[ti-2] has strictly finished reading s_k[buf] before any TPC core starts U[ti]!
            sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s_m_in[ti], 24, ttu, stu);
        };
        auto emit_mme = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            if (flex) pl.set_opt_id(ti);
            const uint32_t wt = (ti < 2) ? 24u : 48u;
            pl.add_mme(*tmpl, sc_.iq, s_k[buf], s_d[buf], 0, s_m_in[ti], wt, s_m_out[ti], {ti, -1, -1, -1}, b_fence);
        };
        auto emit_reduce = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            DirectTpcTensor tr[5] = {
                t3(s_d[buf], DType::F32, 8192u, kIdxHeads, uint32_t(k_ver)),
                t2(sc_.iw, DType::F32, kIdxHeads, dp_t_dim),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, dp_t_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttr[5] = {-1, -1, kTagPosBuf, -1, kv_.paged_idx ? 96 : -1};
            const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, r3b_dp ? 0x200u : 0u};
            const int str[4] = {32 + ti, ti, 65, 66};
            if (ti < n_tiles - 2) {
                if (flex) pl.set_opt_id(n_tiles + ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                 s_m_out[ti], cm, s_m_in[ti + 2], 24, ttr, str, b_fence);
                if (flex) {
                    pl.set_opt_id(2 * n_tiles + ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                     s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
                }
            } else {
                if (flex) pl.set_opt_id(ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                 s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
            }
        };

        emit_unpack(0);
        emit_mme(0);
        emit_unpack(1);
        emit_mme(1);
        for (int ti = 2; ti < n_tiles; ++ti) {
            emit_reduce(ti - 2);
            emit_unpack(ti);
            emit_mme(ti);
        }
        emit_reduce(n_tiles - 2);
        emit_reduce(n_tiles - 1);
        }
        if (flex) pl.set_opt_id(-1);
        if (rt_.device_tick_enabled()) pl.set_prof_tag(use_route1c_ ? "dp_idx_seg_r1c" : "dp_idx_seg");
        pl.prepare();
    }
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][CODE_POOL] dp_mme_idx_seg%s K=%d (flex=%d, full=%d x%d) delta=+%.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    use_route1c_ ? "_r1c" : "", k_ver, kFlexTiles, kFullTiles, kNumPlans - 1,
                    double(cp_after - cp_before) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}

void Dsv41Engine::r1c_invalidate_slot_pages(int kv_owner, int slot, int row0, int row1) noexcept {
    if (!use_route1c_ || !r1c_pool_ || !kv_.paged_idx || row1 <= row0) return;
    r1c_cache_.invalidate_range(kv_.idx_pool.allocator(), kv_owner, slot, row0, row1);
}

DirectPlan* Dsv41Engine::r1c_ensure_iq_plan(int T_iq) {
    if (!use_route1c_ || k_.iq_to_f8 == 0) return nullptr;
    if (T_iq == 6) {
        if (r1c_iq_c1_pl_) return r1c_iq_c1_pl_.get();
    } else if (r1c_iq_pl_ && r1c_iq_pl_t_ == T_iq) {
        return r1c_iq_pl_.get();
    }
    // P2-4: Ensure code_pool headroom before allocating/rebuilding r1c_iq_to_f8 plan.
    ensure_code_pool_headroom(64ull << 10);
    auto pl = std::make_unique<DirectPlan>(rt_);
    const IqToF8OutDims iq_out = dsv41_iq_to_f8_out_dims(uint32_t(kIdxDim), uint32_t(kIdxHeads));
    validate_iq_to_f8_out_shape(iq_out.dim0, iq_out.dim1, uint32_t(kIdxDim), uint32_t(kIdxHeads));
    DirectTpcTensor tq[4] = {
        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, uint32_t(T_iq)),
        t2(sc_.iw, DType::F32, kIdxHeads, uint32_t(T_iq)),
        t3(sc_.iq_f8, DType::U8, iq_out.dim0, iq_out.dim1, uint32_t(T_iq)),
        t2(sc_.iw_eff, DType::F32, kIdxHeads, uint32_t(T_iq)),
    };
    pl->add_tpc_grid(k_.iq_to_f8, tq, {}, {uint32_t(T_iq), 1u, 1u, 1u, 1u}, 0u, 24u);
    if (rt_.device_tick_enabled()) pl->set_prof_tag("r1c_iq_to_f8");
    pl->prepare();
    if (T_iq == 6) {
        r1c_iq_c1_pl_ = std::move(pl);
        return r1c_iq_c1_pl_.get();
    }
    r1c_iq_pl_ = std::move(pl);
    r1c_iq_pl_t_ = T_iq;
    return r1c_iq_pl_.get();
}

void Dsv41Engine::patch_dp_mme_seg_plan(int dp_k_idx, int bi, int k_ver, int kv_owner, int ratio,
                                        uint64_t active_pos_buf, const DpIdxPageJob* jobs, int n_tiles,
                                        int layer_l) {
    auto& pl = *idx_mme_dp_seg_[dp_k_idx][bi];
    patch_plan_pos_buf(&pl, active_pos_buf);
    const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * (use_route1c_ ? 1ull : 2ull);
    if (bi == 0) {
        const int max_tiles = dp_idx_seg_flex_tiles_[dp_k_idx];
        uint64_t mask = (n_tiles >= 64) ? ~0ull : ((1ull << n_tiles) - 1ull);
        const int lim = std::min(n_tiles, max_tiles - 2);
        for (int ti = 0; ti < lim; ++ti) {
            if (ti + 2 < n_tiles) mask |= (1ull << (max_tiles + ti));
            else                  mask |= (1ull << (2 * max_tiles + ti));
        }
        pl.set_opt_mask(mask);
    }
    if (kv_.paged_idx) {
        pl.patch_addr(96, kv_.idx_pool.pt_dev_addr(kv_owner));
    }
    pl.patch_srf(64, (uint32_t(k_ver) << 8) | uint32_t(ratio));
    pl.patch_srf(65, uint32_t(ratio));
    // G2-BUG-58: Must stay paired with idx_mme_dp_seg_ build-time grid red_grid = (use_route1c_ || r3b_dp ? 64 : 128) * k_ver.
    pl.patch_srf(66, dsv41_route3b_reduce_flags(use_route3b_, use_route1c_, cfg_.route3b_l20_only,
                                                sc_.idx_scores_stride_dp, layer_l));
    for (int ti = 0; ti < n_tiles; ++ti) {
        const auto& jb = jobs[ti];
        pl.patch_addr(ti, (use_route1c_ ? sc_.iq_f8 : sc_.iq) + uint64_t(jb.t_base) * iq_tok_bytes);
        if (use_route1c_) {
            const int phys = kv_.idx_pool.phys_frame(kv_owner, jb.slot_b, int(jb.k_base >> 13));
            pl.patch_addr(32 + ti, r1c_f8_addr(phys));
            pl.patch_addr(64 + ti, r1c_ksc_addr(phys));
        } else if (!kv_.paged_idx) {
            pl.patch_addr(32 + ti, kv_.idx_addr(kv_owner, jb.slot_b));
            pl.patch_addr(64 + ti, kv_.idx_sc_addr(kv_owner, jb.slot_b));
        }
        pl.patch_srf(ti, jb.k_base);
        pl.patch_srf(32 + ti, (uint32_t(jb.slot_b & 0xffff) << 16) | uint32_t(jb.t_base & 0xffff));
    }
    if (rt_.device_tick_enabled() && layer_l >= 0) {
        pl.rebind_tick_slots((use_route1c_ ? "dp_idx_seg_r1c_L" : "dp_idx_seg_L") + std::to_string(layer_l));
    }
}

void Dsv41Engine::patch_dp_cand_mme_plan(DirectPlan& pl, int k_ver, int slot_base, uint64_t active_pos_buf,
                                         int t_off, int n_tok, int layer_l) {
    patch_plan_pos_buf(&pl, active_pos_buf);
    const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
    pl.patch_srf(0, uint32_t(t_off) << 8);
    for (int k = 0; k < n_tok; ++k) {
        const int t_cur = t_off + k;
        const int kv_b = std::min(slot_base + (t_cur / k_ver), std::max(0, kv_.max_slots - 1));
        pl.patch_addr(k, sc_.iq + uint64_t(t_cur) * iq_tok_bytes);
        pl.patch_srf(1 + k, slot_fold_const(kv_b));
    }
    if (rt_.device_tick_enabled() && layer_l >= 0) {
        pl.rebind_tick_slots("dp_idx_cand_L" + std::to_string(layer_l));
    }
}

void Dsv41Engine::r1c_run_unpack_job(int kv_owner, int slot, uint32_t k_base, int n_rows, int phys, int ratio) {
    if (!use_route1c_ || !r1c_pool_ || k_.idx_unpack_f4_f8 == 0 || phys < 0 || phys >= r1c_pool_frames_) return;
    const int n_aligned = std::min(8192, std::max(4, (n_rows + 3) & ~3));
    if (!r1c_unpack_pl_) {
        r1c_unpack_pl_ = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor tu[6] = {
            t_idx_data_quad(kv_, kv_owner, 0, 1u),
            t_idx_sc_quad(kv_, kv_owner, 0, 1u),
            t2(r1c_dummy_page_, DType::U8, 256u, 4096u),
            t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
            t1(sc_.pos_buf, DType::I32, 1u),
            t_idx_pt(kv_, kv_owner, sc_.pos_buf),
        };
        const int ttu[6] = {-1, -1, 0, 1, kTagPosBuf, 2};
        const uint32_t su[4] = {0u, 8192u, 0x301u, 0u};
        const int stu[4] = {0, 1, 2, 3};
        r1c_unpack_pl_->add_tpc_grid(k_.idx_unpack_f4_f8, tu, su, {24u, 1u, 1u, 1u, 1u},
                                     0u, 24u, -1, 0, -1, 0xa, ttu, 0, stu);
        if (rt_.device_tick_enabled()) r1c_unpack_pl_->set_prof_tag("r1c_unpack");
        r1c_unpack_pl_->prepare();
    }
    r1c_unpack_pl_->patch_addr(0, r1c_f8_addr(phys));
    r1c_unpack_pl_->patch_addr(1, r1c_ksc_addr(phys));
    r1c_unpack_pl_->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
    r1c_unpack_pl_->patch_srf(0, k_base >> 2);
    r1c_unpack_pl_->patch_srf(1, uint32_t(n_aligned));
    r1c_unpack_pl_->patch_srf(2, 0x300u | uint32_t(ratio & 0xff));
    r1c_unpack_pl_->patch_srf(3, uint32_t(slot));
    DirectPlan* p_arr[1] = {r1c_unpack_pl_.get()};
    rt_.flush_patches(p_arr);
    r1c_unpack_pl_->run();
}

DirectPlan* Dsv41Engine::r1c_prepare_unpack_c1_plan(int kv_owner, int slot, uint32_t k_base,
                                                    int n_rows, int phys, int ratio, uint64_t active_pos_buf) {
    if (!use_route1c_ || !r1c_pool_ || k_.idx_unpack_f4_f8 == 0 ||
        kv_owner < 0 || kv_owner >= 4 || phys < 0 || phys >= r1c_pool_frames_) {
        return nullptr;
    }
    const int n_aligned = std::min(8192, std::max(4, (n_rows + 3) & ~3));
    auto& pl = r1c_unpack_c1_pl_[kv_owner];
    if (!pl) {
        ensure_code_pool_headroom(64ull << 10);
        pl = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor tu[6] = {
            t_idx_data_quad(kv_, kv_owner, 0, 1u),
            t_idx_sc_quad(kv_, kv_owner, 0, 1u),
            t2(r1c_dummy_page_, DType::U8, 256u, 4096u),
            t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
            t1(sc_.pos_buf, DType::I32, 1u),
            t_idx_pt(kv_, kv_owner, sc_.pos_buf),
        };
        const int ttu[6] = {-1, -1, 0, 1, kTagPosBuf, 2};
        const uint32_t su[4] = {0u, 8192u, 0x301u, 0u};
        const int stu[4] = {0, 1, 2, 3};
        pl->add_tpc_grid(k_.idx_unpack_f4_f8, tu, su, {24u, 1u, 1u, 1u, 1u},
                         0u, 24u, -1, 0, -1, 0xa, ttu, 0, stu);
        if (rt_.device_tick_enabled()) pl->set_prof_tag("r1c_unpack_c1_o" + std::to_string(kv_owner));
        pl->prepare();
    }
    patch_plan_pos_buf(pl.get(), active_pos_buf);
    pl->patch_addr(0, r1c_f8_addr(phys));
    pl->patch_addr(1, r1c_ksc_addr(phys));
    pl->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
    pl->patch_srf(0, k_base >> 2);
    pl->patch_srf(1, uint32_t(n_aligned));
    pl->patch_srf(2, 0x300u | uint32_t(ratio & 0xff));
    pl->patch_srf(3, uint32_t(slot));
    return pl.get();
}

void Dsv41Engine::r1c_ensure_pages(int kv_owner, const int* slots, const uint32_t* k_bases,
                                   const int* p_lo_per_job, const int* clen_per_job, int n_jobs,
                                   std::vector<int>& out_tail_idx) {
    out_tail_idx.clear();
    if (!use_route1c_ || !r1c_pool_ || !kv_.paged_idx) return;
    const auto& alloc = kv_.idx_pool.allocator();
    const int ratio = (kv_owner < 3) ? 2 : 1;
    for (int i = 0; i < n_jobs; ++i) {
        const int phys = kv_.idx_pool.phys_frame(kv_owner, slots[i], int(k_bases[i] >> 13));
        if (phys < 0 || phys >= r1c_pool_frames_) continue;
        const bool hit = r1c_cache_.is_full_hit(alloc, phys);
        const bool is_immutable_full = (int(k_bases[i]) + 8192 <= p_lo_per_job[i] - 1) &&
                                       (int(k_bases[i]) + 8192 <= clen_per_job[i]);
        if (is_immutable_full) {
            if (hit) {
                ++r1c_hits_;
            } else {
                r1c_run_unpack_job(kv_owner, slots[i], k_bases[i], 8192, phys, ratio);
                r1c_cache_.mark_full_valid(alloc, phys);
                ++r1c_full_unpacks_;
            }
        } else {
            r1c_cache_.mark_invalid(phys);
            out_tail_idx.push_back(i);
        }
    }
}

void Dsv41Engine::r1c_run_c1_prepare(int kv_owner, int slot, uint32_t k_base, uint32_t n_tiles,
                                     int clen, int ratio, bool run_iq, int T_iq) {
    if (!use_route1c_ || !r1c_pool_ || !kv_.paged_idx) return;
    if (run_iq) {
        if (DirectPlan* iq_p = r1c_ensure_iq_plan(T_iq)) iq_p->run();
    }
    const auto& alloc = kv_.idx_pool.allocator();
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        const uint32_t kb = k_base + ti * 8192u;
        const int phys = kv_.idx_pool.phys_frame(kv_owner, slot, int(kb >> 13));
        if (phys < 0 || phys >= r1c_pool_frames_) continue;
        const bool hit = r1c_cache_.is_full_hit(alloc, phys);
        const int n_rows = std::min(8192, std::max(0, clen - int(kb)));
        if (n_rows <= 0) continue;
        if (n_rows == 8192 && int(kb) + 8192 <= clen - 64 && hit) {
            ++r1c_hits_;
        } else {
            r1c_run_unpack_job(kv_owner, slot, kb, n_rows, phys, ratio);
            if (n_rows == 8192 && int(kb) + 8192 <= clen - 64) {
                r1c_cache_.mark_full_valid(alloc, phys);
                ++r1c_full_unpacks_;
            } else {
                r1c_cache_.mark_invalid(phys);
                ++r1c_tail_unpacks_;
            }
        }
    }
    ++r1c_c1_calls_;
    if (r1c_c1_calls_ == 1 || r1c_c1_calls_ == 8 || r1c_c1_calls_ == 64 || (r1c_c1_calls_ % 256) == 0) {
        print_r1c_stats();
    }
}

void Dsv41Engine::print_r1c_stats() const {
    if (!use_route1c_ || cfg_.rank != 0) return;
    std::printf("[dsv41][R1C_STATS] frames=%d bytes=%.2fGiB hits=%llu full_unpacks=%llu tail_unpacks=%llu dp_calls=%llu c1_calls=%llu\n",
                r1c_pool_frames_, r1c_pool_ ? double(r1c_pool_->size()) / double(1ull << 30) : 0.0,
                static_cast<unsigned long long>(r1c_hits_),
                static_cast<unsigned long long>(r1c_full_unpacks_),
                static_cast<unsigned long long>(r1c_tail_unpacks_),
                static_cast<unsigned long long>(r1c_dp_calls_),
                static_cast<unsigned long long>(r1c_c1_calls_));
}

void Dsv41Engine::ensure_dp_cand_mme_plans(int keep_bi) {
    if (dp_idx_cand_mme_t8_[0] || mme_d_idx_dot_t1_8192_.signal_count == 0 ||
        !kv_.compact_idx || rt_.sram_usable() < (45ull << 20)) {
        return;
    }
    ensure_code_pool_headroom(528ull << 10, keep_bi, nullptr, 3, /*allow_pf=*/false);
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    const uint32_t dp_t_dim = uint32_t(std::max<int>(12, cap_verify_tokens(cfg_.max_slots)));
    const uint32_t dp_pos_dim = std::max<uint32_t>((cfg_.world_size == 8 && !use_tp4_dense_) ? 256u : 64u, dp_t_dim);
    const uint64_t k_sz = align_up(16384ull * kIdxDim * 2ull);  // 4.00 MiB / ping-pong K slot
    const uint64_t d_sz = align_up(32ull * 8192ull * 4ull);     // 1.00 MiB / 8192-key half
    const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
    const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
    const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;

    auto build_cand_plan = [&](std::unique_ptr<DirectPlan>& out, int n_tok) {
        out = std::make_unique<DirectPlan>(rt_);
        auto& pl = *out;
        SobTracker sob;
        const int s_pk[2] = {sob.next_sob++, sob.next_sob++};
        const int s_md[2] = {sob.next_sob++, sob.next_sob++};
        uint32_t acc_pk[2] = {0u, 0u};
        uint32_t acc_md[2] = {0u, 0u};
        uint64_t sp = align_up(s_k[1] + k_sz);
        uint64_t s_d[8][2]{};
        for (int t = 0; t < n_tok; ++t) {
            s_d[t][0] = sp;
            sp += d_sz;
            s_d[t][1] = sp;
            sp += d_sz;
        }
        // Per-token slot_fold tag (1 + t) supports multi-slot DP batches (K in {2,3,6}) in both paged & linear modes;
        // srf tag 0 = (t_off << 8) | 0 (is_pf=0, multi=1); addr tag t = iq_t.
        // L24/28/32/36 always share kv_owner == 3, so ik_cache/ik_sc/idx_pt are static!
        for (int t = 0; t < n_tok; ++t) {
            const int b = t & 1;
            const int b_fence = (b == 0) ? 3 : 2;
            const int w_pk = (t < 2) ? -1 : s_md[b];
            const uint32_t wt_pk = (t < 2) ? 0u : acc_md[b];
            const uint32_t spk_v2[4] = {uint32_t(t), 1u, 0u /*(t_off<<8)|0*/, slot_fold_const(0)};
            const int st_pk_v2[4] = {-1, -1, 0, 1 + t};
            DirectTpcTensor tpk[7] = {
                t_idx_data_quad(kv_, 3, 0, uint32_t(kv_.max_slots)),
                t_idx_sc_quad(kv_, 3, 0, uint32_t(kv_.max_slots)),
                t2(sc_.cand_blocks, DType::I32, 2048u, dp_t_dim),
                t2(sc_.cand_cnt, DType::I32, 64u, dp_t_dim),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int tt_pk_v2[7] = {-1, -1, -1, -1, kTagPosBuf, -1, -1};
            const uint32_t c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, w_pk, wt_pk,
                                                   s_pk[b], 24, tt_pk_v2, st_pk_v2, (w_pk >= 0) ? b_fence : -1);
            acc_pk[b] += c_pk;

            const uint64_t iq_t = sc_.iq + uint64_t(t) * iq_tok_bytes;
            const std::array<int, 4> pt_m = {t, -1, -1, -1};
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b], s_d[t][0], 0,
                       s_pk[b], acc_pk[b], s_md[b], pt_m, b_fence);
            const bool is_last = (t == n_tok - 1);
            const int w_h1 = is_last ? s_md[0] : -1;
            const uint32_t wt_h1 = is_last ? acc_md[0] : 0u;
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b] + 8192ull * kIdxDim * 2ull, s_d[t][1], 0,
                       w_h1, wt_h1, s_md[b], pt_m, is_last ? 3 : -1);
            acc_md[b] += 2u * cm;
        }
        DirectTpcTensor tr[5] = {
            t3(s_d[0][0], DType::F32, 8192u, kIdxHeads, uint32_t(2 * n_tok)),
            t2(sc_.iw, DType::F32, kIdxHeads, dp_t_dim),
            t1(sc_.pos_buf, DType::I32, dp_pos_dim),
            t2(sc_.cand_cnt, DType::I32, 64u, dp_t_dim),
            t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, dp_t_dim),
        };
        const uint32_t sr[5] = {0u, 0u, 1u, 0u /*(t_off<<8)|0*/, 2u /*is_pruned=2 fused launch*/};
        const int st_r[5] = {-1, -1, -1, 0, -1};
        const int tt_r[5] = {-1, -1, kTagPosBuf, -1, -1};
        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u * uint32_t(2 * n_tok),
                         s_md[1], acc_md[1], -1, 24, tt_r, st_r, 2);
        if (rt_.device_tick_enabled()) pl.set_prof_tag("dp_idx_cand");
        pl.prepare();
    };

    build_cand_plan(dp_idx_cand_mme_t8_[0], 8);
    build_cand_plan(dp_idx_cand_mme_t8_[1], 8);
    build_cand_plan(dp_idx_cand_mme_t4_, 4);
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][CODE_POOL] dp_cand_mme (2x8tok + 4tok) delta=+%.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    double(cp_after - cp_before) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}

void Dsv41Engine::patch_idx_unpack_seg(int s, int slot, int row_start, int count, int ratio, bool zero_base_dst,
                                       int buf, uint64_t dst_override) {
    ensure_idx_unpack_plan();
    auto& pl = *idx_unpack_seg_[buf & 3];
    const int cap = kv_.cmp_logical_cap(s);
    const int r0 = std::max(0, row_start) & ~3;
    const int r1 = std::min(cap, row_start + count);
    const int n = std::max(0, r1 - r0);
    if (kv_.paged_idx) {
        pl.patch_addr(3, kv_.idx_pool.pt_dev_addr(s));
        pl.patch_srf(3, uint32_t(slot));
    } else {
        pl.patch_addr(0, kv_.idx_addr(s, slot));
        pl.patch_addr(1, kv_.idx_sc_addr(s, slot));
    }
    pl.patch_addr(2, dst_override ? dst_override : kv_.idx_mirror(s));
    pl.patch_srf(0, uint32_t(r0 >> 2));
    pl.patch_srf(1, uint32_t(n));
    pl.patch_srf(2, uint32_t((ratio & 0xff) | 0x200 | (zero_base_dst ? 0x100 : 0)));
}

void Dsv41Engine::sync_idx_mirror_range(int s, int slot, int row_start, int count) {
    if (!kv_.index_mirror || kv_.stream_idx_mirror || s < 0 || s >= 4 || count <= 0) return;
    const int cap = kv_.cmp_logical_cap(s);
    const int r0 = std::max(0, row_start) & ~3;
    const int r1 = std::min(cap, row_start + count);
    const int n = r1 - r0;
    if (n <= 0) return;
    patch_idx_unpack_seg(s, slot, r0, n, 1, /*zero_base_dst=*/false);
    idx_unpack_seg_[0]->run();
}

void Dsv41Engine::ensure_idx_mirror(int slot, int max_r1_rows) {
    if (!kv_.index_mirror || kv_.stream_idx_mirror || idx_mirror_slot_ == slot) return;
    if (max_r1_rows == 0) {
        idx_mirror_slot_ = slot;
        return;
    }
    for (int s = 0; s < 4; ++s) {
        const int cap = kv_.cmp_logical_cap(s);
        const int want = (max_r1_rows > 0)
                             ? std::min(cap, (((s < 3) ? ((max_r1_rows + 1) / 2) : max_r1_rows) + 3) & ~3)
                             : cap;
        sync_idx_mirror_range(s, slot, 0, want);
    }
    idx_mirror_slot_ = slot;
}

bool Dsv41Engine::all_ranks_agree_and(bool local_val) const {
    if (!comm_ || !comm_->coord() || cfg_.world_size <= 1) return local_val;
    uint8_t my_v = local_val ? 1u : 0u;
    uint8_t all_v[kMaxRanks]{};
    comm_->coord()->oob_allgather(cfg_.rank, &my_v, all_v, 1u);
    for (int r = 0; r < cfg_.world_size; ++r) {
        if (all_v[r] == 0u) return false;
    }
    return true;
}


void Dsv41Engine::maybe_rebalance_ep8_dyn_replicas(int B_local, int TG_ver) {
    // Hard C<=8 (B_local<=1, TG<=48) freeze: NEVER swap or mutate LUT at low concurrency!
    if (!ep8_dyn_rep_active_ || B_local <= 1 || TG_ver <= 48 || !comm_ || !comm_->coord()) return;
    const int my_r = cfg_.rank;
    ShmCoord& coord = *comm_->coord();
    auto sample_synced_now_ns = [&]() -> uint64_t {
        const uint64_t local_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        return sync_eplb_clock_ns(local_ns, eplb_last_synced_ns_,
                                  [&](uint64_t loc, std::array<uint64_t, 8>& all_ns) {
                                      coord.oob_allgather(my_r, &loc, all_ns.data(), sizeof(uint64_t));
                                  });
    };
    const uint64_t w13_exp_bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
    const uint64_t w2_exp_bytes  = uint64_t(kDim) * uint64_t(kInterDim);
    const uint64_t F_loc = uint64_t(moe_inter_dim());
    const uint64_t w13_pc_code_bytes  = uint64_t(2u * F_loc);
    const uint64_t w13_pc_scale_bytes = uint64_t(2u * F_loc) * 2ull;
    const uint64_t w2_pc_code_bytes   = uint64_t(kDim);
    const uint64_t w2_pc_scale_bytes  = uint64_t(kDim) * 2ull;
    const uint32_t ops_per_copy = use_moe_fp8_143_ ? 6u : 2u;
    const int R = ep8_dyn_rep_slots_;
    const EplbPartition part = eplb_ctrl_.partition();
    // P0-2: Unify physical A+S isolation across BOTH STW and Trickle whenever R >= 2 (S > 0).
    const bool enforce_as = eplb_can_enforce_as_staging(part);
    const bool use_trickle = eplb_trickle_enabled();

    auto build_rank_p2p_ops = [&](const std::vector<EplbCopyOp>& chunk) -> std::vector<EpCommunicator::P2pOp> {
        std::vector<EpCommunicator::P2pOp> ops;
        ops.reserve(64);
        for (const auto& c : chunk) {
            if (my_r == c.src_r) {
                ops.push_back({true, c.dst_r, fp8_w13_addr_[c.l] + uint64_t(c.src_le) * w13_exp_bytes, w13_exp_bytes});
                ops.push_back({true, c.dst_r, fp8_w2_addr_[c.l]  + uint64_t(c.src_le) * w2_exp_bytes,  w2_exp_bytes});
                if (use_moe_fp8_143_) {
                    ops.push_back({true, c.dst_r, w13_c_code_addr_[c.l]  + uint64_t(c.src_le) * w13_pc_code_bytes,  w13_pc_code_bytes});
                    ops.push_back({true, c.dst_r, w13_c_scale_addr_[c.l] + uint64_t(c.src_le) * w13_pc_scale_bytes, w13_pc_scale_bytes});
                    ops.push_back({true, c.dst_r, w2_c_code_addr_[c.l]   + uint64_t(c.src_le) * w2_pc_code_bytes,   w2_pc_code_bytes});
                    ops.push_back({true, c.dst_r, w2_c_scale_addr_[c.l]  + uint64_t(c.src_le) * w2_pc_scale_bytes,  w2_pc_scale_bytes});
                }
            }
            if (my_r == c.dst_r) {
                ops.push_back({false, c.src_r, fp8_w13_addr_[c.l] + uint64_t(c.dst_le) * w13_exp_bytes, w13_exp_bytes});
                ops.push_back({false, c.src_r, fp8_w2_addr_[c.l]  + uint64_t(c.dst_le) * w2_exp_bytes,  w2_exp_bytes});
                if (use_moe_fp8_143_) {
                    ops.push_back({false, c.src_r, w13_c_code_addr_[c.l]  + uint64_t(c.dst_le) * w13_pc_code_bytes,  w13_pc_code_bytes});
                    ops.push_back({false, c.src_r, w13_c_scale_addr_[c.l] + uint64_t(c.dst_le) * w13_pc_scale_bytes, w13_pc_scale_bytes});
                    ops.push_back({false, c.src_r, w2_c_code_addr_[c.l]   + uint64_t(c.dst_le) * w2_pc_code_bytes,   w2_pc_code_bytes});
                    ops.push_back({false, c.src_r, w2_c_scale_addr_[c.l]  + uint64_t(c.dst_le) * w2_pc_scale_bytes,  w2_pc_scale_bytes});
                }
            }
        }
        return ops;
    };

    auto clear_win_counts = [&]() {
        for (auto& row : ep8_dyn_win_cnt_) row.fill(0u);
        ep8_dyn_rep_steps_ = 0;
    };

    // P0-2: Snapshot prev routing shadow tables before committing staged routing;
    // P1-2: Zero ep8_dyn_win_cnt_ after flip so stale pre-flip counts never pollute next window.
    auto commit_staged_eplb = [&]() {
        ep8_dyn_lut_prev_ = ep8_dyn_lut_host_;
        ep8_dyn_owner_prev_ = ep8_dyn_owner_;
        ep8_dyn_split_peer_prev_ = ep8_dyn_split_peer_;
        ep8_dyn_has_prev_snapshot_ = enforce_as;
        ep8_dyn_lut_host_ = ep8_dyn_lut_staging_;
        ep8_dyn_owner_ = ep8_dyn_owner_staging_;
        ep8_dyn_split_peer_ = ep8_dyn_split_peer_staging_;
        ep8_dyn_slot_ge_ = ep8_dyn_slot_ge_staging_;
        clear_win_counts();
    };

    // P0-2: Restore routing shadow tables on post-flip rollback WITHOUT rewinding ep8_dyn_slot_ge_,
    // which must remain strictly faithful to what currently resides in physical HBM slots!
    auto restore_prev_routing_eplb = [&]() {
        if (!ep8_dyn_has_prev_snapshot_) return;
        ep8_dyn_lut_host_ = ep8_dyn_lut_prev_;
        ep8_dyn_owner_ = ep8_dyn_owner_prev_;
        ep8_dyn_split_peer_ = ep8_dyn_split_peer_prev_;
        ep8_dyn_has_prev_snapshot_ = false;
    };

    // E7b Mode S1: step-boundary micro-drip P2P (1..2 layers/step), opt-in via --eplb-trickle 1.
    // Synchronizes Rank-0 clock & barriers unconditionally across all 8 ranks, with bilateral send/recv <= 32.
    if (eplb_trickle_active_) {
        const uint64_t synced_now_ns = sample_synced_now_ns();
        EplbTrickleSlice sl{};
        std::vector<int> batch_l;
        if (eplb_ctrl_.next_trickle_slice(sl, batch_l)) {
            std::vector<EplbCopyOp> slice_copies;
            slice_copies.reserve(64);
            for (int l_id : batch_l) {
                for (const auto& c : eplb_pending_copies_) {
                    if (c.l == l_id) slice_copies.push_back(c);
                }
            }
            const bool all_ok = execute_eplb_trickle_chunks_tracked(
                slice_copies, ops_per_copy, kEplbMaxP2pOpsPerRank,
                [&]() { comm_->synchronize(); },
                [&](const std::vector<EplbCopyOp>& chunk) { comm_->send_recv_batch(build_rank_p2p_ops(chunk)); },
                [&]() { coord.barrier(); },
                [&](bool ok) { return all_ranks_agree_and(ok); },
                [&](const std::vector<EplbCopyOp>& chunk, bool ok) {
                    apply_eplb_chunk_slot_ge_update(ep8_dyn_slot_ge_, chunk, ok);
                });
            eplb_ctrl_.finish_trickle_slice(sl.layer_count, all_ok, synced_now_ns);
            eplb_layer_copy_cursor_ += size_t(sl.layer_count);
            if (!all_ok) {
                eplb_trickle_active_ = false;
                eplb_dirty_layers_.clear();
                eplb_pending_copies_.clear();
                ep8_dyn_lut_staging_.clear();
                eplb_layer_copy_cursor_ = 0;
                clear_win_counts();
                if (my_r == 0) {
                    std::printf("[dsv41][EP8_EPLB_ROLLBACK] reason=P2pError mode=trickle buf=%d (active untouched)\n",
                                eplb_ctrl_.active_buf());
                    std::fflush(stdout);
                }
                return;
            }
        }
        if (eplb_ctrl_.state() == EplbBufState::ReadyToFlip) {
            const int stg = eplb_ctrl_.staging_buf();
            if (ep4_eplb_lut_buf_[stg] && ep8_dyn_lut_staging_.size() == ep8_dyn_lut_host_.size()) {
                rt_.pdma_h2d_sync(ep8_dyn_lut_staging_.data(), ep4_eplb_lut_buf_[stg]->address(),
                                  uint32_t(ep8_dyn_lut_staging_.size() * 4ull));
                eplb_ctrl_.flip_if_ready(synced_now_ns, /*allow_guard_rollback=*/enforce_as);
                commit_staged_eplb();
                if (my_r == 0) {
                    std::printf("[dsv41][EP8_EPLB_FLIP] epoch=%llu active_buf=%d layers=%zu copies=%zu\n",
                                static_cast<unsigned long long>(eplb_ctrl_.epoch()),
                                eplb_ctrl_.active_buf(),
                                eplb_dirty_layers_.size(),
                                eplb_pending_copies_.size());
                    std::fflush(stdout);
                }
            }
            eplb_trickle_active_ = false;
            eplb_dirty_layers_.clear();
            eplb_pending_copies_.clear();
            eplb_layer_copy_cursor_ = 0;
        }
        return;
    }

    ++ep8_dyn_rep_steps_;
    const int target_win = (ep8_dyn_rep_rebalances_ == 0) ? 4 : 32;
    if (ep8_dyn_rep_steps_ < target_win) return;

    const double t0 = now_ms();
    const int max_rep = enforce_as ? part.active_replicas : R;
    const int e_loc = 48 + R;
    auto& board = coord.board();
    auto* dyn_moe_cnt = reinterpret_cast<uint32_t (*)[40][64]>(board.model_scratch);
    for (int l = 0; l < 40; ++l) {
        for (int le = 0; le < e_loc; ++le) {
            dyn_moe_cnt[my_r][l][le] = ep8_dyn_win_cnt_[size_t(l)][size_t(le)];
            ep8_dyn_win_cnt_[size_t(l)][size_t(le)] = 0u;
        }
    }
    const int n_steps = ep8_dyn_rep_steps_;
    ep8_dyn_rep_steps_ = 0;
    coord.barrier();
    // P0-1: Broadcast authoritative Rank-0 timestamp across all 8 ranks right after barrier.
    const uint64_t synced_now_ns = sample_synced_now_ns();

    // Gaudi2 FP8_152 Active-Only DynMoE Poisson expected cost model (us/expert/step):
    //   P(active) = 1 - exp(-lambda) * 16.5 us weight-load + 0.22 us/tok compute/tier slope.
    // Smooth, monotonic, and naturally prioritizes persistent high-lambda experts over 1-hit noise!
    auto mme_cost = [](float c) -> float {
        if (c < 0.02f) return 0.0f;
        const float p_act = 1.0f - std::exp(-c);
        return p_act * 16.5f + 0.22f * c;
    };

    // Pass 1: Update EMA and measure exact skew under CURRENT active routing on all 40 layers,
    // then run post-flip guard/rollback BEFORE planning the next epoch so rollback immediately
    // restores routing shadow tables before any staging snapshot is taken!
    double sum_old_max = 0.0, sum_old_mean = 0.0;
    std::array<float, 40> layer_old_max{};
    for (int l = 0; l < 40; ++l) {
        std::array<float, 384> step_cnt{};
        for (int r = 0; r < 8; ++r) {
            for (int le = 0; le < e_loc; ++le) {
                const int ge = int(ep8_dyn_slot_ge_[size_t(r)][size_t(l)][size_t(le)]);
                const uint32_t c = dyn_moe_cnt[r][l][le];
                if (ge >= 0 && ge < 384 && c > 0u) {
                    step_cnt[size_t(ge)] += float(c) / float(n_steps);
                }
            }
        }
        auto& ema = ep8_dyn_ema_[size_t(l)];
        for (int ge = 0; ge < 384; ++ge) {
            ema[size_t(ge)] = (ep8_dyn_rep_rebalances_ == 0)
                                  ? step_cnt[size_t(ge)]
                                  : (0.4f * ema[size_t(ge)] + 0.6f * step_cnt[size_t(ge)]);
        }
        std::array<float, 8> load{};
        const auto& cur_owner = ep8_dyn_owner_[size_t(l)];
        const auto& cur_peer = ep8_dyn_split_peer_[size_t(l)];
        for (int ge = 0; ge < 384; ++ge) {
            const float c = ema[size_t(ge)];
            if (c < 0.02f) continue;
            const int o = int(cur_owner[size_t(ge)]);
            const int p = int(cur_peer[size_t(ge)]);
            if (p >= 0 && c > 28.0f) {
                const float hc = mme_cost(c * 0.5f);
                load[size_t(o)] += hc;
                load[size_t(p)] += hc;
            } else {
                load[size_t(o)] += mme_cost(c);
            }
        }
        float old_max = 0.0f, old_sum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            if (load[size_t(r)] > old_max) old_max = load[size_t(r)];
            old_sum += load[size_t(r)];
        }
        layer_old_max[size_t(l)] = old_max;
        sum_old_max += old_max;
        sum_old_mean += old_sum / 8.0;
    }

    const double old_sk = (sum_old_mean > 1.0) ? (sum_old_max / sum_old_mean) : 1.0;
    if (eplb_ctrl_.observe_post_flip(synced_now_ns, old_sk)) {
        restore_prev_routing_eplb();
        if (my_r == 0) {
            std::printf("[dsv41][EP8_EPLB_ROLLBACK] reason=%d buf=%d meas_sk=%.3f (shadow restored, physical slot_ge preserved)\n",
                        int(eplb_ctrl_.last_rollback_reason()), eplb_ctrl_.active_buf(), old_sk);
            std::fflush(stdout);
        }
    }

    // P0-1 Fail-Closed consensus: verify all 8 ranks agree on rebalance eligibility before planning/P2P.
    const bool local_can_begin = eplb_ctrl_.can_begin_rebalance(synced_now_ns);
    if (!all_ranks_agree_and(local_can_begin)) {
        ++ep8_dyn_rep_rebalances_;
        return;
    }

    const int max_p2p_experts = (ep8_dyn_rep_rebalances_ == 0) ? 640 : 48;
    int total_p2p_experts = 0;
    int layers_updated = 0;
    double sum_new_max = 0.0;
    std::vector<EplbCopyOp> all_copies;
    std::vector<int> dirty_layers;
    all_copies.reserve(128);
    dirty_layers.reserve(40);
    ep8_dyn_owner_staging_ = ep8_dyn_owner_;
    ep8_dyn_split_peer_staging_ = ep8_dyn_split_peer_;
    ep8_dyn_slot_ge_staging_ = ep8_dyn_slot_ge_;
    ep8_dyn_lut_staging_ = ep8_dyn_lut_host_;
    bool lut_dirty = false;

    for (int l = 0; l < 40; ++l) {
        const auto& ema = ep8_dyn_ema_[size_t(l)];

        auto is_resident = [&](int r, int ge) -> bool {
            if (ge / 48 == r) return true;
            for (int le = 48; le < e_loc; ++le) {
                if (int(ep8_dyn_slot_ge_[size_t(r)][size_t(l)][size_t(le)]) == ge) return true;
            }
            return false;
        };

        // Start from current active assignment; return dormant redirected experts home to free replica slots.
        std::array<int8_t, 384> owner = ep8_dyn_owner_[size_t(l)];
        std::array<int8_t, 384> peer  = ep8_dyn_split_peer_[size_t(l)];
        std::array<float, 8> load{};
        std::array<int, 8> rep_used{};
        for (int ge = 0; ge < 384; ++ge) {
            const float c = ema[size_t(ge)];
            if (c < 0.02f) {
                owner[size_t(ge)] = int8_t(ge / 48);
                peer[size_t(ge)] = -1;
                continue;
            }
            const int o = int(owner[size_t(ge)]);
            const int p = int(peer[size_t(ge)]);
            if (p >= 0 && c <= 28.0f) {
                // No longer super-hot: unsplit to save duplicate HBM weight read!
                peer[size_t(ge)] = -1;
                load[size_t(o)] += mme_cost(c);
                if (o != ge / 48) ++rep_used[size_t(o)];
            } else if (p >= 0) {
                const float hc = mme_cost(c * 0.5f);
                load[size_t(o)] += hc;
                load[size_t(p)] += hc;
                if (o != ge / 48) ++rep_used[size_t(o)];
                if (p != ge / 48) ++rep_used[size_t(p)];
            } else {
                load[size_t(o)] += mme_cost(c);
                if (o != ge / 48) ++rep_used[size_t(o)];
            }
        }

        const float old_max = layer_old_max[size_t(l)];

        // Pass A: Super-hot n_rep=2 split (ONLY when ema > 48 tokens/step -> avoids t64/t128 MME stall without inflating mean!)
        for (int ge = 0; ge < 384; ++ge) {
            const float c = ema[size_t(ge)];
            if (c <= 48.0f || peer[size_t(ge)] >= 0) continue;
            const int o = int(owner[size_t(ge)]);
            const float full_w = mme_cost(c);
            const float half_w = mme_cost(c * 0.5f);
            int best_p = -1;
            float best_pair = std::max(load[size_t(o)], 0.0f);
            for (int r = 0; r < 8; ++r) {
                if (r == o) continue;
                if (r != ge / 48 && rep_used[size_t(r)] >= max_rep) continue;
                const float n_pair = std::max(load[size_t(o)] - full_w + half_w, load[size_t(r)] + half_w);
                if (n_pair + 2.0f < best_pair) {
                    best_pair = n_pair;
                    best_p = r;
                }
            }
            if (best_p >= 0) {
                peer[size_t(ge)] = int8_t(best_p);
                load[size_t(o)] += (half_w - full_w);
                load[size_t(best_p)] += half_w;
                if (best_p != ge / 48) ++rep_used[size_t(best_p)];
            }
        }

        // Pass B: Iterative Min-Max 1-hop + 2-hop Augmenting-Path n_rep=1 zero-duplication redirect!
        for (int iter = 0; iter < 64; ++iter) {
            int r_max = 0;
            for (int r = 1; r < 8; ++r) {
                if (load[size_t(r)] > load[size_t(r_max)]) r_max = r;
            }
            const float L_max = load[size_t(r_max)];
            int best_ge1 = -1, best_dst1 = -1;
            float best_gain = 1.5f;  // minimum 1.5 us improvement to prevent thrashing

            // 1-hop move: ge on r_max -> r_dst (only redirect persistent experts ema >= 1.0 into foreign slots!)
            for (int ge = 0; ge < 384; ++ge) {
                if (int(owner[size_t(ge)]) != r_max || peer[size_t(ge)] >= 0) continue;
                const float c = ema[size_t(ge)];
                const float w = mme_cost(c);
                if (w <= 0.0f) continue;
                const int hr = ge / 48;
                for (int rd = 0; rd < 8; ++rd) {
                    if (rd == r_max) continue;
                    if (rd != hr && (rep_used[size_t(rd)] >= max_rep || c < 1.0f)) continue;
                    const float new_pair = std::max(L_max - w, load[size_t(rd)] + w);
                    const float gain = (L_max - new_pair) + (is_resident(rd, ge) ? 0.25f : 0.0f);
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_ge1 = ge;
                        best_dst1 = rd;
                    }
                }
            }
            if (best_ge1 >= 0) {
                const float w = mme_cost(ema[size_t(best_ge1)]);
                const int hr = best_ge1 / 48;
                if (r_max != hr) --rep_used[size_t(r_max)];
                if (best_dst1 != hr) ++rep_used[size_t(best_dst1)];
                owner[size_t(best_ge1)] = int8_t(best_dst1);
                load[size_t(r_max)] -= w;
                load[size_t(best_dst1)] += w;
                continue;
            }

            // 2-hop augmenting path: r_max --(ge1)--> r_mid (full) --(ge2)--> r_cool (has room or home)
            int aug_ge1 = -1, aug_mid = -1, aug_ge2 = -1, aug_cool = -1;
            float aug_gain = 1.5f;
            for (int r_mid = 0; r_mid < 8; ++r_mid) {
                if (r_mid == r_max || rep_used[size_t(r_mid)] < max_rep) continue;
                for (int ge2 = 0; ge2 < 384; ++ge2) {
                    if (int(owner[size_t(ge2)]) != r_mid || peer[size_t(ge2)] >= 0 || ge2 / 48 == r_mid) continue;
                    const float w2 = mme_cost(ema[size_t(ge2)]);
                    if (w2 <= 0.0f) continue;
                    const int hr2 = ge2 / 48;
                    for (int r_cool = 0; r_cool < 8; ++r_cool) {
                        if (r_cool == r_mid || r_cool == r_max) continue;
                        if (r_cool != hr2 && rep_used[size_t(r_cool)] >= max_rep) continue;
                        const float n_cool = load[size_t(r_cool)] + w2;
                        if (n_cool >= L_max - aug_gain) continue;
                        for (int ge1 = 0; ge1 < 384; ++ge1) {
                            if (int(owner[size_t(ge1)]) != r_max || peer[size_t(ge1)] >= 0) continue;
                            const float w1 = mme_cost(ema[size_t(ge1)]);
                            if (w1 <= 0.0f) continue;
                            const float n_max = L_max - w1;
                            const float n_mid = load[size_t(r_mid)] - w2 + w1;
                            const float worst = std::max({n_max, n_mid, n_cool});
                            const float g = L_max - worst;
                            if (g > aug_gain) {
                                aug_gain = g;
                                aug_ge1 = ge1;
                                aug_mid = r_mid;
                                aug_ge2 = ge2;
                                aug_cool = r_cool;
                            }
                        }
                    }
                }
            }
            if (aug_ge1 >= 0) {
                const float w1 = mme_cost(ema[size_t(aug_ge1)]);
                const float w2 = mme_cost(ema[size_t(aug_ge2)]);
                if (r_max != aug_ge1 / 48) --rep_used[size_t(r_max)];
                // aug_mid loses foreign aug_ge2 (-1 rep) and gains aug_ge1 (+1 if foreign)
                --rep_used[size_t(aug_mid)];
                if (aug_mid != aug_ge1 / 48) ++rep_used[size_t(aug_mid)];
                if (aug_cool != aug_ge2 / 48) ++rep_used[size_t(aug_cool)];
                owner[size_t(aug_ge1)] = int8_t(aug_mid);
                owner[size_t(aug_ge2)] = int8_t(aug_cool);
                load[size_t(r_max)] -= w1;
                load[size_t(aug_mid)] += (w1 - w2);
                load[size_t(aug_cool)] += w2;
            } else {
                break;
            }
        }

        float new_max = 0.0f;
        for (int r = 0; r < 8; ++r) {
            if (load[size_t(r)] > new_max) new_max = load[size_t(r)];
        }
        const bool worth_it = (old_max > 1.0f) && (new_max < old_max * 0.96f);
        if (!worth_it) {
            sum_new_max += old_max;
            continue;
        }

        // Compute required foreign experts per rank and minimal P2P diff via single SSOT planner.
        // P0-2: Enforces EplbPartition (A active, S staging) for BOTH STW and Trickle whenever S > 0
        // so destination slots NEVER collide with slots currently routed by active_buf!
        std::array<std::array<int16_t, 64>, 8> layer_cur_slot_ge{};
        for (int r = 0; r < 8; ++r) layer_cur_slot_ge[size_t(r)] = ep8_dyn_slot_ge_[size_t(r)][size_t(l)];
        const EplbLayerPlanResult plan = plan_eplb_layer_copies(
            l, R, part, enforce_as,
            ep8_dyn_owner_[size_t(l)], ep8_dyn_split_peer_[size_t(l)],
            owner, peer, layer_cur_slot_ge);
        if (!plan.ok || (total_p2p_experts + int(plan.copies.size()) > max_p2p_experts && layers_updated > 0)) {
            sum_new_max += old_max;
            continue;
        }

        // Stage layer plan identically on all 8 ranks (active shadow commits ONLY on flip!).
        total_p2p_experts += int(plan.copies.size());
        ++layers_updated;
        sum_new_max += new_max;
        ep8_dyn_owner_staging_[size_t(l)] = owner;
        ep8_dyn_split_peer_staging_[size_t(l)] = peer;
        for (int r = 0; r < 8; ++r) ep8_dyn_slot_ge_staging_[size_t(r)][size_t(l)] = plan.next_slot_ge[size_t(r)];
        for (const auto& cj : plan.copies) {
            all_copies.push_back(cj);
        }
        dirty_layers.push_back(l);
        // Rebuild rank-local staging LUT for layer l (active_buf remains untouched until flip!)
        for (int ge = 0; ge < 384; ++ge) {
            const int o = int(owner[size_t(ge)]);
            const int p = int(peer[size_t(ge)]);
            int32_t entry = -1;
            if (p < 0) {
                if (o == my_r) {
                    int le = -1;
                    if (ge / 48 == my_r) le = ge % 48;
                    else {
                        for (int s = 0; s < R; ++s) {
                            if (int(plan.next_slot_ge[size_t(my_r)][size_t(48 + s)]) == ge) { le = 48 + s; break; }
                        }
                    }
                    if (le >= 0) entry = (le & 0xff);  // n_rep=1, ord=0
                }
            } else {
                const int r0 = std::min(o, p);
                const int r1 = std::max(o, p);
                if (my_r == r0 || my_r == r1) {
                    int le = -1;
                    if (ge / 48 == my_r) le = ge % 48;
                    else {
                        for (int s = 0; s < R; ++s) {
                            if (int(plan.next_slot_ge[size_t(my_r)][size_t(48 + s)]) == ge) { le = 48 + s; break; }
                        }
                    }
                    const int ord = (my_r == r0) ? 0 : 1;
                    if (le >= 0) entry = (le & 0xff) | (1 << 8) | (ord << 12);  // n_rep=2
                }
            }
            ep8_dyn_lut_staging_[size_t(l) * kNumExperts + size_t(ge)] = entry;
        }
        lut_dirty = true;
    }

    const double new_sk = (sum_old_mean > 1.0) ? (sum_new_max / sum_old_mean) : 1.0;
    const bool want_rebal = lut_dirty && (new_sk <= old_sk * 1.05);
    const bool agreed_rebal = all_ranks_agree_and(want_rebal);
    if (lut_dirty && new_sk > old_sk * 1.05) {
        if (my_r == 0) {
            std::printf("[dsv41][EP8_EPLB_SKIP] predicted skew regress %.3fx->%.3fx\n", old_sk, new_sk);
            std::fflush(stdout);
        }
    } else if (agreed_rebal) {
        if (all_copies.empty()) {
            const int stg = eplb_ctrl_.staging_buf();
            if (ep4_eplb_lut_buf_[stg]) {
                eplb_ctrl_.begin_rebalance(dirty_layers, synced_now_ns, old_sk);
                EplbTrickleSlice sl{};
                std::vector<int> bl;
                while (eplb_ctrl_.next_trickle_slice(sl, bl)) {
                    eplb_ctrl_.finish_trickle_slice(sl.layer_count, true, synced_now_ns);
                }
                rt_.pdma_h2d_sync(ep8_dyn_lut_staging_.data(), ep4_eplb_lut_buf_[stg]->address(),
                                  uint32_t(ep8_dyn_lut_staging_.size() * 4ull));
                eplb_ctrl_.flip_if_ready(synced_now_ns, /*allow_guard_rollback=*/enforce_as);
                commit_staged_eplb();
            }
        } else if (!use_trickle) {
            // Default STW path (--eplb-trickle 0): synchronous chunked P2P (bilateral send/recv <= 32)
            // with A+S staging isolation (R >= 2) and unconditional barrier before atomic LUT flip.
            const bool stw_ok = execute_eplb_trickle_chunks_tracked(
                all_copies, ops_per_copy, kEplbMaxP2pOpsPerRank,
                [&]() { comm_->synchronize(); },
                [&](const std::vector<EplbCopyOp>& chunk) { comm_->send_recv_batch(build_rank_p2p_ops(chunk)); },
                [&]() { coord.barrier(); },
                [&](bool ok) { return all_ranks_agree_and(ok); },
                [&](const std::vector<EplbCopyOp>& chunk, bool ok) {
                    apply_eplb_chunk_slot_ge_update(ep8_dyn_slot_ge_, chunk, ok);
                });
            if (stw_ok) {
                const int stg = eplb_ctrl_.staging_buf();
                if (ep4_eplb_lut_buf_[stg]) {
                    eplb_ctrl_.begin_rebalance(dirty_layers, synced_now_ns, old_sk);
                    EplbTrickleSlice sl{};
                    std::vector<int> bl;
                    while (eplb_ctrl_.next_trickle_slice(sl, bl)) {
                        eplb_ctrl_.finish_trickle_slice(sl.layer_count, true, synced_now_ns);
                    }
                    rt_.pdma_h2d_sync(ep8_dyn_lut_staging_.data(), ep4_eplb_lut_buf_[stg]->address(),
                                      uint32_t(ep8_dyn_lut_staging_.size() * 4ull));
                    eplb_ctrl_.flip_if_ready(synced_now_ns, /*allow_guard_rollback=*/enforce_as);
                    commit_staged_eplb();
                }
            } else {
                ep8_dyn_lut_staging_.clear();
                (void)eplb_ctrl_.rollback(EplbRollbackReason::P2pError, synced_now_ns);
                if (!enforce_as) {
                    // P0-2 Fail-Closed (R < 2 in-place): partial P2P may have overwritten active replica
                    // slots, so revert all 40 layers to strict identity LUT and clear unknown slots.
                    reset_eplb_to_identity_routing(my_r, R, ep8_dyn_lut_host_, ep8_dyn_owner_,
                                                   ep8_dyn_split_peer_, ep8_dyn_slot_ge_);
                    ep8_dyn_has_prev_snapshot_ = false;
                    const int act = eplb_ctrl_.active_buf();
                    if (ep4_eplb_lut_buf_[act]) {
                        rt_.pdma_h2d_sync(ep8_dyn_lut_host_.data(), ep4_eplb_lut_buf_[act]->address(),
                                          uint32_t(ep8_dyn_lut_host_.size() * 4ull));
                    }
                }
                clear_win_counts();
                if (my_r == 0) {
                    std::printf("[dsv41][EP8_EPLB_ROLLBACK] reason=P2pError mode=stw buf=%d (%s)\n",
                                eplb_ctrl_.active_buf(),
                                enforce_as ? "A+S active untouched" : "R<2 Fail-Closed identity LUT restored");
                    std::fflush(stdout);
                }
            }
        } else {
            eplb_dirty_layers_ = std::move(dirty_layers);
            eplb_pending_copies_ = std::move(all_copies);
            eplb_layer_copy_cursor_ = 0;
            if (eplb_ctrl_.begin_rebalance(eplb_dirty_layers_, synced_now_ns, old_sk)) {
                eplb_trickle_active_ = true;
            }
        }
    } else if (want_rebal && my_r == 0) {
        std::printf("[dsv41][WARN][EP8_EPLB_SKIP] cross-rank consensus disagreement (Fail-Closed skip)\n");
        std::fflush(stdout);
    }
    ++ep8_dyn_rep_rebalances_;
    if (my_r == 0 && (layers_updated > 0 || ep8_dyn_rep_rebalances_ <= 2)) {
        std::printf("[dsv41][EP8_DYN_REP] epoch=%d B=%d TG=%d win=%d layers_upd=%d/40 p2p_exp=%d dt=%.2f ms est_skew=%.3fx->%.3fx trickle=%d\n",
                    ep8_dyn_rep_rebalances_, B_local, TG_ver, n_steps, layers_updated, total_p2p_experts,
                    now_ms() - t0, old_sk, new_sk, eplb_trickle_active_ ? 1 : 0);
        std::fflush(stdout);
    }
}

Dsv41Engine::EffectiveManifest Dsv41Engine::effective_manifest() const {
    EffectiveManifest m;
    m.git_commit = g2m::git_commit();
    if (is_dp2_tp4()) {
        m.topology = "DP2xTP4xEP8";
    } else if (use_tp4_dense_) {
        m.topology = use_tp4_moe_ ? "TP4-Dense-x-TP4-MoE" : "TP4-Dense-x-EP4";
    } else {
        m.topology = "DP" + std::to_string(dp_groups_) + "xEP" + std::to_string(cfg_.world_size);
    }
    m.comm_backend = comm_backend_name();
    m.dense_weight_dtype = use_hbm_fp8_dense_ ? "FP8_143_PC_PoT" : "BF16";
    if (!use_hbm_fp8_dense_) {
        m.dense_act_prefill = "BF16";
        m.dense_act_decode = "BF16";
    } else if (use_sym_dense_hilo_) {
        const std::string tag = "FP8_143_Sym40L(" + summarize_dense_layer_hilo_masks(layer_hilo_mask_) + ")";
        m.dense_act_prefill = tag;
        m.dense_act_decode = tag;
    } else {
        m.dense_act_prefill = (pf_hilo_mask_ == 63)
                                  ? "FP8_143_HiLo_all6"
                                  : ("FP8_143_HiLo_mask" + std::to_string(pf_hilo_mask_));
        m.dense_act_decode = (c1_dense_1pass_ >= 1) ? "FP8_143_QKV1p_OShHiLo" : "FP8_143_HiLo";
    }
    m.moe_weight_dtype = use_moe_fp8_143_ ? "MXFP4_to_FP8_143_PC" : "MXFP4_to_FP8_152";
    if (use_moe_fp8_143_) {
        const int wht_cnt = popcount_mask40(layer_wht64_mask_);
        const std::string wht_tag = (layer_wht_rot_ == WhtRotBlockSize::Wht32) ? "WHT32" : "WHT64";
        if (wht_cnt == 40) {
            m.moe_act_dtype = "FP8_143_" + wht_tag + "_1pass_40L";
        } else if (wht_cnt > 0) {
            m.moe_act_dtype = "FP8_143_" + wht_tag + "_" + std::to_string(wht_cnt) + "L_W2HiLo_" + std::to_string(40 - wht_cnt) + "L";
        } else if (use_moe_w2_hilo_) {
            m.moe_act_dtype = use_pf_w2_1pass_ ? "FP8_143_decW2HiLo_pfW21p" : "FP8_143_W2HiLo";
        } else {
            m.moe_act_dtype = "FP8_143_1pass";
        }
    } else {
        m.moe_act_dtype = "FP8_152_unscaled";
    }
    m.kv_dtype = use_compact_kv_ ? "win_BF16_cmp_idx_MXFP4" : "BF16";
    m.lm_head_dtype = (use_two_stage_lmhead_ && fp8_head_addr_ != 0)
                          ? "two_stage_FP8_143_top24x24_BF16_rescore"
                          : "BF16_full";
    m.collective_dtype = (dp2_moe_f32() || use_hcl_fp32_) ? "FP32" : "BF16";
    m.world_size = cfg_.world_size;
    m.tp_size = tp_size_;
    m.dp_size = dp_groups_;
    m.pf_hilo_mask = pf_hilo_mask_;
    m.pf_attn_fp8 = pf_attn_fp8_;
    m.pf_w2_1pass = use_pf_w2_1pass_;
    m.use_two_stage_lmhead = use_two_stage_lmhead_ && (fp8_head_addr_ != 0);
    m.use_hcl_fp32 = use_hcl_fp32_;
    {
        const Dsv41CommRsFp32DefaultDecision rs_f32_em = resolve_dsv41_comm_rs_fp32_default({
            cfg_.world_size,
            dsv41_default_ep_size(cfg_.world_size),
            use_tp4_dense_,
            cfg_.comm_rs_fp32,
            cfg_.hcl_fp32,
            /*use_pf_1cat_moe=*/!use_tp4_dense_});
        m.comm_rs_fp32 = rs_f32_em.valid && rs_f32_em.effective_comm_rs_fp32;
    }
    m.pf_1cat_moe = !use_tp4_dense_ && use_pf_1cat_moe_;
    m.pf_tbo = pf_tbo_enabled_;
    m.comm_max_lanes = comm_ ? comm_->max_concurrent_lanes() : 1u;
    m.use_moe_fp8_143 = use_moe_fp8_143_;
    m.use_moe_w2_hilo = use_moe_w2_hilo_;
    m.use_hbm_bf16_dense = use_hbm_bf16_dense_;
    m.use_hbm_fp8_dense = use_hbm_fp8_dense_;
    m.hbm_fp8_layers = hbm_fp8_layers_;
    m.tp4_flat_min_rows = use_tp4_moe_ ? tp4_flat_min_rows_ : 18432ull;
    m.ep8_dyn_replicas = ep8_dyn_rep_active_ ? ep8_dyn_rep_slots_ : 0;
    m.eplb_trickle = eplb_trickle_enabled();
    m.dp_mme_idx_enabled = resolve_dp_mme_idx_enabled(use_hbm_bf16_dense_, rt_.sram_usable(), kv_.compact_idx,
                                                      mme_d_idx_dot_t1_8192_.signal_count != 0);
    m.route3b = use_route3b_;
    m.route3b_l20_only = cfg_.route3b_l20_only;
    m.route1c = use_route1c_;
    m.pf_idx_fp8 = use_pf_idx_fp8_;
    m.pf_att_sp_dedup = cfg_.pf_att_sp_dedup;
    m.dsv41_mme_merge = cfg_.dsv41_mme_merge;
    m.dyn_ovf_batch = cfg_.dyn_ovf_batch;
    m.mme_splitk = cfg_.mme_splitk;
    const int wht_cnt_all = popcount_mask40(layer_wht64_mask_);
    m.moe_w2_wht_rot = wht_rot_block_size_int(layer_wht_rot_);
    m.moe_w2_wht64 = (layer_wht_rot_ == WhtRotBlockSize::Wht64 && layer_wht64_mask_ != 0ull);
    m.moe_w2_wht32 = (layer_wht_rot_ == WhtRotBlockSize::Wht32 && layer_wht64_mask_ != 0ull);
    m.moe_w2_wht32_layers = m.moe_w2_wht32 ? wht_cnt_all : 0;
    m.moe_w2_wht64_scope = cfg_.moe_w2_wht64_scope;
    m.layer_wht64_mask_hex = m.moe_w2_wht64 ? format_layer_mask40_hex(layer_wht64_mask_) : "0x0000000000";
    m.layer_wht_mask_hex = format_layer_mask40_hex(layer_wht64_mask_);
    m.wht64_layer_count = m.moe_w2_wht64 ? wht_cnt_all : 0;
    m.pf_idx_zero_survivor = cfg_.pf_idx_zero_survivor;
    m.dense_hilo_summary = summarize_dense_layer_hilo_masks(layer_hilo_mask_);
    m.sq_calib_sha256 = sq_calib_sha256_;
    m.epilogue_f8_fuse = cfg_.epilogue_f8_fuse;
    m.kv_paged = kv_.paged_idx;
    m.host_kv_offload = host_kv_.enabled();
    m.host_kv_hbm_rows = host_kv_hbm_rows_;
    m.stream_idx_mirror = kv_.stream_idx_mirror;
    m.rdec_surplus = cfg_.rdec_surplus;
    m.rdec_surplus_applied = rdec_surplus_applied_;
    m.stream_mir_unbound = stream_mir_unbound_;
    m.c1_route3b = dsv41_c1_has_r3b_tail(use_route3b_, sc_.idx_scores_stride_dp);
    m.c1_attn_short_4k = cfg_.c1_attn_short_4k;
    m.c1_attn_short_4k_active = dsv41_c1_attn_short_4k_manifest_active(
        cfg_.c1_attn_short_4k, k_.c1_attn_short_4k != 0, c1_tree_enabled_,
        dspark_enabled_, use_hbm_bf16_dense_, rt_.sram_usable(), uint32_t(tp4_heads()));
    m.engram_l1_prelaunch = cfg_.engram_l1_prelaunch;
    m.draft_tp_moe = use_draft_tp_moe_;
    m.draft_tp_moe_f_loc = use_draft_tp_moe_ ? mtp_moe_inter_dim() : 0;
    m.draft_tp_moe_reason = cfg_.draft_tp_moe ? draft_tp_moe_layout_.reason : "disabled";
    m.dspark_enabled = dspark_enabled_;
    m.weight_dir = cfg_.weight_dir;
    m.ckpt_dir = cfg_.ckpt_dir;
    m.weight_fingerprint = prefix_model_fingerprint().hex();
    return m;
}

Dsv41Engine::PathCoverageCounters Dsv41Engine::path_coverage() const noexcept {
    PathCoverageCounters c;
    c.verify_b6_steps = cov_verify_b6_steps_.load(std::memory_order_relaxed);
    c.verify_b12_steps = cov_verify_b12_steps_.load(std::memory_order_relaxed);
    c.verify_t6_steps = cov_verify_t6_steps_.load(std::memory_order_relaxed);
    c.verify_t12_steps = cov_verify_t12_steps_.load(std::memory_order_relaxed);
    c.verify_t24p_steps = cov_verify_t24p_steps_.load(std::memory_order_relaxed);
    c.pf_attn_fp8_sp_calls = cov_pf_attn_fp8_sp_calls_.load(std::memory_order_relaxed);
    c.two_stage_lmhead_calls = cov_two_stage_lmhead_calls_.load(std::memory_order_relaxed);
    c.bf16_full_lmhead_calls = cov_bf16_full_lmhead_calls_.load(std::memory_order_relaxed);
    // ServingEngine allocates max_slots = slots_per_rank + 1 (dummy slot); B in {6,12} folding is TP4 + DSpark only.
    const int live_slots = (cfg_.max_live_slots > 0) ? cfg_.max_live_slots : std::max(0, cfg_.max_slots - 1);
    c.verify_b6_applicable = use_tp4_dense_ && dspark_enabled_ && (live_slots >= 6);
    c.verify_b12_applicable = use_tp4_dense_ && dspark_enabled_ && (live_slots >= 12);
    c.verify_t6_applicable = dspark_enabled_;
    c.verify_t12_applicable = dspark_enabled_ && (live_slots >= 2 || c1_t12_supported() || c1_wide_supported(12));
    c.pf_attn_fp8_sp_applicable = (pf_attn_fp8_ >= 2) && kv_.compact_cmp &&
                                  (cfg_.world_size == 4 || cfg_.world_size == 8) &&
                                  (!use_tp4_dense_ || tp4_fsdp_sp4_enabled_) &&
                                  (mme_p_att_pv_f8_b32_.signal_count > 0);
    c.two_stage_lmhead_applicable = use_two_stage_lmhead_ && (fp8_head_addr_ != 0);
    return c;
}

}  // namespace g2m
