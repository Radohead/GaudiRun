#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

namespace {
void dump_tbo_debug_layer_bf16(const Device& dev,
                               const Stream& syn_st,
                               const DeviceBuffer& arena,
                               uint64_t arena_off,
                               size_t n_elems,
                               int layer_done,
                               int pos0,
                               int rank,
                               int is_tbo) {
    const size_t bytes = n_elems * sizeof(uint16_t);
    HostBuffer hb(dev, bytes);
    syn_st.download(arena, arena_off, hb, 0, bytes);
    syn_st.synchronize();
    const uint16_t* p = hb.as<uint16_t>();
    uint64_t fnv = 14695981039346656037ull;
    double sum = 0.0;
    float absmax = 0.0f;
    auto to_f32 = [](uint16_t u) -> float {
        const uint32_t bits = uint32_t(u) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    for (size_t i = 0; i < n_elems; ++i) {
        const uint16_t u = p[i];
        fnv ^= uint64_t(u & 0xffu);
        fnv *= 1099511628211ull;
        fnv ^= uint64_t(u >> 8);
        fnv *= 1099511628211ull;
        const float v = to_f32(u);
        sum += double(v);
        const float av = std::fabs(v);
        if (av > absmax) absmax = av;
    }
    const float h0 = (n_elems > 0) ? to_f32(p[0]) : 0.0f;
    const float h1 = (n_elems > 1) ? to_f32(p[1]) : 0.0f;
    std::printf("[TBO_DEBUG_LAYER L=%d pos0=%d rank=%d tbo=%d] fnv64=0x%016llx sum=%.6f absmax=%.6f h0=%.6f h1=%.6f\n",
                layer_done, pos0, rank, is_tbo, (unsigned long long)fnv, sum, absmax, h0, h1);
    std::fflush(stdout);
}
}  // namespace

void Dsv41Engine::build_prefill_dp_plans(Prefill128Plans& pf, int chunk_T) {
    const bool is2048 = (chunk_T == 2048);
    const bool is1024 = (chunk_T == 1024);
    const bool tbo_tag = pf_tbo_enabled_ && is1024;
    auto ttag = [&](int t) -> int { return tbo_tag ? t : -1; };
    const bool is512  = (chunk_T == 512);
    const bool is_big = is512 || is1024 || is2048;
    const bool is256  = (chunk_T == kWinCap);
    const bool sp4_only   = is_big;
    const bool linear_win = is_big;
    const uint32_t UT = uint32_t(chunk_T);
    const uint32_t r2_lat = UT / 2u;
    const uint32_t big_m_slices = is_big ? (UT / 512u) : 1u;
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const bool tp4_fsdp_sp4 = use_tp4_dense_ && sp4_only && !use_hbm_fp8_dense_;
    const MmeTemplate& tm_gate = (is2048 && mme_p_gate_2048_.signal_count > 0) ? mme_p_gate_2048_
        : ((is1024 && mme_p_gate_1024_.signal_count > 0) ? mme_p_gate_1024_
        : (is_big ? mme_p_gate_512_ : (is256 ? mme_p_gate_256_ : mme_p_gate_128_)));
    auto emit_mme_tiled = [](SobTracker& sob_t, DirectPlan& pl, const MmeTemplate& tmpl,
                             uint64_t a_base, uint64_t b_base, uint64_t c_base,
                             uint32_t n_slices, uint64_t a_slice_bytes, uint64_t c_slice_bytes,
                             int wait_sob, uint32_t wait_cred, int dst_sob,
                             std::array<int, 4> tags = {-1, -1, -1, -1}) -> uint32_t {
        uint32_t creds = 0u;
        for (uint32_t s = 0; s < n_slices; ++s) {
            creds += sob_t.add_mme_into(pl, tmpl,
                                        a_base + uint64_t(s) * a_slice_bytes,
                                        b_base,
                                        c_base + uint64_t(s) * c_slice_bytes,
                                        (s == 0u) ? wait_sob : -1,
                                        (s == 0u) ? wait_cred : 0u,
                                        dst_sob, tags);
        }
        return creds;
    };
        ensure_code_pool_headroom(1536ull << 10, -1, &pf, -1, /*allow_pf=*/true);
        const uint32_t UG = uint32_t(cfg_.world_size) * UT;  // 512, 1024, 2048, 4096, or 8192
        uint32_t gate_slice = UT;
        const MmeTemplate* tm_gate_slice_p = &tm_gate;
        if (UG >= 4096u && (UG % 4096u) == 0u && mme_p_gate_4096_.signal_count > 0) {
            gate_slice = 4096u; tm_gate_slice_p = &mme_p_gate_4096_;
        } else if (UG >= 2048u && (UG % 2048u) == 0u && mme_p_gate_2048_.signal_count > 0) {
            gate_slice = 2048u; tm_gate_slice_p = &mme_p_gate_2048_;
        } else if (UG >= 1024u && (UG % 1024u) == 0u && mme_p_gate_1024_.signal_count > 0) {
            gate_slice = 1024u; tm_gate_slice_p = &mme_p_gate_1024_;
        } else if (UG >= 512u && (UG % 512u) == 0u && mme_p_gate_512_.signal_count > 0) {
            gate_slice = 512u; tm_gate_slice_p = &mme_p_gate_512_;
        }
        const MmeTemplate& tm_gate_slice = *tm_gate_slice_p;
        const uint32_t n_gate_slices = UG / gate_slice;
        const uint32_t gate_creds = tm_gate_slice.signal_count * n_gate_slices;
        const bool f8_143_dp = use_moe_fp8_143_;
        const bool w2_hilo_dp = use_moe_w2_hilo_;
        const uint32_t dyn_m_cap = (pf.use_sram_moe || w2_hilo_dp) ? std::min<uint32_t>(pf.sram_m_cap, 128u) : 256u;
        const uint32_t dyn_m_cap_w2 = w2_hilo_dp ? (2u * dyn_m_cap) : dyn_m_cap;
        const uint32_t e_loc_u = uint32_t(e_loc);
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t e_half = (pf.use_sram_moe || use_tp_moe()) ? (e_loc_u / 2u) : 16u;
        const uint32_t dp_mpt = std::max<uint32_t>(pf.use_sram_moe ? 4u : (is256 ? 96u : 64u), (UG + 23u) / 24u);
        const uint64_t dy13_stride = uint64_t(dyn_m_cap) * uint64_t(2u * F_loc) * 2ull;
        const uint64_t da_stride   = uint64_t(dyn_m_cap_w2) * uint64_t(F_loc);
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const uint32_t sw_hilo_bit = w2_hilo_dp ? 0x100u : 0u;
        const uint32_t rd_hilo_bit = w2_hilo_dp ? 0x200u : 0u;
        const bool hcl_fp32_eff = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
        const DType y_out_dt = hcl_fp32_eff ? DType::F32 : DType::BF16;
        const uint32_t rd_f32_bit = hcl_fp32_eff ? 0x400u : 0u;
        const uint32_t par_shift = use_tp_moe() ? ((dyn_m_cap >= 32u) ? 1u : 0u)
                                                : ((dyn_m_cap >= 32u) ? 2u : 1u);
        const uint32_t p_step = 1u << par_shift;
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 64u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/pf.use_sram_moe, s_cnt, s_hits, cnt_stride, e_loc_u);

        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
            t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t2(sc_.idx_glob, DType::I32, kTopK, UG),
        };
        DirectTpcTensor t_rg_eplb[6] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
            t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
            t1(eplb_lut_addr(0), DType::I32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t2(sc_.idx_glob, DType::I32, kTopK, UG),
        };
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};
        const int tt_rg[5] = {-1, 1, -1, -1, -1};
        const int tt_rg_eplb[6] = {-1, 1, 2, -1, -1, -1};

        if (pf.use_flat_moe) {
            const bool pf_flat_w2_hilo = f8_143_dp && any_w2_hilo_any(/*is_prefill=*/true);
            const uint32_t flat_max_rows = sc_.moe_flat_max_rows;
            const uint32_t flat_max_rows_1p = sc_.moe_flat_max_rows_1p;
            const uint32_t flat_w2_rows = pf_flat_w2_hilo ? (2u * flat_max_rows) : flat_max_rows;
            const uint32_t flat_rd_hilo_bit = pf_flat_w2_hilo ? 0x200u : 0u;
            const bool do_fp8_ag = is_big && use_pf_fp8_ag_ && !tp4_fsdp_sp4;
            pf.use_fp8_ag = do_fp8_ag;

            if (do_fp8_ag) {
                // Boost Wave 3: Pre-AG Local Route (UT=1024 only, 4x less work!) + 5376B FP8 Packet AllGather!
                // tags: 0=gate_w, 1=gate_bias
                pf.moe_pre_ag = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sobp;
                    auto& pp = *pf.moe_pre_ag;
                    const uint32_t pre_g_slices = ((is2048 && mme_p_gate_2048_.signal_count > 0) ||
                                                   (is1024 && mme_p_gate_1024_.signal_count > 0)) ? 1u : big_m_slices;
                    const int s_g = sobp.next_sob++;
                    const uint32_t c_g = emit_mme_tiled(sobp, pp, tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits,
                                                        pre_g_slices, 512ull * kDim * 2ull, 512ull * kNumExperts * 4ull,
                                                        -1, 0u, s_g, {ttag(TboPatchTag::kXNorm), 0, -1, -1});
                    const int s_r = sobp.next_sob++;
                    uint32_t c_r = 0u;
                    DirectTpcTensor t_pkt_u8 = t2(sc_.act_f8, DType::U8, kDim, UT);
                    t_pkt_u8.strides[1] = 5376u;
                    if (f8_143_dp) {
                        DirectTpcTensor t_cast[3] = {
                            t2(sc_.x_norm, DType::BF16, kDim, UT),
                            t_pkt_u8,
                            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                        };
                        const int tt_cast[3] = {ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kAgSendF8), -1};
                        c_r += sobp.add_tpc_into(pp, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_r, 24,
                                                 tbo_tag ? std::span<const int>(tt_cast, 3) : std::span<const int>{});
                    } else {
                        DirectTpcTensor t_cast[2] = {
                            t2(sc_.x_norm, DType::BF16, kDim, UT),
                            t_pkt_u8,
                        };
                        const int tt_cast[2] = {ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kAgSendF8)};
                        c_r += sobp.add_tpc_into(pp, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_r, 24,
                                                 tbo_tag ? std::span<const int>(tt_cast, 2) : std::span<const int>{});
                    }
                    DirectTpcTensor t_rg_loc[5] = {
                        t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                        t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                        t2(sc_.idx_local, DType::I32, kTopK, UT),
                        t2(sc_.top_w, DType::F32, kTopK, UT),
                        t2(sc_.idx_glob, DType::I32, kTopK, UT),
                    };
                    c_r += sobp.add_tpc_into(pp, k_.route_gate, t_rg_loc, s_rg, UT, s_g, c_g, s_r, 24, tt_rg);
                    sobp.last_sob = s_r;
                    sobp.last_credits = c_r;

                    // mode=0: pack idx_glob, top_w, x_scale into 256B packet tail [5120..5375] respecting pf_tok_active_loc!
                    DirectTpcTensor t_pk2[9] = {
                        t2(sc_.act_f8, DType::I32, 1344u, UT),
                        t2(sc_.idx_glob, DType::I32, kTopK, UT),
                        t2(sc_.idx_local, DType::I32, kTopK, UT),
                        t2(sc_.top_w, DType::I32, kTopK, UT),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t2(sc_.moe_x_scale, DType::I32, 64u, UT),
                        t1(sc_.pf_tok_active_loc, DType::I32, UT),
                    };
                    const uint32_t s_pk2[4] = {0u, uint32_t(kTopK), uint32_t(e_start), e_loc_u};
                    const int tt_pk2[9] = {ttag(TboPatchTag::kAgSendF8), -1, -1, -1, -1, -1, -1, -1, -1};
                    sobp.add_tpc(pp, k_.route_pkt_f8, t_pk2, s_pk2, UT, /*is_final=*/true, -2, 0, 24,
                                 tbo_tag ? std::span<const int>(tt_pk2, 9) : std::span<const int>{});
                    pp.prepare();
                }

                // Post-AG 1-kernel vectorized unpack + EPLB local routing + SRAM/HBM counts (mode=3 skips unused sram_hits!)
                pf.moe_route_pkt_dp = std::make_unique<DirectPlan>(rt_);
                {
                    const uint32_t s_mpkt[4] = {3u, uint32_t(kTopK), uint32_t(e_start), e_loc_u};
                    if (ep4_eplb_active_) {
                        DirectTpcTensor t_mpkt[10] = {
                            t2(sc_.x_glob, DType::I32, 1344u, UG),
                            t2(sc_.idx_glob, DType::I32, kTopK, UG),
                            t2(sc_.idx_local, DType::I32, kTopK, UG),
                            t2(sc_.top_w, DType::I32, kTopK, UG),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                            t2(sc_.moe_x_scale, DType::I32, 64u, UG),
                            t1(sc_.tok_active, DType::I32, UG),
                            t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                        };
                        const int tt_mpkt[10] = {ttag(TboPatchTag::kXGlob), -1, -1, -1, -1, -1, -1, -1, -1, 0};
                        pf.moe_route_pkt_dp->add_tpc_grid(k_.route_pkt_f8_eplb, t_mpkt, s_mpkt, {24u, 1, 1, 1, 1},
                                                          0, 24, -1, 0, -1, 0xa, tt_mpkt);
                    } else {
                        DirectTpcTensor t_mpkt[9] = {
                            t2(sc_.x_glob, DType::I32, 1344u, UG),
                            t2(sc_.idx_glob, DType::I32, kTopK, UG),
                            t2(sc_.idx_local, DType::I32, kTopK, UG),
                            t2(sc_.top_w, DType::I32, kTopK, UG),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                            t2(sc_.moe_x_scale, DType::I32, 64u, UG),
                            t1(sc_.tok_active, DType::I32, UG),
                        };
                        const int tt_mpkt[9] = {ttag(TboPatchTag::kXGlob), -1, -1, -1, -1, -1, -1, -1, -1};
                        pf.moe_route_pkt_dp->add_tpc_grid(k_.route_pkt_f8, t_mpkt, s_mpkt, {24u, 1, 1, 1, 1},
                                                          0, 24, -1, 0, -1, 0xa,
                                                          tbo_tag ? std::span<const int>(tt_mpkt, 9) : std::span<const int>{});
                    }
                    pf.moe_route_pkt_dp->prepare();
                }
            }

            if (!do_fp8_ag) {
                pf.moe_route_dp = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sob2;
                    auto& p2 = *pf.moe_route_dp;
                    const int s_g = sob2.next_sob++;
                    for (uint32_t g = 0; g < n_gate_slices; ++g) {
                        p2.add_mme(tm_gate_slice,
                                   sc_.x_glob + uint64_t(g) * gate_slice * kDim * 2ull,
                                   shared_w_->addr("l0.gate.w"),
                                   sc_.gate_logits + uint64_t(g) * gate_slice * kNumExperts * 4ull,
                                   0, -1, 0, s_g, {-1, 0, -1, -1});
                    }
                    const int s_r = sob2.next_sob++;
                    uint32_t cred_r = 0;
                    if (f8_143_dp) {
                        DirectTpcTensor t_cast[3] = {
                            t2(sc_.x_glob, DType::BF16, kDim, UG),
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                            t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                        };
                        cred_r += sob2.add_tpc_into(p2, k_.bf16_to_f8_dyn, t_cast, {}, UG, -1, 0, s_r);
                    } else {
                        DirectTpcTensor t_cast[2] = {
                            t2(sc_.x_glob, DType::BF16, kDim, UG),
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                        };
                        cred_r += sob2.add_tpc_into(p2, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_r);
                    }
                    if (ep4_eplb_active_) {
                        cred_r += sob2.add_tpc_into(p2, k_.route_gate_eplb, t_rg_eplb, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg_eplb);
                    } else {
                        cred_r += sob2.add_tpc_into(p2, k_.route_gate, t_rg, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg);
                    }
                    sob2.last_sob = s_r;
                    sob2.last_credits = cred_r;

                    DirectTpcTensor t_rp[5] = {
                        t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_cnt, DType::I32, 1u, 1u, 1u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t1(sc_.pf_tok_active_glob, DType::I32, UG),
                    };
                    const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16) | (1u << 17)};
                    sob2.add_tpc(p2, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
                    p2.prepare();
                }
            }

            pf.moe_gather_flat_dp = std::make_unique<DirectPlan>(rt_);
            {
                const uint32_t gather_rows_dp = std::max(flat_max_rows, flat_max_rows_1p);
                DirectTpcTensor t_xg_in = do_fp8_ag ? t2(sc_.x_glob, DType::U8, kDim, UG)
                                                    : t2(sc_.x_glob_fp8, DType::U8, kDim, UG);
                if (do_fp8_ag) t_xg_in.strides[1] = 5376u;
                DirectTpcTensor t_gf[10] = {
                    t_xg_in,
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t2(sc_.idx_local, DType::I32, kTopK, UG),
                    t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                    t2(sc_.moe_x_exp, DType::U8, kDim, gather_rows_dp),
                    t2(sc_.moe_exp_tw, DType::F32, 64u, gather_rows_dp),
                    t2(sc_.moe_exp_sx, DType::F32, 64u, gather_rows_dp),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UG),
                };
                const uint32_t s_gf[1] = {uint32_t(kTopK) | (4u << 8) | (e_loc_u << 12)};
                const int tt_gf[10] = {do_fp8_ag ? ttag(TboPatchTag::kXGlob) : -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                pf.moe_gather_flat_dp->add_tpc_grid(k_.moe_gather_flat_f8, t_gf, s_gf, {24u, 1, 1, 1, 1},
                                                    0, 24, -1, 0, -1, 0xa,
                                                    (tbo_tag && do_fp8_ag) ? std::span<const int>(tt_gf, 10) : std::span<const int>{});
                pf.moe_gather_flat_dp->prepare();
            }

            const bool do_1cat_dp = !use_tp4_dense_ && use_pf_1cat_moe_;
            const uint32_t flat_1cat_dp = do_1cat_dp ? 0x800u : 0u;
            auto build_flat_red_dp = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                out_pl = std::make_unique<DirectPlan>(rt_);
                const uint32_t g_sh = (UG >= 256u) ? 0u : ((UG >= 48u) ? 1u : 0u);
                if (f8_143_dp) {
                    DirectTpcTensor t_rd[7] = {
                        t2(sc_.moe_y_w2, DType::BF16, kDim, flat_w2_rows),
                        t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                        t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                    };
                    const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u) | flat_rd_hilo_bit | rd_f32_bit | flat_1cat_dp, uint32_t(-1)};
                    const int tt_rd[7] = {-1, -1, -1, -1, -1, ttag(TboPatchTag::kYMoeGlob), -1};
                    out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                         0xa, tbo_tag ? std::span<const int>(tt_rd, 7) : std::span<const int>{});
                } else {
                    DirectTpcTensor t_rd[4] = {
                        t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                    };
                    const uint32_t s_rd[1] = {g_sh | (accum ? 0x100u : 0u) | rd_f32_bit | flat_1cat_dp};
                    const int tt_rd[4] = {-1, -1, -1, ttag(TboPatchTag::kYMoeGlob)};
                    out_pl->add_tpc_grid(k_.moe_reduce_flat_h8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                         0xa, tbo_tag ? std::span<const int>(tt_rd, 4) : std::span<const int>{});
                }
                out_pl->prepare();
            };
            build_flat_red_dp(pf.moe_reduce_flat_dp, false);
            build_flat_red_dp(pf.moe_reduce_flat_acc_dp, true);
            if (layer_wht64_mask_ != 0ull && f8_143_dp) {
                // Wave 3A code_pool slimming: reuse pf.moe_gather_flat_dp (sized to max(flat_max_rows, flat_max_rows_1p)).
                pf.moe_gather_flat_dp_wht64.reset();
                auto build_flat_red_dp_wht64 = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                    out_pl = std::make_unique<DirectPlan>(rt_);
                    const uint32_t g_sh = (UG >= 256u) ? 0u : ((UG >= 48u) ? 1u : 0u);
                    DirectTpcTensor t_rd[7] = {
                        t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows_1p),
                        t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                        t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows_1p),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                    };
                    const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u) | rd_f32_bit | flat_1cat_dp, uint32_t(-1)};
                    const int tt_rd[7] = {-1, -1, -1, -1, -1, ttag(TboPatchTag::kYMoeGlob), -1};
                    out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                         0xa, tbo_tag ? std::span<const int>(tt_rd, 7) : std::span<const int>{});
                    out_pl->prepare();
                };
                build_flat_red_dp_wht64(pf.moe_reduce_flat_dp_wht64, false);
                build_flat_red_dp_wht64(pf.moe_reduce_flat_acc_dp_wht64, true);
            }
        } else {
        if (layer_wht64_mask_ != 0ull) {
            throw std::logic_error("dsv41: fail-closed: non-flat prefill DP MoE does not support WHT rotation");
        }
        pf.moe_prep_dp = std::make_unique<DirectPlan>(rt_);
        {
            SobTracker sob2;
            auto& p2 = *pf.moe_prep_dp;
            const int s_g = sob2.next_sob++;
            for (uint32_t g = 0; g < n_gate_slices; ++g) {
                p2.add_mme(tm_gate_slice,
                           sc_.x_glob + uint64_t(g) * gate_slice * kDim * 2ull,
                           shared_w_->addr("l0.gate.w"),
                           sc_.gate_logits + uint64_t(g) * gate_slice * kNumExperts * 4ull,
                           0, -1, 0, s_g, {-1, 0, -1, -1});
            }
            const int s_r = sob2.next_sob++;
            uint32_t cred_r = 0;
            if (f8_143_dp) {
                DirectTpcTensor t_cast[3] = {
                    t2(sc_.x_glob, DType::BF16, kDim, UG),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                };
                cred_r += sob2.add_tpc_into(p2, k_.bf16_to_f8_dyn, t_cast, {}, UG, -1, 0, s_r);
            } else {
                DirectTpcTensor t_cast[2] = {
                    t2(sc_.x_glob, DType::BF16, kDim, UG),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                };
                cred_r += sob2.add_tpc_into(p2, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_r);
            }
            if (ep4_eplb_active_) {
                cred_r += sob2.add_tpc_into(p2, k_.route_gate_eplb, t_rg_eplb, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg_eplb);
            } else {
                cred_r += sob2.add_tpc_into(p2, k_.route_gate, t_rg, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg);
            }
            sob2.last_sob = s_r;
            sob2.last_credits = cred_r;

            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.pf_tok_active_glob, DType::I32, UG),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 17)};
            sob2.add_tpc(p2, k_.moe_route_pack, t_rp, s_rp, 24u);

            if (f8_143_dp) {
                const uint32_t g_sh_dp = use_tp_moe() ? 0u : 2u;
                const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK) | (g_sh_dp << 8)};
                DirectTpcTensor t_gs[10] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                };
                sob2.add_tpc(p2, k_.moe_gather_sram_f8, t_gs, s_gs, (1u << g_sh_dp) * e_loc_u, /*is_final=*/true);
            } else {
                DirectTpcTensor t_gs[8] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                };
                const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
                sob2.add_tpc(p2, k_.moe_gather_sram, t_gs, s_gs, e_loc_u, /*is_final=*/true);
            }
            p2.prepare();
        }

        pf.moe_gather_ovf_dp = std::make_unique<DirectPlan>(rt_);
        {
            auto& po = *pf.moe_gather_ovf_dp;
            const uint32_t s_gs[2] = {dyn_m_cap | (1u << 24), uint32_t(kTopK)};
            const int st_gs[2] = {0, -1};
            if (f8_143_dp) {
                DirectTpcTensor t_gs[10] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                };
                po.add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs, {e_loc_u, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0, st_gs);
            } else {
                DirectTpcTensor t_gs[8] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                };
                po.add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs, {e_loc_u, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0, st_gs);
            }
            po.prepare();
        }

        if (pf.use_sram_moe) {
            auto build_sram_red_dp = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                out_pl = std::make_unique<DirectPlan>(rt_);
                if (f8_143_dp) {
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, 384u),
                    };
                    const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u) | rd_hilo_bit | rd_f32_bit,
                                              accum ? 0u : uint32_t(-1)};
                    if (accum) {
                        const int srd_tags[2] = {-1, 0};
                        out_pl->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1},
                                             0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                    } else {
                        out_pl->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                } else {
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                    };
                    if (accum) {
                        const uint32_t s_rd[3] = {0u, e_loc_u, 1u | (hcl_fp32_eff ? 2u : 0u)};
                        out_pl->add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd, {UG, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    } else {
                        const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                        const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                        out_pl->add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    }
                }
                out_pl->prepare();
            };
            build_sram_red_dp(pf.sram_reduce_dp, false);
            build_sram_red_dp(pf.sram_ovf_red_dp, true);
        } else {
            pf.dyn_moe_exec_ovf_dp = std::make_unique<DirectPlan>(rt_);
            {
                auto& po = *pf.dyn_moe_exec_ovf_dp;
                po.add_dyn_mme(pf.dyn_moe_set.get(), 0u, -1, 0);
                po.set_next_dyn_wait(0);
                if (f8_143_dp) {
                    DirectTpcTensor t_sw[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * dyn_m_cap, e_loc_u)
                                        : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, dyn_m_cap, e_loc_u),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, dyn_m_cap_w2, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, par_shift | sw_hilo_bit};
                    po.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {p_step * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    po.add_dyn_mme(pf.dyn_moe_set.get(), 1u, 1, 2);
                    po.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    po.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                } else {
                    DirectTpcTensor t_sw[4] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_loc_u),
                    };
                    po.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    po.add_dyn_mme(pf.dyn_moe_set.get(), 1u, 1, 2);
                    po.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                    };
                    const uint32_t s_rd[3] = {0u, e_loc_u, 1u | (hcl_fp32_eff ? 2u : 0u)};
                    po.add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd, {UG, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                }
                po.prepare();
            }
        }

        if (!pf.use_sram_moe || hbm_fp8_layers_ > 0) {
            pf.dyn_moe_exec_dp = std::make_unique<DirectPlan>(rt_);
            {
                auto& pe = *pf.dyn_moe_exec_dp;
                pe.add_dyn_mme(pf.dyn_moe_set.get(), 0u, -1, 0);
                pe.set_next_dyn_wait(0);
                if (f8_143_dp) {
                    DirectTpcTensor t_sw[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * dyn_m_cap, e_loc_u)
                                        : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, dyn_m_cap, e_loc_u),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, dyn_m_cap_w2, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, par_shift | sw_hilo_bit};
                    pe.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {p_step * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(pf.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[2] = {g_sh | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    pe.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                } else {
                    DirectTpcTensor t_sw[4] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_loc_u),
                    };
                    pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(pf.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                    };
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                    pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                }
                pe.prepare();
            }
            pf.dyn_moe_exec_pipe_dp = std::make_unique<DirectPlan>(rt_);
            {
                auto& pp = *pf.dyn_moe_exec_pipe_dp;
                pp.add_dyn_mme(pf.dyn_moe_set.get(), 0u, -1, 0, 3);
                pp.add_dyn_mme(pf.dyn_moe_set.get(), 1u, -1, 1, 2);
                if (f8_143_dp) {
                    pp.set_next_dyn_wait(0);
                    DirectTpcTensor t_swa[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * dyn_m_cap, e_half)
                                        : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, dyn_m_cap, e_half),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_half),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, dyn_m_cap_w2, e_half),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_half),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_swa[3] = {f32_bits(kSwigluLimit), 0u, par_shift | sw_hilo_bit};
                    pp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swa, s_swa, {p_step * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                                    0xa, {}, 0, {}, 3);
                    pp.set_next_dyn_wait(1);
                    DirectTpcTensor t_swb[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13 + uint64_t(e_half) * dy13_stride, DType::BF16, F_loc, 2u * dyn_m_cap, e_loc_u - e_half)
                                        : t3(sc_.moe_y_w13 + uint64_t(e_half) * dy13_stride, DType::BF16, 2u * F_loc, dyn_m_cap, e_loc_u - e_half),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                        t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                        t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                        t3(sc_.moe_act_exp + uint64_t(e_half) * da_stride, DType::U8, F_loc, dyn_m_cap_w2, e_loc_u - e_half),
                        t3(sc_.moe_exp_as + uint64_t(e_half) * 64ull * 256ull * 4ull, DType::F32, 64, 256, e_loc_u - e_half),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_swb[3] = {f32_bits(kSwigluLimit), e_half, par_shift | sw_hilo_bit};
                    pp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swb, s_swb, {p_step * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                    0xa, {}, 0, {}, 2);
                    pp.add_dyn_mme(pf.dyn_moe_set.get(), 2u, 2, 4, 3);
                    pp.add_dyn_mme(pf.dyn_moe_set.get(), 3u, 3, 4, 2);
                    pp.set_next_dyn_wait(2);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[2] = {g_sh | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    pp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                                    0xa, {}, 0, {}, 3);
                } else {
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
                        t3(sc_.moe_y_w13 + uint64_t(e_half) * dy13_stride, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u - e_half),
                        t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                        t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                        t3(sc_.moe_act_exp + uint64_t(e_half) * da_stride, DType::U8, kInterDim, dyn_m_cap, e_loc_u - e_half),
                    };
                    pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                    0xa, {}, 0, {}, 2);
                    pp.add_dyn_mme(pf.dyn_moe_set.get(), 2u, 2, 4, 3);
                    pp.add_dyn_mme(pf.dyn_moe_set.get(), 3u, 3, 4, 2);
                    pp.set_next_dyn_wait(2);
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, UG),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                        t2(sc_.y_moe_glob, y_out_dt, kDim, UG),
                    };
                    const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                    pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                                    0xa, {}, 0, {}, 3);
                }
                pp.prepare();
            }
        }
        }  // !pf.use_flat_moe

        if (chunk_T == 128 || is256 || is_big) {
            auto build_sp4_stage = [&](std::unique_ptr<DirectPlan>& out_pl, uint32_t n_lat) {
                out_pl = std::make_unique<DirectPlan>(rt_);
                SobTracker sobs;
                auto& pl = *out_pl;
                if (kv_.compact_idx) {
                    DirectTpcTensor t_ik[5] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat),
                        t2(sc_.sp4_idx_send, DType::U8, 64u, n_lat),
                        t2(sc_.sp4_idx_sc_send, DType::U8, 4u, n_lat),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_ik[4] = {3u, 0u, 2u, kSlotFoldLegacy};
                    sobs.add_tpc(pl, k_.kv_commit_f4, t_ik, s_ik, n_lat, /*is_final=*/false);
                } else {
                    DirectTpcTensor t_ik[3] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat),
                        t2(sc_.sp4_idx_send, DType::BF16, kIdxDim, n_lat),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_ik[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                    sobs.add_tpc(pl, k_.kv_commit, t_ik, s_ik, n_lat, /*is_final=*/false);
                }
                if (kv_.compact_cmp) {
                    DirectTpcTensor t_cp[5] = {
                        t2(sc_.latent, DType::BF16, kHeadDim, n_lat),
                        t2(sc_.sp4_cmp_send, DType::U8, 256u, n_lat),
                        t2(sc_.sp4_cmp_sc_send, DType::U8, 32u, n_lat),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_cp[4] = {qm_cmp, 0u, 2u, kSlotFoldLegacy};
                    sobs.add_tpc(pl, k_.kv_commit_f4, t_cp, s_cp, n_lat, /*is_final=*/true);
                } else {
                    DirectTpcTensor t_cp[3] = {
                        t2(sc_.latent, DType::BF16, kHeadDim, n_lat),
                        t2(sc_.sp4_cmp_send, DType::BF16, kHeadDim, n_lat),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_cp[4] = {qm_cmp, 0u, 2u, kSlotFoldLegacy};
                    sobs.add_tpc(pl, k_.kv_commit, t_cp, s_cp, n_lat, /*is_final=*/true);
                }
                pl.prepare();
            };
            build_sp4_stage(pf.sp4_stage_cmp_r2, r2_lat);
            build_sp4_stage(pf.sp4_stage_cmp_r1, UT);

            if (linear_win) {
                // Rank 0 copies previous macro-chunk's last 128 tokens win_kv[128..255] -> sp4_kv_glob[0..127] (already quantized -> qm=0!)
                pf.sp4_win_head_copy = std::make_unique<DirectPlan>(rt_);
                if (kv_.compact_win) {
                    DirectTpcTensor t_wh[3] = {
                        t2(kv_.win_addr(0, 0) + uint64_t(kWinSize) * 512ull, DType::U8, kHeadDim, kWinSize),
                        t2(kv_.win_sc_addr(0, 0) + uint64_t(kWinSize) * 16ull, DType::U8, 16u, kWinSize),
                        t2(sc_.sp4_kv_glob, DType::BF16, kHeadDim, kWinSize),
                    };
                    const int tt_wh[3] = {0, 1, -1};
                    const uint32_t s_wh[1] = {0u};
                    pf.sp4_win_head_copy->add_tpc_grid(k_.win_unpack_f8, t_wh, s_wh, {uint32_t(kWinSize), 1, 1, 1, 1},
                                                       0, 24, -1, 0, -1, 0xa, tt_wh);
                    pf.sp4_win_head_copy->prepare();
                } else {
                    DirectTpcTensor t_wh[3] = {
                        t2(kv_.win_addr(0, 0) + uint64_t(kWinSize) * kHeadDim * 2ull, DType::BF16, kHeadDim, kWinSize),
                        t2(sc_.sp4_kv_glob, DType::BF16, kHeadDim, kWinSize),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const int tt_wh[3] = {0, -1, -1};
                    const uint32_t s_wh[4] = {0u, 0u, 2u, kSlotFoldLegacy};
                    pf.sp4_win_head_copy->add_tpc_grid(k_.kv_commit, t_wh, s_wh, {uint32_t(kWinSize), 1, 1, 1, 1},
                                                       0, 24, -1, 0, -1, 0xa, tt_wh);
                    pf.sp4_win_head_copy->prepare();
                }
                // All 4 ranks copy macro-chunk's last 256 rows (or shifted by sp4_win_sync_back on overshoot) of sp4_kv_glob -> win_kv[0..255]
                pf.sp4_win_sync_256 = std::make_unique<DirectPlan>(rt_);
                if (kv_.compact_win) {
                    const uint64_t tail_row = uint64_t(kWinSize) + uint64_t(cfg_.world_size) * uint64_t(UT) - uint64_t(kWinCap);
                    DirectTpcTensor t_ws[5] = {
                        t2(sc_.sp4_kv_glob + tail_row * kHeadDim * 2ull, DType::BF16, kHeadDim, kWinCap),
                        t2(kv_.win_addr(0, 0), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_tail_buf),
                    };
                    const int tt_ws[5] = {2, 0, 1, -1, -1};
                    const uint32_t s_ws[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    pf.sp4_win_sync_256->add_tpc_grid(k_.kv_commit_f4, t_ws, s_ws, {uint32_t(kWinCap), 1, 1, 1, 1},
                                                      0, 24, -1, 0, -1, 0xa, tt_ws);
                    pf.sp4_win_sync_256->prepare();
                } else {
                    const uint64_t tail_row = uint64_t(kWinSize) + uint64_t(cfg_.world_size) * uint64_t(UT) - uint64_t(kWinCap);
                    DirectTpcTensor t_ws[3] = {
                        t2(sc_.sp4_kv_glob + tail_row * kHeadDim * 2ull, DType::BF16, kHeadDim, kWinCap),
                        t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                    };
                    const int tt_ws[3] = {2, 0, -1};
                    const uint32_t s_ws[4] = {0u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    pf.sp4_win_sync_256->add_tpc_grid(k_.kv_commit, t_ws, s_ws, {uint32_t(kWinCap), 1, 1, 1, 1},
                                                      0, 24, -1, 0, -1, 0xa, tt_ws);
                    pf.sp4_win_sync_256->prepare();
                }
            } else {
                pf.sp4_win_copy = std::make_unique<DirectPlan>(rt_);
                if (kv_.compact_win) {
                    DirectTpcTensor t_wc[5] = {
                        t2(sc_.sp4_kv_glob, DType::BF16, kHeadDim, kWinSize),
                        t2(kv_.win_addr(0, 0), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const int tt_wc[5] = {0, 1, 2, -1, -1};
                    const uint32_t s_wc[4] = {1u, 0u, 2u, kSlotFoldLegacy};
                    pf.sp4_win_copy->add_tpc_grid(k_.kv_commit_f4, t_wc, s_wc, {uint32_t(kWinSize), 1, 1, 1, 1},
                                                  0, 24, -1, 0, -1, 0xa, tt_wc);
                    pf.sp4_win_copy->prepare();
                } else {
                    DirectTpcTensor t_wc[3] = {
                        t2(sc_.sp4_kv_glob, DType::BF16, kHeadDim, kWinSize),
                        t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const int tt_wc[3] = {0, 1, -1};
                    const uint32_t s_wc[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
                    pf.sp4_win_copy->add_tpc_grid(k_.kv_commit, t_wc, s_wc, {uint32_t(kWinSize), 1, 1, 1, 1},
                                                  0, 24, -1, 0, -1, 0xa, tt_wc);
                    pf.sp4_win_copy->prepare();
                }

                pf.sp4_win_sync_256 = std::make_unique<DirectPlan>(rt_);
                if (kv_.compact_win) {
                    const uint64_t tail_row = uint64_t(cfg_.world_size) * uint64_t(UT) - uint64_t(kWinCap);
                    DirectTpcTensor t_ws[5] = {
                        t2(sc_.sp4_kv_glob + tail_row * kHeadDim * 2ull, DType::BF16, kHeadDim, kWinCap),
                        t2(kv_.win_addr(0, 0), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_tail_buf),
                    };
                    const int tt_ws[5] = {2, 0, 1, -1, -1};
                    const uint32_t s_ws[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    pf.sp4_win_sync_256->add_tpc_grid(k_.kv_commit_f4, t_ws, s_ws, {uint32_t(kWinCap), 1, 1, 1, 1},
                                                      0, 24, -1, 0, -1, 0xa, tt_ws);
                    pf.sp4_win_sync_256->prepare();
                } else {
                    const uint64_t tail_row = uint64_t(cfg_.world_size) * uint64_t(UT) - uint64_t(kWinCap);
                    DirectTpcTensor t_ws[3] = {
                        t2(sc_.sp4_kv_glob + tail_row * kHeadDim * 2ull, DType::BF16, kHeadDim, kWinCap),
                        t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                    };
                    const int tt_ws[3] = {2, 0, -1};
                    const uint32_t s_ws[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    pf.sp4_win_sync_256->add_tpc_grid(k_.kv_commit, t_ws, s_ws, {uint32_t(kWinCap), 1, 1, 1, 1},
                                                      0, 24, -1, 0, -1, 0xa, tt_ws);
                    pf.sp4_win_sync_256->prepare();
                }
            }
            if (kv_.index_mirror) {
                ensure_idx_unpack_plan();
            }
        }
        pf.dp_built = true;
}

void Dsv41Engine::ensure_pf_vl_route_dp(Prefill128Plans& pf, int chunk_T, const Prefill128Plans* keep_pf) {
    const bool is2048 = (chunk_T == 2048);
    const bool is1024 = (chunk_T == 1024);
    const bool is512  = (chunk_T == 512);
    const bool is_big = is512 || is1024 || is2048;
    const bool is256  = (chunk_T == kWinCap);
    const bool sp4_only = is_big;
    if (is_dp2_tp4() && !sp4_only) {
        throw std::runtime_error("dsv41: ensure_pf_vl_route_dp called on hybrid DP2xTP4 non-SP4 plan");
    }
    const bool tp4_fsdp_sp4 = use_tp4_dense_ && sp4_only && !use_hbm_fp8_dense_;
    const bool do_fp8_ag = pf.use_flat_moe && pf.use_fp8_ag && !tp4_fsdp_sp4;
    if (do_fp8_ag && pf.moe_pre_ag_vl) return;
    if (!do_fp8_ag && pf.use_flat_moe && pf.moe_route_dp_vl) return;
    if (!pf.use_flat_moe && pf.moe_prep_dp_vl) return;
    ensure_code_pool_headroom(512ull << 10, -1, keep_pf ? keep_pf : &pf, -1, /*allow_pf=*/true);
    ensure_vl_kernels_and_mask();

    const uint32_t UT = uint32_t(chunk_T);
    const uint32_t UG = uint32_t(cfg_.world_size) * UT;
    const uint32_t big_m_slices = is_big ? (UT / 512u) : 1u;
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t e_loc_u = uint32_t(e_loc);
    const MmeTemplate& tm_gate = (is2048 && mme_p_gate_2048_.signal_count > 0) ? mme_p_gate_2048_
        : ((is1024 && mme_p_gate_1024_.signal_count > 0) ? mme_p_gate_1024_
        : (is_big ? mme_p_gate_512_ : (is256 ? mme_p_gate_256_ : mme_p_gate_128_)));
    auto emit_mme_tiled = [](SobTracker& sob_t, DirectPlan& pl, const MmeTemplate& tmpl,
                             uint64_t a_base, uint64_t b_base, uint64_t c_base,
                             uint32_t n_slices, uint64_t a_slice_bytes, uint64_t c_slice_bytes,
                             int wait_sob, uint32_t wait_cred, int dst_sob,
                             std::array<int, 4> tags = {-1, -1, -1, -1}) -> uint32_t {
        uint32_t creds = 0u;
        for (uint32_t s = 0; s < n_slices; ++s) {
            creds += sob_t.add_mme_into(pl, tmpl,
                                        a_base + uint64_t(s) * a_slice_bytes,
                                        b_base,
                                        c_base + uint64_t(s) * c_slice_bytes,
                                        (s == 0u) ? wait_sob : -1,
                                        (s == 0u) ? wait_cred : 0u,
                                        dst_sob, tags);
        }
        return creds;
    };
    uint32_t gate_slice = UT;
    const MmeTemplate* tm_gate_slice_p = &tm_gate;
    if (UG >= 4096u && (UG % 4096u) == 0u && mme_p_gate_4096_.signal_count > 0) {
        gate_slice = 4096u; tm_gate_slice_p = &mme_p_gate_4096_;
    } else if (UG >= 2048u && (UG % 2048u) == 0u && mme_p_gate_2048_.signal_count > 0) {
        gate_slice = 2048u; tm_gate_slice_p = &mme_p_gate_2048_;
    } else if (UG >= 1024u && (UG % 1024u) == 0u && mme_p_gate_1024_.signal_count > 0) {
        gate_slice = 1024u; tm_gate_slice_p = &mme_p_gate_1024_;
    } else if (UG >= 512u && (UG % 512u) == 0u && mme_p_gate_512_.signal_count > 0) {
        gate_slice = 512u; tm_gate_slice_p = &mme_p_gate_512_;
    }
    const MmeTemplate& tm_gate_slice = *tm_gate_slice_p;
    const uint32_t n_gate_slices = UG / gate_slice;
    const uint32_t gate_creds = tm_gate_slice.signal_count * n_gate_slices;
    const bool f8_143_dp = use_moe_fp8_143_;
    const bool w2_hilo_dp = use_moe_w2_hilo_;
    const uint32_t dyn_m_cap = (pf.use_sram_moe || w2_hilo_dp) ? std::min<uint32_t>(pf.sram_m_cap, 128u) : 256u;
    const uint32_t dp_mpt = std::max<uint32_t>(pf.use_sram_moe ? 4u : (is256 ? 96u : 64u), (UG + 23u) / 24u);
    uint64_t s_cnt = 0, s_hits = 0;
    uint32_t cnt_stride = 64u;
    sram_route_addrs(rt_.sram_base(), /*high_sram=*/pf.use_sram_moe, s_cnt, s_hits, cnt_stride, e_loc_u);
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};

    if (do_fp8_ag) {
        pf.moe_pre_ag_vl = std::make_unique<DirectPlan>(rt_);
        SobTracker sobp;
        auto& pp = *pf.moe_pre_ag_vl;
        const uint32_t pre_g_slices = ((is2048 && mme_p_gate_2048_.signal_count > 0) ||
                                       (is1024 && mme_p_gate_1024_.signal_count > 0)) ? 1u : big_m_slices;
        const int s_g = sobp.next_sob++;
        const uint32_t c_g = emit_mme_tiled(sobp, pp, tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits,
                                            pre_g_slices, 512ull * kDim * 2ull, 512ull * kNumExperts * 4ull,
                                            -1, 0u, s_g, {-1, 0, -1, -1});
        const int s_r = sobp.next_sob++;
        uint32_t c_r = 0u;
        DirectTpcTensor t_pkt_u8 = t2(sc_.act_f8, DType::U8, kDim, UT);
        t_pkt_u8.strides[1] = 5376u;
        if (f8_143_dp) {
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t_pkt_u8,
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            c_r += sobp.add_tpc_into(pp, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_r);
        } else {
            DirectTpcTensor t_cast[2] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t_pkt_u8,
            };
            c_r += sobp.add_tpc_into(pp, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_r);
        }
        DirectTpcTensor t_rg_loc[7] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
            t1(bias_vl_addr(0), DType::F32, kNumExperts),
            t1(vl_mask_addr(), DType::I32, UT),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        const int tt_rg_loc[7] = {-1, 1, 2, -1, -1, -1, -1};
        c_r += sobp.add_tpc_into(pp, k_.route_gate_vl, t_rg_loc, s_rg, UT, s_g, c_g, s_r, 24, tt_rg_loc);
        sobp.last_sob = s_r;
        sobp.last_credits = c_r;
        DirectTpcTensor t_pk2[9] = {
            t2(sc_.act_f8, DType::I32, 1344u, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::I32, kTopK, UT),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t2(sc_.moe_x_scale, DType::I32, 64u, UT),
            t1(sc_.pf_tok_active_loc, DType::I32, UT),
        };
        const uint32_t s_pk2[4] = {0u, uint32_t(kTopK), uint32_t(e_start), e_loc_u};
        sobp.add_tpc(pp, k_.route_pkt_f8, t_pk2, s_pk2, UT, /*is_final=*/true);
        pp.prepare();
        return;
    }

    auto emit_rg_dp_vl = [&](SobTracker& sob2, DirectPlan& p2, int s_g, int s_r) -> uint32_t {
        if (ep4_eplb_active_) {
            DirectTpcTensor t_rg_eplb[8] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                t1(bias_vl_addr(0), DType::F32, kNumExperts),
                t1(vl_mask_addr(), DType::I32, UG),
                t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t2(sc_.idx_glob, DType::I32, kTopK, UG),
            };
            const int tt_rg_eplb[8] = {-1, 1, 2, -1, 3, -1, -1, -1};
            return sob2.add_tpc_into(p2, k_.route_gate_eplb_vl, t_rg_eplb, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg_eplb);
        } else {
            DirectTpcTensor t_rg[7] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                t1(bias_vl_addr(0), DType::F32, kNumExperts),
                t1(vl_mask_addr(), DType::I32, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t2(sc_.idx_glob, DType::I32, kTopK, UG),
            };
            const int tt_rg[7] = {-1, 1, 2, -1, -1, -1, -1};
            return sob2.add_tpc_into(p2, k_.route_gate_vl, t_rg, s_rg, UG, s_g, gate_creds, s_r, 24, tt_rg);
        }
    };

    if (pf.use_flat_moe) {
        pf.moe_route_dp_vl = std::make_unique<DirectPlan>(rt_);
        SobTracker sob2;
        auto& p2 = *pf.moe_route_dp_vl;
        const int s_g = sob2.next_sob++;
        for (uint32_t g = 0; g < n_gate_slices; ++g) {
            p2.add_mme(tm_gate_slice,
                       sc_.x_glob + uint64_t(g) * gate_slice * kDim * 2ull,
                       shared_w_->addr("l0.gate.w"),
                       sc_.gate_logits + uint64_t(g) * gate_slice * kNumExperts * 4ull,
                       0, -1, 0, s_g, {-1, 0, -1, -1});
        }
        const int s_r = sob2.next_sob++;
        uint32_t cred_r = 0;
        if (f8_143_dp) {
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_glob, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            };
            cred_r += sob2.add_tpc_into(p2, k_.bf16_to_f8_dyn, t_cast, {}, UG, -1, 0, s_r);
        } else {
            DirectTpcTensor t_cast[2] = {
                t2(sc_.x_glob, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            cred_r += sob2.add_tpc_into(p2, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_r);
        }
        cred_r += emit_rg_dp_vl(sob2, p2, s_g, s_r);
        sob2.last_sob = s_r;
        sob2.last_credits = cred_r;
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_cnt, DType::I32, 1u, 1u, 1u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.pf_tok_active_glob, DType::I32, UG),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16) | (1u << 17)};
        sob2.add_tpc(p2, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        p2.prepare();
    } else {
        pf.moe_prep_dp_vl = std::make_unique<DirectPlan>(rt_);
        SobTracker sob2;
        auto& p2 = *pf.moe_prep_dp_vl;
        const int s_g = sob2.next_sob++;
        for (uint32_t g = 0; g < n_gate_slices; ++g) {
            p2.add_mme(tm_gate_slice,
                       sc_.x_glob + uint64_t(g) * gate_slice * kDim * 2ull,
                       shared_w_->addr("l0.gate.w"),
                       sc_.gate_logits + uint64_t(g) * gate_slice * kNumExperts * 4ull,
                       0, -1, 0, s_g, {-1, 0, -1, -1});
        }
        const int s_r = sob2.next_sob++;
        uint32_t cred_r = 0;
        if (f8_143_dp) {
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_glob, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            };
            cred_r += sob2.add_tpc_into(p2, k_.bf16_to_f8_dyn, t_cast, {}, UG, -1, 0, s_r);
        } else {
            DirectTpcTensor t_cast[2] = {
                t2(sc_.x_glob, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            cred_r += sob2.add_tpc_into(p2, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_r);
        }
        cred_r += emit_rg_dp_vl(sob2, p2, s_g, s_r);
        sob2.last_sob = s_r;
        sob2.last_credits = cred_r;
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.pf_tok_active_glob, DType::I32, UG),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 17)};
        sob2.add_tpc(p2, k_.moe_route_pack, t_rp, s_rp, 24u);
        if (f8_143_dp) {
            const uint32_t g_sh_dp = use_tp_moe() ? 0u : 2u;
            const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK) | (g_sh_dp << 8)};
            DirectTpcTensor t_gs[10] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
            };
            sob2.add_tpc(p2, k_.moe_gather_sram_f8, t_gs, s_gs, (1u << g_sh_dp) * e_loc_u, /*is_final=*/true);
        } else {
            DirectTpcTensor t_gs[8] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, dp_mpt, e_loc_u, 24u),
                t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
            };
            const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
            sob2.add_tpc(p2, k_.moe_gather_sram, t_gs, s_gs, e_loc_u, /*is_final=*/true);
        }
        p2.prepare();
    }
}

Dsv41StepResult Dsv41Engine::run_prefill_chunk(Prefill128Plans& pf,
                                               int chunk_T,
                                               int kv_slot,
                                               const std::vector<int32_t>& token_ids,
                                               int start_pos,
                                               bool dp_mode,
                                               bool copy_logits,
                                               bool compute_logits,
                                               bool seed_dspark,
                                               PrefillEngramLookahead* lookahead,
                                               const int32_t* score_targets,
                                               int score_n,
                                               std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                               int max_layers,
                                               int replay_min_pos,
                                               bool sp4_mode,
                                               int sp4_win_sync_back,
                                               int valid_len_override,
                                               const int32_t* dp_chunk_valid_lens,
                                               int dp_groups_n) {
    const double t0 = now_ms();
    const int T = chunk_T;
    const int eff_valid = (valid_len_override >= 0 && valid_len_override <= T) ? valid_len_override : T;
    const int n_halves = (chunk_T == kWinCap) ? 2 : 1;
    const bool tp4_fsdp_sp4 = use_tp4_dense_ && sp4_mode && !use_hbm_fp8_dense_;
    const bool use_dp = (!use_tp4_dense_ || tp4_fsdp_sp4) && (dp_mode || sp4_mode) && cfg_.world_size > 1 && comm_ != nullptr;
    prepare_prefill_chunk(pf, chunk_T, use_dp);
    Prefill128Plans* dec_pf = nullptr;
    if (!use_sym_dense_hilo_ && pf_dec_hilo_mode_ > 0 && use_pf_dense_1pass_ && (&pf == &pf256_) && ((pf_hilo_mask_ & 63) != 63) &&
        (max_layers > 21 || pf_dec_hilo_mode_ >= 2)) {
        prepare_prefill_chunk(pf256_dec_, kWinCap, use_dp, /*force_hilo=*/true);
        dec_pf = &pf256_dec_;
    }
    Prefill128Plans& pf_outer = pf;
    const uint64_t sp4_win_sync_src =
        sc_.sp4_kv_glob +
        ((pf.linear_win ? uint64_t(kWinSize) : 0ull) + uint64_t(cfg_.world_size) * uint64_t(T) -
         uint64_t(kWinCap) - uint64_t(sp4_win_sync_back)) *
            kHeadDim * 2ull;

    // 1. Update host Engram history (unless pre-pushed by prefill_slot), compute hashes, and launch L1 Engram ASYNC!
    drain_c1_engram_prelaunch();
    auto& hist = comp_hist_[size_t(kv_slot)];
    if (!lookahead) {
        engram_->push_tokens(hist, start_pos, token_ids.data(), T);
    }
    const int cur_buf_idx = lookahead ? lookahead->buf_idx : 0;
    HostBuffer* cur_l1_buf = (cur_buf_idx == 0) ? h_engram_l1_.get() : h_engram_l1_next_.get();
    HostBuffer* alt_l1_buf = (cur_buf_idx == 0) ? h_engram_l1_next_.get() : h_engram_l1_.get();

    std::vector<int64_t> h_l1(size_t(T) * 24), h_l14(size_t(T) * 24);
    std::future<void> fut_l1_local;
    const bool has_prefetched_l1 = (lookahead && lookahead->ready_pos == start_pos &&
                                    lookahead->ready_len == T && lookahead->fut_l1.valid());
    if (!has_prefetched_l1) {
        engram_->compute_hashes(0, hist, start_pos, T, h_l1.data());
        fut_l1_local = std::async(std::launch::async, [&, cur_l1_buf]() {
            engram_->prefetch_bf16(0, h_l1.data(), T);
            engram_->gather_bf16(0, h_l1.data(), T, cur_l1_buf->as<uint16_t>());
        });
    }
    engram_->compute_hashes(1, hist, start_pos, T, h_l14.data());

    // 2. Upload tok_ids, pos[0..T-1] (pos_buf[0] == start_pos, pos_buf[128] == start_pos+128!), pos_tail_buf
    //    + per-token pf_tok_active_loc/glob when use_dp (Landmine #1 + W4.9 Escape-PF hetero DP waves, +0 B HBM).
    std::vector<int32_t> pos_arr(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) pos_arr[t] = start_pos + t;
    const int32_t tail_val = sp4_mode
        ? ((start_pos - cfg_.rank * T) + cfg_.world_size * T - kWinCap - sp4_win_sync_back)
        : (start_pos + std::max(0, eff_valid - kWinCap));
    std::vector<int32_t> pf_act_loc;
    std::vector<int32_t> pf_act_glob;
    DirectRuntime::PdmaH2D h2ds[5];
    size_t n_h2d = 0;
    h2ds[n_h2d++] = {token_ids.data(), sc_.tok_ids, uint32_t(T * 4)};
    h2ds[n_h2d++] = {pos_arr.data(), sc_.pos_buf, uint32_t(T * 4)};
    h2ds[n_h2d++] = {&tail_val, sc_.pos_tail_buf, 4u};
    if (use_dp) {
        pf_act_loc.assign(static_cast<size_t>(T), 0);
        for (int t = 0; t < eff_valid; ++t) pf_act_loc[size_t(t)] = 1;
        h2ds[n_h2d++] = {pf_act_loc.data(), sc_.pf_tok_active_loc, uint32_t(T * 4)};
        if (!(pf.use_flat_moe && pf.use_fp8_ag)) {
            const int ug_n = std::max(1, cfg_.world_size) * T;
            pf_act_glob.assign(static_cast<size_t>(ug_n), 0);
            if (dp_chunk_valid_lens && dp_groups_n > 0) {
                for (int r = 0; r < cfg_.world_size; ++r) {
                    const int dgr = (dp_groups_n == cfg_.world_size) ? r : (r % dp_groups_n);
                    const int rv = std::clamp(int(dp_chunk_valid_lens[dgr]), 0, T);
                    for (int t = 0; t < rv; ++t) pf_act_glob[size_t(r * T + t)] = 1;
                }
            } else {
                std::fill(pf_act_glob.begin(), pf_act_glob.end(), 1);
            }
            h2ds[n_h2d++] = {pf_act_glob.data(), sc_.pf_tok_active_glob, uint32_t(ug_n * 4)};
        }
    }
    rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(h2ds, n_h2d));

    // 3. Embedding init (runs concurrently with L1 CPU Engram!) + Phase 9A VL Hook #1 & #2
    const bool cap_ticks = pf_tick_capture_armed_ && rt_.device_tick_enabled();
    double t_cap_ticks_0 = 0.0;
    if (cap_ticks) {
        rt_.drain_fence63_sync();
        rt_.reset_device_tick_buffer();
        t_cap_ticks_0 = now_ms();
        pf.embed->rebind_tick_slots("pf_embed");
    }
    pf.embed->run();
    apply_vl_embed_overwrite(start_pos, T);
    const bool dp_local_pre_ag = use_dp && !tp4_fsdp_sp4 && pf.use_flat_moe && pf.use_fp8_ag;
    const bool dp_global_sp4 = use_dp && !dp_local_pre_ag && sp4_mode;
    const bool dp_global_ag  = use_dp && !dp_local_pre_ag && !sp4_mode;
    const bool chunk_use_vl_route = prepare_chunk_vl_mask(token_ids.data(), start_pos, T, dp_global_sp4, dp_global_ag,
                                                          /*sp4_local_consensus=*/(dp_local_pre_ag && sp4_mode));
    if (chunk_use_vl_route) {
        const Prefill128Plans* shield_pf = dec_pf ? dec_pf : &pf;
        if (dec_pf) {
            // keep_pf == &pf256_dec_ shields BOTH pf256_dec_ and pf256_ from evicting each other.
            ensure_code_pool_headroom(1024ull << 10, -1, dec_pf, -1, /*allow_pf=*/true);
        }
        if (use_dp) {
            if (dec_pf) ensure_pf_vl_route_dp(*dec_pf, chunk_T, shield_pf);
            ensure_pf_vl_route_dp(pf, chunk_T, shield_pf);
            if (dec_pf && !dec_pf->built) {
                prepare_prefill_chunk(*dec_pf, chunk_T, use_dp, /*force_hilo=*/true);
                ensure_pf_vl_route_dp(*dec_pf, chunk_T, shield_pf);
            }
        } else {
            if (dec_pf) ensure_pf_vl_route_c1(*dec_pf, chunk_T, shield_pf);
            ensure_pf_vl_route_c1(pf, chunk_T, shield_pf);
            if (dec_pf && !dec_pf->built) {
                prepare_prefill_chunk(*dec_pf, chunk_T, use_dp, /*force_hilo=*/true);
                ensure_pf_vl_route_c1(*dec_pf, chunk_T, shield_pf);
            }
        }
    }

    // 4. 40 Transformer layers: flat address cache, 4-stage DynMME MoE, split shared, async Engram, zero-gap chaining!
    const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
    const int e_loc = ep_local_experts();
    const int e_half = (pf.use_sram_moe || use_tp_moe()) ? (e_loc / 2) : 16;
    const uint64_t F_loc = uint64_t(moe_inter_dim());
    const uint64_t w13_stride  = (2ull * F_loc) * kDim;
    const uint64_t w2_stride   = uint64_t(kDim) * F_loc;
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();

    const bool use_sh768_r2_h[2] = {
        pf.linear_win ? (((start_pos + T) >> 1) <= kIdxTopK) : (((start_pos + kWinSize) >> 1) <= kIdxTopK),
        (((start_pos + T) >> 1) <= kIdxTopK),
    };
    const bool use_sh768_r1_h[2] = {
        pf.linear_win ? ((start_pos + T) <= kIdxTopK) : ((start_pos + kWinSize) <= kIdxTopK),
        ((start_pos + T) <= kIdxTopK),
    };
    const bool all_sh768_r2 = use_sh768_r2_h[n_halves - 1];
    const bool all_sh768_r1 = use_sh768_r1_h[n_halves - 1];
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_mme_hcmix = use_hbm_bf16_dense_ && (chunk_T > 24);

    std::vector<DirectPlan*> pre_chain;
    std::vector<DirectPlan*> flush_list;
    pre_chain.reserve(16);
    flush_list.reserve(18);
    int32_t cnt_raw[384 * 64];
    int32_t route_cnt_host[24 * 384];
    int active_e[384];
    int32_t meta_host[2688] = {};
    std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
    j13_a.reserve(384); j13_b.reserve(384); j2_a.reserve(384); j2_b.reserve(384);

    std::future<void> fut_l14;

    const bool f8_143_pf = use_moe_fp8_143_;
    const bool w2_hilo_pf = use_moe_w2_hilo_;
    const bool has_f8_t512 = !use_tp_moe() && f8_143_pf && (mme_moe13_f8_t512_.signal_count > 0) && (mme_moe2_f8_t512_.signal_count > 0);
    const MmeTemplate* tm13_tab[7] = {
        f8_143_pf ? &mme_moe13_f8_t8_   : &mme_moe13_fp8_t8_,
        f8_143_pf ? &mme_moe13_f8_t16_  : &mme_moe13_fp8_t16_,
        f8_143_pf ? &mme_moe13_f8_t32_  : &mme_moe13_fp8_t32_,
        f8_143_pf ? &mme_moe13_f8_t64_  : &mme_moe13_fp8_t64_,
        f8_143_pf ? &mme_moe13_f8_t128_ : &mme_moe13_fp8_t128_,
        f8_143_pf ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_,
        has_f8_t512 ? &mme_moe13_f8_t512_ : (f8_143_pf ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_),
    };
    const MmeTemplate* tm2_tab[7] = {
        f8_143_pf ? &mme_moe2_f8_t8_   : &mme_moe2_fp8_t8_,
        f8_143_pf ? &mme_moe2_f8_t16_  : &mme_moe2_fp8_t16_,
        f8_143_pf ? &mme_moe2_f8_t32_  : &mme_moe2_fp8_t32_,
        f8_143_pf ? &mme_moe2_f8_t64_  : &mme_moe2_fp8_t64_,
        f8_143_pf ? &mme_moe2_f8_t128_ : &mme_moe2_fp8_t128_,
        f8_143_pf ? &mme_moe2_f8_t256_ : &mme_moe2_fp8_t256_,
        has_f8_t512 ? &mme_moe2_f8_t512_ : (f8_143_pf ? &mme_moe2_f8_t256_ : &mme_moe2_fp8_t256_),
    };

    auto dispatch_dyn_moe = [&](int l, bool is_dp) -> DirectPlan* {
        const uint32_t dyn_m_cap = (pf.use_sram_moe || w2_hilo_pf)
                                       ? std::min<uint32_t>(pf.sram_m_cap, 128u)
                                       : (is_dp ? 256u : pf.sram_m_cap);
        const uint32_t dyn_m_cap_w2 = w2_hilo_pf ? (2u * dyn_m_cap) : dyn_m_cap;
        const uint64_t dx_stride   = uint64_t(dyn_m_cap) * kDim;
        const uint64_t dy13_stride = uint64_t(dyn_m_cap) * (2ull * F_loc) * 2ull;
        const uint64_t da_stride   = uint64_t(dyn_m_cap_w2) * F_loc;
        const uint64_t dy2_stride  = uint64_t(dyn_m_cap_w2) * kDim * 2ull;
        rt_.pdma_d2h_sync(sc_.moe_exp_cnt, cnt_raw, size_t(e_loc) * 64 * 4);
        int max_raw_cnt = 0;
        for (int e = 0; e < e_loc; ++e) {
            if (cnt_raw[e * 64 + 1] > max_raw_cnt) max_raw_cnt = cnt_raw[e * 64 + 1];
        }
        j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
        const int n_tiers_13 = (dyn_m_cap >= 256u) ? 6 : 5;
        for (int tier = 0; tier < n_tiers_13; ++tier) {
            const MmeTemplate* tm13 = tm13_tab[tier];
            for (int e = 0; e < e_loc; ++e) {
                const int cnt = std::min(cnt_raw[e * 64 + 1], int(dyn_m_cap));
                if (cnt <= 0) continue;
                const int et = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                if (et != tier) continue;
                DirectMmeJob jm13{tm13, sc_.moe_x_exp + uint64_t(e) * dx_stride,
                                  fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                  sc_.moe_y_w13 + uint64_t(e) * dy13_stride, 0};
                if (e < e_half) j13_a.push_back(jm13);
                else            j13_b.push_back(jm13);
            }
        }
        const int n_tiers_2 = (dyn_m_cap_w2 >= 256u) ? 6 : 5;
        for (int tier = 0; tier < n_tiers_2; ++tier) {
            const MmeTemplate* tm2 = tm2_tab[tier];
            for (int e = 0; e < e_loc; ++e) {
                const int cnt = std::min(cnt_raw[e * 64 + 1], int(dyn_m_cap));
                if (cnt <= 0) continue;
                const int cnt_w2 = w2_hilo_pf ? (2 * cnt) : cnt;
                const int et = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : 5))));
                if (et != tier) continue;
                DirectMmeJob jm2{tm2, sc_.moe_act_exp + uint64_t(e) * da_stride,
                                 fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                 sc_.moe_y_w2 + uint64_t(e) * dy2_stride, 0};
                if (e < e_half) j2_a.push_back(jm2);
                else            j2_b.push_back(jm2);
            }
        }
        if (f8_143_pf) {
            const int32_t eb = l * e_loc;
            rt_.pdma_h2d_sync(&eb, sc_.moe_meta + 256ull * 4ull, 4u);
        }
        auto& exec_pipe = is_dp ? pf.dyn_moe_exec_pipe_dp : pf.dyn_moe_exec_pipe_c1;
        auto& exec_2s   = is_dp ? pf.dyn_moe_exec_dp      : pf.dyn_moe_exec_c1;
        if (cap_ticks) {
            pf.dyn_moe_set->set_prof_tag("pf_dyn_mme_L" + std::to_string(l));
            exec_pipe->rebind_tick_slots("pf_dyn_exec_L" + std::to_string(l));
            exec_2s->rebind_tick_slots("pf_dyn_exec_L" + std::to_string(l));
        }
        pf.dyn_moe_set->reset();
        DirectPlan* pass1_pl = nullptr;
        if (!j13_a.empty() && !j13_b.empty()) {
            const uint32_t c13_a = pf.dyn_moe_set->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t c13_b = pf.dyn_moe_set->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
            const uint32_t c2_a  = pf.dyn_moe_set->set_stage(2u, j2_a,  true, 24u, 3u, rt_.sob_base() + 4u);
            const uint32_t c2_b  = pf.dyn_moe_set->set_stage(3u, j2_b,  true, 24u, 2u, rt_.sob_base() + 4u);
            pf.dyn_moe_set->upload();
            exec_pipe->set_dyn_wait(0, c13_a);
            exec_pipe->set_dyn_wait(1, c13_b);
            exec_pipe->set_dyn_wait(2, c2_a + c2_b);
            pass1_pl = exec_pipe.get();
        } else {
            auto& j13_all = j13_a.empty() ? j13_b : j13_a;
            auto& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
            if (j13_all.empty()) {
                j13_all.push_back({tm13_tab[0], sc_.moe_x_exp, fp8_w13_addr_[l], sc_.moe_y_w13, 0});
                j2_all.push_back({tm2_tab[0], sc_.moe_act_exp, fp8_w2_addr_[l], sc_.moe_y_w2, 0});
            }
            const uint32_t c13 = pf.dyn_moe_set->set_stage(0u, j13_all, false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t c2  = pf.dyn_moe_set->set_stage(1u, j2_all,  true, 24u, 3u, rt_.sob_base() + 2u);
            pf.dyn_moe_set->upload();
            exec_2s->set_dyn_wait(0, c13);
            exec_2s->set_dyn_wait(1, c2);
            pass1_pl = exec_2s.get();
        }
        if (max_raw_cnt <= int(dyn_m_cap)) {
            return pass1_pl;
        }
        // Lossless multi-pass overflow handling for hot experts (> dyn_m_cap tokens)
        if (pf.use_sram_moe || (!is_dp && f8_143_pf && pf.moe_gather_ovf_c1 && pf.sram_ovf_red_c1 && pf.hbm_ovf_exp_c1)) {
            DirectPlan* gather_ovf = is_dp ? pf.moe_gather_ovf_dp.get() : pf.moe_gather_ovf_c1.get();
            DirectPlan* red_ovf    = is_dp ? pf.sram_ovf_red_dp.get()   : pf.sram_ovf_red_c1.get();
            pass1_pl->run();
            for (uint32_t m_start = dyn_m_cap; m_start < uint32_t(max_raw_cnt); m_start += dyn_m_cap) {
                const bool is_last_pass = (m_start + dyn_m_cap >= uint32_t(max_raw_cnt));
                gather_ovf->patch_srf(0, dyn_m_cap | ((m_start >> 4) << 24));
                gather_ovf->run();
                for (int e = 0; e < e_loc; ++e) {
                    if (cnt_raw[e * 64 + 1] <= int(m_start)) continue;
                    pf.hbm_ovf_exp_c1->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * dx_stride);
                    pf.hbm_ovf_exp_c1->patch_addr(1, fp8_w13_addr_[l] + uint64_t(e) * w13_stride);
                    pf.hbm_ovf_exp_c1->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                    pf.hbm_ovf_exp_c1->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                    if (use_moe_fp8_143_) {
                        pf.hbm_ovf_exp_c1->patch_addr(4, sc_.moe_exp_sx + uint64_t(e) * 256ull * 4ull);
                        pf.hbm_ovf_exp_c1->patch_addr(5, sc_.moe_act_exp + uint64_t(e) * da_stride);
                        pf.hbm_ovf_exp_c1->patch_addr(6, sc_.moe_exp_as + uint64_t(e) * 64ull * 256ull * 4ull);
                        pf.hbm_ovf_exp_c1->patch_addr(7, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                        pf.hbm_ovf_exp_c1->patch_addr(8, sc_.moe_y_w2 + uint64_t(e) * dy2_stride);
                        pf.hbm_ovf_exp_c1->patch_srf(0, uint32_t(e));
                    } else {
                        pf.hbm_ovf_exp_c1->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * da_stride);
                        pf.hbm_ovf_exp_c1->patch_addr(5, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                        pf.hbm_ovf_exp_c1->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * dy2_stride);
                    }
                    pf.hbm_ovf_exp_c1->run();
                }
                if (use_moe_fp8_143_) {
                    red_ovf->patch_srf(0, uint32_t(l * e_loc));
                    DirectPlan* rfl[1] = {red_ovf};
                    rt_.flush_patches(rfl);
                }
                if (is_last_pass) return red_ovf;
                red_ovf->run();
            }
            return red_ovf;
        }
        if (!is_dp) return pass1_pl;
        pass1_pl->run();
        for (uint32_t m_start = dyn_m_cap; m_start < uint32_t(max_raw_cnt); m_start += dyn_m_cap) {
            const bool is_last_pass = (m_start + dyn_m_cap >= uint32_t(max_raw_cnt));
            pf.moe_gather_ovf_dp->patch_srf(0, dyn_m_cap | ((m_start >> 4) << 24));
            pf.moe_gather_ovf_dp->run();
            j13_a.clear(); j2_a.clear();
            for (int tier = 0; tier < n_tiers_13; ++tier) {
                const MmeTemplate* tm13 = tm13_tab[tier];
                for (int e = 0; e < e_loc; ++e) {
                    const int cnt = std::min(int(dyn_m_cap), cnt_raw[e * 64 + 1] - int(m_start));
                    if (cnt <= 0) continue;
                    const int et = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                    if (et != tier) continue;
                    j13_a.push_back({tm13, sc_.moe_x_exp + uint64_t(e) * dx_stride,
                                     fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                     sc_.moe_y_w13 + uint64_t(e) * dy13_stride, 0});
                }
            }
            for (int tier = 0; tier < n_tiers_2; ++tier) {
                const MmeTemplate* tm2 = tm2_tab[tier];
                for (int e = 0; e < e_loc; ++e) {
                    const int cnt = std::min(int(dyn_m_cap), cnt_raw[e * 64 + 1] - int(m_start));
                    if (cnt <= 0) continue;
                    const int cnt_w2 = w2_hilo_pf ? (2 * cnt) : cnt;
                    const int et = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : 5))));
                    if (et != tier) continue;
                    j2_a.push_back({tm2, sc_.moe_act_exp + uint64_t(e) * da_stride,
                                    fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                    sc_.moe_y_w2 + uint64_t(e) * dy2_stride, 0});
                }
            }
            pf.dyn_moe_set->reset();
            const uint32_t c13 = pf.dyn_moe_set->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t c2  = pf.dyn_moe_set->set_stage(1u, j2_a,  true, 24u, 3u, rt_.sob_base() + 2u);
            pf.dyn_moe_set->upload();
            pf.dyn_moe_exec_ovf_dp->set_dyn_wait(0, c13);
            pf.dyn_moe_exec_ovf_dp->set_dyn_wait(1, c2);
            if (is_last_pass) return pf.dyn_moe_exec_ovf_dp.get();
            pf.dyn_moe_exec_ovf_dp->run();
        }
        return pf.dyn_moe_exec_ovf_dp.get();
    };

    if (kv_.paged_idx) {
        if (!dp_mode && kv_slot >= 0 && kv_slot == dummy_sink_slot_ && kv_.idx_pool.has_sink_frame()) {
            throw std::logic_error("dsv41: dummy_sink_slot forbidden in dp_mode=false prefill (cross-DP SP/AR requires exact idx_k)");
        }
        const int pos0_m = sp4_mode ? (start_pos - cfg_.rank * T) : start_pos;
        const int len_m = sp4_mode ? (cfg_.world_size * T) : T;
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_slot, pos0_m, pos0_m + len_m)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split during prefill (slot=" +
                                     std::to_string(kv_slot) + ", tokens=" +
                                     std::to_string(pos0_m + len_m) + ")");
        }
        if (!ensure_idx_mapped(kv_slot, pos0_m + len_m)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted during prefill (slot=" +
                                     std::to_string(kv_slot) + ", tokens=" +
                                     std::to_string(pos0_m + len_m) + ")");
        }
    }
    {
        const int pos0_m = sp4_mode ? (start_pos - cfg_.rank * T) : start_pos;
        const int len_m = sp4_mode ? (cfg_.world_size * T) : T;
        set_slot_kv_seq_len(kv_slot, std::max(slot_kv_seq_len(kv_slot), pos0_m + len_m));
    }
    const bool use_tiled_mme_idx = (!kv_.compact_idx || kv_.index_mirror);
    if (kv_.index_mirror) {
        ensure_idx_mirror(kv_slot, start_pos);
    }
    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool l20_compress_only = true;
    const bool sp4_dev_chain = sp4_mode && use_t2 && use_sp4_dev_chain_ && (!tp4_fsdp_sp4 || use_t2_tp);
    const int pf_prof = env_int_or("G2M_PF_PROFILE", 0);
    const bool pf_prof3 = (pf_prof >= 3);
    const bool pf_prof4 = (pf_prof >= 4);
    constexpr bool pf_diag_union = false;
    constexpr bool pf_dump_routes = false;
    double pr_agkv = 0.0, pr_idx = 0.0, pr_pre_moe = 0.0, pr_moe_hbm = 0.0, pr_moe_sram = 0.0, pr_moe_ovf = 0.0, pr_rs_post = 0.0;
    double p3_eng_host = 0.0, p3_qkv = 0.0, p3_agkv_hcl = 0.0, p3_mir = 0.0, p3_idx = 0.0, p3_att = 0.0, p3_post_attn = 0.0;
    double p3_idx_unp = 0.0, p3_idx_mme = 0.0, p3_idx_tk = 0.0;
    double p3_agmoe = 0.0, p3_shup = 0.0, p3_route = 0.0, p3_moecpu = 0.0, p3_moegath = 0.0, p3_moehbm = 0.0;
    double p3_moesram13 = 0.0, p3_moesram2 = 0.0, p3_moered = 0.0, p3_rs = 0.0, p3_shdn = 0.0, p3_post = 0.0;
    double p3_setup = 0.0;
    double p3_hk_ing = 0.0, p3_hk_try = 0.0, p3_hk_sub_remap = 0.0, p3_hk_sub_att = 0.0;
    int p3_hk_sub_cnt = 0;
    if (pf_prof3) p3_setup = now_ms() - t0;
    const uint32_t trace_step_pf = kv_trace_.enabled() ? kv_trace_.next_step_id() : 0u;
    int pr_ovf_layers = 0, pr_ovf_passes = 0, pr_max_cnt = 0, pr_hbm_ovf_layers = 0;
    int unpacked_kv_owner = -1;
    int unpacked_kv_slot = -1;
    uint64_t unpacked_kv_buf = 0ull;
    KvHbmRegion unpacked_kv_reg = KvHbmRegion::Decode;
    int unpacked_kv_clen = 0;
    const uint64_t sp4_kv_dst = sc_.sp4_kv_glob + (pf.linear_win ? uint64_t(kWinSize) * kHeadDim * 2ull : 0ull);
    const int pos0_chunk = sp4_mode ? (start_pos - cfg_.rank * T) : start_pos;
    const int macro_chunk_len = sp4_mode ? (cfg_.world_size * T) : T;
    const int chunk_end_pos = pos0_chunk + macro_chunk_len;
    const int stage_upg_tokens =
        (cur_prefill_total_hint_ >= chunk_end_pos && cur_prefill_total_hint_ <= kv_.stage_max_seq)
            ? cur_prefill_total_hint_
            : chunk_end_pos;
    if (host_kv_.enabled()) {
        bool local_in_st = (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) && kv_.prefill_stage_active();
        bool local_need_grow = false;
        if (local_in_st) {
            int need_r2 = 0, need_r1 = 0;
            KvGeometry::stage_caps_for_tokens(chunk_end_pos, need_r2, need_r1);
            local_need_grow = (need_r2 > kv_.stage_cmp_cap(0) || need_r1 > kv_.stage_cmp_cap(3));
        }
        if (!dp_mode && comm_ && cfg_.world_size > 1) {
            const bool all_in_st = all_ranks_agree_and(local_in_st);
            if (!all_in_st) {
                if (local_in_st) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                }
            } else if (!all_ranks_agree_and(!local_need_grow)) {
                const bool local_grow =
                    local_need_grow
                        ? (host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                       stage_upg_tokens) &&
                           kv_.prefill_stage_active())
                        : true;
                if (!all_ranks_agree_and(local_grow)) {
                    if (kv_.prefill_stage_active()) {
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                    }
                }
            }
        } else if (local_need_grow) {
            (void)host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens);
        }
    }
    bool union_seg_ok = false;
    bool host_kv_subbatch = false;
    bool use_stage = host_kv_.enabled() &&
                     (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) &&
                     kv_.prefill_stage_active();
    // Phase 5 W1.2 Fix #2: Linear non-wrapped Decode chunk (e.g. R_dec >= prompt_len) shares
    // PrefillStage's zero-remap, SP4 dev-chain, async Engram, and async PDMA D2H ingest fast paths!
    bool linear_decode = false;
    if (host_kv_.enabled() && !use_stage && host_kv_.slot_region(kv_slot) == KvHbmRegion::Decode) {
        const int end_pos = pos0_chunk + macro_chunk_len;
        linear_decode = true;
        for (int s = 0; s < 4; ++s) {
            const int r = (s < 3) ? 2 : 1;
            const int end_rows = (end_pos + r - 1) / r;
            if (!host_kv_.identity_resident(s, kv_slot) || end_rows > kv_.cmp_hbm_cap(s)) {
                linear_decode = false;
                break;
            }
        }
    }
    if (host_kv_.enabled() && !use_stage && !dp_mode && comm_ && cfg_.world_size > 1) {
        linear_decode = all_ranks_agree_and(linear_decode);
    }
    auto is_linear_cmp = [&]() -> bool {
        return use_stage || linear_decode;
    };
    auto cmp_reg = [&]() -> KvHbmRegion {
        return use_stage ? KvHbmRegion::PrefillStage : KvHbmRegion::Decode;
    };
    uint32_t pending_stage_d2h_credits = 0u;
    struct StageD2hDrainGuard {
        DirectRuntime& rt;
        uint32_t& credits;
        ~StageD2hDrainGuard() {
            if (credits > 0u) {
                try { rt.wait_host_credits(credits); } catch (...) {}
                credits = 0u;
            }
        }
    } stage_d2h_guard{rt_, pending_stage_d2h_credits};
    auto drain_stage_d2h = [&]() {
        if (pending_stage_d2h_credits > 0u) {
            rt_.wait_host_credits(pending_stage_d2h_credits);
            pending_stage_d2h_credits = 0u;
        }
    };
    std::vector<int32_t> u_cnt_host(size_t(std::max(16, T / 16)) * 64u, 0);
    max_layers = std::clamp(max_layers, 1, 40);
    const bool async_eng = use_pf_async_engram_ && (!host_kv_.enabled() || is_linear_cmp());
    const uint64_t eng_bytes = uint64_t(T) * 6144ull * 2ull;
    const uint64_t eng_l1_off = sc_.engram_emb_l1 - sc_.arena->address();
    const uint64_t eng_l14_off = sc_.engram_emb_l14 - sc_.arena->address();
    bool l1_dma_pending = false;
    bool l14_dma_pending = false;

    // Phase 2 Step 2.2: Non-splitting interior SWA checkpoint capture (Rank 0 only, pf2048/pf1024 linear_win first chunk!)
    // Captures up to 3 interior checkpoints (e.g. {2048, 4096, 6144}) directly from sp4_kv_dst overlapped behind MoE!
    int cap_pts[3] = {};
    int cap_cnt = 0;
    if (sp4_mode && pf.linear_win && cfg_.rank == 0 && pos0_chunk == 0 && max_layers >= 21 &&
        use_prefix_compact_swa_ && !interior_cap_pos_.empty()) {
        for (int p : interior_cap_pos_) {
            if (p >= PrefixKvLayout::kBlockTokens && p < macro_chunk_len &&
                (p % PrefixKvLayout::kBlockTokens) == 0 && cap_cnt < 3) {
                cap_pts[cap_cnt++] = p;
            }
        }
        if (cap_cnt > 0) {
            ensure_prefix_stage_bufs(/*double_buf=*/false);
        }
    }
    bool interior_dma_pending = false;
    constexpr uint64_t kCapSwaRows = uint64_t(PrefixKvLayout::kSwaActRows);
    constexpr uint64_t kCapPointLayerBytes = kCapSwaRows * uint64_t(kHeadDim) * 2ull;  // 137,216 B
    const uint64_t kCapPointStride = uint64_t(PrefixKvLayout::kNumEncLayers) * kCapPointLayerBytes;
    auto sync_interior_dma = [&]() {
        if (interior_dma_pending) {
            prefix_stage_ev_[0]->synchronize();
            interior_dma_pending = false;
        }
    };
    auto launch_interior_dma = [&](int layer_id) {
        if (cap_cnt <= 0 || layer_id < 0 || layer_id >= PrefixKvLayout::kNumEncLayers) return;
        const uint64_t sp4_dst_off = sp4_kv_dst - sc_.arena->address();
        for (int ci = 0; ci < cap_cnt; ++ci) {
            const uint64_t src_off = sp4_dst_off + uint64_t(cap_pts[ci] - int(kCapSwaRows)) * uint64_t(kHeadDim) * 2ull;
            const uint64_t dst_off = uint64_t(ci) * kCapPointStride + uint64_t(layer_id) * kCapPointLayerBytes;
            syn_st_.download(*sc_.arena, src_off, *prefix_stage_buf_[0], dst_off, kCapPointLayerBytes);
        }
        prefix_stage_ev_[0]->record(syn_st_);
        interior_dma_pending = true;
    };
    if (async_eng && max_layers > 1 && has_prefetched_l1) {
        const double te0 = pf_prof3 ? now_ms() : 0.0;
        lookahead->fut_l1.get();
        lookahead->ready_pos = -1;
        lookahead->ready_len = 0;
        syn_st_.upload(*cur_l1_buf, 0, *sc_.arena, eng_l1_off, eng_bytes);
        l1_dma_pending = true;
        if (max_layers > 14) {
            fut_l14 = std::async(std::launch::async, [&]() {
                engram_->prefetch_bf16(1, h_l14.data(), T);
                engram_->gather_bf16(1, h_l14.data(), T, h_engram_l14_->as<uint16_t>());
            });
        }
        if (pf_prof3) p3_eng_host += (now_ms() - te0);
    }
    if (tp4_fsdp_sp4 && tpc) {
        tpc->all_gather(bf16_wqb_addr_[0], sc_.sp4_w_wob, 8192ull * kQLora, hcclBfloat16);
        tpc->synchronize();
        sp4_unpack_wqb_->run();
    }
    bool has_ev_wqb = false;
    for (int l = 0; l < max_layers; ++l) {
        // Drain any prior layer's async PrefillStage zero-copy D2H BEFORE layer l emits any host_sob work!
        drain_stage_d2h();
        const bool use_dec_hl = (dec_pf != nullptr) &&
            ((pf_dec_hilo_mode_ == 1 && l >= 21) ||
             (pf_dec_hilo_mode_ == 2 && (l >= 21 || Dsv41KvCache::kv_src_slot(l) >= 0)) ||
             (pf_dec_hilo_mode_ == 3 && (l <= 1 || l >= 21 || Dsv41KvCache::kv_src_slot(l) >= 0)) ||
             (pf_dec_hilo_mode_ == 4 && (l <= 1 || l >= 21)) ||
             (pf_dec_hilo_mode_ == 5 && (l <= 1)));
        Prefill128Plans& pf = use_dec_hl ? *dec_pf : pf_outer;
        if (l == 1) {
            const double te0 = pf_prof3 ? now_ms() : 0.0;
            if (l1_dma_pending) {
                syn_st_.synchronize();
                l1_dma_pending = false;
            } else {
                if (has_prefetched_l1) {
                    lookahead->fut_l1.get();
                    lookahead->ready_pos = -1;
                    lookahead->ready_len = 0;
                } else {
                    fut_l1_local.get();
                }
                if (async_eng) {
                    syn_st_.upload(*cur_l1_buf, 0, *sc_.arena, eng_l1_off, eng_bytes);
                    syn_st_.synchronize();
                } else {
                    rt_.pdma_h2d_sync(cur_l1_buf->data(), sc_.engram_emb_l1, uint32_t(eng_bytes));
                }
            }
            if (!fut_l14.valid() && max_layers > 14) {
                fut_l14 = std::async(std::launch::async, [&]() {
                    engram_->prefetch_bf16(1, h_l14.data(), T);
                    engram_->gather_bf16(1, h_l14.data(), T, h_engram_l14_->as<uint16_t>());
                });
            }
            if (pf_prof3) p3_eng_host += (now_ms() - te0);
        } else if (l == 10 && async_eng && max_layers > 14 && fut_l14.valid()) {
            const double te0 = pf_prof3 ? now_ms() : 0.0;
            fut_l14.get();
            syn_st_.upload(*h_engram_l14_, 0, *sc_.arena, eng_l14_off, eng_bytes);
            l14_dma_pending = true;
            if (pf_prof3) p3_eng_host += (now_ms() - te0);
        } else if (l == 14) {
            const double te0 = pf_prof3 ? now_ms() : 0.0;
            if (l14_dma_pending) {
                syn_st_.synchronize();
                l14_dma_pending = false;
            } else {
                fut_l14.get();
                if (async_eng) {
                    syn_st_.upload(*h_engram_l14_, 0, *sc_.arena, eng_l14_off, eng_bytes);
                    syn_st_.synchronize();
                } else {
                    rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(eng_bytes));
                }
            }
            // Launch NEXT chunk's L1 Engram lookahead behind L14..L39 (~60 ms >> ~5 ms -> 0 ms stall!)
            if (lookahead && lookahead->next_chunk_pos >= 0 && lookahead->next_chunk_len > 0) {
                const int next_pos = lookahead->next_chunk_pos;
                const int next_len = lookahead->next_chunk_len;
                lookahead->ready_pos = next_pos;
                lookahead->ready_len = next_len;
                lookahead->buf_idx = cur_buf_idx ^ 1;
                lookahead->fut_l1 = std::async(std::launch::async, [this, kv_slot, next_pos, next_len, alt_l1_buf]() {
                    std::vector<int64_t> hn(size_t(next_len) * 24);
                    engram_->compute_hashes(0, comp_hist_[size_t(kv_slot)], next_pos, next_len, hn.data());
                    engram_->prefetch_bf16(0, hn.data(), next_len);
                    engram_->gather_bf16(0, hn.data(), next_len, alt_l1_buf->as<uint16_t>());
                });
            }
            if (pf_prof3) p3_eng_host += (now_ms() - te0);
        }

        const auto& la = laddr_[l];
        const int db = l & 1;
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_src = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const bool is_idx_src = Dsv41KvCache::is_index_source(l);
        const bool all_sh768 = (ratio == 2) ? all_sh768_r2 : all_sh768_r1;
        const bool need_dfly_save = dfly2_enabled_ && compute_logits && (l == 28 || l == 32 || l == 36);
        const bool need_idx = (ratio > 0) && is_idx_src && (!all_sh768 || need_dfly_save);
        const bool stop_after_l20_comp = l20_compress_only && (l == 20) && (max_layers == 21) &&
                                         !compute_logits && !seed_dspark && !out_prompt_logprobs;
        bool stage_ingest_pending = false;
        int stage_ing_start = 0;
        int stage_ing_count = 0;
        auto launch_stage_d2h = [&](bool post_signal_host = false) -> bool {
            if (!stage_ingest_pending) return false;
            stage_ingest_pending = false;
            const double thi0 = pf_prof3 ? now_ms() : 0.0;
            if (host_kv_.can_ingest_stage_async(rt_, kv_, kv_src, kv_slot, stage_ing_start, stage_ing_count)) {
                pending_stage_d2h_credits += host_kv_.submit_ingest_stage_async(
                    rt_, syn_st_, kv_, kv_src, kv_slot, stage_ing_start, stage_ing_count);
                if (pf_prof3) {
                    if (post_signal_host) {
                        rt_.wait_host_credits(1u + pending_stage_d2h_credits);
                        pending_stage_d2h_credits = 0u;
                        p3_hk_ing += (now_ms() - thi0);
                        return true;
                    }
                    drain_stage_d2h();
                    p3_hk_ing += (now_ms() - thi0);
                }
                return false;
            }
            // Synchronous fallback waits on s.host_sob: drain any in-flight post_pl/D2H credits FIRST
            // so pdma_d2h_*_sync never races with post_pl's s.host_sob credit!
            bool drained_post = false;
            if (post_signal_host) {
                rt_.wait_host_credits(1u + pending_stage_d2h_credits);
                pending_stage_d2h_credits = 0u;
                drained_post = true;
            } else {
                drain_stage_d2h();
            }
            host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, kv_slot, stage_ing_start, stage_ing_count);
            if (pf_prof3) p3_hk_ing += (now_ms() - thi0);
            return drained_post;
        };

        pre_chain.clear();
        flush_list.clear();
        auto tag_pf = [&](DirectPlan* pl, const char* stg) {
            if (cap_ticks && pl) {
                pl->rebind_tick_slots(std::string("pf_") + stg + "_L" + std::to_string(l));
            }
        };
        if (tp4_fsdp_sp4 && l > 0 && !stop_after_l20_comp) {
            tag_pf(sp4_unpack_wqb_.get(), "unpack_wqb");
            pre_chain.push_back(sp4_unpack_wqb_.get());
        }

        if (dspark_enabled_ && seed_dspark && l >= 37 && l <= 39 && pf.hmean) {
            pf.hmean->patch_srf(0, uint32_t(l - 37));
            pre_chain.push_back(pf.hmean.get());
            flush_list.push_back(pf.hmean.get());
        }
        if (l == 1 || l == 14) {
            const int eng_i = (l == 1) ? 0 : 1;
            const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
            const int eng_k = layer_dense_hilo(l, kDenseHiloBitEng, (pf_hilo_mask_ & 1) != 0) ? 1 : 0;
            DirectPlan* eng_pl = (use_fp8_engwkv_ && pf.engram_var[eng_k]) ? pf.engram_var[eng_k].get() : pf.engram.get();
            eng_pl->patch_addr(0, emb_addr);
            if (use_mxfp8_engwkv_) {
                eng_pl->patch_addr(1, shared_w_->addr((l == 1) ? "l1.engram.wkv.w" : "l14.engram.wkv.w"));
                eng_pl->patch_addr(3, shared_w_->addr((l == 1) ? "l1.engram.wkv.s" : "l14.engram.wkv.s"));
            } else {
                eng_pl->patch_addr(1, bf16_engwkv_addr_[eng_i]);
                if (use_fp8_engwkv_) eng_pl->patch_addr(3, f8_engwkv_scale_addr_[eng_i]);
                else if (T >= 1024) {
                    eng_pl->patch_addr(4, emb_addr + 512ull * 6144ull * 2ull);
                    if (T == 2048) {
                        eng_pl->patch_addr(5, emb_addr + 1024ull * 6144ull * 2ull);
                        eng_pl->patch_addr(6, emb_addr + 1536ull * 6144ull * 2ull);
                    }
                }
            }
            eng_pl->patch_addr(2, la.engram_qk_w);
            tag_pf(eng_pl, "engram");
            pre_chain.push_back(eng_pl);
            flush_list.push_back(eng_pl);
        }

        // Linear-window SP4 head copy on rank 0: copies previous macro-chunk's last 128 win_kv rows -> sp4_kv_glob[0..127]
        const int pos0 = sp4_mode ? (start_pos - cfg_.rank * T) : start_pos;
        if (sp4_mode && pf.linear_win && cfg_.rank == 0 && pos0 > 0 && !stop_after_l20_comp) {
            if (kv_.compact_win) {
                pf.sp4_win_head_copy->patch_addr(0, kv_.win_addr(l, kv_slot) + uint64_t(kWinSize) * 512ull);
                pf.sp4_win_head_copy->patch_addr(1, kv_.win_sc_addr(l, kv_slot) + uint64_t(kWinSize) * 16ull);
            } else {
                pf.sp4_win_head_copy->patch_addr(0, kv_.win_addr(l, kv_slot) + uint64_t(kWinSize) * kHeadDim * 2ull);
            }
            tag_pf(pf.sp4_win_head_copy.get(), "win_head_copy");
            pre_chain.push_back(pf.sp4_win_head_copy.get());
            flush_list.push_back(pf.sp4_win_head_copy.get());
        }

        const int clen_l_chk = (ratio == 2) ? ((start_pos + T) >> 1) : (start_pos + T);
        if (kv_src >= 0 || (!sc_.pf_cmp_kv_f8_persist_dedicated && need_idx)) {
            unpacked_kv_owner = -1;
            unpacked_kv_slot = -1;
        }
        const bool l_wqkv_hilo = layer_dense_hilo(l, kDenseHiloBitWqkv, (pf_hilo_mask_ & 2) != 0);
        const bool l_wqb_hilo  = layer_dense_hilo(l, kDenseHiloBitWqb,  (pf_hilo_mask_ & 4) != 0);
        const int qkv_k = (l_wqkv_hilo ? 2 : 0) | (l_wqb_hilo ? 1 : 0);
        const int wqb_k = l_wqb_hilo ? 1 : 0;
        DirectPlan* qkv_base_pl     = pf.qkv_var[qkv_k]     ? pf.qkv_var[qkv_k].get()     : pf.qkv.get();
        DirectPlan* qkv_idx_base_pl = pf.qkv_idx_var[qkv_k] ? pf.qkv_idx_var[qkv_k].get() : pf.qkv_idx.get();
        DirectPlan* q_proj_base_pl     = pf.q_proj_var[wqb_k]     ? pf.q_proj_var[wqb_k].get()     : pf.q_proj.get();
        DirectPlan* q_proj_idx_base_pl = pf.q_proj_idx_var[wqb_k] ? pf.q_proj_idx_var[wqb_k].get() : pf.q_proj_idx.get();
        DirectPlan* idx_prep_base_pl       = pf.idx_prep_var[wqb_k]       ? pf.idx_prep_var[wqb_k].get()       : pf.idx_prep.get();
        DirectPlan* idx_prep_nomme_base_pl = pf.idx_prep_nomme_var[wqb_k] ? pf.idx_prep_nomme_var[wqb_k].get() : pf.idx_prep_nomme.get();
        const bool fuse_idx_qb_l = need_idx && !stop_after_l20_comp && (clen_l_chk > kIdxTopK) &&
                                   (bf16_idxqb_addr_[l] != 0ull) && (idx_prep_nomme_base_pl != nullptr) &&
                                   (q_proj_base_pl ? (q_proj_idx_base_pl != nullptr) : (qkv_idx_base_pl != nullptr));
        DirectPlan* q_proj_act = (q_proj_base_pl != nullptr)
                                     ? (fuse_idx_qb_l ? q_proj_idx_base_pl : q_proj_base_pl)
                                     : nullptr;
        DirectPlan* idx_prep_act = (idx_prep_base_pl != nullptr)
                                       ? (fuse_idx_qb_l ? idx_prep_nomme_base_pl : idx_prep_base_pl)
                                       : nullptr;
        // QKV (L20 prefix-only skips Q-branch & HC via pf.qkv_kv_only!)
        if (stop_after_l20_comp && pf.qkv_kv_only) {
            auto& qk = *pf.qkv_kv_only;
            qk.patch_addr(0, la.attn_norm);
            qk.patch_addr(1, bf16_wkv_addr_[l]);
            qk.patch_addr(2, la.kv_norm);
            if (!pf.linear_win) {
                qk.patch_addr(3, kv_.win_addr(l, kv_slot));
                if (kv_.compact_win) qk.patch_addr(5, kv_.win_sc_addr(l, kv_slot));
            }
            if (use_fp8_wkv_) qk.patch_addr(4, f8_wkv_scale_addr_[l]);
            tag_pf(&qk, "qkv_kvonly");
            pre_chain.push_back(&qk);
            flush_list.push_back(&qk);
        } else {
            auto& q = *(fuse_idx_qb_l && !q_proj_act ? qkv_idx_base_pl : qkv_base_pl);
            q.patch_addr(0, use_mme_hcmix ? bf16_hc_attn_fn_[l] : la.hc_attn_fn);
            q.patch_addr(1, la.hc_attn_scale);
            q.patch_addr(2, la.hc_attn_base);
            q.patch_addr(3, la.attn_norm);
            q.patch_addr(4, pf.use_v41f_wqkv ? f8_wqkv_addr_[l] : bf16_wqa_addr_[l]);
            if (!pf.use_v41f_wqkv) q.patch_addr(5, bf16_wkv_addr_[l]);
            q.patch_addr(6, la.q_norm);
            q.patch_addr(7, la.kv_norm);
            q.patch_addr(9, (ratio > 0) ? cos_cmp : cos_win);
            q.patch_addr(10, (ratio > 0) ? sin_cmp : sin_win);
            if (!pf.linear_win) {
                q.patch_addr(11, kv_.win_addr(l, kv_slot));
                if (kv_.compact_win) q.patch_addr(15, kv_.win_sc_addr(l, kv_slot));
            }
            if (use_fp8_wqa_) q.patch_addr(13, f8_wqa_scale_addr_[l]);
            if (use_fp8_wkv_) q.patch_addr(14, f8_wkv_scale_addr_[l]);
            if (q_proj_act) {
                auto& qp = *q_proj_act;
                qp.patch_addr(0, tp4_fsdp_sp4 ? sc_.sp4_w_wqb : bf16_wqb_addr_[l]);
                qp.patch_addr(1, (ratio > 0) ? cos_cmp : cos_win);
                qp.patch_addr(2, (ratio > 0) ? sin_cmp : sin_win);
                if (use_hbm_fp8_dense_) qp.patch_addr(3, f8_wqb_scale_addr_[l]);
                if (fuse_idx_qb_l) qp.patch_addr(4, bf16_idxqb_addr_[l]);
                tag_pf(&qp, fuse_idx_qb_l ? "q_proj_idx" : "q_proj");
                flush_list.push_back(&qp);
            } else {
                q.patch_addr(8, tp4_fsdp_sp4 ? sc_.sp4_w_wqb : bf16_wqb_addr_[l]);
                if (use_hbm_fp8_dense_) q.patch_addr(12, f8_wqb_scale_addr_[l]);
                if (fuse_idx_qb_l) q.patch_addr(16, bf16_idxqb_addr_[l]);
            }
            tag_pf(&q, (fuse_idx_qb_l && !q_proj_act) ? "qkv_idx" : "qkv");
            pre_chain.push_back(&q);
            flush_list.push_back(&q);
            if (!sp4_mode && q_proj_act) pre_chain.push_back(q_proj_act);
        }

        // Compressor
        if (kv_src >= 0) {
            const KvHbmRegion cur_reg = cmp_reg();
            const uint32_t mod_cap = (kv_.host_offload && !use_stage) ? uint32_t(kv_.cmp_hbm_cap(kv_src)) : 0u;
            if (ratio == 2) {
                auto& cp = *pf.comp_r2;
                cp.patch_addr(0, la.comp_wkv);
                cp.patch_addr(1, la.comp_wgate);
                cp.patch_addr(2, kv_.comp_kv_addr(kv_src, kv_slot));
                cp.patch_addr(3, kv_.comp_sc_addr(kv_src, kv_slot));
                cp.patch_addr(4, la.comp_norm);
                cp.patch_addr(5, la.idx_wk);
                cp.patch_addr(6, la.idx_k_norm);
                if (kv_.paged_idx) {
                    cp.patch_addr(7, kv_.idx_pool.pt_dev_addr(kv_src));
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(7, kv_.idx_addr(kv_src, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(10, kv_.idx_sc_addr(kv_src, kv_slot));
                }
                cp.patch_addr(8, kv_.region_cmp_addr(cur_reg, kv_src, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(9, kv_.region_cmp_sc_addr(cur_reg, kv_src, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                tag_pf(&cp, "comp_r2");
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            } else {
                auto& cp = *pf.comp_r1;
                if (kv_.paged_idx) {
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(0, kv_.idx_addr(3, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(3, kv_.idx_sc_addr(3, kv_slot));
                }
                cp.patch_addr(1, kv_.region_cmp_addr(cur_reg, 3, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(2, kv_.region_cmp_sc_addr(cur_reg, 3, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                tag_pf(&cp, "comp_r1");
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            }
            // P0-8: Invalidate Route 1C sidecar pages overwritten by local comp_r2/comp_r1.
            if (kv_.paged_idx && T > 0) {
                r1c_invalidate_slot_pages(kv_src, kv_slot, start_pos / ratio,
                                          (start_pos + T + ratio - 1) / ratio);
            }
        }

        // SP4 Phase P3-3 / P7-1: replicate local kv_cur (+ cmp_kv/idx_k on kv_src layers) across all 4 ranks before attention.
        // With G2M_SP4_DEV_CHAIN=1 (Tier-2 Long-SO): 0 Host syncs around all_gather, and overlaps q_proj+idx_prep with all_gather!
        bool early_idx_prep = false;
        bool idx_prep_launched = false;
        if (sp4_mode && !pf_prof3 && sp4_dev_chain && !stop_after_l20_comp && pf.q_proj && pf.idx_prep &&
            need_idx && !all_sh768 && (!host_kv_.enabled() || is_linear_cmp() || kv_src < 0)) {
            const uint32_t cm0 = (all_sh768_r1 || max_layers <= 21) ? 0u : ((l == 20) ? 1u : ((l > 20) ? 2u : 0u));
            const int clm0 = (ratio == 2) ? ((start_pos + T) >> 1) : (start_pos + T);
            const uint32_t mcl0 = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const bool cand_mme0 = use_pf_cand_mme_ && (start_pos >= pf_cand_mme_min_pos_) &&
                                   ((T % 8) == 0) && (pf.idx_scores_stride == sc_.idx_scores_stride) &&
                                   (mme_d_idx_dot_t1_8192_.signal_count > 0);
            if (l > 20 && cm0 == 2u && cand_mme0) {
                early_idx_prep = true;
            } else if (l > 20 && cm0 == 2u && clm0 > 16384 && use_pf_cand_l24_ && pf.idx_score_r1) {
                early_idx_prep = false;
            } else if (use_tiled_mme_idx && clm0 <= 4096 && (use_pf_idx_fp8_ || mcl0 >= 4096u)) {
                early_idx_prep = true;
            } else if (use_tiled_mme_idx) {
                uint32_t bt0 = (pf.idx_mme_8192[0] != nullptr)
                                   ? 8192u
                                   : ((pf.idx_mme_4096[0] != nullptr) ? 4096u : 2048u);
                const bool ds0 = use_pf_stream_idx_ && (clm0 > 65536);
                const uint32_t mc0 = std::min(mcl0, pf.idx_scores_stride);
                uint32_t rc0 = ((uint32_t(clm0) + bt0 - 1u) / bt0) * bt0;
                if (!use_pf_idx_fp8_ && !ds0 && rc0 > mc0 && bt0 == 8192u && pf.idx_mme_4096[0] != nullptr) {
                    bt0 = 4096u;
                    rc0 = ((uint32_t(clm0) + 4095u) / 4096u) * 4096u;
                }
                if (!use_pf_idx_fp8_ && !ds0 && T < 2048 && rc0 > mc0 && bt0 == 4096u && pf.idx_mme_2048[0] != nullptr) {
                    bt0 = 2048u;
                    rc0 = ((uint32_t(clm0) + 2047u) / 2048u) * 2048u;
                }
                early_idx_prep = (use_pf_idx_fp8_ || ds0 || rc0 <= mc0) &&
                                 (bt0 != 2048u || pf.idx_mme_2048[0] != nullptr);
            }
            if (early_idx_prep) {
                if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                idx_prep_act->patch_addr(1, la.idx_wproj);
                if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                tag_pf(idx_prep_act, fuse_idx_qb_l ? "idx_prep_nm" : "idx_prep");
                flush_list.push_back(idx_prep_act);
            }
        }
        const uint64_t sink_dst_l = (!stop_after_l20_comp && sc_.cur_attn_sink != 0) ? sc_.cur_attn_sink : 0ull;
        const void* sink_src_l = sink_dst_l ? static_cast<const void*>(host_attn_sink_full_[l]) : nullptr;
        const size_t sink_bytes_l = sink_dst_l ? sizeof(host_attn_sink_full_[l]) : 0u;
        bool has_ev_kv = false;
        HclSyncInfo ev_kv{};
        bool has_ev_wo = false;
        HclSyncInfo ev_wo{};
        DirectPlan* sp4_overlap_pl = nullptr;
        if (sp4_mode) {
            const double t_ag0 = pf_prof ? now_ms() : 0.0;
            if (kv_src >= 0) {
                DirectPlan* stg_p = (ratio == 2) ? pf.sp4_stage_cmp_r2.get() : pf.sp4_stage_cmp_r1.get();
                tag_pf(stg_p, "sp4_stage_cmp");
                pre_chain.push_back(stg_p);
            }
            if (!pf_prof3 && sp4_dev_chain) {
                rt_.flush_patches_fence63(flush_list, sink_dst_l, sink_src_l, sink_bytes_l);
            } else {
                rt_.flush_patches_and_upload(flush_list, sink_dst_l, sink_src_l, sink_bytes_l);
            }
            if (has_ev_wqb && tpc) {
                tpc->synchronize();
                has_ev_wqb = false;
            }
            if (pf_prof3) {
                const double tq0 = now_ms();
                rt_.run_chain(pre_chain);
                p3_qkv += (now_ms() - tq0);
            } else if (sp4_dev_chain) {
                const uint64_t seq_kv = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_kv);
                if (tp4_fsdp_sp4 && is_dp2_tp4() && tpc) {
                    tpc->wait_long_so(rt_.hcl_out_long_so(), seq_kv);
                }
            } else {
                rt_.run_chain(pre_chain);
            }
            pre_chain.clear();
            flush_list.clear();

            const double thcl0 = pf_prof3 ? now_ms() : 0.0;
            sync_interior_dma();
            comm_->all_gather(sc_.kv_cur, sp4_kv_dst, size_t(T) * kHeadDim, hcclBfloat16);
            bool sp4_idx_scatter_needed = false;
            int sp4_idx_row0 = 0;
            int sp4_idx_nrows = 0;
            if (kv_src >= 0) {
                const KvHbmRegion cur_reg = cmp_reg();
                const int dst_cap = kv_.region_cmp_cap(cur_reg, kv_src);
                const size_t n_c = (ratio == 2) ? size_t(T / 2) : size_t(T);
                const uint64_t dst_row = (kv_.host_offload && !use_stage)
                                             ? uint64_t((pos0 / ratio) % dst_cap)
                                             : uint64_t(pos0 / ratio);
                if (kv_.host_offload && dst_row + n_c * size_t(cfg_.world_size) > uint64_t(dst_cap)) {
                    throw std::runtime_error("dsv41: SP4 host_kv all_gather would wrap past region_cmp_cap");
                }
                if (kv_.compact_cmp) {
                    comm_->all_gather(sc_.sp4_cmp_send,
                                      kv_.region_cmp_addr(cur_reg, kv_src, kv_slot) + dst_row * 256ull,
                                      n_c * 128ull, hcclBfloat16);
                    comm_->all_gather(sc_.sp4_cmp_sc_send,
                                      kv_.region_cmp_sc_addr(cur_reg, kv_src, kv_slot) + dst_row * 32ull,
                                      n_c * 16ull, hcclBfloat16);
                } else {
                    comm_->all_gather(sc_.sp4_cmp_send,
                                      kv_.cmp_addr(kv_src, kv_slot) + uint64_t(pos0 / ratio) * kHeadDim * 2ull,
                                      n_c * kHeadDim, hcclBfloat16);
                }
                if (kv_.compact_idx && kv_.paged_idx) {
                    const int row0 = pos0 / ratio;
                    const int n_c_all = int(n_c) * cfg_.world_size;
                    const int pg = row0 >> KvGeometry::kPageShift;
                    const int in_pg = row0 & (KvGeometry::kPageRows - 1);
                    if (in_pg + n_c_all <= KvGeometry::kPageRows) {
                        // Fast path (100% of aligned cold SP4 chunks): direct all_gather into mapped 544 KiB frame!
                        const int phys = kv_.idx_pool.phys_frame(kv_src, kv_slot, pg);
                        if (phys < 0 || kv_.idx_pool.allocator().is_sink_frame(phys)) {
                            throw std::runtime_error("dsv41: SP4 paged idx_k frame unmapped or sink (src=" +
                                                     std::to_string(kv_src) + ", slot=" + std::to_string(kv_slot) +
                                                     ", pg=" + std::to_string(pg) + ")");
                        }
                        comm_->all_gather(sc_.sp4_idx_send,
                                          kv_.idx_pool.frame_data_addr(phys) + uint64_t(in_pg) * 64ull,
                                          n_c * 32ull, hcclBfloat16);
                        comm_->all_gather(sc_.sp4_idx_sc_send,
                                          kv_.idx_pool.frame_sc_addr(phys) + uint64_t(in_pg) * 4ull,
                                          n_c * 2ull, hcclBfloat16);
                        // P0-8: Invalidate Route 1C sidecar page overwritten by SP4 same-page all_gather.
                        r1c_invalidate_slot_pages(kv_src, kv_slot, row0, row0 + n_c_all);
                    } else {
                        // Straddling cross-page SP4 continuation: gather into dedicated 544 KiB non-aliasing
                        // sc_.sp4_idx_gather staging then scatter across 8192-row page boundary via idx_page_scatter!
                        comm_->all_gather(sc_.sp4_idx_send, sc_.sp4_idx_gather, n_c * 32ull, hcclBfloat16);
                        comm_->all_gather(sc_.sp4_idx_sc_send,
                                          sc_.sp4_idx_gather + uint64_t(KvGeometry::kPageDataB),
                                          n_c * 2ull, hcclBfloat16);
                        sp4_idx_scatter_needed = true;
                        sp4_idx_row0 = row0;
                        sp4_idx_nrows = n_c_all;
                    }
                } else if (kv_.compact_idx) {
                    comm_->all_gather(sc_.sp4_idx_send,
                                      kv_.idx_addr(kv_src, kv_slot) + uint64_t(pos0 / ratio) * 64ull,
                                      n_c * 32ull, hcclBfloat16);
                    comm_->all_gather(sc_.sp4_idx_sc_send,
                                      kv_.idx_sc_addr(kv_src, kv_slot) + uint64_t(pos0 / ratio) * 4ull,
                                      n_c * 2ull, hcclBfloat16);
                } else {
                    comm_->all_gather(sc_.sp4_idx_send,
                                      kv_.idx_addr(kv_src, kv_slot) + uint64_t(pos0 / ratio) * kIdxDim * 2ull,
                                      n_c * kIdxDim, hcclBfloat16);
                }
            }
            if (!pf_prof3 && sp4_dev_chain && (!host_kv_.enabled() || is_linear_cmp() || kv_src < 0)) {
                ev_kv = comm_->record_long_so();
                has_ev_kv = true;
                if (sp4_idx_scatter_needed) {
                    patch_idx_page_scatter(kv_src, kv_slot, sp4_idx_row0, sp4_idx_nrows);
                    r1c_invalidate_slot_pages(kv_src, kv_slot, sp4_idx_row0, sp4_idx_row0 + sp4_idx_nrows);
                    pre_chain.push_back(idx_page_scatter_pl_.get());
                    flush_list.push_back(idx_page_scatter_pl_.get());
                }
                if (kv_src >= 0 && is_linear_cmp()) {
                    stage_ingest_pending = true;
                    stage_ing_start = pos0 / ratio;
                    stage_ing_count = ((ratio == 2) ? (T / 2) : T) * cfg_.world_size;
                }
                if (kv_src >= 0 && kv_.index_mirror && !kv_.stream_idx_mirror) {
                    const int n_c_all = ((ratio == 2) ? (T / 2) : T) * cfg_.world_size;
                    if (n_c_all > 0) {
                        patch_idx_unpack_seg(kv_src, kv_slot, pos0 / ratio, n_c_all, ratio, /*zero_base_dst=*/false);
                        pre_chain.push_back(idx_unpack_seg_[0].get());
                        flush_list.push_back(idx_unpack_seg_[0].get());
                    }
                }
            } else {
                comm_->synchronize();
                if (pf_prof3) p3_agkv_hcl += (now_ms() - thcl0);
                if (sp4_idx_scatter_needed) {
                    patch_idx_page_scatter(kv_src, kv_slot, sp4_idx_row0, sp4_idx_nrows);
                    r1c_invalidate_slot_pages(kv_src, kv_slot, sp4_idx_row0, sp4_idx_row0 + sp4_idx_nrows);
                    idx_page_scatter_pl_->run();
                }
                if (kv_src >= 0) {
                    const int n_c_all = ((ratio == 2) ? (T / 2) : T) * cfg_.world_size;
                    if (host_kv_.enabled()) {
                        if (is_linear_cmp()) {
                            stage_ingest_pending = true;
                            stage_ing_start = pos0 / ratio;
                            stage_ing_count = n_c_all;
                        } else {
                            const double thi0 = pf_prof3 ? now_ms() : 0.0;
                            host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, kv_slot, pos0 / ratio, n_c_all);
                            if (pf_prof3) p3_hk_ing += (now_ms() - thi0);
                        }
                    }
                    if (kv_.index_mirror && !kv_.stream_idx_mirror) {
                        const double tm0 = pf_prof3 ? now_ms() : 0.0;
                        sync_idx_mirror_range(kv_src, kv_slot, pos0 / ratio, n_c_all);
                        if (pf_prof3) p3_mir += (now_ms() - tm0);
                    }
                }
            }
            if (pf_prof) pr_agkv += (now_ms() - t_ag0);

            if (stop_after_l20_comp) {
                // Prefix-only L20 early exit (gaudi-cookbook Replay parity): keep L20 win_kv + cmp_kv[3] + idx_k[3],
                // skip 128K Indexer + Attention + Post-Attn + MoE (~40% prefix Indexer + 1 full layer saved!).
                if (pf.linear_win || T != kWinCap || cfg_.rank < cfg_.world_size - 1 || sp4_win_sync_back > 0) {
                    pf.sp4_win_sync_256->patch_addr(2, sp4_win_sync_src);
                    pf.sp4_win_sync_256->patch_addr(0, kv_.win_addr(l, kv_slot));
                    if (kv_.compact_win) pf.sp4_win_sync_256->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
                    tag_pf(pf.sp4_win_sync_256.get(), "win_sync");
                    pre_chain.push_back(pf.sp4_win_sync_256.get());
                    flush_list.push_back(pf.sp4_win_sync_256.get());
                } else if (n_halves == 2) {
                    pf.win_commit_hi->patch_addr(0, kv_.win_addr(l, kv_slot));
                    if (kv_.compact_win) pf.win_commit_hi->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
                    tag_pf(pf.win_commit_hi.get(), "win_commit_hi");
                    pre_chain.push_back(pf.win_commit_hi.get());
                    flush_list.push_back(pf.win_commit_hi.get());
                }
                if (!pre_chain.empty()) {
                    rt_.flush_patches(flush_list);
                    if (has_ev_kv) {
                        rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_kv.long_so_index), ev_kv.target_value,
                                                           pre_chain, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                        rt_.wait_host_credits(1);
                    } else {
                        rt_.run_chain(pre_chain);
                    }
                } else if (has_ev_kv) {
                    comm_->synchronize();
                }
                launch_stage_d2h();
                launch_interior_dma(l);
                break;
            }
            if (!stop_after_l20_comp && q_proj_act) {
                if (has_ev_kv) {
                    // Phase 9B W9B.2/B4: Launch q_proj (+ idx_prep on L2/L8/L14) IMMEDIATELY after ag_kv enqueue
                    // (0 host wait, overlapped with BOTH RoCE ag_kv AND host-side idx_mme/att_sp/post_attn patching!).
                    if (early_idx_prep) {
                        DirectPlan* ov2[2] = {q_proj_act, idx_prep_act};
                        (void)rt_.submit_chain_signal_hcl(ov2, /*also_fence63=*/true, /*also_host=*/false);
                        idx_prep_launched = true;
                    } else {
                        (void)rt_.submit_plan_signal_hcl(*q_proj_act, /*also_fence63=*/true, /*also_host=*/false);
                    }
                } else {
                    pre_chain.push_back(q_proj_act);
                }
            }
            if (tp4_fsdp_sp4 && tpc) {
                tpc->all_gather(bf16_woa_addr_[l], sc_.sp4_w_woa, 2ull * 4096ull * kOLora, hcclBfloat16);
                tpc->all_gather(bf16_wob_addr_[l], sc_.sp4_w_wob, 2048ull * kDim, hcclBfloat16);
                if (!pf_prof3 && sp4_dev_chain) {
                    ev_wo = tpc->record_long_so();
                    has_ev_wo = true;
                } else {
                    tpc->synchronize();
                }
            }
        } else {
            if (sink_dst_l) {
                if (!pf_prof3 && use_t2) {
                    rt_.flush_patches_fence63({}, sink_dst_l, sink_src_l, sink_bytes_l);
                } else {
                    rt_.pdma_h2d_sync(sink_src_l, sink_dst_l, uint32_t(sink_bytes_l));
                }
            }
            if (is_linear_cmp() && kv_src >= 0) {
                stage_ingest_pending = true;
                stage_ing_start = start_pos / ratio;
                stage_ing_count = T / ratio;
            }
            if (((host_kv_.enabled() && !is_linear_cmp()) || (kv_.index_mirror && !kv_.stream_idx_mirror)) && kv_src >= 0) {
                rt_.flush_patches(flush_list);
                rt_.run_chain(pre_chain);
                pre_chain.clear();
                flush_list.clear();
                if (host_kv_.enabled() && !is_linear_cmp()) {
                    const double thi0 = pf_prof3 ? now_ms() : 0.0;
                    host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, kv_slot, start_pos / ratio, T / ratio);
                    if (pf_prof3) p3_hk_ing += (now_ms() - thi0);
                }
                if (kv_.index_mirror && !kv_.stream_idx_mirror) {
                    sync_idx_mirror_range(kv_src, kv_slot, start_pos / ratio, T / ratio);
                }
            }
            if (stop_after_l20_comp) {
                if (n_halves == 2) {
                    pf.win_commit_hi->patch_addr(0, kv_.win_addr(l, kv_slot));
                    if (kv_.compact_win) pf.win_commit_hi->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
                    tag_pf(pf.win_commit_hi.get(), "win_commit_hi");
                    pre_chain.push_back(pf.win_commit_hi.get());
                    flush_list.push_back(pf.win_commit_hi.get());
                }
                if (!pre_chain.empty()) {
                    rt_.flush_patches(flush_list);
                    rt_.run_chain(pre_chain);
                }
                launch_stage_d2h();
                break;
            }
        }

        // Shared helper for flushing queued pre-MoE plans while preserving any pending SP4 HCL wait/overlap.
        auto flush_and_run_pre = [&](double* prof_acc = nullptr) {
            if (pre_chain.empty() && !has_ev_kv) return;
            if (!pf_prof3 && sp4_dev_chain) {
                rt_.flush_patches_fence63(flush_list);
            } else {
                rt_.flush_patches(flush_list);
            }
            const double t_s = prof_acc ? now_ms() : 0.0;
            if (has_ev_kv) {
                if (pre_chain.empty()) {
                    if (sp4_overlap_pl) {
                        DirectPlan* ov_p = sp4_overlap_pl;
                        rt_.run_chain(std::span<DirectPlan* const>(&ov_p, 1));
                    }
                    comm_->synchronize();
                } else {
                    rt_.submit_overlap_chain_after_hcl(sp4_overlap_pl, uint32_t(ev_kv.long_so_index), ev_kv.target_value,
                                                       pre_chain, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                    rt_.wait_host_credits(1);
                }
                has_ev_kv = false;
                sp4_overlap_pl = nullptr;
            } else {
                rt_.run_chain(pre_chain);
            }
            if (prof_acc) *prof_acc += (now_ms() - t_s);
            pre_chain.clear();
            flush_list.clear();
        };

        // Indexer
        if (need_idx) {
            // Phase 9B W9B.3: When max_layers <= 21 (YOCO SP8 prefix chunks), L24..36 never run in this chunk,
            // so L20 cand_blocks are never read -> set cand_mode=0 to unlock rev_stream + 24-Chunk Dual-SQZ on L20!
            const uint32_t cand_mode = (all_sh768_r1 || max_layers <= 21) ? 0u : ((l == 20) ? 1u : ((l > 20) ? 2u : 0u));
            const int clen_max = (ratio == 2) ? ((start_pos + T) >> 1) : (start_pos + T);
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const uint64_t ik_mme_base = use_pf_idx_fp8_
                                             ? sc_.ik_f8
                                             : (kv_.index_mirror ? kv_.idx_mirror(kv_owner)
                                                                 : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr()
                                                                                  : kv_.idx_addr(kv_owner, kv_slot)));
            const uint64_t ik_row_bytes = use_pf_idx_fp8_ ? uint64_t(kIdxDim) : (uint64_t(kIdxDim) * 2ull);
            auto push_mme_tile = [&](DirectPlan* pl_m, uint32_t k_off) {
                pl_m->patch_addr(0, ik_mme_base + uint64_t(k_off) * ik_row_bytes);
                pl_m->patch_srf(0, k_off);
                pl_m->patch_srf(1, uint32_t(ratio));
                pre_chain.push_back(pl_m);
                flush_list.push_back(pl_m);
            };
            auto push_tpc_idx = [&]() {
                DirectPlan* idx_pl = (ratio == 2)
                                         ? (pf.idx_score_r2_var[wqb_k] ? pf.idx_score_r2_var[wqb_k].get() : pf.idx_score_r2.get())
                                         : (pf.idx_score_r1_var[wqb_k] ? pf.idx_score_r1_var[wqb_k].get() : pf.idx_score_r1.get());
                if (!idx_pl) {
                    throw std::runtime_error("dsv41: TPC indexer plan unavailable for T=" + std::to_string(T) +
                                             " (enable G2M_INDEX_MIRROR=1 and G2M_TILED_MME_IDX=1)");
                }
                idx_pl->patch_addr(0, bf16_idxqb_addr_[l]);
                idx_pl->patch_addr(1, la.idx_wproj);
                if (kv_.paged_idx) {
                    idx_pl->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
                    idx_pl->patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    idx_pl->patch_addr(2, kv_.idx_addr(kv_owner, kv_slot));
                    if (kv_.compact_idx) idx_pl->patch_addr(4, kv_.idx_sc_addr(kv_owner, kv_slot));
                }
                if (use_fp8_idxqb_) idx_pl->patch_addr(3, f8_idxqb_scale_addr_[l]);
                idx_pl->patch_srf(0, cand_mode);
                pre_chain.push_back(idx_pl);
                flush_list.push_back(idx_pl);
            };
            const uint32_t vpu_radix_bit = (use_pf_topk_1t_ && use_pf_topk_vpu_radix_) ? 0x2000u : 0u;
            const uint32_t no_zero_surv_bit = cfg_.pf_idx_zero_survivor ? 0u : 0x8000u;
            const uint32_t topk_r1_flag = (use_online_sram_idx_ ? 0u : 0x100u) | vpu_radix_bit | no_zero_surv_bit;
            const bool do_pf_cand_mme = use_pf_cand_mme_ && (start_pos >= pf_cand_mme_min_pos_) &&
                                        ((T % 8) == 0) && (pf.idx_scores_stride == sc_.idx_scores_stride) &&
                                        (mme_d_idx_dot_t1_8192_.signal_count > 0);
            const uint32_t topk_cm = ((do_pf_cand_mme || use_pf_cand_l24_ || !use_tiled_mme_idx) && l == 20 && cand_mode == 1u) ? 1u : 0u;
            const int n_idx_halves = (T == 2048) ? 2 : 1;
            if (all_sh768) {
                // clen <= topk (512) for ALL tokens -> skip idx_prep & idx_mme, emit exact [0..clen-1, -1..] in idx_topk!
                for (int hi = 0; hi < n_idx_halves; ++hi) {
                    pf.idx_topk[hi]->patch_srf(0, uint32_t(ratio));
                    pf.idx_topk[hi]->patch_srf(1, topk_r1_flag);
                    pre_chain.push_back(pf.idx_topk[hi].get());
                    flush_list.push_back(pf.idx_topk[hi].get());
                }
            } else if (l > 20 && cand_mode == 2u && do_pf_cand_mme) {
                // MME-accelerated L20 -> L24..36 Candidate-Block sparse Indexer: O(1) 16,384 keys via SRAM ping-pong MME!
                const double t_ix0 = pf_prof ? now_ms() : 0.0;
                if (!idx_prep_launched) {
                    if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                    idx_prep_act->patch_addr(1, la.idx_wproj);
                    if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                    flush_list.push_back(idx_prep_act);
                    if (has_ev_kv && !sp4_overlap_pl) {
                        sp4_overlap_pl = idx_prep_act;
                    } else {
                        pre_chain.push_back(idx_prep_act);
                    }
                }
                ensure_pf_cand_mme_plans();
                const uint32_t idx_sub_T = (T == 2048) ? 1024u : uint32_t(T);
                const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                const uint64_t ik_a = kv_.paged_idx ? 0ull : kv_.idx_addr(kv_owner, kv_slot);
                const uint64_t ik_sa = (!kv_.paged_idx && kv_.compact_idx) ? kv_.idx_sc_addr(kv_owner, kv_slot) : 0ull;
                const uint64_t ik_pt = kv_.paged_idx ? kv_.idx_pool.pt_dev_addr(kv_owner) : 0ull;
                const uint32_t ik_sf = kv_.paged_idx ? slot_fold_const(kv_slot) : kSlotFoldLegacy;
                for (int hi = 0; hi < n_idx_halves; ++hi) {
                    const uint32_t half_off = uint32_t(hi) * idx_sub_T;
                    const uint64_t cb_base = sc_.cand_blocks + uint64_t(half_off) * 2048ull * 4ull;
                    const uint64_t cc_base = sc_.cand_cnt + uint64_t(half_off) * 64ull * 4ull;
                    const uint64_t pos_base = sc_.pos_buf + uint64_t(half_off) * 4ull;
                    const uint64_t iw_base = sc_.iw + uint64_t(half_off) * kIdxHeads * 4ull;
                    for (uint32_t t_off = 0u; t_off < idx_sub_T; t_off += 32u) {
                        const uint32_t n_b = std::min<uint32_t>(4u, (idx_sub_T - t_off) / 8u);
                        for (uint32_t b = 0u; b < n_b; ++b) {
                            const uint32_t tb = t_off + b * 8u;
                            DirectPlan* pl_c = idx_cand_mme_t8_[b].get();
                            if (kv_.paged_idx) {
                                pl_c->patch_addr(14, ik_pt);
                                pl_c->patch_srf(1, ik_sf);
                            } else {
                                pl_c->patch_addr(0, ik_a);
                                if (kv_.compact_idx) pl_c->patch_addr(1, ik_sa);
                            }
                            for (int k = 0; k < 8; ++k) {
                                pl_c->patch_addr(2 + k, sc_.iq + uint64_t(half_off + tb + uint32_t(k)) * iq_tok_bytes);
                            }
                            pl_c->patch_addr(10, cb_base);
                            pl_c->patch_addr(11, cc_base);
                            pl_c->patch_addr(12, pos_base);
                            pl_c->patch_addr(13, iw_base);
                            pl_c->patch_srf(0, (tb << 8) | 1u);
                            pre_chain.push_back(pl_c);
                            flush_list.push_back(pl_c);
                        }
                        const bool is_final_b = (t_off + n_b * 8u >= idx_sub_T);
                        if (!is_final_b || pf_prof4) {
                            flush_and_run_pre(pf_prof4 ? &p3_idx_mme : (pf_prof3 ? &p3_idx : nullptr));
                        }
                    }
                    pf.idx_topk[hi]->patch_srf(0, 1u);
                    pf.idx_topk[hi]->patch_srf(1, 2u | topk_r1_flag);
                    pre_chain.push_back(pf.idx_topk[hi].get());
                    flush_list.push_back(pf.idx_topk[hi].get());
                    if (pf_prof4) {
                        flush_and_run_pre(&p3_idx_tk);
                    } else if (hi + 1 < n_idx_halves) {
                        flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
                    }
                }
                if (pf_prof) pr_idx += (now_ms() - t_ix0);
            } else if (l > 20 && cand_mode == 2u && clen_max > 16384 && use_pf_cand_l24_ && pf.idx_score_r1) {
                // Candidate-Block cross-layer sparse Indexer (L20 -> L24..36): score ONLY L20's 2048 blocks (16,384 keys)!
                push_tpc_idx();
            } else if (use_tiled_mme_idx && clen_max <= 4096 && (use_pf_idx_fp8_ || max_cmp_l >= 4096u)) {
                if (!idx_prep_launched) {
                    if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                    idx_prep_act->patch_addr(1, la.idx_wproj);
                    if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                    flush_list.push_back(idx_prep_act);
                    if (has_ev_kv && !sp4_overlap_pl) {
                        sp4_overlap_pl = idx_prep_act;
                    } else {
                        pre_chain.push_back(idx_prep_act);
                    }
                }
                if (use_pf_idx_fp8_) {
                    patch_idx_unpack_f8_seg(kv_owner, kv_slot, 0, clen_max, ratio);
                    pre_chain.push_back(idx_unpack_f8_seg_.get());
                    flush_list.push_back(idx_unpack_f8_seg_.get());
                } else if (kv_.stream_idx_mirror) {
                    patch_idx_unpack_seg(kv_owner, kv_slot, 0, clen_max, ratio, /*zero_base_dst=*/true);
                    pre_chain.push_back(idx_unpack_seg_[0].get());
                    flush_list.push_back(idx_unpack_seg_[0].get());
                }
                auto patch_idx_mme_half = [&](DirectPlan* pl, int& last_hi, int hi) {
                    if (!pf.idx_half_shared || last_hi == hi) return;
                    const int64_t ho = int64_t(hi) * 1024;
                    pl->patch_addr_delta(1, ho * int64_t(kIdxHeads * kIdxDim * (use_pf_idx_fp8_ ? 1 : 2)));
                    pl->patch_addr_delta(2, ho * int64_t(kIdxHeads * 4));
                    pl->patch_addr_delta(3, ho * 4);
                    pl->patch_addr_delta(4, ho * int64_t(64 * 4));
                    last_hi = hi;
                };
                for (int hi = 0; hi < n_idx_halves; ++hi) {
                    if (clen_max <= 1024 && pf.idx_mme_1024[hi]) {
                        push_mme_tile(pf.idx_mme_1024[hi].get(), 0u);
                    } else if (clen_max <= 2048 && pf.idx_mme_2048[hi]) {
                        push_mme_tile(pf.idx_mme_2048[hi].get(), 0u);
                    } else if (pf.idx_mme_4096[pf.idx_half_shared ? 0 : (2 * hi)]) {
                        DirectPlan* p4 = pf.idx_mme_4096[pf.idx_half_shared ? 0 : (2 * hi)].get();
                        patch_idx_mme_half(p4, *pf.idx_4k_last_hi_ptr, hi);
                        push_mme_tile(p4, 0u);
                    } else if (T < 2048 && clen_max <= 3072 && pf.idx_mme_2048[0] && pf.idx_mme_1024[0]) {
                        push_mme_tile(pf.idx_mme_2048[0].get(), 0u);
                        push_mme_tile(pf.idx_mme_1024[0].get(), 2048u);
                    } else if (T == 2048 || !pf.idx_mme_2048[1]) {
                        push_mme_tile(pf.idx_mme_2048[hi].get(), 0u);
                        flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
                        push_mme_tile(pf.idx_mme_2048[hi].get(), 2048u);
                    } else {
                        push_mme_tile(pf.idx_mme_2048[0].get(), 0u);
                        push_mme_tile(pf.idx_mme_2048[1].get(), 2048u);
                    }
                    pf.idx_topk[hi]->patch_srf(0, uint32_t(ratio));
                    pf.idx_topk[hi]->patch_srf(1, topk_cm | topk_r1_flag);
                    pre_chain.push_back(pf.idx_topk[hi].get());
                    flush_list.push_back(pf.idx_topk[hi].get());
                    if (pf.idx_half_shared && hi + 1 < n_idx_halves) {
                        flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
                    }
                }
            } else if (use_tiled_mme_idx) {
                uint32_t big_tile = (pf.idx_mme_8192[0] != nullptr)
                                        ? 8192u
                                        : ((pf.idx_mme_4096[0] != nullptr) ? 4096u : 2048u);
                const bool do_stream = use_pf_stream_idx_ && (clen_max > 65536);
                const uint32_t mme_cap = std::min(max_cmp_l, pf.idx_scores_stride);
                uint32_t rounded_clen = ((uint32_t(clen_max) + big_tile - 1u) / big_tile) * big_tile;
                if (!use_pf_idx_fp8_ && !do_stream && rounded_clen > mme_cap && big_tile == 8192u && pf.idx_mme_4096[0] != nullptr) {
                    big_tile = 4096u;
                    rounded_clen = ((uint32_t(clen_max) + 4095u) / 4096u) * 4096u;
                }
                if (!use_pf_idx_fp8_ && !do_stream && T < 2048 && rounded_clen > mme_cap && big_tile == 4096u && pf.idx_mme_2048[0] != nullptr) {
                    big_tile = 2048u;
                    rounded_clen = ((uint32_t(clen_max) + 2047u) / 2048u) * 2048u;
                }
                if ((use_pf_idx_fp8_ || do_stream || rounded_clen <= mme_cap) && (big_tile != 2048u || pf.idx_mme_2048[0] != nullptr)) {
                    const double t_ix0 = pf_prof ? now_ms() : 0.0;
                    if (!idx_prep_launched) {
                        if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                        idx_prep_act->patch_addr(1, la.idx_wproj);
                        if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                    }
                    const uint32_t n_segs = do_stream ? ((uint32_t(clen_max) + 65535u) >> 16) : 1u;
                    // Reverse segment sweep: when the newest tail segment is <= 4096 keys (e.g. 131K/262K/393K.. where
                    // rank 0 tokens have seg_len <= 1024 -> loose/missing T_run), visit the newest FULL 64K segment
                    // (n_segs-2) first to set a tight T_run, then visit the tiny <=4K tail (n_segs-1, forward >T_run,
                    // R before S, unfused ~1 ms), then sweep older 64K segments (n_segs-3..0) with 24-Chunk Dual-SQZ!
                    // For tail_len > 4096 (e.g. 8K at 139K/270K..), visit tail directly (already tight T_run, saves ~36 ms!).
                    const bool rev_stream = do_stream && (topk_cm == 0u) && use_pf_topk_1t_;
                    const uint32_t tail_len = do_stream ? (uint32_t(clen_max) - ((n_segs - 1u) << 16)) : uint32_t(clen_max);
                    const bool swap_top2 = rev_stream && (n_segs >= 2u) && (tail_len <= 4096u);
                    auto patch_idx_mme_half = [&](DirectPlan* pl, int& last_hi, int hi) {
                        if (!pf.idx_half_shared || last_hi == hi) return;
                        const int64_t ho = int64_t(hi) * 1024;
                        pl->patch_addr_delta(1, ho * int64_t(kIdxHeads * kIdxDim * (use_pf_idx_fp8_ ? 1 : 2)));
                        pl->patch_addr_delta(2, ho * int64_t(kIdxHeads * 4));
                        pl->patch_addr_delta(3, ho * 4);
                        pl->patch_addr_delta(4, ho * int64_t(64 * 4));
                        last_hi = hi;
                    };
                    bool prep_done = idx_prep_launched;
                    uint32_t total_tiles = 0u;
                    for (uint32_t si = 0u; si < n_segs; ++si) {
                        const uint32_t seg = swap_top2
                                                 ? ((si == 0u) ? (n_segs - 2u)
                                                               : ((si == 1u) ? (n_segs - 1u) : (n_segs - 1u - si)))
                                                 : (rev_stream ? (n_segs - 1u - si) : si);
                        const bool seg_is_rev = swap_top2 ? (si != 1u) : rev_stream;
                        const bool seg_is_first = (si == 0u);
                        const uint32_t k_seg = seg << 16;
                        const uint32_t seg_len = do_stream
                                                     ? std::min<uint32_t>(65536u, uint32_t(clen_max) - k_seg)
                                                     : uint32_t(clen_max);
                        const uint32_t seg_tiles = (seg_len + big_tile - 1u) / big_tile;
                        total_tiles += seg_tiles;
                        if (!prep_done) {
                            tag_pf(idx_prep_act, fuse_idx_qb_l ? "idx_prep_nm" : "idx_prep");
                            flush_list.push_back(idx_prep_act);
                            if (has_ev_kv && !sp4_overlap_pl) {
                                sp4_overlap_pl = idx_prep_act;
                            } else {
                                pre_chain.push_back(idx_prep_act);
                            }
                            prep_done = true;
                        }
                        if (use_pf_idx_fp8_) {
                            if (pf_prof4) flush_and_run_pre(&p3_idx);
                            patch_idx_unpack_f8_seg(kv_owner, kv_slot, int(k_seg), int(seg_len), ratio);
                            tag_pf(idx_unpack_f8_seg_.get(), "idx_unp");
                            pre_chain.push_back(idx_unpack_f8_seg_.get());
                            flush_list.push_back(idx_unpack_f8_seg_.get());
                            if (pf_prof4) flush_and_run_pre(&p3_idx_unp);
                        } else if (kv_.stream_idx_mirror) {
                            if (pf_prof4) flush_and_run_pre(&p3_idx);
                            patch_idx_unpack_seg(kv_owner, kv_slot, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                            tag_pf(idx_unpack_seg_[0].get(), "idx_unp");
                            pre_chain.push_back(idx_unpack_seg_[0].get());
                            flush_list.push_back(idx_unpack_seg_[0].get());
                            if (pf_prof4) flush_and_run_pre(&p3_idx_unp);
                        }
                        const bool do_fuse_reduce = use_pf_idx_reduce_fuse_ && use_pf_topk_vpu_radix_ && do_stream &&
                            seg_is_rev && (si > 0u) && (topk_cm == 0u) && use_pf_topk_1t_ &&
                            (big_tile == 8192u) && (pf.idx_mme_8k_bf16 || use_pf_idx_fp8_) && (pf.cand_bmax_stride >= 24640u);
                        const uint32_t fuse_mode = do_fuse_reduce ? 1u : 0u;
                        const uint32_t fused_reduce_bit = do_fuse_reduce ? 0x4000u : 0u;
                        const uint32_t seg_topk_flag = do_stream
                                                           ? (0x200u | vpu_radix_bit | fused_reduce_bit | no_zero_surv_bit |
                                                              (seg_is_rev ? (0x800u | (seg_is_first ? 0x1000u : 0u))
                                                                          : ((!rev_stream && (seg + 1u == n_segs)) ? 0x400u : 0u)) |
                                                              (seg << 16))
                                                           : topk_r1_flag;
                        const bool split_half_8k = (big_tile == 8192u) && (T == 2048) && pf.idx_half_shared &&
                                                   (seg_tiles <= 2u) && (pf.idx_mme_8192[2] != nullptr) &&
                                                   (pf.idx_mme_8192[3] != nullptr);
                        for (int hi = 0; hi < n_idx_halves; ++hi) {
                            DirectPlan* mslot[8] = {};
                            int* mlast[8] = {};
                            uint32_t n_slots = 0u;
                            if (big_tile == 8192u) {
                                if (split_half_8k) {
                                    for (int k = 0; k < 2; ++k) {
                                        const int idx = 2 * hi + k;
                                        mslot[n_slots] = pf.idx_mme_8192[idx].get();
                                        mlast[n_slots] = &pf.idx_8k_last_hi_ptr[idx];
                                        ++n_slots;
                                    }
                                } else if (pf.idx_half_shared) {
                                    for (int k = 0; k < 8; ++k) if (pf.idx_mme_8192[k]) {
                                        mslot[n_slots] = pf.idx_mme_8192[k].get();
                                        mlast[n_slots] = &pf.idx_8k_last_hi_ptr[k];
                                        ++n_slots;
                                    }
                                } else if (T == 2048) {
                                    for (int k = 0; k < 2; ++k) if (pf.idx_mme_8192[2 * hi + k]) mslot[n_slots++] = pf.idx_mme_8192[2 * hi + k].get();
                                } else {
                                    for (int k = 0; k < 8; ++k) if (pf.idx_mme_8192[k]) mslot[n_slots++] = pf.idx_mme_8192[k].get();
                                }
                            } else if (big_tile == 4096u) {
                                if (pf.idx_half_shared) {
                                    if (pf.idx_mme_4096[0]) {
                                        mslot[0] = pf.idx_mme_4096[0].get();
                                        mlast[0] = pf.idx_4k_last_hi_ptr;
                                        n_slots = 1u;
                                    }
                                } else if (T == 2048) {
                                    for (int k = 0; k < 2; ++k) if (pf.idx_mme_4096[2 * hi + k]) mslot[n_slots++] = pf.idx_mme_4096[2 * hi + k].get();
                                } else {
                                    for (int k = 0; k < 4; ++k) if (pf.idx_mme_4096[k]) mslot[n_slots++] = pf.idx_mme_4096[k].get();
                                }
                            } else {
                                if (T == 2048) {
                                    if (pf.idx_mme_2048[hi]) mslot[n_slots++] = pf.idx_mme_2048[hi].get();
                                } else {
                                    for (int k = 0; k < 2; ++k) if (pf.idx_mme_2048[k]) mslot[n_slots++] = pf.idx_mme_2048[k].get();
                                }
                            }
                            if (n_slots == 0u) {
                                throw std::runtime_error("dsv41: no MME indexer tile slots available for big_tile=" +
                                                         std::to_string(big_tile) + " T=" + std::to_string(T));
                            }
                            for (uint32_t t0 = 0u; t0 < seg_tiles; t0 += n_slots) {
                                const uint32_t cnt = std::min<uint32_t>(n_slots, seg_tiles - t0);
                                const bool is_final_b = (t0 + cnt == seg_tiles);
                                for (uint32_t j = 0; j < cnt; ++j) {
                                    const uint32_t k_loc = (t0 + j) * big_tile;
                                    const uint32_t k_glob = k_seg + k_loc;
                                    const uint64_t ik_addr = ik_mme_base + uint64_t((use_pf_idx_fp8_ || kv_.stream_idx_mirror) ? k_loc : k_glob) * ik_row_bytes;
                                    if (mlast[j]) patch_idx_mme_half(mslot[j], *mlast[j], hi);
                                    mslot[j]->patch_addr(0, ik_addr);
                                    mslot[j]->patch_srf(0, k_glob);
                                    mslot[j]->patch_srf(1, uint32_t(ratio) | (fuse_mode << 8));
                                    tag_pf(mslot[j], "idx_mme");
                                    pre_chain.push_back(mslot[j]);
                                    flush_list.push_back(mslot[j]);
                                }
                                if (!is_final_b || pf_prof4) {
                                    flush_and_run_pre(pf_prof4 ? &p3_idx_mme : (pf_prof3 ? &p3_idx : nullptr));
                                }
                            }
                            pf.idx_topk[hi]->patch_srf(0, uint32_t(ratio));
                            pf.idx_topk[hi]->patch_srf(1, topk_cm | seg_topk_flag);
                            tag_pf(pf.idx_topk[hi].get(), "idx_topk");
                            pre_chain.push_back(pf.idx_topk[hi].get());
                            flush_list.push_back(pf.idx_topk[hi].get());
                            if (pf_prof4) {
                                flush_and_run_pre(&p3_idx_tk);
                            } else if (pf.idx_half_shared && !split_half_8k && hi + 1 < n_idx_halves) {
                                flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
                            }
                        }
                        if (si + 1u < n_segs) {
                            flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
                        }
                    }
                    if (pf_prof && total_tiles > 2u) pr_idx += (now_ms() - t_ix0);
                } else {
                    push_tpc_idx();
                }
            } else {
                push_tpc_idx();
            }
            if (need_dfly_save && pf.dfly_save) {
                const uint32_t m_idx = uint32_t((l - 28) / 4);
                pf.dfly_save->patch_srf(0, (uint32_t(kv_slot) << 2) | m_idx);
                pre_chain.push_back(pf.dfly_save.get());
                flush_list.push_back(pf.dfly_save.get());
            }
            if ((pf_prof3 || pf_diag_union) && (!pre_chain.empty() || has_ev_kv)) {
                flush_and_run_pre(pf_prof3 ? &p3_idx : nullptr);
            }
            if (pf_diag_union && cfg_.rank == 0 && !all_sh768 && (l == 2 || l == 8 || l == 14) &&
                (start_pos == 4096 || start_pos == 16384 || start_pos == 65536 || start_pos == 114688)) {
                std::vector<int32_t> ci_host(size_t(T) * kIdxTopK);
                rt_.pdma_d2h_sync(sc_.c_idxs, ci_host.data(), ci_host.size() * sizeof(int32_t));
                for (int Q : {8, 16, 32, 64}) {
                    if (T % Q != 0) continue;
                    std::vector<int> us;
                    std::vector<int32_t> tmp;
                    tmp.reserve(size_t(Q) * kIdxTopK);
                    for (int b = 0; b < T; b += Q) {
                        tmp.clear();
                        for (int q = 0; q < Q; ++q) {
                            const int32_t* row = ci_host.data() + size_t(b + q) * kIdxTopK;
                            for (int k = 0; k < kIdxTopK; ++k) {
                                if (row[k] >= 0) tmp.push_back(row[k]);
                            }
                        }
                        std::sort(tmp.begin(), tmp.end());
                        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                        us.push_back(int(tmp.size()));
                    }
                    std::sort(us.begin(), us.end());
                    double mean_u = 0.0;
                    for (int u : us) mean_u += u;
                    mean_u /= std::max(1.0, double(us.size()));
                    std::printf("  [union_diag L=%d pos0=%d T=%d Q=%2d] blocks=%zu mean=%.1f p50=%d p90=%d max=%d\n",
                                l, start_pos, T, Q, us.size(), mean_u, us[us.size() / 2],
                                us[(us.size() * 9) / 10], us.back());
                }
            }
        }

        // P9-2 / Phase 4A W2 / Phase 5 W1.2: ShadowKV Host RAM -> HBM hot-row fetch & bit-exact c_idxs remap before Attention.
        // In PrefillStage (`use_stage`) OR linear non-wrapped Decode (`linear_decode`), all logical rows are linearly resident -> 0 host sync, 0 remap!
        if (host_kv_.enabled() && !is_linear_cmp() && ratio > 0 && is_idx_src) {
            flush_and_run_pre();
            host_kv_subbatch = false;
            const int clen_max = (ratio == 2) ? ((start_pos + T) >> 1) : (start_pos + T);
            const bool any_sh = pf.linear_win
                                    ? all_sh768
                                    : ((ratio == 2) ? (use_sh768_r2_h[0] || (n_halves == 2 && use_sh768_r2_h[1]))
                                                    : (use_sh768_r1_h[0] || (n_halves == 2 && use_sh768_r1_h[1])));
            if (any_sh) {
                host_kv_.ensure_linear_prefix(rt_, syn_st_, kv_, kv_owner, kv_slot, clen_max);
            }
            if (!all_sh768) {
                int slot_arr[2048];
                for (int ti = 0; ti < T; ++ti) slot_arr[ti] = kv_slot;
                const double tht0 = pf_prof3 ? now_ms() : 0.0;
                const bool remap_ok = host_kv_.try_sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner, slot_arr, T, sc_.c_idxs, l);
                if (pf_prof3) p3_hk_try += (now_ms() - tht0);
                if (kv_trace_.kv_file_open()) {
                    int32_t pos_arr[2048];
                    for (int ti = 0; ti < T; ++ti) pos_arr[ti] = start_pos + ti;
                    trace_emit_c_idxs(trace_step_pf, kKvTracePhasePrefill, l, kv_owner, ratio,
                                      slot_arr, pos_arr, T, /*from_host_kv_cache=*/true,
                                      /*capture_cand_blocks=*/false);
                }
                if (!dp_mode && comm_ && cfg_.world_size > 1) {
                    if (!all_ranks_agree_and(remap_ok)) {
                        const bool local_upg =
                            !sp4_mode && kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                        stage_upg_tokens) &&
                            kv_.prefill_stage_active();
                        if (all_ranks_agree_and(local_upg)) {
                            if (remap_ok && host_kv_.has_cached_logical_cidxs(T)) {
                                host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T);
                            }
                            host_kv_.record_stage_upgrade();
                            use_stage = true;
                            host_kv_subbatch = false;
                        } else {
                            if (local_upg && kv_.prefill_stage_active()) {
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                            }
                            if (!remap_ok) {
                                if (pf.n_sp640_plans > 0 && pf.sp640_plan_uh > 0 &&
                                    (pf.linear_win || (pf.sp640_plan_uh <= kWinSize && (kWinSize % pf.sp640_plan_uh) == 0))) {
                                    host_kv_subbatch = true;
                                    union_seg_ok = false;
                                } else {
                                    throw std::runtime_error("host_kv_offload: HBM hot-row cache capacity exhausted by non-subbatchable prefill chunk");
                                }
                            }
                        }
                    }
                } else if (!remap_ok) {
                    if (!sp4_mode && kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens) &&
                        kv_.prefill_stage_active()) {
                        host_kv_.record_stage_upgrade();
                        use_stage = true;
                        host_kv_subbatch = false;
                    } else if (pf.n_sp640_plans > 0 && pf.sp640_plan_uh > 0 &&
                               (pf.linear_win || (pf.sp640_plan_uh <= kWinSize && (kWinSize % pf.sp640_plan_uh) == 0))) {
                        host_kv_subbatch = true;
                        union_seg_ok = false;
                    } else {
                        throw std::runtime_error("host_kv_offload: HBM hot-row cache capacity exhausted by non-subbatchable prefill chunk");
                    }
                }
            }
        } else if (is_linear_cmp() && ratio > 0 && is_idx_src) {
            host_kv_subbatch = false;
            if (kv_trace_.kv_file_open() && !all_sh768) {
                flush_and_run_pre();
                int32_t slot_arr[2048], pos_arr[2048];
                for (int ti = 0; ti < T; ++ti) {
                    slot_arr[ti] = kv_slot;
                    pos_arr[ti] = start_pos + ti;
                }
                trace_emit_c_idxs(trace_step_pf, kKvTracePhasePrefill, l, kv_owner, ratio,
                                  slot_arr, pos_arr, T, /*from_host_kv_cache=*/false,
                                  /*capture_cand_blocks=*/false);
            }
        }

        // Boost Wave 1: Build 8-Query Union tables ONCE per Indexer segment (L2, L8, L14) and collect >2048 overflow blocks!
        if (pf.use_union_attn && ratio == 2 && is_idx_src && !all_sh768 && !host_kv_subbatch) {
            pre_chain.push_back(pf.att_union_build.get());
            flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
            const int u_B = pf.n_union_blk;
            rt_.pdma_d2h_sync(sc_.u_cnt, u_cnt_host.data(), uint32_t(size_t(u_B) * 64u * sizeof(int32_t)));
            union_seg_ok = true;
            for (int b = 0; b < u_B; ++b) {
                const int ovf = u_cnt_host[size_t(b) * 64u + 6u];
                if (ovf != 0) {
                    union_seg_ok = false;
                    break;
                }
            }
        }

        // Non-linear SP4/SP8 window copy (T=128/256 rank > 0) before Attention
        if (sp4_mode && !pf.linear_win && cfg_.rank > 0) {
            const uint64_t prev_row = uint64_t(cfg_.rank * T - kWinSize);
            const uint64_t dst_slot = prev_row & uint64_t(kWinCap - 1);
            pf.sp4_win_copy->patch_addr(0, sc_.sp4_kv_glob + prev_row * kHeadDim * 2ull);
            if (kv_.compact_win) {
                pf.sp4_win_copy->patch_addr(1, kv_.win_addr(l, kv_slot) + dst_slot * 512ull);
                pf.sp4_win_copy->patch_addr(2, kv_.win_sc_addr(l, kv_slot) + dst_slot * 16ull);
            } else {
                pf.sp4_win_copy->patch_addr(1, kv_.win_addr(l, kv_slot) + dst_slot * kHeadDim * 2ull);
            }
            tag_pf(pf.sp4_win_copy.get(), "win_copy");
            pre_chain.push_back(pf.sp4_win_copy.get());
            flush_list.push_back(pf.sp4_win_copy.get());
        }

        // Attention (SRAM MME: T=512/1024/2048 linear_win; T=128 1 half; T=256 2 halves with win_commit_hi!)
        const uint64_t att_sink_a = tp4_fsdp_sp4 ? la.attn_sink_full : la.attn_sink;
        auto patch_sp640_subplan = [&](DirectPlan* att_pl, int p_idx) {
            if (pf.n_sp640_plans <= 1) return;
            const uint32_t uh = uint32_t(pf.sp640_plan_uh);
            const uint32_t h_off = uint32_t(p_idx) * uh;
            const uint32_t sl_base = h_off & ~uint32_t(kWinSize - 1);
            att_pl->patch_addr_delta(10, int64_t(h_off) * int64_t(pf.sp640_q_h_loc) * kHeadDim * 2ll);
            att_pl->patch_addr_delta(11, int64_t(h_off) * kIdxTopK * 4ll);
            att_pl->patch_addr_delta(12, int64_t(h_off) * 4ll);
            if (pf.linear_win) {
                att_pl->patch_addr_delta(13, int64_t(sl_base) * kHeadDim * 2ll);
                att_pl->patch_addr_delta(17, int64_t(h_off) * kHeadDim * 2ll);
            }
            att_pl->patch_addr_delta(14, int64_t(h_off) * 4096ll * 2ll);
            att_pl->patch_addr_delta(15, int64_t(sl_base) * 4ll);
            if (uh < uint32_t(kWinSize)) {
                att_pl->patch_addr_delta(16, int64_t(sl_base) * kIdxTopK * 4ll);
            }
            const uint32_t W = pf.sp640_wave_w;
            const uint32_t nw = uh / W;
            const uint32_t w_mask = (uint32_t(kWinSize) / W) - 1u;
            for (uint32_t w = 0u; w < nw; ++w) {
                att_pl->patch_srf(10 + int(w), h_off + w * W);
                if (uh < uint32_t(kWinSize)) {
                    att_pl->patch_srf(30 + int(w), (h_off & uint32_t(kWinSize - 1)) + (w & w_mask) * W);
                }
            }
        };
        if (pf.linear_win) {
            const int n_big_att = T / 512;
            if (ratio == 0) {
                for (int p = 0; p < n_big_att; ++p) {
                    if (!sc_.cur_attn_sink) pf.att_win[p]->patch_addr(1, att_sink_a);
                    tag_pf(pf.att_win[p].get(), "att_win");
                    pre_chain.push_back(pf.att_win[p].get());
                    if (!sc_.cur_attn_sink) flush_list.push_back(pf.att_win[p].get());
                }
            } else if (all_sh768 && pf.att_sh768_r2[0]) {
                const KvHbmRegion cur_reg = cmp_reg();
                for (int p = 0; p < n_big_att; ++p) {
                    pf.att_sh768_r2[p]->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                    if (!sc_.cur_attn_sink) pf.att_sh768_r2[p]->patch_addr(2, att_sink_a);
                    if (kv_.compact_cmp) pf.att_sh768_r2[p]->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                    tag_pf(pf.att_sh768_r2[p].get(), "att_sh768");
                    pre_chain.push_back(pf.att_sh768_r2[p].get());
                    flush_list.push_back(pf.att_sh768_r2[p].get());
                }
            } else if (pf.use_union_attn && union_seg_ok) {
                const KvHbmRegion cur_reg = cmp_reg();
                const uint64_t cmp_a = kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot);
                const uint64_t cmp_sa = kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot);
                const int u_Q = int(pf.union_q_blk);
                const uint32_t u_nsg = uint32_t(u_Q / 16);
                const int b_per_sl = 128 / u_Q;
                DirectPlan* blk = pf.att_union_blk[0].get();
                if (pf.union_last_cmp_a != cmp_a) {
                    blk->patch_addr(0, cmp_a);
                    blk->patch_addr(1, cmp_sa);
                    pf.union_last_cmp_a = cmp_a;
                }
                if (!sc_.cur_attn_sink) blk->patch_addr(2, att_sink_a);
                for (int sl = 0; sl < pf.n_union_win; ++sl) {
                    pre_chain.push_back(pf.att_union_win[sl].get());
                    const uint64_t pos_sl = sc_.pos_buf + uint64_t(sl * 128) * 4ull;
                    blk->patch_addr(3, pos_sl);
                    for (int bi = 0; bi < b_per_sl; ++bi) {
                        const int b = sl * b_per_sl + bi;
                        const uint32_t t_blk = uint32_t(b * u_Q);
                        const uint32_t t_in_sl = t_blk & 127u;
                        const uint64_t q_blk_addr = sc_.q + uint64_t(t_blk) * kNumHeads * kHeadDim * 2ull;
                        const int n_tiles = std::clamp(u_cnt_host[size_t(b) * 64u + 1u], 1, int(pf.union_max_tiles));
                        blk->set_opt_mask((1ull << uint32_t(n_tiles)) - 1ull);
                        blk->patch_srf(0, uint32_t(b));
                        blk->patch_srf(1, t_in_sl);
                        blk->patch_addr(4, sc_.pos_buf + uint64_t(t_blk) * 4ull);
                        blk->patch_addr(5, sc_.o_grp + uint64_t(t_blk) * 4096ull * 2ull);
                        for (uint32_t sg = 0u; sg < u_nsg; ++sg) {
                            blk->patch_addr(10 + int(sg), q_blk_addr + uint64_t(sg) * 16ull * kNumHeads * kHeadDim * 2ull);
                            for (uint32_t k = 0u; k < 2u; ++k) {
                                blk->patch_addr(20 + int(sg * 2u + k),
                                                q_blk_addr + uint64_t(sg * 16u + k * 8u) * kNumHeads * kHeadDim * 2ull);
                            }
                        }
                        pre_chain.push_back(blk);
                        flush_list.push_back(blk);
                        flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
                    }
                }
            } else if (host_kv_subbatch && host_kv_.enabled()) {
                // Single-batch hbm_cap fallback: remap each sub-plan, or auto-upgrade in-place to PrefillStage on R_dec overflow!
                flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
                for (int p = 0; p < pf.n_sp640_plans; ++p) {
                    const double tsr0 = pf_prof3 ? now_ms() : 0.0;
                    if (!use_stage) {
                        const bool sub_ok = host_kv_.try_remap_cached_subrange(
                            rt_, syn_st_, kv_, kv_owner, kv_slot,
                            p * pf.sp640_plan_uh, pf.sp640_plan_uh, sc_.c_idxs, l, /*throw_on_overflow=*/false);
                        if (!sub_ok) {
                            const bool allow_local_upg = dp_mode || !comm_ || cfg_.world_size <= 1;
                            if (allow_local_upg && !sp4_mode && kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens) &&
                                kv_.prefill_stage_active()) {
                                host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T);
                                host_kv_.record_stage_upgrade();
                                use_stage = true;
                                host_kv_subbatch = false;
                            } else {
                                host_kv_.remap_cached_subrange(rt_, syn_st_, kv_, kv_owner, kv_slot,
                                                               p * pf.sp640_plan_uh, pf.sp640_plan_uh, sc_.c_idxs, l);
                            }
                        }
                    }
                    const double tsr1 = pf_prof3 ? now_ms() : 0.0;
                    if (pf_prof3) { p3_hk_sub_remap += (tsr1 - tsr0); ++p3_hk_sub_cnt; }
                    const KvHbmRegion cur_reg = cmp_reg();
                    const bool split_ded = (pf.n_sp640_plans >= 2 && pf.n_sp640_plans <= 4 && pf.att_sp640_r2_extra[0] != nullptr);
                    DirectPlan* att_pl = (split_ded && p > 0) ? pf.att_sp640_r2_extra[p - 1].get() : pf.att_sp640_r2.get();
                    att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                    if (!sc_.cur_attn_sink) att_pl->patch_addr(2, att_sink_a);
                    if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                    if (pf.sp640_has_preunpack) att_pl->patch_srf(1, 1u);
                    if (!split_ded) patch_sp640_subplan(att_pl, p);
                    if (pf.sp640_wave_w == 32u) cov_pf_attn_fp8_sp_calls_.fetch_add(1, std::memory_order_relaxed);
                    att_pl->run();
                    if (pf_prof3) p3_hk_sub_att += (now_ms() - tsr1);
                }
            } else {
                const KvHbmRegion cur_reg = cmp_reg();
                const int clen_att = (ratio == 2) ? ((start_pos + T + 1) >> 1) : (start_pos + T);
                const int reg_cmp_cap = kv_.region_cmp_cap(cur_reg, kv_owner);
                const int all_cmp_cap = kv_.max_cmp_kv_rows_all();
                const bool can_persist = (sc_.pf_cmp_kv_f8_persist != 0ull) &&
                                         (uint64_t(clen_att) <= sc_.pf_cmp_kv_f8_persist_rows);
                const bool can_temp = (sc_.pf_cmp_kv_f8 != 0ull) &&
                                      (uint64_t(clen_att) <= sc_.pf_cmp_kv_f8_cap_rows);
                const bool use_preunpack = pf.sp640_has_preunpack && kv_.compact_cmp &&
                                           (pf_pack_cmp_kv_f8_ != nullptr) &&
                                           (clen_att > 0) && (clen_att <= reg_cmp_cap) &&
                                           (clen_att <= all_cmp_cap) &&
                                           (can_persist || can_temp) &&
                                           (!host_kv_.enabled() || is_linear_cmp());
                uint64_t preunpack_buf = 0ull;
                if (use_preunpack) {
                    preunpack_buf = can_persist ? sc_.pf_cmp_kv_f8_persist : sc_.pf_cmp_kv_f8;
                    const bool cache_hit = pf_tbo_pack_kv_cache_hit(
                        can_persist, unpacked_kv_owner, kv_owner, unpacked_kv_slot, kv_slot,
                        unpacked_kv_buf, preunpack_buf, int(unpacked_kv_reg), int(cur_reg),
                        unpacked_kv_clen, clen_att);
                    if (!cache_hit) {
                        pf_pack_cmp_kv_f8_->patch_addr(0, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                        pf_pack_cmp_kv_f8_->patch_addr(1, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                        pf_pack_cmp_kv_f8_->patch_addr(2, preunpack_buf);
                        pf_pack_cmp_kv_f8_->patch_srf(0, uint32_t(clen_att));
                        tag_pf(pf_pack_cmp_kv_f8_.get(), "pack_cmp_kv_f8");
                        pre_chain.push_back(pf_pack_cmp_kv_f8_.get());
                        flush_list.push_back(pf_pack_cmp_kv_f8_.get());
                        if (can_persist) {
                            unpacked_kv_owner = kv_owner;
                            unpacked_kv_slot = kv_slot;
                            unpacked_kv_buf = preunpack_buf;
                            unpacked_kv_reg = cur_reg;
                            unpacked_kv_clen = clen_att;
                        } else {
                            unpacked_kv_owner = -1;
                            unpacked_kv_slot = -1;
                        }
                    }
                }
                const bool split_ded = (pf.n_sp640_plans >= 2 && pf.n_sp640_plans <= 4 && pf.att_sp640_r2_extra[0] != nullptr);
                for (int p = 0; p < pf.n_sp640_plans; ++p) {
                    DirectPlan* att_pl = (split_ded && p > 0) ? pf.att_sp640_r2_extra[p - 1].get() : pf.att_sp640_r2.get();
                    att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                    if (!sc_.cur_attn_sink) att_pl->patch_addr(2, att_sink_a);
                    if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                    if (pf.sp640_has_preunpack) {
                        if (use_preunpack) {
                            att_pl->patch_addr(18, preunpack_buf);
                            att_pl->patch_srf(1, 3u);
                        } else {
                            att_pl->patch_srf(1, 1u);
                        }
                    }
                    if (!split_ded) patch_sp640_subplan(att_pl, p);
                    if (pf.sp640_wave_w == 32u) cov_pf_attn_fp8_sp_calls_.fetch_add(1, std::memory_order_relaxed);
                    if (split_ded) {
                        if (cap_ticks && att_pl) {
                            att_pl->rebind_tick_slots("pf_att_sp" + std::to_string(p) + "_L" + std::to_string(l));
                        }
                    } else {
                        tag_pf(att_pl, "att_sp");
                    }
                    pre_chain.push_back(att_pl);
                    flush_list.push_back(att_pl);
                    if (!split_ded && pf.n_sp640_plans > 1 && (p + 1 < pf.n_sp640_plans)) {
                        flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
                    }
                }
            }
            pf.sp4_win_sync_256->patch_addr(2, sp4_win_sync_src);
            pf.sp4_win_sync_256->patch_addr(0, kv_.win_addr(l, kv_slot));
            if (kv_.compact_win) pf.sp4_win_sync_256->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
            tag_pf(pf.sp4_win_sync_256.get(), "win_sync");
            pre_chain.push_back(pf.sp4_win_sync_256.get());
            flush_list.push_back(pf.sp4_win_sync_256.get());
        } else {
            const int sub_per_half = std::max(1, kWinSize / pf.sp640_plan_uh);
            for (int h = 0; h < n_halves; ++h) {
                if (h == 1) {
                    pf.win_commit_hi->patch_addr(0, kv_.win_addr(l, kv_slot));
                    if (kv_.compact_win) pf.win_commit_hi->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
                    tag_pf(pf.win_commit_hi.get(), "win_commit_hi");
                    pre_chain.push_back(pf.win_commit_hi.get());
                    flush_list.push_back(pf.win_commit_hi.get());
                }
                if (ratio == 0) {
                    pf.att_win[h]->patch_addr(0, kv_.win_addr(l, kv_slot));
                    if (!sc_.cur_attn_sink) pf.att_win[h]->patch_addr(1, la.attn_sink);
                    if (kv_.compact_win) pf.att_win[h]->patch_addr(4, kv_.win_sc_addr(l, kv_slot));
                    pre_chain.push_back(pf.att_win[h].get());
                    flush_list.push_back(pf.att_win[h].get());
                } else {
                    const bool use_sh = (ratio == 2) ? use_sh768_r2_h[h] : use_sh768_r1_h[h];
                    if (use_sh) {
                        const KvHbmRegion cur_reg = cmp_reg();
                        DirectPlan* att_pl = (ratio == 2) ? pf.att_sh768_r2[h].get() : pf.att_sh768_r1[h].get();
                        att_pl->patch_addr(0, kv_.win_addr(l, kv_slot));
                        att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                        if (!sc_.cur_attn_sink) att_pl->patch_addr(2, la.attn_sink);
                        if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                        if (kv_.compact_win) att_pl->patch_addr(4, kv_.win_sc_addr(l, kv_slot));
                        if (ratio == 1) {
                            const uint32_t wmin = (l >= 21 && replay_min_pos > 0) ? uint32_t(replay_min_pos) : 0u;
                            att_pl->patch_srf(0, uint32_t(kWinSize) | (wmin << 10));
                        }
                        pre_chain.push_back(att_pl);
                        flush_list.push_back(att_pl);
                    } else if (host_kv_subbatch && host_kv_.enabled()) {
                        flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
                        for (int sp = 0; sp < sub_per_half; ++sp) {
                            const int p_idx = h * sub_per_half + sp;
                            const double tsr0 = pf_prof3 ? now_ms() : 0.0;
                            if (!use_stage) {
                                const bool sub_ok = host_kv_.try_remap_cached_subrange(
                                    rt_, syn_st_, kv_, kv_owner, kv_slot,
                                    p_idx * pf.sp640_plan_uh, pf.sp640_plan_uh, sc_.c_idxs, l, /*throw_on_overflow=*/false);
                                if (!sub_ok) {
                                    const bool allow_local_upg = dp_mode || !comm_ || cfg_.world_size <= 1;
                                    if (allow_local_upg && !sp4_mode && kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens) &&
                                        kv_.prefill_stage_active()) {
                                        host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T);
                                        host_kv_.record_stage_upgrade();
                                        use_stage = true;
                                        host_kv_subbatch = false;
                                    } else {
                                        host_kv_.remap_cached_subrange(rt_, syn_st_, kv_, kv_owner, kv_slot,
                                                                       p_idx * pf.sp640_plan_uh, pf.sp640_plan_uh, sc_.c_idxs, l);
                                    }
                                }
                            }
                            const double tsr1 = pf_prof3 ? now_ms() : 0.0;
                            if (pf_prof3) { p3_hk_sub_remap += (tsr1 - tsr0); ++p3_hk_sub_cnt; }
                            const KvHbmRegion cur_reg = cmp_reg();
                            DirectPlan* att_pl = (ratio == 2) ? pf.att_sp640_r2.get() : pf.att_sp640_r1.get();
                            att_pl->patch_addr(0, kv_.win_addr(l, kv_slot));
                            att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                            if (!sc_.cur_attn_sink) att_pl->patch_addr(2, la.attn_sink);
                            if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                            if (kv_.compact_win) att_pl->patch_addr(4, kv_.win_sc_addr(l, kv_slot));
                            if (ratio == 1) {
                                const uint32_t wmin = (l >= 21 && replay_min_pos > 0) ? uint32_t(replay_min_pos) : 0u;
                                att_pl->patch_srf(0, uint32_t(kWinSize) | (wmin << 10));
                            }
                            patch_sp640_subplan(att_pl, p_idx);
                            if (pf.sp640_wave_w == 32u) cov_pf_attn_fp8_sp_calls_.fetch_add(1, std::memory_order_relaxed);
                            att_pl->run();
                            if (pf_prof3) p3_hk_sub_att += (now_ms() - tsr1);
                        }
                    } else {
                        const KvHbmRegion cur_reg = cmp_reg();
                        DirectPlan* att_pl = (ratio == 2) ? pf.att_sp640_r2.get() : pf.att_sp640_r1.get();
                        for (int sp = 0; sp < sub_per_half; ++sp) {
                            const int p_idx = h * sub_per_half + sp;
                            att_pl->patch_addr(0, kv_.win_addr(l, kv_slot));
                            att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                            if (!sc_.cur_attn_sink) att_pl->patch_addr(2, la.attn_sink);
                            if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                            if (kv_.compact_win) att_pl->patch_addr(4, kv_.win_sc_addr(l, kv_slot));
                            if (ratio == 1) {
                                const uint32_t wmin = (l >= 21 && replay_min_pos > 0) ? uint32_t(replay_min_pos) : 0u;
                                att_pl->patch_srf(0, uint32_t(kWinSize) | (wmin << 10));
                            }
                            patch_sp640_subplan(att_pl, p_idx);
                            if (pf.sp640_wave_w == 32u) cov_pf_attn_fp8_sp_calls_.fetch_add(1, std::memory_order_relaxed);
                            pre_chain.push_back(att_pl);
                            flush_list.push_back(att_pl);
                            const bool more_sp640_after =
                                (sp + 1 < sub_per_half) ||
                                (h + 1 < n_halves && !((ratio == 2) ? use_sh768_r2_h[h + 1] : use_sh768_r1_h[h + 1]));
                            if (pf.n_sp640_plans > 1 && more_sp640_after) {
                                flush_and_run_pre(pf_prof3 ? &p3_att : nullptr);
                            }
                        }
                    }
                }
            }
            if (sp4_mode && (T != kWinCap || cfg_.rank < cfg_.world_size - 1 || sp4_win_sync_back > 0)) {
                pf.sp4_win_sync_256->patch_addr(2, sp4_win_sync_src);
                pf.sp4_win_sync_256->patch_addr(0, kv_.win_addr(l, kv_slot));
                if (kv_.compact_win) pf.sp4_win_sync_256->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
                tag_pf(pf.sp4_win_sync_256.get(), "win_sync");
                pre_chain.push_back(pf.sp4_win_sync_256.get());
                flush_list.push_back(pf.sp4_win_sync_256.get());
            }
        }

        if (pf_prof3 && !pre_chain.empty()) {
            rt_.flush_patches(flush_list);
            const double ta0 = now_ms();
            rt_.run_chain(pre_chain);
            p3_att += (now_ms() - ta0);
            pre_chain.clear();
            flush_list.clear();
        }

        // Post-Attn (wo_a + wo_b + [optional hc_post + hc_ffn])
        const int pa_k = (layer_dense_hilo(l, kDenseHiloBitWoa, (pf_hilo_mask_ & 8) != 0) ? 2 : 0) |
                         (layer_dense_hilo(l, kDenseHiloBitWob, (pf_hilo_mask_ & 16) != 0) ? 1 : 0);
        DirectPlan* pa_pl = pf.post_attn_var[pa_k] ? pf.post_attn_var[pa_k].get() : pf.post_attn.get();
        {
            auto& pa = *pa_pl;
            const int g_loc = tp4_fsdp_sp4 ? kOGroups : tp4_woa_grps();
            const uint64_t woa_base = tp4_fsdp_sp4 ? sc_.sp4_w_woa : bf16_woa_addr_[l];
            const uint64_t wob_base = tp4_fsdp_sp4 ? sc_.sp4_w_wob : bf16_wob_addr_[l];
            for (int gr = 0; gr < g_loc; ++gr)
                pa.patch_addr(gr, woa_base + uint64_t(gr) * kWoaGrpW);
            pa.patch_addr(8, wob_base);
            if (!use_tp4_dense_ || tp4_fsdp_sp4) {
                pa.patch_addr(9, use_mme_hcmix ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
                pa.patch_addr(10, la.hc_ffn_scale);
                pa.patch_addr(11, la.hc_ffn_base);
                pa.patch_addr(12, la.ffn_norm);
            }
            if (use_hbm_fp8_dense_) {
                pa.patch_addr(13, f8_woa_scale_addr_[l]);
                pa.patch_addr(14, f8_wob_scale_addr_[l]);
            }
            tag_pf(&pa, "post_attn");
            if (!tp4_fsdp_sp4) pre_chain.push_back(&pa);
            flush_list.push_back(&pa);
        }
        if (use_tp4_dense_ && !tp4_fsdp_sp4 && comm_) {
            auto& pab = *pf.post_attn_b;
            pab.patch_addr(0, use_mme_hcmix ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
            pab.patch_addr(1, la.hc_ffn_scale);
            pab.patch_addr(2, la.hc_ffn_base);
            pab.patch_addr(3, la.ffn_norm);
            flush_list.push_back(&pab);
            DirectPlan* route_c1_pl = chunk_use_vl_route
                ? (pf.use_flat_moe ? pf.moe_route_c1_vl.get() : pf.moe_prep_c1_vl.get())
                : (pf.use_flat_moe ? pf.moe_route_c1.get() : pf.moe_prep_c1.get());
            route_c1_pl->patch_addr(0, la.gate_w);
            route_c1_pl->patch_addr(1, la.gate_bias);
            if (chunk_use_vl_route) {
                route_c1_pl->patch_addr(2, bias_vl_addr(l));
                if (ep4_eplb_active_) route_c1_pl->patch_addr(3, eplb_lut_addr(l));
            } else if (ep4_eplb_active_) {
                route_c1_pl->patch_addr(2, eplb_lut_addr(l));
            }
            flush_list.push_back(route_c1_pl);
            rt_.flush_patches(flush_list);
            flush_list.clear();
            const double tpa0 = pf_prof3 ? now_ms() : 0.0;
            const bool pf_tp4_ag = use_tp4_dense_ && !is_dp2_tp4() && !tp4_fsdp_sp4 && tp4_use_ag(T);
            if (use_t2 && use_t2_tp) {
                const uint64_t seq_att = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/false, /*also_host=*/false);
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (pf_tp4_ag) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
                else           tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
                const auto ev_att = tpc->record_long_so();
                DirectPlan* post_att_chain[2] = {&pab, route_c1_pl};
                rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                    post_att_chain, /*signal_host=*/true);
                rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(pre_chain);
                if (pf_tp4_ag) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
                else           tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
                tpc->synchronize();
                pab.run();
                route_c1_pl->run();
            }
            if (pf_prof3) p3_post_attn += (now_ms() - tpa0);
            pre_chain.clear();
        } else if (pf_prof3 && (!pre_chain.empty() || tp4_fsdp_sp4)) {
            if (tp4_fsdp_sp4) pre_chain.push_back(pa_pl);
            rt_.flush_patches(flush_list);
            const double tpa0 = now_ms();
            rt_.run_chain(pre_chain);
            p3_post_attn += (now_ms() - tpa0);
            pre_chain.clear();
            flush_list.clear();
        }

        auto build_sram_moe_plans = [&](int layer_id, bool is_dp, DirectPlan* out_plans[8], int& n_out) {
            n_out = 0;
            const uint32_t m_cap = pf.sram_m_cap;
            const uint32_t m_cap_w2 = use_moe_w2_hilo_ ? (2u * m_cap) : m_cap;
            const uint64_t sb = align4k_u(rt_.sram_base());
            constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
            constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);
            const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
            const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
            const uint64_t x_stride   = uint64_t(m_cap) * kDim;
            const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
            const uint64_t a_stride   = uint64_t(m_cap_w2) * kInterDim;
            const uint64_t y2_stride  = uint64_t(m_cap_w2) * kDim * 2ull;

            rt_.pdma_d2h_sync(sc_.moe_exp_cnt, cnt_raw, size_t(e_loc) * 64 * 4);
            int max_raw_cnt = 0;
            for (int e = 0; e < e_loc; ++e) {
                const int c = cnt_raw[e * 64 + 1];
                if (c > max_raw_cnt) max_raw_cnt = c;
            }
            const int l_off = (layer_id - hbm_fp8_layers_) * e_loc;

            auto populate_sram_pass = [&](int m_start, DirectPlan* gather_pl, DirectPlan* red_pl,
                                          DirectPlan* dst_plans[8], int& dst_n) {
                dst_n = 0;
                if (gather_pl) dst_plans[dst_n++] = gather_pl;
                int n_act = 0;
                for (int e = 0; e < e_loc; ++e) {
                    if (cnt_raw[e * 64 + 1] > m_start) active_e[n_act++] = e;
                }
                for (int i = 0; i < n_act; ++i) {
                    meta_host[i] = l_off + active_e[i];
                    meta_host[128 + i] = active_e[i];
                }
                for (int i = n_act; i < 128; ++i) {
                    meta_host[i] = -1;
                    meta_host[128 + i] = -1;
                }
                meta_host[256] = layer_id * e_loc;
                if (n_act > 0) {
                    rt_.pdma_h2d_sync(meta_host, sc_.moe_meta, 260u * 4u);
                    auto* dset = pf.sram_dyn_set.get();
                    dset->reset();
                    const int n_chunks = (n_act + 47) / 48;
                    for (int c = 0; c < n_chunks; ++c) {
                        const uint32_t base = uint32_t(c * 48);
                        const uint32_t n_c = uint32_t(std::min(48, n_act - c * 48));
                        const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                        auto& p13 = *pf.sram_w13[c];
                        auto& p2  = *pf.sram_w2[c];
                        p13.set_opt_mask(opt_m13);

                        uint32_t tail13_sigs = 0;
                        for (uint32_t k = 0; k < n_c; ++k) {
                            const uint32_t e = uint32_t(active_e[base + k]);
                            const int cnt = std::min(cnt_raw[e * 64 + 1] - m_start, int(m_cap));
                            const int tier = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                            const uint32_t buf = k & 1u;
                            const bool is_tail = (k + 2u >= n_c);
                            const DirectMmeJob jm13{tm13_tab[tier],
                                                    sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                    s_w13[buf],
                                                    sc_.moe_y_w13 + uint64_t(k) * y13_stride, 0};
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + 94u) : (rt_.sob_base() + 48u + k);
                            const uint32_t sig13 = dset->set_stage(base + k, std::span<const DirectMmeJob>(&jm13, 1),
                                                                   /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(k), sig13);
                        }
                        p13.set_dyn_wait(46, tail13_sigs);

                        const uint32_t n_pairs = (n_c + 1u) / 2u;
                        const uint64_t opt_m2 = (1ull << n_pairs) - 1ull;
                        p2.set_opt_mask(opt_m2);
                        uint32_t tail2_sigs = 0;
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const uint32_t k0 = p * 2u;
                            const uint32_t e0 = uint32_t(active_e[base + k0]);
                            const int cnt0 = std::min(cnt_raw[e0 * 64 + 1] - m_start, int(m_cap));
                            const int cnt0_w2 = use_moe_w2_hilo_ ? (2 * cnt0) : cnt0;
                            const int t0 = (cnt0_w2 <= 8) ? 0 : ((cnt0_w2 <= 16) ? 1 : ((cnt0_w2 <= 32) ? 2 : ((cnt0_w2 <= 64) ? 3 : ((cnt0_w2 <= 128) ? 4 : 5))));
                            const uint32_t buf = p & 1u;
                            const uint64_t sb_pair = s_w2_pair[buf];
                            DirectMmeJob jobs2[2];
                            size_t nj = 1;
                            jobs2[0] = {tm2_tab[t0], sc_.moe_act_exp + uint64_t(e0) * a_stride,
                                        sb_pair, sc_.moe_y_w2 + uint64_t(e0) * y2_stride, 0};
                            if (k0 + 1u < n_c) {
                                const uint32_t e1 = uint32_t(active_e[base + k0 + 1u]);
                                const int cnt1 = std::min(cnt_raw[e1 * 64 + 1] - m_start, int(m_cap));
                                const int cnt1_w2 = use_moe_w2_hilo_ ? (2 * cnt1) : cnt1;
                                const int t1 = (cnt1_w2 <= 8) ? 0 : ((cnt1_w2 <= 16) ? 1 : ((cnt1_w2 <= 32) ? 2 : ((cnt1_w2 <= 64) ? 3 : ((cnt1_w2 <= 128) ? 4 : 5))));
                                jobs2[1] = {tm2_tab[t1], sc_.moe_act_exp + uint64_t(e1) * a_stride,
                                            sb_pair + kW2Bytes, sc_.moe_y_w2 + uint64_t(e1) * y2_stride, 0};
                                nj = 2;
                            }
                            const bool is_tail = (p + 2u >= n_pairs);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 24u + p);
                            const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * 24u + p,
                                                                  std::span<const DirectMmeJob>(jobs2, nj),
                                                                  /*has_wait=*/true, 24u, buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                        dst_plans[dst_n++] = &p13;
                        dst_plans[dst_n++] = &p2;
                    }
                    dset->upload();
                }
                dst_plans[dst_n++] = red_pl;
            };

            DirectPlan* red_pl     = is_dp ? pf.sram_reduce_dp.get()    : pf.sram_reduce_c1.get();
            DirectPlan* gather_ovf = is_dp ? pf.moe_gather_ovf_dp.get() : pf.moe_gather_ovf_c1.get();
            DirectPlan* red_ovf    = is_dp ? pf.sram_ovf_red_dp.get()   : pf.sram_ovf_red_c1.get();
            populate_sram_pass(0, nullptr, red_pl, out_plans, n_out);

            // Batched 2-way pipelined SRAM Ping-Pong overflow (replaces serial 1-expert sram_ovf_exp!)
            if (max_raw_cnt > pr_max_cnt) pr_max_cnt = max_raw_cnt;
            if (kv_trace_.enabled()) {
                int32_t moe_cnt_tmp[MoeRoutingHistogram::kMaxLocalExperts]{};
                const int ne = std::min(e_loc, MoeRoutingHistogram::kMaxLocalExperts);
                for (int e = 0; e < ne; ++e) moe_cnt_tmp[e] = cnt_raw[e * 64 + 1];
                kv_trace_.record_moe_counts(layer_id, moe_cnt_tmp, ne, T, /*is_decode=*/false);
            }
            if (max_raw_cnt > int(m_cap)) {
                ++pr_ovf_layers;
                const double t_ov0 = pf_prof ? now_ms() : 0.0;
                rt_.run_chain(std::span<DirectPlan* const>(out_plans, size_t(n_out)));
                const double t_p0 = pf_prof ? now_ms() : 0.0;
                if (pf_prof) pr_moe_sram += (t_p0 - t_ov0);
                for (uint32_t m_start = m_cap; m_start < uint32_t(max_raw_cnt); m_start += m_cap) {
                    ++pr_ovf_passes;
                    const bool is_last_pass = (m_start + m_cap >= uint32_t(max_raw_cnt));
                    gather_ovf->patch_srf(0, m_cap | ((m_start >> 4) << 24));
                    if (use_moe_fp8_143_) red_ovf->patch_srf(0, uint32_t(layer_id * e_loc));
                    {
                        DirectPlan* ovf_fl[2] = {gather_ovf, red_ovf};
                        rt_.flush_patches(std::span<DirectPlan* const>(ovf_fl, use_moe_fp8_143_ ? 2u : 1u));
                    }
                    populate_sram_pass(int(m_start), gather_ovf, red_ovf, out_plans, n_out);
                    if (!is_last_pass) {
                        rt_.run_chain(std::span<DirectPlan* const>(out_plans, size_t(n_out)));
                    }
                }
                if (pf_prof) pr_moe_ovf += (now_ms() - t_p0);
            }
        };

        auto build_flat_moe_plans = [&](int layer_id, bool is_dp, DirectPlan* out_plans[12], int& n_out,
                                        bool rx_from_dyn = false, bool defer_upload = false,
                                        DirectDynMmeSet** out_dset = nullptr, uint32_t* out_meta_bytes = nullptr) {
            n_out = 0;
            if (out_dset) *out_dset = nullptr;
            if (out_meta_bytes) *out_meta_bytes = 0u;
            const bool is_hbm = (fp8_w13_addr_[layer_id] != 0);
            const uint32_t flat_max_rows = sc_.moe_flat_max_rows;
            const uint32_t flat_y13_rows = sc_.moe_flat_y13_rows;
            const uint32_t kChunk = flat_sram_kchunk_;
            const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
            const uint32_t kTailSob13 = 2u * kChunk - 2u;
            const uint32_t kTailWait13 = kChunk - 2u;
            const uint64_t sb = align4k_u(rt_.sram_base());
            const uint64_t F_loc_pf = uint64_t(moe_inter_dim());
            const uint64_t kW13SlotB = uint64_t(2u * F_loc_pf) * uint64_t(kDim);
            const uint64_t kW2SlotB  = uint64_t(kDim) * uint64_t(F_loc_pf);
            const uint64_t s_w13[2]      = {sb, sb + (use_tp4_moe_ ? 4ull : 1ull) * kW13SlotB};
            const uint64_t s_w2_pair[2]  = {sb, sb + (use_tp4_moe_ ? 8ull : 2ull) * kW2SlotB};

            const uint32_t rcnt_stride_pf = use_tp_moe() ? 384u : (pf.use_sram_moe ? 128u : 64u);
            const uint32_t meta_bytes_pf = use_tp_moe() ? (2688u * 4u) : (768u * 4u);
            if (rx_from_dyn) {
                std::memcpy(route_cnt_host, rt_.pdma_rx_data(), 24ull * uint64_t(rcnt_stride_pf) * 4ull);
            } else {
                rt_.pdma_d2h_sync(sc_.moe_route_cnt, route_cnt_host, 24ull * uint64_t(rcnt_stride_pf) * 4ull);
            }
            int32_t exp_cnt[384] = {};
            int max_raw_cnt = 0;
            int all_act[384];
            int n_all_act = 0;
            for (int e = 0; e < e_loc; ++e) {
                int32_t c = 0;
                for (int p = 0; p < 24; ++p) c += route_cnt_host[p * int(rcnt_stride_pf) + e];
                exp_cnt[e] = c;
                if (c > 0) {
                    all_act[n_all_act++] = e;
                    if (c > max_raw_cnt) max_raw_cnt = c;
                }
            }
            if (max_raw_cnt > pr_max_cnt) pr_max_cnt = max_raw_cnt;
            if (kv_trace_.enabled()) {
                kv_trace_.record_moe_counts(layer_id, exp_cnt, e_loc, T, /*is_decode=*/false);
            }
            if (pf_dump_routes && is_dp && T >= 1024) {
                static FILE* rf = nullptr;
                if (!rf) {
                    const std::string rp = "/tmp/pf_routes_r" + std::to_string(cfg_.rank) + ".csv";
                    rf = std::fopen(rp.c_str(), "w");
                }
                if (rf) {
                    int tot_r = 0;
                    for (int e = 0; e < e_loc; ++e) tot_r += exp_cnt[e];
                    std::fprintf(rf, "%d,%d,%d,%d", start_pos, layer_id, tot_r, max_raw_cnt);
                    for (int e = 0; e < e_loc; ++e) std::fprintf(rf, ",%d", exp_cnt[e]);
                    std::fprintf(rf, "\n");
                    std::fflush(rf);
                }
            }

            const bool layer_wht64 = f8_143_pf && layer_uses_wht64(layer_id);
            const bool layer_w2_hilo = f8_143_pf && layer_uses_w2_hilo(layer_id, /*is_prefill=*/true);
            DirectPlan* gather_pl  = (layer_wht64 && (is_dp ? pf.moe_gather_flat_dp_wht64 : pf.moe_gather_flat_c1_wht64))
                                         ? (is_dp ? pf.moe_gather_flat_dp_wht64.get()     : pf.moe_gather_flat_c1_wht64.get())
                                         : (is_dp ? pf.moe_gather_flat_dp.get()           : pf.moe_gather_flat_c1.get());
            DirectPlan* red_pl     = layer_wht64
                                         ? (is_dp ? pf.moe_reduce_flat_dp_wht64.get()     : pf.moe_reduce_flat_c1_wht64.get())
                                         : (is_dp ? pf.moe_reduce_flat_dp.get()           : pf.moe_reduce_flat_c1.get());
            DirectPlan* red_acc_pl = layer_wht64
                                         ? (is_dp ? pf.moe_reduce_flat_acc_dp_wht64.get() : pf.moe_reduce_flat_acc_c1_wht64.get())
                                         : (is_dp ? pf.moe_reduce_flat_acc_dp.get()       : pf.moe_reduce_flat_acc_c1.get());

            if (n_all_act == 0) {
                meta_host[256] = layer_id * e_loc;
                if (defer_upload) {
                    if (out_meta_bytes) *out_meta_bytes = meta_bytes_pf;
                } else {
                    const int32_t eb = layer_id * e_loc;
                    rt_.pdma_h2d_sync(&eb, sc_.moe_meta + 256ull * 4ull, 4u);
                }
                if (cap_ticks && red_pl) red_pl->rebind_tick_slots("pf_moe_reduce_L" + std::to_string(layer_id));
                out_plans[n_out++] = red_pl;
                return;
            }

            std::sort(all_act, all_act + n_all_act, [&](int a, int b) {
                return (exp_cnt[a] != exp_cnt[b]) ? (exp_cnt[a] > exp_cnt[b]) : (a < b);
            });

            const uint32_t flat_max_rows_eff = layer_wht64 ? sc_.moe_flat_max_rows_1p : flat_max_rows;
            auto padded_m = [&](int c) -> uint32_t {
                uint32_t tot = 0u;
                int rem = c;
                while (rem > 0) {
                    if (has_f8_t512 && rem > 320) {
                        tot += 512u;
                        rem -= 512;
                    } else if (rem > 128) {
                        tot += 256u;
                        rem -= 256;
                    } else {
                        tot += (rem <= 8) ? 8u : ((rem <= 16) ? 16u : ((rem <= 32) ? 32u : ((rem <= 64) ? 64u : 128u)));
                        rem = 0;
                    }
                }
                return tot;
            };
            auto emit_w13_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, uint32_t y13_off, int cnt, uint64_t w_addr) {
                for (int off = 0; off < cnt; ) {
                    const int rem = cnt - off;
                    int tier = 5;
                    int step = 256;
                    if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                    else if (rem <= 8)   { tier = 0; step = 8; }
                    else if (rem <= 16)  { tier = 1; step = 16; }
                    else if (rem <= 32)  { tier = 2; step = 32; }
                    else if (rem <= 64)  { tier = 3; step = 64; }
                    else if (rem <= 128) { tier = 4; step = 128; }
                    dst.push_back({tm13_tab[tier],
                                   sc_.moe_x_exp + uint64_t(row_off + uint32_t(off)) * kDim,
                                   w_addr,
                                   sc_.moe_y_w13 + uint64_t(y13_off + uint32_t(off)) * (2ull * F_loc_pf) * 2ull,
                                   0});
                    off += step;
                }
            };
            auto emit_w2_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
                const uint32_t base_w2 = layer_w2_hilo ? (2u * row_off) : row_off;
                const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
                for (int off = 0; off < cnt_w2; ) {
                    const int rem = cnt_w2 - off;
                    int tier = 5;
                    int step = 256;
                    if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                    else if (rem <= 8)   { tier = 0; step = 8; }
                    else if (rem <= 16)  { tier = 1; step = 16; }
                    else if (rem <= 32)  { tier = 2; step = 32; }
                    else if (rem <= 64)  { tier = 3; step = 64; }
                    else if (rem <= 128) { tier = 4; step = 128; }
                    dst.push_back({tm2_tab[tier],
                                   sc_.moe_act_exp + uint64_t(base_w2 + uint32_t(off)) * F_loc_pf,
                                   w_addr,
                                   sc_.moe_y_w2 + uint64_t(base_w2 + uint32_t(off)) * kDim * 2ull,
                                   0});
                    off += step;
                }
            };

            const int l_sram_off = (layer_id - hbm_fp8_layers_) * e_loc;
            const int kHalfHbm = (e_loc + 1) / 2;
            std::vector<DirectMmeJob> tmp_jobs;
            tmp_jobs.reserve(32);

            int idx = 0;
            int sub_batch = 0;
            while (idx < n_all_act) {
                int batch_e[384];
                int n_b = 0;
                uint32_t cur_row = 0u;
                uint32_t cur_y13 = 0u;
                while (idx < n_all_act) {
                    const int e = all_act[idx];
                    const uint32_t pm = padded_m(exp_cnt[e]);
                    if (!is_hbm && n_b > 0 && (uint32_t(n_b) % kChunk) == 0u) cur_y13 = 0u;
                    const uint32_t y_lim = is_hbm ? std::min(flat_max_rows_eff, flat_y13_rows) : flat_y13_rows;
                    if (pm > flat_max_rows_eff || pm > y_lim) {
                        throw std::runtime_error("dsv41: single expert padded rows " + std::to_string(pm) +
                                                 " exceeds flat MoE scratch limit " +
                                                 std::to_string(std::min(flat_max_rows_eff, y_lim)));
                    }
                    if (n_b > 0 && (cur_row + pm > flat_max_rows_eff || cur_y13 + pm > y_lim)) break;
                    batch_e[n_b++] = e;
                    cur_row += pm;
                    cur_y13 += pm;
                    ++idx;
                }
                const bool is_last_batch = (idx >= n_all_act);
                const bool defer_this = defer_upload && is_last_batch;
                const bool fuse_ovf_upload = !is_last_batch && rt_.chain_enabled();
                const bool skip_sync_upload = defer_this || fuse_ovf_upload;
                DirectDynMmeSet* cur_dset = nullptr;
                if (sub_batch > 0) ++pr_ovf_passes;
                if (sub_batch == 1) ++pr_ovf_layers;

                if (use_tp_moe()) {
                    for (int i = 0; i < 384; ++i) {
                        meta_host[384 + i]  = -1;
                        meta_host[768 + i]  = -1;
                        meta_host[1152 + i] = -1;
                        meta_host[1536 + i] = 0;
                        meta_host[1920 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                        meta_host[2304 + i] = 0;
                    }
                } else {
                    for (int i = 0; i < 128; ++i) {
                        meta_host[i] = -1;
                        meta_host[128 + i] = -1;
                        meta_host[384 + i] = -1;
                        meta_host[512 + i] = 0;
                        meta_host[640 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                    }
                }
                meta_host[256] = layer_id * e_loc;

                DirectPlan* b_plans[12];
                int n_bp = 0;
                if (cap_ticks && gather_pl) {
                    gather_pl->rebind_tick_slots("pf_moe_gather_L" + std::to_string(layer_id));
                }
                b_plans[n_bp++] = gather_pl;

                if (is_hbm) {
                    j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
                    uint32_t r_off = 0u;
                    int na = 0, nb = 0;
                    for (int i = 0; i < n_b; ++i) {
                        const int e = batch_e[i];
                        const int c = exp_cnt[e];
                        const uint32_t pm = padded_m(c);
                        const bool go_b = (n_b >= 2) && ((i & 1) != 0);
                        const int mk = go_b ? (kHalfHbm + nb++) : (na++);
                        if (use_tp_moe()) {
                            meta_host[1152 + e] = int32_t(r_off);
                            meta_host[1536 + e] = int32_t(r_off);
                            meta_host[2304 + e] = int32_t(pm);
                            meta_host[384 + mk] = layer_id * e_loc + e;
                            meta_host[768 + mk] = e;
                        } else {
                            meta_host[384 + e] = int32_t(r_off);
                            meta_host[512 + e] = int32_t(r_off);
                            meta_host[mk] = layer_id * e_loc + e;
                            meta_host[128 + mk] = e;
                        }
                        emit_w13_jobs(go_b ? j13_b : j13_a, r_off, r_off, c, fp8_w13_addr_[layer_id] + uint64_t(e) * w13_stride);
                        emit_w2_jobs(go_b ? j2_b : j2_a, r_off, c, fp8_w2_addr_[layer_id] + uint64_t(e) * w2_stride);
                        r_off += pm;
                    }
                    if (!skip_sync_upload) rt_.pdma_h2d_sync(meta_host, sc_.moe_meta, meta_bytes_pf);
                    auto* dset = flat_hbm_dyn_set_.get();
                    cur_dset = dset;
                    auto* exec_4s = layer_wht64 ? flat_hbm_exec_4s_wht64_.get() : flat_hbm_exec_4s_.get();
                    auto* exec_2s = layer_wht64 ? flat_hbm_exec_2s_wht64_.get() : flat_hbm_exec_2s_.get();
                    if (cap_ticks) {
                        dset->set_prof_tag("pf_flat_mme_L" + std::to_string(layer_id));
                        exec_4s->rebind_tick_slots("pf_flat_exec_L" + std::to_string(layer_id));
                        exec_2s->rebind_tick_slots("pf_flat_exec_L" + std::to_string(layer_id));
                    }
                    dset->reset();
                    if (nb > 0) {
                        const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                        const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                        const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.chain_sob());
                        if (!skip_sync_upload) dset->upload();
                        else if (defer_this) {
                            if (out_dset) *out_dset = dset;
                            if (out_meta_bytes) *out_meta_bytes = meta_bytes_pf;
                        }
                        exec_4s->set_dyn_wait(0, c13_a);
                        exec_4s->set_dyn_wait(1, c13_b);
                        exec_4s->set_dyn_host_credits(c2_a + c2_b);
                        b_plans[n_bp++] = exec_4s;
                    } else {
                        const uint32_t c13 = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c2  = dset->set_stage(1u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                        if (!skip_sync_upload) dset->upload();
                        else if (defer_this) {
                            if (out_dset) *out_dset = dset;
                            if (out_meta_bytes) *out_meta_bytes = meta_bytes_pf;
                        }
                        exec_2s->set_dyn_wait(0, c13);
                        exec_2s->set_dyn_host_credits(c2);
                        b_plans[n_bp++] = exec_2s;
                    }
                } else {
                    const int n_chunks = (n_b + int(kChunk) - 1) / int(kChunk);
                    uint32_t r_off = 0u;
                    uint32_t y_off = 0u;
                    for (int i = 0; i < n_b; ++i) {
                        if (i > 0 && (uint32_t(i) % kChunk) == 0u) y_off = 0u;
                        const int e = batch_e[i];
                        const uint32_t pm = padded_m(exp_cnt[e]);
                        if (use_tp_moe()) {
                            meta_host[384 + i]  = l_sram_off + e;
                            meta_host[768 + i]  = e;
                            meta_host[1152 + e] = int32_t(r_off);
                            meta_host[1536 + e] = int32_t(y_off);
                            meta_host[2304 + e] = int32_t(pm);
                        } else {
                            meta_host[i] = l_sram_off + e;
                            meta_host[128 + i] = e;
                            meta_host[384 + e] = int32_t(r_off);
                            meta_host[512 + e] = int32_t(y_off);
                        }
                        r_off += pm;
                        y_off += pm;
                    }
                    if (!skip_sync_upload) rt_.pdma_h2d_sync(meta_host, sc_.moe_meta, meta_bytes_pf);
                    auto* dset = flat_sram_dyn_set_.get();
                    cur_dset = dset;
                    if (cap_ticks) {
                        dset->set_prof_tag("pf_flat_sram_mme_L" + std::to_string(layer_id));
                    }
                    dset->reset();
                    for (int c = 0; c < n_chunks; ++c) {
                        const uint32_t base = uint32_t(c) * kChunk;
                        const uint32_t n_c = uint32_t(std::min<int>(int(kChunk), n_b - c * int(kChunk)));
                        auto& p13 = *(layer_wht64 ? flat_sram_w13_wht64_[c] : flat_sram_w13_[c]);
                        auto& p2  = *(layer_wht64 ? flat_sram_w2_wht64_[c]  : flat_sram_w2_[c]);
                        const uint32_t w2_deq_wait = layer_wht64 ? (use_tp4_moe_ ? 192u : 48u) : 24u;

                        if (use_tp4_moe_) {
                            const uint32_t n_b13 = (n_c + 3u) / 4u;
                            p13.set_opt_mask((1ull << n_b13) - 1ull);
                            uint32_t tail13_sigs = 0u;
                            for (uint32_t b = 0; b < n_b13; ++b) {
                                const uint32_t buf = b & 1u;
                                const bool is_tail = (b + 2u >= n_b13);
                                tmp_jobs.clear();
                                for (uint32_t s = 0; s < 4u; ++s) {
                                    const uint32_t k = b * 4u + s;
                                    if (k >= n_c) break;
                                    const int e = batch_e[base + k];
                                    emit_w13_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), uint32_t(meta_host[1536 + e]),
                                                  exp_cnt[e], s_w13[buf] + uint64_t(s) * kW13SlotB);
                                }
                                const uint32_t sob13 = is_tail ? (rt_.sob_base() + 46u) : (rt_.sob_base() + 24u + b);
                                const uint32_t sig13 = dset->set_stage(uint32_t(c) * 24u + b, tmp_jobs,
                                                                       /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13);
                                if (is_tail) tail13_sigs += sig13;
                                else         p13.set_dyn_wait(int(b), sig13);
                            }
                            p13.set_dyn_wait(22, tail13_sigs);

                            const uint32_t n_b2 = (n_c + 7u) / 8u;
                            p2.set_opt_mask((1ull << n_b2) - 1ull);
                            uint32_t tail2_sigs = 0u;
                            for (uint32_t p = 0; p < n_b2; ++p) {
                                const uint32_t buf = p & 1u;
                                const uint64_t sb2 = s_w2_pair[buf];
                                tmp_jobs.clear();
                                for (uint32_t s = 0; s < 8u; ++s) {
                                    const uint32_t k = p * 8u + s;
                                    if (k >= n_c) break;
                                    const int e = batch_e[base + k];
                                    emit_w2_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), exp_cnt[e],
                                                 sb2 + uint64_t(s) * kW2SlotB);
                                }
                                const bool is_tail = (p + 2u >= n_b2);
                                const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 12u + p);
                                const uint32_t sig2 = dset->set_stage(96u + uint32_t(c) * 12u + p, tmp_jobs,
                                                                      /*has_wait=*/true, w2_deq_wait, buf ? 2u : 3u, sob2);
                                if (is_tail) tail2_sigs += sig2;
                                else         p2.set_dyn_wait(int(p), sig2);
                            }
                            p2.set_dyn_host_credits(tail2_sigs);
                        } else {
                            const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                            p13.set_opt_mask(opt_m13);

                            uint32_t tail13_sigs = 0u;
                            for (uint32_t k = 0; k < n_c; ++k) {
                                const int e = batch_e[base + k];
                                const uint32_t buf = k & 1u;
                                const bool is_tail = (k + 2u >= n_c);
                                tmp_jobs.clear();
                                emit_w13_jobs(tmp_jobs, uint32_t(meta_host[384 + e]), uint32_t(meta_host[512 + e]),
                                              exp_cnt[e], s_w13[buf]);
                                const uint32_t sob13 = is_tail ? (rt_.sob_base() + kTailSob13) : (rt_.sob_base() + kChunk + k);
                                const uint32_t sig13 = dset->set_stage(base + k, tmp_jobs,
                                                                       /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13);
                                if (is_tail) tail13_sigs += sig13;
                                else         p13.set_dyn_wait(int(k), sig13);
                            }
                            p13.set_dyn_wait(int(kTailWait13), tail13_sigs);

                            const uint32_t n_pairs = (n_c + 1u) / 2u;
                            const uint64_t opt_m2 = (1ull << n_pairs) - 1ull;
                            p2.set_opt_mask(opt_m2);
                            uint32_t tail2_sigs = 0u;
                            for (uint32_t p = 0; p < n_pairs; ++p) {
                                const uint32_t k0 = p * 2u;
                                const int e0 = batch_e[base + k0];
                                const uint32_t buf = p & 1u;
                                const uint64_t sb_pair = s_w2_pair[buf];
                                tmp_jobs.clear();
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e0]), exp_cnt[e0], sb_pair);
                                if (k0 + 1u < n_c) {
                                    const int e1 = batch_e[base + k0 + 1u];
                                    emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e1]), exp_cnt[e1], sb_pair + kW2SlotB);
                                }
                                const bool is_tail = (p + 2u >= n_pairs);
                                const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + kPairsChunk + p);
                                const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * kPairsChunk + p,
                                                                      tmp_jobs, /*has_wait=*/true, w2_deq_wait, buf ? 2u : 3u, sob2);
                                if (is_tail) tail2_sigs += sig2;
                                else         p2.set_dyn_wait(int(p), sig2);
                            }
                            p2.set_dyn_host_credits(tail2_sigs);
                        }
                        if (cap_ticks) {
                            // Rebind AFTER set_opt_mask so newly enabled stages receive fresh dynamic tick slots.
                            p13.rebind_tick_slots("pf_flat_sram_w13_L" + std::to_string(layer_id));
                            p2.rebind_tick_slots("pf_flat_sram_w2_L" + std::to_string(layer_id));
                        }
                        b_plans[n_bp++] = &p13;
                        b_plans[n_bp++] = &p2;
                    }
                    if (!skip_sync_upload) dset->upload();
                    else if (defer_this) {
                        if (out_dset) *out_dset = dset;
                        if (out_meta_bytes) *out_meta_bytes = meta_bytes_pf;
                    }
                }

                DirectPlan* cur_red = (sub_batch == 0) ? red_pl : red_acc_pl;
                if (cap_ticks && cur_red) {
                    cur_red->rebind_tick_slots("pf_moe_reduce_L" + std::to_string(layer_id));
                }
                b_plans[n_bp++] = cur_red;
                if (is_last_batch) {
                    for (int bi = 0; bi < n_bp; ++bi) out_plans[n_out++] = b_plans[bi];
                } else {
                    const double t_ov0 = pf_prof ? now_ms() : 0.0;
                    if (fuse_ovf_upload) {
                        rt_.submit_dyn_upload_join_gather_chain_sync(
                            cur_dset, meta_host, sc_.moe_meta, meta_bytes_pf, /*gather_credits=*/0u,
                            std::span<DirectPlan* const>(b_plans, size_t(n_bp)));
                    } else {
                        rt_.run_chain(std::span<DirectPlan* const>(b_plans, size_t(n_bp)));
                    }
                    if (pf_prof) pr_moe_ovf += (now_ms() - t_ov0);
                }
                ++sub_batch;
            }
        };

        const hcclDataType_t moe_ar_dt = ((!use_tp4_dense_ && use_hcl_fp32_) || dp2_moe_f32()) ? hcclFloat32 : hcclBfloat16;
        DirectPlan* post_pl = pf.post_moe_for(db);
        const int sh_k = layer_dense_hilo(l, kDenseHiloBitSh13, (pf_hilo_mask_ & 32) != 0) ? 1 : 0;
        DirectPlan* sh_up_pl = (use_fp8_shared_expert_ && pf.shared_up_hilo[sh_k][db])
                                   ? pf.shared_up_hilo[sh_k][db].get()
                                   : pf.shared_up[db].get();
        DirectPlan* sh_pl = (use_fp8_shared_expert_ && pf.shared_hilo[sh_k][db])
                                ? pf.shared_hilo[sh_k][db].get()
                                : pf.shared[db].get();
        if (use_dp) {
            if (tp4_fsdp_sp4) {
                pf.shared_tp4_sp4[db]->patch_addr(0, bf16_sh13_addr_[l]);
                pf.shared_tp4_sp4[db]->patch_addr(1, bf16_sh2_addr_[l]);
                flush_list.push_back(pf.shared_tp4_sp4[db].get());
            } else {
                sh_up_pl->patch_addr(0, bf16_sh13_addr_[l]);
                if (use_fp8_shared_expert_) {
                    sh_up_pl->patch_addr(1, f8_sh13_scale_addr_[l]);
                }
                if (use_fp8_sh2_) {
                    pf.post_moe_db[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                    flush_list.push_back(pf.post_moe_db[db].get());
                }
                pf.shared_dn[db]->patch_addr(0, bf16_sh2_addr_[l]);
                flush_list.push_back(sh_up_pl);
                flush_list.push_back(pf.shared_dn[db].get());
            }
            DirectPlan* route_dp_pl = nullptr;
            DirectPlan* pre_ag_pl = chunk_use_vl_route ? pf.moe_pre_ag_vl.get() : pf.moe_pre_ag.get();
            if (!tp4_fsdp_sp4 && pf.use_flat_moe && pf.use_fp8_ag) {
                pre_ag_pl->patch_addr(0, la.gate_w);
                pre_ag_pl->patch_addr(1, la.gate_bias);
                if (chunk_use_vl_route) pre_ag_pl->patch_addr(2, bias_vl_addr(l));
                tag_pf(pre_ag_pl, "moe_pre_ag");
                flush_list.push_back(pre_ag_pl);
                if (!tp4_fsdp_sp4 && !pf_prof3) pre_chain.push_back(pre_ag_pl);
                route_dp_pl = pf.moe_route_pkt_dp.get();
                if (ep4_eplb_active_) {
                    route_dp_pl->patch_addr(0, eplb_lut_addr(l));
                    flush_list.push_back(route_dp_pl);
                }
                tag_pf(route_dp_pl, "moe_route");
            } else {
                route_dp_pl = chunk_use_vl_route
                    ? (pf.use_flat_moe ? pf.moe_route_dp_vl.get() : pf.moe_prep_dp_vl.get())
                    : (pf.use_flat_moe ? pf.moe_route_dp.get() : pf.moe_prep_dp.get());
                route_dp_pl->patch_addr(0, la.gate_w);
                route_dp_pl->patch_addr(1, la.gate_bias);
                if (chunk_use_vl_route) {
                    route_dp_pl->patch_addr(2, bias_vl_addr(l));
                    if (ep4_eplb_active_) route_dp_pl->patch_addr(3, eplb_lut_addr(l));
                } else if (ep4_eplb_active_) {
                    route_dp_pl->patch_addr(2, eplb_lut_addr(l));
                }
                tag_pf(route_dp_pl, "moe_route");
                flush_list.push_back(route_dp_pl);
            }
            if (cap_ticks) {
                tag_pf(tp4_fsdp_sp4 ? pf.shared_up[0].get() : sh_up_pl, "sh_up");
                if (tp4_fsdp_sp4) tag_pf(pf.shared_tp4_sp4[db].get(), "sh_dn");
                else tag_pf(pf.shared_dn[db].get(), "sh_dn");
                tag_pf(post_pl, "post_moe");
            }
            if (!pf_prof3 && use_t2) {
                rt_.flush_patches_fence63(flush_list);
            } else {
                rt_.flush_patches(flush_list);
            }

            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            const bool is_last = (l == max_layers - 1);
            const bool need_host_sync = is_last || (sp4_mode && !sp4_dev_chain);
            const bool prefetch_next_wqb = tp4_fsdp_sp4 && (l + 1 < max_layers) &&
                !(l20_compress_only && (l + 1 == 20) && (max_layers == 21) &&
                  !compute_logits && !seed_dspark && !out_prompt_logprobs);
            DirectPlan* ag_ov_pl = tp4_fsdp_sp4 ? pf.shared_up[0].get() : sh_up_pl;
            auto emit_ag = [&]() {
                // Safe ping-pong/epoch RTR elision: every layer separates x_glob AG by an all-to-all
                // reduce_scatter/all_reduce after compute completion (seq_rs), proving x_glob is dead on all ranks.
                CommStreamDesc ag_desc{};
                ag_desc.allow_rtr_elision = true;
                if (pf.use_fp8_ag) {
                    // 5376 raw bytes/tok = 2688 x 2B elements (HCCL AllGather is raw byte copy; hcclBfloat16 is supported).
                    (void)comm_->all_gather_async(sc_.act_f8, sc_.x_glob, size_t(T) * 2688u, hcclBfloat16, ag_desc);
                } else {
                    (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T) * kDim, hcclBfloat16, ag_desc);
                }
            };
            if (pf_prof3) {
                if (!pre_chain.empty()) {
                    rt_.run_chain(pre_chain);
                    pre_chain.clear();
                }
                if (tp4_fsdp_sp4) pa_pl->run();
                if (pf.use_fp8_ag) {
                    const double trp0 = now_ms();
                    pre_ag_pl->run();
                    p3_route += (now_ms() - trp0);
                }
                const double tag0 = now_ms();
                emit_ag();
                comm_->synchronize();
                p3_agmoe += (now_ms() - tag0);
                if (prefetch_next_wqb && tpc) {
                    tpc->all_gather(bf16_wqb_addr_[l + 1], sc_.sp4_w_wob, 8192ull * kQLora, hcclBfloat16);
                    if (is_dp2_tp4()) has_ev_wqb = true;
                }
                const double tsu0 = now_ms();
                if (ag_ov_pl) ag_ov_pl->run();
                p3_shup += (now_ms() - tsu0);
                const double trt0 = now_ms();
                route_dp_pl->run();
                p3_route += (now_ms() - trt0);
                launch_interior_dma(l);

                const double tmc0 = now_ms();
                if (pf.use_flat_moe) {
                    build_flat_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans);
                } else if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) {
                    build_sram_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans);
                } else {
                    moe_plans[n_moe_plans++] = dispatch_dyn_moe(l, /*is_dp=*/true);
                }
                if (tp4_fsdp_sp4) moe_plans[n_moe_plans++] = pf.shared_tp4_sp4[db].get();
                p3_moecpu += (now_ms() - tmc0);

                for (int mi = 0; mi < n_moe_plans; ++mi) {
                    const double tm0 = now_ms();
                    moe_plans[mi]->run();
                    const double dt = now_ms() - tm0;
                    if (moe_plans[mi] == pf.moe_gather_flat_dp.get() || moe_plans[mi] == pf.moe_gather_flat_dp_wht64.get()) p3_moegath += dt;
                    else if (moe_plans[mi] == pf.moe_reduce_flat_dp.get() || moe_plans[mi] == pf.moe_reduce_flat_acc_dp.get() ||
                             moe_plans[mi] == pf.moe_reduce_flat_dp_wht64.get() || moe_plans[mi] == pf.moe_reduce_flat_acc_dp_wht64.get()) p3_moered += dt;
                    else if (moe_plans[mi] == flat_hbm_exec_4s_.get() || moe_plans[mi] == flat_hbm_exec_2s_.get() ||
                             moe_plans[mi] == flat_hbm_exec_4s_wht64_.get() || moe_plans[mi] == flat_hbm_exec_2s_wht64_.get()) p3_moehbm += dt;
                    else if (moe_plans[mi] == flat_sram_w13_[0].get() || moe_plans[mi] == flat_sram_w13_[1].get() || moe_plans[mi] == flat_sram_w13_[2].get() ||
                             moe_plans[mi] == flat_sram_w13_wht64_[0].get() || moe_plans[mi] == flat_sram_w13_wht64_[1].get() || moe_plans[mi] == flat_sram_w13_wht64_[2].get()) p3_moesram13 += dt;
                    else if (moe_plans[mi] == flat_sram_w2_[0].get() || moe_plans[mi] == flat_sram_w2_[1].get() || moe_plans[mi] == flat_sram_w2_[2].get() ||
                             moe_plans[mi] == flat_sram_w2_wht64_[0].get() || moe_plans[mi] == flat_sram_w2_wht64_[1].get() || moe_plans[mi] == flat_sram_w2_wht64_[2].get()) p3_moesram2 += dt;
                    else if (tp4_fsdp_sp4 && moe_plans[mi] == pf.shared_tp4_sp4[db].get()) p3_shdn += dt;
                    else p3_moesram13 += dt;
                }
                const double trs0 = now_ms();
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                comm_->synchronize();
                p3_rs += (now_ms() - trs0);
                if (!tp4_fsdp_sp4) {
                    const double tsd0 = now_ms();
                    pf.shared_dn[db]->run();
                    p3_shdn += (now_ms() - tsd0);
                }
                const double tpo0 = now_ms();
                post_pl->run();
                p3_post += (now_ms() - tpo0);
                launch_stage_d2h();
            } else if (use_t2) {
                const double t_pm0 = pf_prof ? now_ms() : 0.0;
                uint64_t seq_ag = 0;
                if (tp4_fsdp_sp4) {
                    if (!pre_chain.empty()) {
                        if (has_ev_kv) {
                            rt_.submit_overlap_chain_after_hcl(sp4_overlap_pl, uint32_t(ev_kv.long_so_index), ev_kv.target_value,
                                                               pre_chain, /*signal_host=*/false, nullptr, /*also_fence63=*/true);
                        } else {
                            rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true, /*also_host=*/false);
                        }
                    } else if (has_ev_kv) {
                        if (sp4_overlap_pl) {
                            DirectPlan* ov_p = sp4_overlap_pl;
                            rt_.run_chain(std::span<DirectPlan* const>(&ov_p, 1));
                        }
                        comm_->synchronize();
                    }
                    DirectPlan* tp4_post_chain[2] = {pa_pl, pre_ag_pl};
                    const size_t n_tp4_post = (pf.use_flat_moe && pf.use_fp8_ag) ? 2u : 1u;
                    if (has_ev_wo) {
                        if (n_tp4_post == 1u) {
                            rt_.submit_plan_after_hcl(uint32_t(ev_wo.long_so_index), ev_wo.target_value,
                                                      *pa_pl, /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                        } else {
                            rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_wo.long_so_index), ev_wo.target_value,
                                                               std::span<DirectPlan* const>(tp4_post_chain, n_tp4_post),
                                                               /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                        }
                    } else {
                        seq_ag = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(tp4_post_chain, n_tp4_post),
                                                             /*also_fence63=*/true, /*also_host=*/false);
                    }
                } else {
                    if (has_ev_kv) {
                        rt_.submit_overlap_chain_after_hcl(sp4_overlap_pl, uint32_t(ev_kv.long_so_index), ev_kv.target_value,
                                                           pre_chain, /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                    } else {
                        seq_ag = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true, /*also_host=*/false);
                    }
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                emit_ag();
                const auto ev_ag = comm_->record_long_so();
                if (prefetch_next_wqb && tpc) {
                    if (is_dp2_tp4()) {
                        tpc->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                    }
                    tpc->all_gather(bf16_wqb_addr_[l + 1], sc_.sp4_w_wob, 8192ull * kQLora, hcclBfloat16);
                    if (is_dp2_tp4()) has_ev_wqb = true;
                }

                DirectDynMmeSet* flat_dset = nullptr;
                uint32_t flat_meta_bytes = 0u;
                const bool route_wait_rx = pf.use_flat_moe && (ag_ov_pl != nullptr);
                if (ag_ov_pl) {
                    if (pf.use_flat_moe) {
                        const uint32_t rcnt_bytes_dp = 24u * (use_tp_moe() ? 384u : (pf.use_sram_moe ? 128u : 64u)) * 4u;
                        rt_.submit_overlap_then_route_rx(*ag_ov_pl, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                         *route_dp_pl, sc_.moe_route_cnt, rcnt_bytes_dp);
                        rt_.wait_host_credits(1);
                    } else {
                        rt_.submit_overlap_then_join_hcl(*ag_ov_pl, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                         *route_dp_pl, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                        rt_.wait_host_credits(1);
                    }
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                              *route_dp_pl, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                    rt_.wait_host_credits(1);
                }
                launch_interior_dma(l);
                const double t_m0 = pf_prof ? now_ms() : 0.0;
                if (pf_prof) pr_pre_moe += (t_m0 - t_pm0);

                if (pf.use_flat_moe) {
                    build_flat_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans,
                                         /*rx_from_dyn=*/route_wait_rx, /*defer_upload=*/route_wait_rx,
                                         &flat_dset, &flat_meta_bytes);
                } else if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) {
                    build_sram_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans);
                } else {
                    moe_plans[n_moe_plans++] = dispatch_dyn_moe(l, /*is_dp=*/true);
                    if (pf_prof && moe_plans[0] == pf.sram_ovf_red_dp.get()) ++pr_hbm_ovf_layers;
                }
                if (tp4_fsdp_sp4) moe_plans[n_moe_plans++] = pf.shared_tp4_sp4[db].get();
                const double t_m1 = pf_prof ? now_ms() : 0.0;
                if (pf_prof) {
                    if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) pr_moe_sram += (t_m1 - t_m0);
                    else pr_moe_hbm += (t_m1 - t_m0);
                }
                uint64_t seq_rs = 0;
                if (pf.use_flat_moe && (flat_dset != nullptr || flat_meta_bytes > 0u)) {
                    seq_rs = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                        flat_dset, meta_host, sc_.moe_meta, flat_meta_bytes, /*gather_credits=*/0u,
                        std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                        /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq_rs = rt_.submit_chain_signal_hcl(
                        std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                        /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                const auto ev_rs = comm_->record_long_so();

                const bool prof_sync = (pf_prof >= 2);
                const bool do_host_sync = need_host_sync || prof_sync;
                if (tp4_fsdp_sp4) {
                    rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                              *post_pl, /*signal_host=*/do_host_sync, nullptr,
                                              /*also_fence63=*/!do_host_sync);
                } else {
                    rt_.submit_overlap_then_join_hcl(*pf.shared_dn[db], uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                     *post_pl, /*signal_host=*/do_host_sync, nullptr,
                                                     /*also_fence63=*/!do_host_sync);
                }
                // Race-free async zero-copy D2H strictly AFTER build_flat_moe_plans + submit_*_signal_hcl + submit_*_after_hcl!
                const bool post_drained = launch_stage_d2h(do_host_sync);
                if (do_host_sync && !post_drained) {
                    rt_.wait_host_credits(1u + pending_stage_d2h_credits);
                    pending_stage_d2h_credits = 0u;
                }
                if (pf_prof) pr_rs_post += (now_ms() - t_m1);
            } else {
                rt_.run_chain(pre_chain);
                if (tp4_fsdp_sp4) {
                    pa_pl->run();
                    if (pf.use_flat_moe && pf.use_fp8_ag) pre_ag_pl->run();
                }
                emit_ag();
                if (ag_ov_pl) ag_ov_pl->run();
                comm_->synchronize();
                if (prefetch_next_wqb && tpc) {
                    tpc->all_gather(bf16_wqb_addr_[l + 1], sc_.sp4_w_wob, 8192ull * kQLora, hcclBfloat16);
                    if (is_dp2_tp4()) has_ev_wqb = true;
                }
                launch_interior_dma(l);
                route_dp_pl->run();
                if (pf.use_flat_moe) {
                    build_flat_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans);
                } else if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) {
                    build_sram_moe_plans(l, /*is_dp=*/true, moe_plans, n_moe_plans);
                } else {
                    moe_plans[n_moe_plans++] = dispatch_dyn_moe(l, /*is_dp=*/true);
                }
                if (tp4_fsdp_sp4) moe_plans[n_moe_plans++] = pf.shared_tp4_sp4[db].get();
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                if (!tp4_fsdp_sp4) pf.shared_dn[db]->run();
                comm_->synchronize();
                post_pl->run();
                launch_stage_d2h();
            }
        } else if (use_tp4_dense_ && comm_) {
            sh_pl->patch_addr(0, bf16_sh13_addr_[l]);
            if (use_fp8_shared_expert_) {
                sh_pl->patch_addr(1, f8_sh13_scale_addr_[l]);
                sh_pl->patch_addr(2, bf16_sh2_addr_[l]);
                if (use_fp8_sh2_) {
                    pf.add_sh_to_moe[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                    flush_list.push_back(pf.add_sh_to_moe[db].get());
                }
            } else {
                sh_pl->patch_addr(1, bf16_sh2_addr_[l]);
            }
            flush_list.push_back(sh_pl);
            if (!pf_prof3 && use_t2) {
                rt_.flush_patches_fence63(flush_list);
            } else {
                rt_.flush_patches(flush_list);
            }

            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            if (pf.use_flat_moe) {
                build_flat_moe_plans(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            } else if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) {
                build_sram_moe_plans(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            } else {
                moe_plans[n_moe_plans++] = dispatch_dyn_moe(l, /*is_dp=*/false);
            }
            if (!is_dp2_tp4() || dp_rank_ == 0) {
                moe_plans[n_moe_plans++] = sh_pl;
                moe_plans[n_moe_plans++] = pf.add_sh_to_moe[db].get();
            }

            const bool pf_tp4_ag = use_tp4_dense_ && !is_dp2_tp4() && !tp4_fsdp_sp4 && tp4_use_ag(T);
            if (use_t2) {
                const uint64_t seq = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                    /*also_fence63=*/false, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (pf_tp4_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T) * kDim, hcclBfloat16);
                else           comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                const auto hcl_ev = comm_->record_long_so();
                const bool is_last = (l == max_layers - 1);
                rt_.submit_plan_after_hcl(uint32_t(hcl_ev.long_so_index), hcl_ev.target_value,
                                          *post_pl, /*signal_host=*/is_last, nullptr, /*also_fence63=*/!is_last);
                const bool post_drained = launch_stage_d2h(is_last);
                if (is_last && !post_drained) {
                    rt_.wait_host_credits(1u + pending_stage_d2h_credits);
                    pending_stage_d2h_credits = 0u;
                }
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                if (pf_tp4_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T) * kDim, hcclBfloat16);
                else           comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                comm_->synchronize();
                post_pl->run();
                launch_stage_d2h();
            }
        } else {
            sh_pl->patch_addr(0, bf16_sh13_addr_[l]);
            if (use_fp8_shared_expert_) {
                sh_pl->patch_addr(1, f8_sh13_scale_addr_[l]);
                sh_pl->patch_addr(2, bf16_sh2_addr_[l]);
                if (use_fp8_sh2_) {
                    pf.post_moe_db[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                    flush_list.push_back(pf.post_moe_db[db].get());
                }
            } else {
                sh_pl->patch_addr(1, bf16_sh2_addr_[l]);
            }
            DirectPlan* route_c1_pl = chunk_use_vl_route
                ? (pf.use_flat_moe ? pf.moe_route_c1_vl.get() : pf.moe_prep_c1_vl.get())
                : (pf.use_flat_moe ? pf.moe_route_c1.get() : pf.moe_prep_c1.get());
            route_c1_pl->patch_addr(0, la.gate_w);
            route_c1_pl->patch_addr(1, la.gate_bias);
            if (chunk_use_vl_route) {
                route_c1_pl->patch_addr(2, bias_vl_addr(l));
                if (ep4_eplb_active_) route_c1_pl->patch_addr(3, eplb_lut_addr(l));
            } else if (ep4_eplb_active_) {
                route_c1_pl->patch_addr(2, eplb_lut_addr(l));
            }
            pre_chain.push_back(route_c1_pl);
            flush_list.push_back(sh_pl);
            flush_list.push_back(route_c1_pl);
            rt_.flush_patches(flush_list);

            rt_.run_chain(pre_chain);

            DirectPlan* moe_plans[12];
            int n_moe_plans = 0;
            if (pf.use_flat_moe) {
                build_flat_moe_plans(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            } else if (pf.use_sram_moe && fp8_w13_addr_[l] == 0) {
                build_sram_moe_plans(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            } else {
                moe_plans[n_moe_plans++] = dispatch_dyn_moe(l, /*is_dp=*/false);
            }

            if (use_t2) {
                const uint64_t seq = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                    /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                const auto hcl_ev = comm_->record_long_so();
                const bool is_last = (l == max_layers - 1);
                rt_.submit_overlap_then_join_hcl(*sh_pl, uint32_t(hcl_ev.long_so_index), hcl_ev.target_value,
                                                 *post_pl, /*signal_host=*/is_last, nullptr, /*also_fence63=*/!is_last);
                const bool post_drained = launch_stage_d2h(is_last);
                if (is_last && !post_drained) {
                    rt_.wait_host_credits(1u + pending_stage_d2h_credits);
                    pending_stage_d2h_credits = 0u;
                }
            } else if (cfg_.world_size > 1 && comm_) {
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                sh_pl->run();
                comm_->synchronize();
                post_pl->run();
                launch_stage_d2h();
            } else {
                moe_plans[n_moe_plans++] = sh_pl;
                moe_plans[n_moe_plans++] = post_pl;
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                launch_stage_d2h();
            }
        }
        if (cfg_.tbo_debug_stop_layer >= 0 && sp4_mode && max_layers == 21 && T == 1024 &&
            l == cfg_.tbo_debug_stop_layer) {
            drain_stage_d2h();
            rt_.drain_fence63_sync();
            const int dbg_pos0 = start_pos - cfg_.rank * T;
            dump_tbo_debug_layer_bf16(dev_, syn_st_, *sc_.arena, sc_.h - sc_.arena->address(),
                                      size_t(T) * 4u * kDim, l, dbg_pos0, cfg_.rank, /*is_tbo=*/0);
        }
    }
    drain_stage_d2h();
    if (has_ev_wqb && tpc) {
        tpc->synchronize();
        has_ev_wqb = false;
    }
    if (cap_ticks) {
        rt_.drain_fence63_sync();
        last_pf_tick_chunk_ms_ = now_ms() - t_cap_ticks_0;
        last_pf_tick_chunk_T_ = sp4_mode ? (cfg_.world_size * T) : T;
        last_pf_tick_chunk_pos0_ = sp4_mode ? (start_pos - cfg_.rank * T) : start_pos;
        last_pf_tick_events_ = rt_.collect_device_ticks();
    }

    if (cap_cnt > 0) {
        sync_interior_dma();
        const uint8_t* raw_base = prefix_stage_buf_[0]->as<uint8_t>();
        const uint64_t win_packed_bytes =
            uint64_t(PrefixKvLayout::kNumEncLayers) * kCapSwaRows * uint64_t(compact_kv::kSwaRowBytes);
        const uint64_t comp_st_bytes = 6ull * kv_.comp_state_slot_bytes();
        std::vector<InteriorSwaCapture> caps(static_cast<size_t>(cap_cnt));
        for (int ci = 0; ci < cap_cnt; ++ci) {
            caps[size_t(ci)].prefix_len = cap_pts[ci];
            caps[size_t(ci)].ckpt_blob.assign(size_t(win_packed_bytes + comp_st_bytes), 0u);
        }
        const int total_tasks = cap_cnt * PrefixKvLayout::kNumEncLayers;
        auto pack_tasks = [&](int t0, int t1) {
            for (int task = t0; task < t1; ++task) {
                const int ci = task / PrefixKvLayout::kNumEncLayers;
                const int l = task % PrefixKvLayout::kNumEncLayers;
                const uint8_t* pt_raw = raw_base + uint64_t(ci) * kCapPointStride;
                const uint16_t* src_layer =
                    reinterpret_cast<const uint16_t*>(pt_raw + uint64_t(l) * kCapPointLayerBytes);
                uint8_t* dst_layer =
                    caps[size_t(ci)].ckpt_blob.data() + uint64_t(l) * kCapSwaRows * uint64_t(compact_kv::kSwaRowBytes);
                for (uint64_t i = 0; i < kCapSwaRows; ++i) {
                    compact_kv::pack_swa_row_g32(src_layer + i * kHeadDim,
                                                 dst_layer + i * uint64_t(compact_kv::kSwaRowBytes));
                }
            }
        };
        constexpr int kPackThreads = 4;
        std::thread workers[kPackThreads - 1];
        const int per = (total_tasks + kPackThreads - 1) / kPackThreads;
        for (int ti = 0; ti < kPackThreads - 1; ++ti) {
            const int a = std::min(total_tasks, (ti + 1) * per);
            const int b = std::min(total_tasks, a + per);
            workers[ti] = std::thread(pack_tasks, a, b);
        }
        pack_tasks(0, std::min(total_tasks, per));
        for (int ti = 0; ti < kPackThreads - 1; ++ti) workers[ti].join();
        for (auto& cap : caps) interior_captures_.push_back(std::move(cap));
        interior_cap_pos_.clear();
    }

    if (pf_prof && cfg_.rank == 0) {
        const double chunk_ms = now_ms() - t0;
        if (pf_prof3) {
            std::printf("  [pf_prof3 T=%d sp4=%d pos0=%d L=%d] tot=%.1f | set=%.1f engH=%.1f qkv=%.1f agkv=%.1f mir=%.1f idx=%.1f(u=%.1f,m=%.1f,t=%.1f) att=%.1f postA=%.1f | hk(ing=%.1f,try=%.1f,subR=%.1f,subA=%.1f,n=%d) | agM=%.1f shU=%.1f rt=%.1f mCPU=%.1f mG=%.1f mHBM=%.1f mS13=%.1f mS2=%.1f mR=%.1f rs=%.1f shD=%.1f postM=%.1f | max_cnt=%d\n",
                        T, sp4_mode ? 1 : 0, start_pos, max_layers, chunk_ms,
                        p3_setup, p3_eng_host, p3_qkv, p3_agkv_hcl, p3_mir,
                        pf_prof4 ? (p3_idx + p3_idx_unp + p3_idx_mme + p3_idx_tk) : p3_idx,
                        p3_idx_unp, p3_idx_mme, p3_idx_tk,
                        p3_att, p3_post_attn,
                        p3_hk_ing, p3_hk_try, p3_hk_sub_remap, p3_hk_sub_att, p3_hk_sub_cnt,
                        p3_agmoe, p3_shup, p3_route, p3_moecpu, p3_moegath, p3_moehbm, p3_moesram13, p3_moesram2,
                        p3_moered, p3_rs, p3_shdn, p3_post, pr_max_cnt);
        } else {
            std::printf("  [pf_prof T=%d sp4=%d pos0=%d L=%d] tot=%.1fms | agkv=%.1f idx_loop=%.1f pre+att+agmoe=%.1f moe_hbm=%.1f moe_sram=%.1f moe_ovf=%.1f rs+post=%.1f | ovf=%dL/%dP(hbm=%dL) max_cnt=%d\n",
                        T, sp4_mode ? 1 : 0, start_pos, max_layers, chunk_ms,
                        pr_agkv, pr_idx, pr_pre_moe, pr_moe_hbm, pr_moe_sram, pr_moe_ovf, pr_rs_post,
                        pr_ovf_layers, pr_ovf_passes, pr_hbm_ovf_layers, pr_max_cnt);
        }
    }

    // 4b. Seed DSpark MTP context KV ring if requested
    if (dspark_enabled_ && seed_dspark && eff_valid > 0) {
        dspark_seed_prefill_context(kv_slot, eff_valid);
    }

    if (out_prompt_logprobs && score_targets && score_n > 0) {
        compute_chunk_prompt_logprobs(T, score_targets, score_n, *out_prompt_logprobs);
    }

    if (!compute_logits) {
        Dsv41StepResult res;
        res.step_ms = now_ms() - t0;
        return res;
    }

    // 5. Final norm + LM head + argmax on last valid token (eff_valid - 1) using pre-built reusable pf.head!
    if (eff_valid > 0 && eff_valid < T) {
        const uint64_t arena_base = sc_.arena->address();
        const uint64_t h_row_b = 4ull * uint64_t(kDim) * 2ull;
        const uint64_t pm_row_b = 4ull * 4ull;
        syn_st_.copy(*sc_.arena, (sc_.h - arena_base) + uint64_t(eff_valid - 1) * h_row_b,
                     *sc_.arena, (sc_.h - arena_base) + uint64_t(T - 1) * h_row_b, h_row_b);
        syn_st_.copy(*sc_.arena, (sc_.pre_mix_a - arena_base) + uint64_t(eff_valid - 1) * pm_row_b,
                     *sc_.arena, (sc_.pre_mix_a - arena_base) + uint64_t(T - 1) * pm_row_b, pm_row_b);
        syn_st_.synchronize();
    }
    if (dfly2_enabled_ && eff_valid > 0 && eff_valid <= int(token_ids.size())) {
        dfly_last_tok_[size_t(kv_slot)] = token_ids[size_t(eff_valid - 1)];
        pf.head->patch_srf(0, uint32_t(kv_slot));
    }
    pf.head->run();

    float best_v = -1.0e30f;
    int32_t best_i = 0;
    if (use_tp4_dense_ && tpc) {
        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
        tpc->synchronize();
        uint32_t raw[4 * 64]{};
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw, sizeof(raw));
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            int32_t idx = 0;
            std::memcpy(&v, &raw[r * 64 + 0], 4);
            std::memcpy(&idx, &raw[r * 64 + 1], 4);
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    } else {
        float mv[24 * 64];
        int32_t mi[24 * 64];
        DirectRuntime::PdmaD2H d2hs[2] = {
            {sc_.argmax_val, mv, sizeof(mv)},
            {sc_.argmax_idx, mi, sizeof(mi)},
        };
        rt_.pdma_d2h_scatter_sync(d2hs);

        for (int p = 0; p < 24; ++p) {
            const float v = mv[p * 64];
            const int32_t idx = mi[p * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    Dsv41StepResult res;
    res.next_token = best_i;
    res.max_logit = best_v;
    res.step_ms = now_ms() - t0;
    if (copy_logits) {
        if (use_tp4_dense_) {
            gather_tp4_logits(0, 1);
            download_slot_logits(0, res.logits);
        } else {
            res.logits.resize(size_t(kVocab));
            rt_.pdma_d2h_sync(sc_.logits, res.logits.data(), res.logits.size() * 4);
        }
    }
    return res;
}

Dsv41Engine::TboMicroBatchView Dsv41Engine::make_tbo_mb_view(uint32_t lane, int start_pos) const noexcept {
    TboMicroBatchView v{};
    v.lane = lane;
    v.db = int(lane & 1u);
    v.start_pos = start_pos;
    if (lane == 0u) {
        v.h              = sc_.h;
        v.pre_mix_a      = sc_.pre_mix_a;
        v.x_norm         = sc_.x_norm;
        v.hc_post        = sc_.hc_post;
        v.hc_comb        = sc_.hc_comb;
        v.x_ffn_f8       = sc_.x_ffn_f8;
        v.sh_x_scale     = sc_.sh_x_scale;
        v.ag_send_f8     = ag_send_f8_[0];  // Union-external! NEVER sc_.act_f8!
        v.x_glob         = sc_.x_glob;
        v.y_moe_glob     = sc_.y_moe_glob;
        v.y_moe_sum      = sc_.y_moe_sum;
        v.sh_y           = sc_.sh_y;
        v.sh_act         = sc_.sh_act;
        v.sh_act_f8      = sc_.sh_act_f8;
        v.sh_act_scale   = sc_.sh_act_scale;
        v.s_out          = sc_.s_out;
        v.engram_emb_l1  = sc_.engram_emb_l1;
        v.engram_emb_l14 = sc_.engram_emb_l14;
        v.c_idxs         = sc_.c_idxs;
    } else {
        v.h              = sc_mb1_.h;
        v.pre_mix_a      = sc_mb1_.pre_mix_a;
        v.x_norm         = sc_mb1_.x_norm;
        v.hc_post        = sc_mb1_.hc_post;
        v.hc_comb        = sc_mb1_.hc_comb;
        v.x_ffn_f8       = sc_mb1_.x_ffn_f8;
        v.sh_x_scale     = sc_mb1_.sh_x_scale;
        v.ag_send_f8     = ag_send_f8_[1];
        v.x_glob         = sc_mb1_.x_glob;
        v.y_moe_glob     = sc_mb1_.y_moe_glob;
        v.y_moe_sum      = sc_mb1_.y_moe_sum;
        v.sh_y           = sc_mb1_.sh_y;
        v.sh_act         = sc_mb1_.sh_act;
        v.sh_act_f8      = sc_mb1_.sh_act_f8;
        v.sh_act_scale   = sc_mb1_.sh_act_scale;
        v.s_out          = sc_mb1_.s_out;
        v.engram_emb_l1  = sc_mb1_.engram_emb_l1;
        v.engram_emb_l14 = sc_mb1_.engram_emb_l14;
        v.c_idxs         = sc_mb1_.c_idxs;
    }
    return v;
}

void Dsv41Engine::patch_tbo_plans_for_mb(Prefill128Plans& pf, const TboMicroBatchView& mb,
                                         std::vector<DirectPlan*>& dirty_out) {
    const int64_t d_h    = int64_t(mb.h)            - int64_t(sc_.h);
    const int64_t d_pma  = int64_t(mb.pre_mix_a)    - int64_t(sc_.pre_mix_a);
    const int64_t d_xn   = int64_t(mb.x_norm)       - int64_t(sc_.x_norm);
    const int64_t d_hcp  = int64_t(mb.hc_post)      - int64_t(sc_.hc_post);
    const int64_t d_hcc  = int64_t(mb.hc_comb)      - int64_t(sc_.hc_comb);
    const int64_t d_xf8  = int64_t(mb.x_ffn_f8)     - int64_t(sc_.x_ffn_f8);
    const int64_t d_shxs = int64_t(mb.sh_x_scale)   - int64_t(sc_.sh_x_scale);
    const int64_t d_ag   = int64_t(mb.ag_send_f8)   - int64_t(sc_.act_f8);
    const int64_t d_shy  = int64_t(mb.sh_y)         - int64_t(sc_.sh_y);
    const int64_t d_sha  = int64_t(mb.sh_act)       - int64_t(sc_.sh_act);
    const int64_t d_saf8 = int64_t(mb.sh_act_f8)    - int64_t(sc_.sh_act_f8);
    const int64_t d_shas = int64_t(mb.sh_act_scale) - int64_t(sc_.sh_act_scale);
    const int64_t d_so   = int64_t(mb.s_out)        - int64_t(sc_.s_out);
    const int64_t d_yms  = int64_t(mb.y_moe_sum)    - int64_t(sc_.y_moe_sum);
    const int64_t d_xg   = int64_t(mb.x_glob)       - int64_t(sc_.x_glob);
    const int64_t d_ymg  = int64_t(mb.y_moe_glob)   - int64_t(sc_.y_moe_glob);
    auto apply = [&](DirectPlan* pl) {
        if (!pl) return;
        pl->patch_addr_delta(TboPatchTag::kH,          d_h);
        pl->patch_addr_delta(TboPatchTag::kPreMixA,    d_pma);
        pl->patch_addr_delta(TboPatchTag::kXNorm,      d_xn);
        pl->patch_addr_delta(TboPatchTag::kHcPost,     d_hcp);
        pl->patch_addr_delta(TboPatchTag::kHcComb,     d_hcc);
        pl->patch_addr_delta(TboPatchTag::kXFfnF8,     d_xf8);
        pl->patch_addr_delta(TboPatchTag::kShXScale,   d_shxs);
        pl->patch_addr_delta(TboPatchTag::kAgSendF8,   d_ag);
        pl->patch_addr_delta(TboPatchTag::kShY,        d_shy);
        pl->patch_addr_delta(TboPatchTag::kShAct,      d_sha);
        pl->patch_addr_delta(TboPatchTag::kShActF8,    d_saf8);
        pl->patch_addr_delta(TboPatchTag::kShActScale, d_shas);
        pl->patch_addr_delta(TboPatchTag::kSOut,       d_so);
        pl->patch_addr_delta(TboPatchTag::kYMoeSum,    d_yms);
        pl->patch_addr_delta(TboPatchTag::kXGlob,      d_xg);
        pl->patch_addr_delta(TboPatchTag::kYMoeGlob,   d_ymg);
        dirty_out.push_back(pl);
    };
    const int db = mb.db;
    apply(pf.shared_up[db].get());
    apply(pf.shared_up_hilo[0][db].get());
    apply(pf.shared_up_hilo[1][db].get());
    apply(pf.shared_dn[db].get());
    apply(pf.post_moe_db[db].get());
}

void Dsv41Engine::restore_tbo_plans_to_mb0(Prefill128Plans& pf) {
    std::vector<DirectPlan*> all_pl;
    all_pl.reserve(48);
    auto reset_one = [&](DirectPlan* pl) {
        if (!pl) return;
        for (int tag = TboPatchTag::kH; tag <= TboPatchTag::kCIdxs; ++tag) {
            pl->patch_addr_delta(tag, 0ll);
        }
        all_pl.push_back(pl);
    };
    reset_one(pf.embed.get());
    reset_one(pf.engram.get());
    for (auto& p : pf.engram_var) reset_one(p.get());
    reset_one(pf.qkv.get());
    reset_one(pf.qkv_idx.get());
    for (auto& p : pf.qkv_var) reset_one(p.get());
    for (auto& p : pf.qkv_idx_var) reset_one(p.get());
    reset_one(pf.q_proj.get());
    reset_one(pf.q_proj_idx.get());
    for (auto& p : pf.q_proj_var) reset_one(p.get());
    for (auto& p : pf.q_proj_idx_var) reset_one(p.get());
    reset_one(pf.qkv_kv_only.get());
    reset_one(pf.comp_r2.get());
    reset_one(pf.comp_r1.get());
    reset_one(pf.idx_score_r2.get());
    reset_one(pf.idx_score_r1.get());
    for (auto& p : pf.idx_score_r2_var) reset_one(p.get());
    for (auto& p : pf.idx_score_r1_var) reset_one(p.get());
    for (auto& p : pf.idx_topk) reset_one(p.get());
    for (int p = 0; p < 2; ++p) {
        reset_one(pf.att_sh768_r2[p].get());
        reset_one(pf.att_sh768_r1[p].get());
    }
    reset_one(pf.att_sp640_r2.get());
    for (auto& p : pf.att_sp640_r2_extra) reset_one(p.get());
    if (pf.n_sp640_plans > 1 && !pf.att_sp640_r2_extra[0] && pf.att_sp640_r2) {
        for (int tag = 10; tag <= 17; ++tag) {
            pf.att_sp640_r2->patch_addr_delta(tag, 0ll);
        }
    }
    reset_one(pf.idx_prep.get());
    reset_one(pf.idx_prep_nomme.get());
    for (auto& p : pf.idx_prep_var) reset_one(p.get());
    for (auto& p : pf.idx_prep_nomme_var) reset_one(p.get());
    reset_one(pf.post_attn.get());
    for (auto& p : pf.post_attn_var) reset_one(p.get());
    reset_one(pf.moe_pre_ag.get());
    reset_one(pf.moe_route_pkt_dp.get());
    reset_one(pf.moe_gather_flat_dp.get());
    reset_one(pf.moe_reduce_flat_dp.get());
    reset_one(pf.moe_reduce_flat_acc_dp.get());
    reset_one(pf.moe_reduce_flat_dp_wht64.get());
    reset_one(pf.moe_reduce_flat_acc_dp_wht64.get());
    for (int db = 0; db < 2; ++db) {
        reset_one(pf.shared_up[db].get());
        reset_one(pf.shared_up_hilo[0][db].get());
        reset_one(pf.shared_up_hilo[1][db].get());
        reset_one(pf.shared_dn[db].get());
        reset_one(pf.post_moe_db[db].get());
    }
    reset_one(pf.post_moe.get());
    rt_.flush_patches_fence63(all_pl);
    rt_.drain_fence63_sync();
}

void Dsv41Engine::run_prefill_tbo_pair(Prefill128Plans& pf,
                                       int chunk_T,
                                       int kv_slot,
                                       const std::vector<int32_t>& mb0_tokens,
                                       int mb0_start_pos,
                                       const std::vector<int32_t>& mb1_tokens,
                                       int mb1_start_pos,
                                       int sp4_win_sync_back_mb1) {
    const bool ws_ok = (cfg_.world_size == 8) || (cfg_.pf_tbo_test_allow_4c && cfg_.world_size == 4);
    if (!pf_tbo_enabled_ || chunk_T != 1024 || !ws_ok || use_tp4_dense_ ||
        !comm_ || comm_->max_concurrent_lanes() < 2u || rt_.hcl_bridge_lanes() < 2u) {
        throw std::logic_error("dsv41: run_prefill_tbo_pair precondition violated (requires 8c dual-lane Fence 59 TBO)");
    }
    const int T = chunk_T;  // 1024
    prepare_prefill_chunk(pf, T, /*need_dp=*/true);
    if (!pf.linear_win || !pf.use_flat_moe || !pf.use_fp8_ag || !pf.q_proj || !pf.qkv_kv_only) {
        throw std::logic_error("dsv41: run_prefill_tbo_pair requires linear_win + flat_moe + fp8_ag + q_proj + qkv_kv_only");
    }

    const int pos0_m[2] = {mb0_start_pos - cfg_.rank * T, mb1_start_pos - cfg_.rank * T};
    const int macro_len = cfg_.world_size * T;  // 8192
    const int pair_len = 2 * macro_len;         // 16384
    const int chunk_end_pos = pos0_m[0] + pair_len;

    // 1. Paged idx_k CoW/mapping + Host-KV PrefillStage readiness for BOTH MB0 and MB1
    if (kv_.paged_idx) {
        if (kv_slot >= 0 && kv_slot == dummy_sink_slot_ && kv_.idx_pool.has_sink_frame()) {
            throw std::logic_error("dsv41: dummy_sink_slot forbidden in TBO prefill");
        }
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_slot, pos0_m[0], chunk_end_pos)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split during TBO prefill");
        }
        if (!ensure_idx_mapped(kv_slot, chunk_end_pos)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted during TBO prefill");
        }
    }
    set_slot_kv_seq_len(kv_slot, std::max(slot_kv_seq_len(kv_slot), chunk_end_pos));
    const bool use_tiled_mme_idx = (!kv_.compact_idx || kv_.index_mirror);
    if (kv_.index_mirror) {
        ensure_idx_mirror(kv_slot, mb0_start_pos);
    }
    const int stage_upg_tokens =
        (cur_prefill_total_hint_ >= chunk_end_pos && cur_prefill_total_hint_ <= kv_.stage_max_seq)
            ? cur_prefill_total_hint_
            : chunk_end_pos;
    if (host_kv_.enabled()) {
        bool local_in_st = (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) && kv_.prefill_stage_active();
        bool local_need_grow = false;
        if (local_in_st) {
            int need_r2 = 0, need_r1 = 0;
            KvGeometry::stage_caps_for_tokens(chunk_end_pos, need_r2, need_r1);
            local_need_grow = (need_r2 > kv_.stage_cmp_cap(0) || need_r1 > kv_.stage_cmp_cap(3));
        }
        const bool all_in_st = all_ranks_agree_and(local_in_st);
        if (!all_in_st) {
            if (local_in_st) host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
        } else if (!all_ranks_agree_and(!local_need_grow)) {
            const bool local_grow =
                local_need_grow
                    ? (host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                   stage_upg_tokens) && kv_.prefill_stage_active())
                    : true;
            if (!all_ranks_agree_and(local_grow)) {
                if (kv_.prefill_stage_active()) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                }
            }
        }
    }
    const bool use_stage = host_kv_.enabled() &&
                           (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) &&
                           kv_.prefill_stage_active();
    bool linear_decode = false;
    if (host_kv_.enabled() && !use_stage && host_kv_.slot_region(kv_slot) == KvHbmRegion::Decode) {
        linear_decode = true;
        for (int s = 0; s < 4; ++s) {
            const int r = (s < 3) ? 2 : 1;
            const int end_rows = (chunk_end_pos + r - 1) / r;
            if (!host_kv_.identity_resident(s, kv_slot) || end_rows > kv_.cmp_hbm_cap(s)) {
                linear_decode = false;
                break;
            }
        }
        linear_decode = all_ranks_agree_and(linear_decode);
    }
    const bool is_linear_cmp = use_stage || linear_decode;
    if (host_kv_.enabled() && !is_linear_cmp) {
        throw std::runtime_error("dsv41: run_prefill_tbo_pair requires linear host_kv residency (PrefillStage or non-wrapped Decode)");
    }
    const KvHbmRegion cur_reg = use_stage ? KvHbmRegion::PrefillStage : KvHbmRegion::Decode;

    uint32_t pending_stage_d2h_credits = 0u;
    struct TboStageD2hGuard {
        DirectRuntime& rt;
        uint32_t& credits;
        ~TboStageD2hGuard() {
            if (credits > 0u) {
                try { rt.wait_host_credits(credits); } catch (...) {}
                credits = 0u;
            }
        }
    } stage_d2h_guard{rt_, pending_stage_d2h_credits};
    auto drain_stage_d2h = [&]() {
        if (pending_stage_d2h_credits > 0u) {
            rt_.wait_host_credits(pending_stage_d2h_credits);
            pending_stage_d2h_credits = 0u;
        }
    };

    // 2. Micro-batch boundary views + RAII plan restore guard (always restores pf1024_ to pristine sc_.* on exit!)
    const TboMicroBatchView mb[2] = {
        make_tbo_mb_view(0u, mb0_start_pos),
        make_tbo_mb_view(1u, mb1_start_pos),
    };
    struct TboRestoreGuard {
        Dsv41Engine& eng;
        Prefill128Plans& pf_ref;
        ~TboRestoreGuard() {
            try { eng.restore_tbo_plans_to_mb0(pf_ref); } catch (...) {}
        }
    } restore_guard{*this, pf};

    auto apply_mb_deltas = [&](DirectPlan* pl, const TboMicroBatchView& v) {
        if (!pl) return;
        pl->patch_addr_delta(TboPatchTag::kH,          int64_t(v.h)            - int64_t(sc_.h));
        pl->patch_addr_delta(TboPatchTag::kPreMixA,    int64_t(v.pre_mix_a)    - int64_t(sc_.pre_mix_a));
        pl->patch_addr_delta(TboPatchTag::kXNorm,      int64_t(v.x_norm)       - int64_t(sc_.x_norm));
        pl->patch_addr_delta(TboPatchTag::kHcPost,     int64_t(v.hc_post)      - int64_t(sc_.hc_post));
        pl->patch_addr_delta(TboPatchTag::kHcComb,     int64_t(v.hc_comb)      - int64_t(sc_.hc_comb));
        pl->patch_addr_delta(TboPatchTag::kXFfnF8,     int64_t(v.x_ffn_f8)     - int64_t(sc_.x_ffn_f8));
        pl->patch_addr_delta(TboPatchTag::kShXScale,   int64_t(v.sh_x_scale)   - int64_t(sc_.sh_x_scale));
        pl->patch_addr_delta(TboPatchTag::kAgSendF8,   int64_t(v.ag_send_f8)   - int64_t(sc_.act_f8));
        pl->patch_addr_delta(TboPatchTag::kShY,        int64_t(v.sh_y)         - int64_t(sc_.sh_y));
        pl->patch_addr_delta(TboPatchTag::kShAct,      int64_t(v.sh_act)       - int64_t(sc_.sh_act));
        pl->patch_addr_delta(TboPatchTag::kShActF8,    int64_t(v.sh_act_f8)    - int64_t(sc_.sh_act_f8));
        pl->patch_addr_delta(TboPatchTag::kShActScale, int64_t(v.sh_act_scale) - int64_t(sc_.sh_act_scale));
        pl->patch_addr_delta(TboPatchTag::kSOut,       int64_t(v.s_out)        - int64_t(sc_.s_out));
        pl->patch_addr_delta(TboPatchTag::kYMoeSum,    int64_t(v.y_moe_sum)    - int64_t(sc_.y_moe_sum));
        pl->patch_addr_delta(TboPatchTag::kXGlob,      int64_t(v.x_glob)       - int64_t(sc_.x_glob));
        pl->patch_addr_delta(TboPatchTag::kYMoeGlob,   int64_t(v.y_moe_glob)   - int64_t(sc_.y_moe_glob));
        pl->patch_addr_delta(TboPatchTag::kCIdxs,      int64_t(v.c_idxs)       - int64_t(sc_.c_idxs));
    };

    // 3. Host Engram L1/L14 async lookups for MB0 and MB1
    auto& hist = comp_hist_[size_t(kv_slot)];
    std::vector<int64_t> h_l1[2], h_l14[2];
    std::future<void> fut_l1[2], fut_l14[2];
    struct EngramPairGuard {
        std::future<void>* f1;
        std::future<void>* f14;
        ~EngramPairGuard() {
            for (int i = 0; i < 2; ++i) {
                if (f1[i].valid()) f1[i].wait();
                if (f14[i].valid()) f14[i].wait();
            }
        }
    } eng_guard{fut_l1, fut_l14};
    drain_c1_engram_prelaunch();
    for (int mi = 0; mi < 2; ++mi) {
        h_l1[mi].resize(size_t(T) * 24u);
        h_l14[mi].resize(size_t(T) * 24u);
        engram_->compute_hashes(0, hist, mb[mi].start_pos, T, h_l1[mi].data());
        engram_->compute_hashes(1, hist, mb[mi].start_pos, T, h_l14[mi].data());
        HostBuffer* dst_l1 = (mi == 0) ? h_engram_l1_.get() : h_engram_l1_mb1_.get();
        fut_l1[mi] = std::async(std::launch::async, [this, &h_l1, mi, T, dst_l1]() {
            engram_->prefetch_bf16(0, h_l1[mi].data(), T);
            engram_->gather_bf16(0, h_l1[mi].data(), T, dst_l1->as<uint16_t>());
        });
    }

    // 4. Pre-loop pos arrays, active mask, Embed MB0 + Embed MB1, and per-db shared plan binding
    std::vector<int32_t> pos_arr[2];
    int32_t tail_val[2] = {};
    uint64_t sp4_win_sync_src[2] = {};
    const uint64_t sp4_kv_dst = sc_.sp4_kv_glob + uint64_t(kWinSize) * kHeadDim * 2ull;
    for (int mi = 0; mi < 2; ++mi) {
        pos_arr[mi].resize(size_t(T));
        for (int t = 0; t < T; ++t) pos_arr[mi][size_t(t)] = mb[mi].start_pos + t;
        const int ov_m = (mi == 1) ? sp4_win_sync_back_mb1 : 0;
        tail_val[mi] = pos0_m[mi] + macro_len - kWinCap - ov_m;
        sp4_win_sync_src[mi] = sc_.sp4_kv_glob +
            (uint64_t(kWinSize) + uint64_t(macro_len) - uint64_t(kWinCap) - uint64_t(ov_m)) * kHeadDim * 2ull;
    }
    std::vector<int32_t> pf_act_loc(size_t(T), 1);
    rt_.pdma_h2d_sync(pf_act_loc.data(), sc_.pf_tok_active_loc, uint32_t(T * 4));

    const bool cap_ticks = pf_tick_capture_armed_ && rt_.device_tick_enabled();
    double t_cap_ticks_0 = 0.0;
    if (cap_ticks) {
        rt_.drain_fence63_sync();
        rt_.reset_device_tick_buffer();
        t_cap_ticks_0 = now_ms();
    }
    for (int mi = 0; mi < 2; ++mi) {
        const auto& toks = (mi == 0) ? mb0_tokens : mb1_tokens;
        apply_mb_deltas(pf.embed.get(), mb[mi]);
        DirectPlan* ep[1] = {pf.embed.get()};
        rt_.flush_patches_fence63(ep, sc_.tok_ids, toks.data(), size_t(T) * 4u);
        if (cap_ticks) pf.embed->rebind_tick_slots(mi == 0 ? "pf_embed_mb0" : "pf_embed_mb1");
        pf.embed->run();
    }
    {
        std::vector<DirectPlan*> init_dirty;
        init_dirty.reserve(12);
        patch_tbo_plans_for_mb(pf, mb[0], init_dirty);
        patch_tbo_plans_for_mb(pf, mb[1], init_dirty);
        rt_.flush_patches_fence63(init_dirty);
    }

    // 5. Layer loop invariants & scratch working arrays
    const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
    const int e_loc = ep_local_experts();
    const uint64_t F_loc = uint64_t(moe_inter_dim());
    const uint64_t w13_stride = (2ull * F_loc) * kDim;
    const uint64_t w2_stride = uint64_t(kDim) * F_loc;
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();
    const bool use_mme_hcmix = use_hbm_bf16_dense_;
    const bool f8_143_pf = use_moe_fp8_143_;
    const bool has_f8_t512 = !use_tp_moe() && f8_143_pf &&
                             (mme_moe13_f8_t512_.signal_count > 0) && (mme_moe2_f8_t512_.signal_count > 0);
    const MmeTemplate* tm13_tab[7] = {
        f8_143_pf ? &mme_moe13_f8_t8_   : &mme_moe13_fp8_t8_,
        f8_143_pf ? &mme_moe13_f8_t16_  : &mme_moe13_fp8_t16_,
        f8_143_pf ? &mme_moe13_f8_t32_  : &mme_moe13_fp8_t32_,
        f8_143_pf ? &mme_moe13_f8_t64_  : &mme_moe13_fp8_t64_,
        f8_143_pf ? &mme_moe13_f8_t128_ : &mme_moe13_fp8_t128_,
        f8_143_pf ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_,
        has_f8_t512 ? &mme_moe13_f8_t512_ : (f8_143_pf ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_),
    };
    const MmeTemplate* tm2_tab[7] = {
        f8_143_pf ? &mme_moe2_f8_t8_   : &mme_moe2_fp8_t8_,
        f8_143_pf ? &mme_moe2_f8_t16_  : &mme_moe2_fp8_t16_,
        f8_143_pf ? &mme_moe2_f8_t32_  : &mme_moe2_fp8_t32_,
        f8_143_pf ? &mme_moe2_f8_t64_  : &mme_moe2_fp8_t64_,
        f8_143_pf ? &mme_moe2_f8_t128_ : &mme_moe2_fp8_t128_,
        f8_143_pf ? &mme_moe2_f8_t256_ : &mme_moe2_fp8_t256_,
        has_f8_t512 ? &mme_moe2_f8_t512_ : (f8_143_pf ? &mme_moe2_f8_t256_ : &mme_moe2_fp8_t256_),
    };
    const hcclDataType_t moe_ar_dt = use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16;
    const uint32_t rcnt_stride_pf = use_tp_moe() ? 384u : (pf.use_sram_moe ? 128u : 64u);
    const uint32_t rcnt_bytes_dp = 24u * rcnt_stride_pf * 4u;
    const uint32_t meta_bytes_pf = use_tp_moe() ? (2688u * 4u) : (768u * 4u);
    const uint64_t eng_bytes = uint64_t(T) * 6144ull * 2ull;

    int32_t route_cnt_host[24 * 384];
    int32_t meta_host[2688] = {};
    std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b, tmp_jobs;
    j13_a.reserve(384); j13_b.reserve(384); j2_a.reserve(384); j2_b.reserve(384); tmp_jobs.reserve(32);
    std::vector<DirectPlan*> pre_chain, flush_list;
    pre_chain.reserve(24);
    flush_list.reserve(24);

    int unpacked_kv_owner = -1;
    int unpacked_kv_slot = -1;
    uint64_t unpacked_kv_buf = 0ull;
    KvHbmRegion unpacked_kv_reg = KvHbmRegion::Decode;
    int unpacked_kv_clen = 0;

    CommToken ag_tok[2]{};
    CommToken rs_tok[2]{};

    auto tag_tbo = [&](DirectPlan* pl, const char* stg, int mi, int l) {
        if (cap_ticks && pl) {
            pl->rebind_tick_slots(std::string("pf_") + stg + "_mb" + std::to_string(mi) + "_L" + std::to_string(l));
        }
    };

    auto patch_sp640_subplan = [&](DirectPlan* att_pl, int p_idx, const TboMicroBatchView& v) {
        if (pf.n_sp640_plans <= 1) return;
        const uint32_t uh = uint32_t(pf.sp640_plan_uh);
        const uint32_t h_off = uint32_t(p_idx) * uh;
        const uint32_t sl_base = h_off & ~uint32_t(kWinSize - 1);
        const int64_t d_ci = int64_t(v.c_idxs) - int64_t(sc_.c_idxs);
        att_pl->patch_addr_delta(10, int64_t(h_off) * int64_t(pf.sp640_q_h_loc) * kHeadDim * 2ll);
        att_pl->patch_addr_delta(11, d_ci + int64_t(h_off) * kIdxTopK * 4ll);
        att_pl->patch_addr_delta(12, int64_t(h_off) * 4ll);
        att_pl->patch_addr_delta(13, int64_t(sl_base) * kHeadDim * 2ll);
        att_pl->patch_addr_delta(17, int64_t(h_off) * kHeadDim * 2ll);
        att_pl->patch_addr_delta(14, int64_t(h_off) * 4096ll * 2ll);
        att_pl->patch_addr_delta(15, int64_t(sl_base) * 4ll);
        if (uh < uint32_t(kWinSize)) {
            att_pl->patch_addr_delta(16, d_ci + int64_t(sl_base) * kIdxTopK * 4ll);
        }
        const uint32_t W = pf.sp640_wave_w;
        const uint32_t nw = uh / W;
        const uint32_t w_mask = (uint32_t(kWinSize) / W) - 1u;
        for (uint32_t w = 0u; w < nw; ++w) {
            att_pl->patch_srf(10 + int(w), h_off + w * W);
            if (uh < uint32_t(kWinSize)) {
                att_pl->patch_srf(30 + int(w), (h_off & uint32_t(kWinSize - 1)) + (w & w_mask) * W);
            }
        }
    };

    const int stop_l_dbg = cfg_.tbo_debug_stop_layer;
    // -------------------------------------------------------------------------
    // Half-A (Phase 1 = MB0/Lane 0/Fence 62, Phase 2 = MB1/Lane 1/Fence 59):
    //   [l > 0: SharedDn_{l-1} || wait RS_{l-1} -> PostMoE_{l-1}] ->
    //   [Engram L1/14] -> QKV + Comp -> sig -> KV_AG || q_proj[+idx_prep] ->
    //   wait KV_AG -> Indexer + [pack_kv] + Attn + win_sync + PostAttn + PreAG ->
    //   sig -> launch MoE_AG(ag_send_f8[mi] -> mb[mi].x_glob)
    // -------------------------------------------------------------------------
    auto run_half_a = [&](int l, int mi) {
        const auto& la = laddr_[l];
        const uint32_t lane = uint32_t(mi);
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_src = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const bool is_idx_src = Dsv41KvCache::is_index_source(l);
        const int cur_start = mb[mi].start_pos;
        const bool all_sh768 = (ratio == 2) ? (((cur_start + T) >> 1) <= kIdxTopK) : ((cur_start + T) <= kIdxTopK);
        const bool need_idx = (ratio > 0) && is_idx_src && !all_sh768;
        const bool stop_after_l20_comp = (l == 20);

        // Step A0: Finalize prior layer (l - 1) SharedDn || MoE_RS -> PostMoE on this lane!
        if (l > 0) {
            DirectPlan* sh_dn_prev = pf.shared_dn[mi].get();
            DirectPlan* post_prev = pf.post_moe_for(mi);
            sh_dn_prev->patch_addr(0, bf16_sh2_addr_[l - 1]);
            if (use_fp8_sh2_) {
                pf.post_moe_db[mi]->patch_addr(0, f8_sh2_scale_addr_[l - 1]);
            } else {
                apply_mb_deltas(post_prev, mb[mi]);
            }
            tag_tbo(sh_dn_prev, "sh_dn_prev", mi, l);
            tag_tbo(post_prev, "post_moe_prev", mi, l);
            DirectPlan* prev_fl[2] = {sh_dn_prev, post_prev};
            rt_.flush_patches_fence63(prev_fl);
            rt_.submit_overlap_then_join_hcl(
                *sh_dn_prev, rs_tok[mi].sm3_long_so_idx, rs_tok[mi].target_value,
                *post_prev, /*signal_host=*/false, /*out_hcl_seq=*/nullptr,
                /*also_fence63=*/true, /*next_flush=*/{},
                /*wait_lane=*/lane, /*out_lane=*/lane);
            if (stop_l_dbg >= 0 && (l - 1) == stop_l_dbg) {
                drain_stage_d2h();
                rt_.drain_fence63_sync();
                const DeviceBuffer& h_arena = (mi == 0) ? *sc_.arena : *tbo_arena_;
                const uint64_t h_off = mb[mi].h - h_arena.address();
                dump_tbo_debug_layer_bf16(dev_, syn_st_, h_arena, h_off,
                                          size_t(T) * 4u * kDim, l - 1, pos0_m[mi], cfg_.rank, /*is_tbo=*/1);
            }
        }

        // Step A1: Engram L1/L14 H2D sync into disjoint MB0/MB1 arena slots
        if (l == 1) {
            fut_l1[mi].get();
            if (mi == 0) {
                syn_st_.upload(*h_engram_l1_, 0, *sc_.arena, sc_.engram_emb_l1 - sc_.arena->address(), eng_bytes);
            } else {
                syn_st_.upload(*h_engram_l1_mb1_, 0, *tbo_arena_, sc_mb1_.engram_emb_l1 - tbo_arena_->address(), eng_bytes);
            }
            syn_st_.synchronize();
            HostBuffer* dst_l14 = (mi == 0) ? h_engram_l14_.get() : h_engram_l14_mb1_.get();
            fut_l14[mi] = std::async(std::launch::async, [this, &h_l14, mi, T, dst_l14]() {
                engram_->prefetch_bf16(1, h_l14[mi].data(), T);
                engram_->gather_bf16(1, h_l14[mi].data(), T, dst_l14->as<uint16_t>());
            });
        } else if (l == 14) {
            fut_l14[mi].get();
            if (mi == 0) {
                syn_st_.upload(*h_engram_l14_, 0, *sc_.arena, sc_.engram_emb_l14 - sc_.arena->address(), eng_bytes);
            } else {
                syn_st_.upload(*h_engram_l14_mb1_, 0, *tbo_arena_, sc_mb1_.engram_emb_l14 - tbo_arena_->address(), eng_bytes);
            }
            syn_st_.synchronize();
        }

        pre_chain.clear();
        flush_list.clear();

        if (l == 1 || l == 14) {
            const int eng_i = (l == 1) ? 0 : 1;
            const uint64_t emb_addr = (l == 1) ? mb[mi].engram_emb_l1 : mb[mi].engram_emb_l14;
            const int eng_k = layer_dense_hilo(l, kDenseHiloBitEng, (pf_hilo_mask_ & 1) != 0) ? 1 : 0;
            DirectPlan* eng_pl = (use_fp8_engwkv_ && pf.engram_var[eng_k]) ? pf.engram_var[eng_k].get() : pf.engram.get();
            apply_mb_deltas(eng_pl, mb[mi]);
            eng_pl->patch_addr(0, emb_addr);
            if (use_mxfp8_engwkv_) {
                eng_pl->patch_addr(1, shared_w_->addr((l == 1) ? "l1.engram.wkv.w" : "l14.engram.wkv.w"));
                eng_pl->patch_addr(3, shared_w_->addr((l == 1) ? "l1.engram.wkv.s" : "l14.engram.wkv.s"));
            } else {
                eng_pl->patch_addr(1, bf16_engwkv_addr_[eng_i]);
                if (use_fp8_engwkv_) eng_pl->patch_addr(3, f8_engwkv_scale_addr_[eng_i]);
                else eng_pl->patch_addr(4, emb_addr + 512ull * 6144ull * 2ull);
            }
            eng_pl->patch_addr(2, la.engram_qk_w);
            tag_tbo(eng_pl, "engram", mi, l);
            pre_chain.push_back(eng_pl);
            flush_list.push_back(eng_pl);
        }

        if (cfg_.rank == 0 && pos0_m[mi] > 0 && !stop_after_l20_comp) {
            if (kv_.compact_win) {
                pf.sp4_win_head_copy->patch_addr(0, kv_.win_addr(l, kv_slot) + uint64_t(kWinSize) * 512ull);
                pf.sp4_win_head_copy->patch_addr(1, kv_.win_sc_addr(l, kv_slot) + uint64_t(kWinSize) * 16ull);
            } else {
                pf.sp4_win_head_copy->patch_addr(0, kv_.win_addr(l, kv_slot) + uint64_t(kWinSize) * kHeadDim * 2ull);
            }
            tag_tbo(pf.sp4_win_head_copy.get(), "win_head_copy", mi, l);
            pre_chain.push_back(pf.sp4_win_head_copy.get());
            flush_list.push_back(pf.sp4_win_head_copy.get());
        }

        const int clen_l_chk = (ratio == 2) ? ((cur_start + T) >> 1) : (cur_start + T);
        if (!sc_.pf_cmp_kv_f8_persist_dedicated && need_idx) {
            unpacked_kv_owner = -1;
            unpacked_kv_slot = -1;
        }
        const bool l_wqkv_hilo = layer_dense_hilo(l, kDenseHiloBitWqkv, (pf_hilo_mask_ & 2) != 0);
        const bool l_wqb_hilo  = layer_dense_hilo(l, kDenseHiloBitWqb,  (pf_hilo_mask_ & 4) != 0);
        const int qkv_k = (l_wqkv_hilo ? 2 : 0) | (l_wqb_hilo ? 1 : 0);
        const int wqb_k = l_wqb_hilo ? 1 : 0;
        DirectPlan* qkv_base_pl        = pf.qkv_var[qkv_k]        ? pf.qkv_var[qkv_k].get()        : pf.qkv.get();
        DirectPlan* q_proj_base_pl     = pf.q_proj_var[wqb_k]     ? pf.q_proj_var[wqb_k].get()     : pf.q_proj.get();
        DirectPlan* q_proj_idx_base_pl = pf.q_proj_idx_var[wqb_k] ? pf.q_proj_idx_var[wqb_k].get() : pf.q_proj_idx.get();
        DirectPlan* idx_prep_base_pl       = pf.idx_prep_var[wqb_k]       ? pf.idx_prep_var[wqb_k].get()       : pf.idx_prep.get();
        DirectPlan* idx_prep_nomme_base_pl = pf.idx_prep_nomme_var[wqb_k] ? pf.idx_prep_nomme_var[wqb_k].get() : pf.idx_prep_nomme.get();
        const bool fuse_idx_qb_l = need_idx && !stop_after_l20_comp && (clen_l_chk > kIdxTopK) &&
                                   (bf16_idxqb_addr_[l] != 0ull) && (idx_prep_nomme_base_pl != nullptr) &&
                                   (q_proj_idx_base_pl != nullptr);
        DirectPlan* q_proj_act   = fuse_idx_qb_l ? q_proj_idx_base_pl : q_proj_base_pl;
        DirectPlan* idx_prep_act = fuse_idx_qb_l ? idx_prep_nomme_base_pl : idx_prep_base_pl;

        if (stop_after_l20_comp) {
            auto& qk = *pf.qkv_kv_only;
            apply_mb_deltas(&qk, mb[mi]);
            qk.patch_addr(0, la.attn_norm);
            qk.patch_addr(1, bf16_wkv_addr_[l]);
            qk.patch_addr(2, la.kv_norm);
            if (use_fp8_wkv_) qk.patch_addr(4, f8_wkv_scale_addr_[l]);
            tag_tbo(&qk, "qkv_kvonly", mi, l);
            pre_chain.push_back(&qk);
            flush_list.push_back(&qk);
        } else {
            auto& q = *qkv_base_pl;
            apply_mb_deltas(&q, mb[mi]);
            q.patch_addr(0, use_mme_hcmix ? bf16_hc_attn_fn_[l] : la.hc_attn_fn);
            q.patch_addr(1, la.hc_attn_scale);
            q.patch_addr(2, la.hc_attn_base);
            q.patch_addr(3, la.attn_norm);
            q.patch_addr(4, pf.use_v41f_wqkv ? f8_wqkv_addr_[l] : bf16_wqa_addr_[l]);
            if (!pf.use_v41f_wqkv) q.patch_addr(5, bf16_wkv_addr_[l]);
            q.patch_addr(6, la.q_norm);
            q.patch_addr(7, la.kv_norm);
            q.patch_addr(9, (ratio > 0) ? cos_cmp : cos_win);
            q.patch_addr(10, (ratio > 0) ? sin_cmp : sin_win);
            if (use_fp8_wqa_) q.patch_addr(13, f8_wqa_scale_addr_[l]);
            if (use_fp8_wkv_) q.patch_addr(14, f8_wkv_scale_addr_[l]);
            tag_tbo(&q, "qkv", mi, l);
            pre_chain.push_back(&q);
            flush_list.push_back(&q);

            auto& qp = *q_proj_act;
            apply_mb_deltas(&qp, mb[mi]);
            qp.patch_addr(0, bf16_wqb_addr_[l]);
            qp.patch_addr(1, (ratio > 0) ? cos_cmp : cos_win);
            qp.patch_addr(2, (ratio > 0) ? sin_cmp : sin_win);
            if (use_hbm_fp8_dense_) qp.patch_addr(3, f8_wqb_scale_addr_[l]);
            if (fuse_idx_qb_l) qp.patch_addr(4, bf16_idxqb_addr_[l]);
            tag_tbo(&qp, fuse_idx_qb_l ? "q_proj_idx" : "q_proj", mi, l);
            flush_list.push_back(&qp);
        }

        if (kv_src >= 0) {
            const uint32_t mod_cap = (kv_.host_offload && !use_stage) ? uint32_t(kv_.cmp_hbm_cap(kv_src)) : 0u;
            if (ratio == 2) {
                auto& cp = *pf.comp_r2;
                apply_mb_deltas(&cp, mb[mi]);
                cp.patch_addr(0, la.comp_wkv);
                cp.patch_addr(1, la.comp_wgate);
                cp.patch_addr(2, kv_.comp_kv_addr(kv_src, kv_slot));
                cp.patch_addr(3, kv_.comp_sc_addr(kv_src, kv_slot));
                cp.patch_addr(4, la.comp_norm);
                cp.patch_addr(5, la.idx_wk);
                cp.patch_addr(6, la.idx_k_norm);
                if (kv_.paged_idx) {
                    cp.patch_addr(7, kv_.idx_pool.pt_dev_addr(kv_src));
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(7, kv_.idx_addr(kv_src, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(10, kv_.idx_sc_addr(kv_src, kv_slot));
                }
                cp.patch_addr(8, kv_.region_cmp_addr(cur_reg, kv_src, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(9, kv_.region_cmp_sc_addr(cur_reg, kv_src, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                tag_tbo(&cp, "comp_r2", mi, l);
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            } else {
                auto& cp = *pf.comp_r1;
                apply_mb_deltas(&cp, mb[mi]);
                if (kv_.paged_idx) {
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(0, kv_.idx_addr(3, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(3, kv_.idx_sc_addr(3, kv_slot));
                }
                cp.patch_addr(1, kv_.region_cmp_addr(cur_reg, 3, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(2, kv_.region_cmp_sc_addr(cur_reg, 3, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                tag_tbo(&cp, "comp_r1", mi, l);
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            }
            if (kv_.paged_idx) {
                r1c_invalidate_slot_pages(kv_src, kv_slot, cur_start / ratio, (cur_start + T + ratio - 1) / ratio);
            }
            DirectPlan* stg_p = (ratio == 2) ? pf.sp4_stage_cmp_r2.get() : pf.sp4_stage_cmp_r1.get();
            tag_tbo(stg_p, "sp4_stage_cmp", mi, l);
            pre_chain.push_back(stg_p);
        }

        // Check if idx_prep can overlap with KV_AG behind q_proj
        bool early_idx_prep = false;
        if (!stop_after_l20_comp && idx_prep_act && need_idx && use_tiled_mme_idx) {
            const uint32_t mcl0 = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            if (clen_l_chk <= 4096 && (use_pf_idx_fp8_ || mcl0 >= 4096u)) {
                early_idx_prep = true;
            } else {
                uint32_t bt0 = (pf.idx_mme_8192[0] != nullptr)
                                   ? 8192u
                                   : ((pf.idx_mme_4096[0] != nullptr) ? 4096u : 2048u);
                const bool ds0 = use_pf_stream_idx_ && (clen_l_chk > 65536);
                const uint32_t mc0 = std::min(mcl0, pf.idx_scores_stride);
                uint32_t rc0 = ((uint32_t(clen_l_chk) + bt0 - 1u) / bt0) * bt0;
                if (!use_pf_idx_fp8_ && !ds0 && rc0 > mc0 && bt0 == 8192u && pf.idx_mme_4096[0] != nullptr) {
                    bt0 = 4096u;
                    rc0 = ((uint32_t(clen_l_chk) + 4095u) / 4096u) * 4096u;
                }
                early_idx_prep = (use_pf_idx_fp8_ || ds0 || rc0 <= mc0) &&
                                 (bt0 != 2048u || pf.idx_mme_2048[0] != nullptr);
            }
            if (early_idx_prep) {
                apply_mb_deltas(idx_prep_act, mb[mi]);
                if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                idx_prep_act->patch_addr(1, la.idx_wproj);
                if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                tag_tbo(idx_prep_act, fuse_idx_qb_l ? "idx_prep_nm" : "idx_prep", mi, l);
                flush_list.push_back(idx_prep_act);
            }
        }

        // Flush QKV/Comp patches + MB's pos_buf / pos_tail_buf (+ attn.sink on MB0) strictly in-stream via Fence 63
        rt_.flush_patches_fence63(flush_list, sc_.pos_buf, pos_arr[mi].data(), size_t(T) * 4u);
        rt_.flush_patches_fence63({}, sc_.pos_tail_buf, &tail_val[mi], 4u);
        if (mi == 0 && !stop_after_l20_comp && sc_.cur_attn_sink != 0) {
            rt_.flush_patches_fence63({}, sc_.cur_attn_sink, host_attn_sink_full_[l], sizeof(host_attn_sink_full_[l]));
        }

        // Step A2: Execute QKV + Comp + Stage -> signal SM3 LongSO[lane] -> launch KV_AG on `lane`!
        const uint64_t seq_kv = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true,
                                                            /*also_host=*/false, /*comm_lane=*/lane);
        pre_chain.clear();
        flush_list.clear();

        CommStreamDesc kv_d0{};
        kv_d0.lane = static_cast<uint8_t>(lane);
        kv_d0.dep_sm3_long_so_idx = rt_.hcl_out_long_so(lane);
        kv_d0.dep_target = seq_kv;
        CommToken tok_kv = comm_->all_gather_async(sc_.kv_cur, sp4_kv_dst, size_t(T) * kHeadDim, hcclBfloat16, kv_d0);

        bool sp4_idx_scatter_needed = false;
        int sp4_idx_row0 = 0;
        int sp4_idx_nrows = 0;
        if (kv_src >= 0) {
            CommStreamDesc kv_dn{};
            kv_dn.lane = static_cast<uint8_t>(lane);
            const int dst_cap = kv_.region_cmp_cap(cur_reg, kv_src);
            const size_t n_c = (ratio == 2) ? size_t(T / 2) : size_t(T);
            const uint64_t dst_row = (kv_.host_offload && !use_stage)
                                         ? uint64_t((pos0_m[mi] / ratio) % dst_cap)
                                         : uint64_t(pos0_m[mi] / ratio);
            if (kv_.host_offload && dst_row + n_c * size_t(cfg_.world_size) > uint64_t(dst_cap)) {
                throw std::runtime_error("dsv41: TBO SP8 host_kv all_gather would wrap past region_cmp_cap");
            }
            if (kv_.compact_cmp) {
                tok_kv = comm_->all_gather_async(sc_.sp4_cmp_send,
                                                 kv_.region_cmp_addr(cur_reg, kv_src, kv_slot) + dst_row * 256ull,
                                                 n_c * 128ull, hcclBfloat16, kv_dn);
                tok_kv = comm_->all_gather_async(sc_.sp4_cmp_sc_send,
                                                 kv_.region_cmp_sc_addr(cur_reg, kv_src, kv_slot) + dst_row * 32ull,
                                                 n_c * 16ull, hcclBfloat16, kv_dn);
            } else {
                tok_kv = comm_->all_gather_async(sc_.sp4_cmp_send,
                                                 kv_.cmp_addr(kv_src, kv_slot) + uint64_t(pos0_m[mi] / ratio) * kHeadDim * 2ull,
                                                 n_c * kHeadDim, hcclBfloat16, kv_dn);
            }
            if (kv_.compact_idx && kv_.paged_idx) {
                const int row0 = pos0_m[mi] / ratio;
                const int n_c_all = int(n_c) * cfg_.world_size;
                const int pg = row0 >> KvGeometry::kPageShift;
                const int in_pg = row0 & (KvGeometry::kPageRows - 1);
                if (in_pg + n_c_all <= KvGeometry::kPageRows) {
                    const int phys = kv_.idx_pool.phys_frame(kv_src, kv_slot, pg);
                    if (phys < 0 || kv_.idx_pool.allocator().is_sink_frame(phys)) {
                        throw std::runtime_error("dsv41: TBO SP8 paged idx_k frame unmapped or sink");
                    }
                    tok_kv = comm_->all_gather_async(sc_.sp4_idx_send,
                                                     kv_.idx_pool.frame_data_addr(phys) + uint64_t(in_pg) * 64ull,
                                                     n_c * 32ull, hcclBfloat16, kv_dn);
                    tok_kv = comm_->all_gather_async(sc_.sp4_idx_sc_send,
                                                     kv_.idx_pool.frame_sc_addr(phys) + uint64_t(in_pg) * 4ull,
                                                     n_c * 2ull, hcclBfloat16, kv_dn);
                    r1c_invalidate_slot_pages(kv_src, kv_slot, row0, row0 + n_c_all);
                } else {
                    tok_kv = comm_->all_gather_async(sc_.sp4_idx_send, sc_.sp4_idx_gather, n_c * 32ull, hcclBfloat16, kv_dn);
                    tok_kv = comm_->all_gather_async(sc_.sp4_idx_sc_send,
                                                     sc_.sp4_idx_gather + uint64_t(KvGeometry::kPageDataB),
                                                     n_c * 2ull, hcclBfloat16, kv_dn);
                    sp4_idx_scatter_needed = true;
                    sp4_idx_row0 = row0;
                    sp4_idx_nrows = n_c_all;
                }
            } else if (kv_.compact_idx) {
                tok_kv = comm_->all_gather_async(sc_.sp4_idx_send,
                                                 kv_.idx_addr(kv_src, kv_slot) + uint64_t(pos0_m[mi] / ratio) * 64ull,
                                                 n_c * 32ull, hcclBfloat16, kv_dn);
                tok_kv = comm_->all_gather_async(sc_.sp4_idx_sc_send,
                                                 kv_.idx_sc_addr(kv_src, kv_slot) + uint64_t(pos0_m[mi] / ratio) * 4ull,
                                                 n_c * 2ull, hcclBfloat16, kv_dn);
            } else {
                tok_kv = comm_->all_gather_async(sc_.sp4_idx_send,
                                                 kv_.idx_addr(kv_src, kv_slot) + uint64_t(pos0_m[mi] / ratio) * kIdxDim * 2ull,
                                                 n_c * kIdxDim, hcclBfloat16, kv_dn);
            }
        }

        if (sp4_idx_scatter_needed) {
            patch_idx_page_scatter(kv_src, kv_slot, sp4_idx_row0, sp4_idx_nrows);
            r1c_invalidate_slot_pages(kv_src, kv_slot, sp4_idx_row0, sp4_idx_row0 + sp4_idx_nrows);
            pre_chain.push_back(idx_page_scatter_pl_.get());
            flush_list.push_back(idx_page_scatter_pl_.get());
        }
        if (kv_src >= 0 && kv_.index_mirror && !kv_.stream_idx_mirror) {
            const int n_c_all = ((ratio == 2) ? (T / 2) : T) * cfg_.world_size;
            patch_idx_unpack_seg(kv_src, kv_slot, pos0_m[mi] / ratio, n_c_all, ratio, /*zero_base_dst=*/false);
            pre_chain.push_back(idx_unpack_seg_[0].get());
            flush_list.push_back(idx_unpack_seg_[0].get());
        }

        if (stop_after_l20_comp) {
            pf.sp4_win_sync_256->patch_addr(2, sp4_win_sync_src[mi]);
            pf.sp4_win_sync_256->patch_addr(0, kv_.win_addr(l, kv_slot));
            if (kv_.compact_win) pf.sp4_win_sync_256->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
            tag_tbo(pf.sp4_win_sync_256.get(), "win_sync", mi, l);
            pre_chain.push_back(pf.sp4_win_sync_256.get());
            flush_list.push_back(pf.sp4_win_sync_256.get());
            rt_.flush_patches_fence63(flush_list);
            rt_.submit_overlap_chain_after_hcl(nullptr, tok_kv.sm3_long_so_idx, tok_kv.target_value,
                                               pre_chain, /*signal_host=*/false, nullptr,
                                               /*also_fence63=*/true, /*wait_lane=*/lane, /*out_lane=*/lane);
            return;
        }

        // Overlap q_proj (+ idx_prep) immediately behind KV_AG on `lane`!
        bool idx_prep_launched = false;
        if (early_idx_prep) {
            DirectPlan* ov2[2] = {q_proj_act, idx_prep_act};
            (void)rt_.submit_chain_signal_hcl(ov2, /*also_fence63=*/true, /*also_host=*/false, /*comm_lane=*/lane);
            idx_prep_launched = true;
        } else {
            (void)rt_.submit_plan_signal_hcl(*q_proj_act, /*also_fence63=*/true, /*also_host=*/false, /*comm_lane=*/lane);
        }

        bool has_tok_kv = true;
        DirectPlan* sp4_overlap_pl = nullptr;
        auto flush_post_kv_mid = [&]() {
            if (pre_chain.empty() && !has_tok_kv) return;
            rt_.flush_patches_fence63(flush_list);
            if (has_tok_kv) {
                rt_.submit_overlap_chain_after_hcl(sp4_overlap_pl, tok_kv.sm3_long_so_idx, tok_kv.target_value,
                                                   pre_chain, /*signal_host=*/false, nullptr,
                                                   /*also_fence63=*/true, /*wait_lane=*/lane, /*out_lane=*/lane);
                has_tok_kv = false;
                sp4_overlap_pl = nullptr;
            } else {
                (void)rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true,
                                                  /*also_host=*/false, /*comm_lane=*/lane);
            }
            pre_chain.clear();
            flush_list.clear();
        };

        // Step A3: Indexer (128K single-seg or 1M multi-seg streaming, zero host waits!)
        if ((ratio > 0) && is_idx_src && all_sh768) {
            // clen <= topk (512) for ALL tokens in this micro-batch -> emit exact [0..clen-1, -1..]
            // into this micro-batch's isolated c_idxs buffer (mirrors non-TBO dsv41_prefill.cpp:2421-2428).
            const uint32_t vpu_radix_bit = (use_pf_topk_1t_ && use_pf_topk_vpu_radix_) ? 0x2000u : 0u;
            const uint32_t no_zero_surv_bit = cfg_.pf_idx_zero_survivor ? 0u : 0x8000u;
            const uint32_t topk_r1_flag = (use_online_sram_idx_ ? 0u : 0x100u) | vpu_radix_bit | no_zero_surv_bit;
            apply_mb_deltas(pf.idx_topk[0].get(), mb[mi]);
            pf.idx_topk[0]->patch_srf(0, uint32_t(ratio));
            pf.idx_topk[0]->patch_srf(1, topk_r1_flag);
            tag_tbo(pf.idx_topk[0].get(), "idx_topk_sh768", mi, l);
            pre_chain.push_back(pf.idx_topk[0].get());
            flush_list.push_back(pf.idx_topk[0].get());
        } else if (need_idx) {
            const int clen_max = clen_l_chk;
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const uint64_t ik_mme_base = use_pf_idx_fp8_
                                             ? sc_.ik_f8
                                             : (kv_.index_mirror ? kv_.idx_mirror(kv_owner)
                                                                 : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr()
                                                                                  : kv_.idx_addr(kv_owner, kv_slot)));
            const uint64_t ik_row_bytes = use_pf_idx_fp8_ ? uint64_t(kIdxDim) : (uint64_t(kIdxDim) * 2ull);
            const uint32_t vpu_radix_bit = (use_pf_topk_1t_ && use_pf_topk_vpu_radix_) ? 0x2000u : 0u;
            const uint32_t no_zero_surv_bit = cfg_.pf_idx_zero_survivor ? 0u : 0x8000u;
            const uint32_t topk_r1_flag = (use_online_sram_idx_ ? 0u : 0x100u) | vpu_radix_bit | no_zero_surv_bit;

            auto push_tpc_idx = [&]() {
                DirectPlan* idx_pl = (ratio == 2)
                                         ? (pf.idx_score_r2_var[wqb_k] ? pf.idx_score_r2_var[wqb_k].get() : pf.idx_score_r2.get())
                                         : (pf.idx_score_r1_var[wqb_k] ? pf.idx_score_r1_var[wqb_k].get() : pf.idx_score_r1.get());
                if (!idx_pl) throw std::runtime_error("dsv41: TBO TPC indexer fallback unavailable");
                apply_mb_deltas(idx_pl, mb[mi]);
                idx_pl->patch_addr(0, bf16_idxqb_addr_[l]);
                idx_pl->patch_addr(1, la.idx_wproj);
                if (kv_.paged_idx) {
                    idx_pl->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
                    idx_pl->patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    idx_pl->patch_addr(2, kv_.idx_addr(kv_owner, kv_slot));
                    if (kv_.compact_idx) idx_pl->patch_addr(4, kv_.idx_sc_addr(kv_owner, kv_slot));
                }
                if (use_fp8_idxqb_) idx_pl->patch_addr(3, f8_idxqb_scale_addr_[l]);
                idx_pl->patch_srf(0, 0u);
                tag_tbo(idx_pl, "idx_tpc", mi, l);
                pre_chain.push_back(idx_pl);
                flush_list.push_back(idx_pl);
            };

            if (use_tiled_mme_idx && clen_max <= 4096 && (use_pf_idx_fp8_ || max_cmp_l >= 4096u)) {
                if (!idx_prep_launched) {
                    apply_mb_deltas(idx_prep_act, mb[mi]);
                    if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                    idx_prep_act->patch_addr(1, la.idx_wproj);
                    if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                    tag_tbo(idx_prep_act, fuse_idx_qb_l ? "idx_prep_nm" : "idx_prep", mi, l);
                    flush_list.push_back(idx_prep_act);
                    if (has_tok_kv && !sp4_overlap_pl) sp4_overlap_pl = idx_prep_act;
                    else pre_chain.push_back(idx_prep_act);
                }
                if (use_pf_idx_fp8_) {
                    patch_idx_unpack_f8_seg(kv_owner, kv_slot, 0, clen_max, ratio);
                    tag_tbo(idx_unpack_f8_seg_.get(), "idx_unp", mi, l);
                    pre_chain.push_back(idx_unpack_f8_seg_.get());
                    flush_list.push_back(idx_unpack_f8_seg_.get());
                } else if (kv_.stream_idx_mirror) {
                    patch_idx_unpack_seg(kv_owner, kv_slot, 0, clen_max, ratio, /*zero_base_dst=*/true);
                    tag_tbo(idx_unpack_seg_[0].get(), "idx_unp", mi, l);
                    pre_chain.push_back(idx_unpack_seg_[0].get());
                    flush_list.push_back(idx_unpack_seg_[0].get());
                }
                auto push_mme_tile = [&](DirectPlan* pl_m, uint32_t k_off) {
                    pl_m->patch_addr(0, ik_mme_base + uint64_t(k_off) * ik_row_bytes);
                    pl_m->patch_srf(0, k_off);
                    pl_m->patch_srf(1, uint32_t(ratio));
                    tag_tbo(pl_m, "idx_mme", mi, l);
                    pre_chain.push_back(pl_m);
                    flush_list.push_back(pl_m);
                };
                if (clen_max <= 1024 && pf.idx_mme_1024[0]) {
                    push_mme_tile(pf.idx_mme_1024[0].get(), 0u);
                } else if (clen_max <= 2048 && pf.idx_mme_2048[0]) {
                    push_mme_tile(pf.idx_mme_2048[0].get(), 0u);
                } else if (pf.idx_mme_4096[0]) {
                    push_mme_tile(pf.idx_mme_4096[0].get(), 0u);
                } else {
                    push_mme_tile(pf.idx_mme_2048[0].get(), 0u);
                    if (pf.idx_mme_2048[1]) {
                        push_mme_tile(pf.idx_mme_2048[1].get(), 2048u);
                    } else {
                        flush_post_kv_mid();
                        push_mme_tile(pf.idx_mme_2048[0].get(), 2048u);
                    }
                }
                apply_mb_deltas(pf.idx_topk[0].get(), mb[mi]);
                pf.idx_topk[0]->patch_srf(0, uint32_t(ratio));
                pf.idx_topk[0]->patch_srf(1, topk_r1_flag);
                tag_tbo(pf.idx_topk[0].get(), "idx_topk", mi, l);
                pre_chain.push_back(pf.idx_topk[0].get());
                flush_list.push_back(pf.idx_topk[0].get());
            } else if (use_tiled_mme_idx) {
                uint32_t big_tile = (pf.idx_mme_8192[0] != nullptr)
                                        ? 8192u
                                        : ((pf.idx_mme_4096[0] != nullptr) ? 4096u : 2048u);
                const bool do_stream = use_pf_stream_idx_ && (clen_max > 65536);
                const uint32_t mme_cap = std::min(max_cmp_l, pf.idx_scores_stride);
                uint32_t rounded_clen = ((uint32_t(clen_max) + big_tile - 1u) / big_tile) * big_tile;
                if (!use_pf_idx_fp8_ && !do_stream && rounded_clen > mme_cap && big_tile == 8192u && pf.idx_mme_4096[0] != nullptr) {
                    big_tile = 4096u;
                    rounded_clen = ((uint32_t(clen_max) + 4095u) / 4096u) * 4096u;
                }
                if ((use_pf_idx_fp8_ || do_stream || rounded_clen <= mme_cap) && (big_tile != 2048u || pf.idx_mme_2048[0] != nullptr)) {
                    const uint32_t n_segs = do_stream ? ((uint32_t(clen_max) + 65535u) >> 16) : 1u;
                    const bool rev_stream = do_stream && use_pf_topk_1t_;
                    const uint32_t tail_len = do_stream ? (uint32_t(clen_max) - ((n_segs - 1u) << 16)) : uint32_t(clen_max);
                    const bool swap_top2 = rev_stream && (n_segs >= 2u) && (tail_len <= 4096u);
                    bool prep_done = idx_prep_launched;
                    for (uint32_t si = 0u; si < n_segs; ++si) {
                        const uint32_t seg = swap_top2
                                                 ? ((si == 0u) ? (n_segs - 2u)
                                                               : ((si == 1u) ? (n_segs - 1u) : (n_segs - 1u - si)))
                                                 : (rev_stream ? (n_segs - 1u - si) : si);
                        const bool seg_is_rev = swap_top2 ? (si != 1u) : rev_stream;
                        const bool seg_is_first = (si == 0u);
                        const uint32_t k_seg = seg << 16;
                        const uint32_t seg_len = do_stream
                                                     ? std::min<uint32_t>(65536u, uint32_t(clen_max) - k_seg)
                                                     : uint32_t(clen_max);
                        const uint32_t seg_tiles = (seg_len + big_tile - 1u) / big_tile;
                        if (!prep_done) {
                            apply_mb_deltas(idx_prep_act, mb[mi]);
                            if (!fuse_idx_qb_l) idx_prep_act->patch_addr(0, bf16_idxqb_addr_[l]);
                            idx_prep_act->patch_addr(1, la.idx_wproj);
                            if (use_fp8_idxqb_) idx_prep_act->patch_addr(2, f8_idxqb_scale_addr_[l]);
                            tag_tbo(idx_prep_act, fuse_idx_qb_l ? "idx_prep_nm" : "idx_prep", mi, l);
                            flush_list.push_back(idx_prep_act);
                            if (has_tok_kv && !sp4_overlap_pl) sp4_overlap_pl = idx_prep_act;
                            else pre_chain.push_back(idx_prep_act);
                            prep_done = true;
                        }
                        if (use_pf_idx_fp8_) {
                            patch_idx_unpack_f8_seg(kv_owner, kv_slot, int(k_seg), int(seg_len), ratio);
                            tag_tbo(idx_unpack_f8_seg_.get(), "idx_unp", mi, l);
                            pre_chain.push_back(idx_unpack_f8_seg_.get());
                            flush_list.push_back(idx_unpack_f8_seg_.get());
                        } else if (kv_.stream_idx_mirror) {
                            patch_idx_unpack_seg(kv_owner, kv_slot, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                            tag_tbo(idx_unpack_seg_[0].get(), "idx_unp", mi, l);
                            pre_chain.push_back(idx_unpack_seg_[0].get());
                            flush_list.push_back(idx_unpack_seg_[0].get());
                        }
                        const bool do_fuse_reduce = use_pf_idx_reduce_fuse_ && use_pf_topk_vpu_radix_ && do_stream &&
                            seg_is_rev && (si > 0u) && use_pf_topk_1t_ &&
                            (big_tile == 8192u) && (pf.idx_mme_8k_bf16 || use_pf_idx_fp8_) && (pf.cand_bmax_stride >= 24640u);
                        const uint32_t fuse_mode = do_fuse_reduce ? 1u : 0u;
                        const uint32_t fused_reduce_bit = do_fuse_reduce ? 0x4000u : 0u;
                        const uint32_t seg_topk_flag = do_stream
                                                           ? (0x200u | vpu_radix_bit | fused_reduce_bit | no_zero_surv_bit |
                                                              (seg_is_rev ? (0x800u | (seg_is_first ? 0x1000u : 0u))
                                                                          : ((!rev_stream && (seg + 1u == n_segs)) ? 0x400u : 0u)) |
                                                              (seg << 16))
                                                           : topk_r1_flag;
                        DirectPlan* mslot[8] = {};
                        uint32_t n_slots = 0u;
                        if (big_tile == 8192u) {
                            for (int k = 0; k < 8; ++k) if (pf.idx_mme_8192[k]) mslot[n_slots++] = pf.idx_mme_8192[k].get();
                        } else if (big_tile == 4096u) {
                            for (int k = 0; k < 4; ++k) if (pf.idx_mme_4096[k]) mslot[n_slots++] = pf.idx_mme_4096[k].get();
                        } else {
                            for (int k = 0; k < 2; ++k) if (pf.idx_mme_2048[k]) mslot[n_slots++] = pf.idx_mme_2048[k].get();
                        }
                        for (uint32_t t0 = 0u; t0 < seg_tiles; t0 += n_slots) {
                            const uint32_t cnt = std::min<uint32_t>(n_slots, seg_tiles - t0);
                            const bool is_final_b = (t0 + cnt == seg_tiles);
                            for (uint32_t j = 0; j < cnt; ++j) {
                                const uint32_t k_loc = (t0 + j) * big_tile;
                                const uint32_t k_glob = k_seg + k_loc;
                                const uint64_t ik_addr = ik_mme_base + uint64_t((use_pf_idx_fp8_ || kv_.stream_idx_mirror) ? k_loc : k_glob) * ik_row_bytes;
                                mslot[j]->patch_addr(0, ik_addr);
                                mslot[j]->patch_srf(0, k_glob);
                                mslot[j]->patch_srf(1, uint32_t(ratio) | (fuse_mode << 8));
                                tag_tbo(mslot[j], "idx_mme", mi, l);
                                pre_chain.push_back(mslot[j]);
                                flush_list.push_back(mslot[j]);
                            }
                            if (!is_final_b) flush_post_kv_mid();
                        }
                        apply_mb_deltas(pf.idx_topk[0].get(), mb[mi]);
                        pf.idx_topk[0]->patch_srf(0, uint32_t(ratio));
                        pf.idx_topk[0]->patch_srf(1, seg_topk_flag);
                        tag_tbo(pf.idx_topk[0].get(), "idx_topk", mi, l);
                        pre_chain.push_back(pf.idx_topk[0].get());
                        flush_list.push_back(pf.idx_topk[0].get());
                        if (si + 1u < n_segs) flush_post_kv_mid();
                    }
                } else {
                    push_tpc_idx();
                }
            } else {
                push_tpc_idx();
            }
        }

        // Step A4: Attention (with B14 pack_kv causal prefix hit/miss reuse!) + sp4_win_sync_256
        const uint64_t att_sink_a = la.attn_sink;
        const int n_big_att = T / 512;  // 2
        if (ratio == 0) {
            for (int p = 0; p < n_big_att; ++p) {
                if (!sc_.cur_attn_sink) {
                    pf.att_win[p]->patch_addr(1, att_sink_a);
                    flush_list.push_back(pf.att_win[p].get());
                }
                tag_tbo(pf.att_win[p].get(), "att_win", mi, l);
                pre_chain.push_back(pf.att_win[p].get());
            }
        } else if (all_sh768 && pf.att_sh768_r2[0]) {
            for (int p = 0; p < n_big_att; ++p) {
                apply_mb_deltas(pf.att_sh768_r2[p].get(), mb[mi]);
                pf.att_sh768_r2[p]->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                if (!sc_.cur_attn_sink) pf.att_sh768_r2[p]->patch_addr(2, att_sink_a);
                if (kv_.compact_cmp) pf.att_sh768_r2[p]->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                tag_tbo(pf.att_sh768_r2[p].get(), "att_sh768", mi, l);
                pre_chain.push_back(pf.att_sh768_r2[p].get());
                flush_list.push_back(pf.att_sh768_r2[p].get());
            }
        } else {
            const int clen_att = (ratio == 2) ? ((cur_start + T + 1) >> 1) : (cur_start + T);
            const int reg_cmp_cap = kv_.region_cmp_cap(cur_reg, kv_owner);
            const int all_cmp_cap = kv_.max_cmp_kv_rows_all();
            const bool can_persist = (sc_.pf_cmp_kv_f8_persist != 0ull) &&
                                     (uint64_t(clen_att) <= sc_.pf_cmp_kv_f8_persist_rows);
            const bool can_temp = (sc_.pf_cmp_kv_f8 != 0ull) &&
                                  (uint64_t(clen_att) <= sc_.pf_cmp_kv_f8_cap_rows);
            const bool use_preunpack = pf.sp640_has_preunpack && kv_.compact_cmp &&
                                       (pf_pack_cmp_kv_f8_ != nullptr) &&
                                       (clen_att > 0) && (clen_att <= reg_cmp_cap) &&
                                       (clen_att <= all_cmp_cap) && (can_persist || can_temp);
            uint64_t preunpack_buf = 0ull;
            if (use_preunpack) {
                preunpack_buf = can_persist ? sc_.pf_cmp_kv_f8_persist : sc_.pf_cmp_kv_f8;
                const bool cache_hit = pf_tbo_pack_kv_cache_hit(
                    can_persist, unpacked_kv_owner, kv_owner, unpacked_kv_slot, kv_slot,
                    unpacked_kv_buf, preunpack_buf, int(unpacked_kv_reg), int(cur_reg),
                    unpacked_kv_clen, clen_att);
                if (!cache_hit) {
                    pf_pack_cmp_kv_f8_->patch_addr(0, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                    pf_pack_cmp_kv_f8_->patch_addr(1, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                    pf_pack_cmp_kv_f8_->patch_addr(2, preunpack_buf);
                    pf_pack_cmp_kv_f8_->patch_srf(0, uint32_t(clen_att));
                    tag_tbo(pf_pack_cmp_kv_f8_.get(), "pack_cmp_kv_f8", mi, l);
                    pre_chain.push_back(pf_pack_cmp_kv_f8_.get());
                    flush_list.push_back(pf_pack_cmp_kv_f8_.get());
                    if (can_persist) {
                        unpacked_kv_owner = kv_owner;
                        unpacked_kv_slot = kv_slot;
                        unpacked_kv_buf = preunpack_buf;
                        unpacked_kv_reg = cur_reg;
                        unpacked_kv_clen = clen_att;
                    } else {
                        unpacked_kv_owner = -1;
                        unpacked_kv_slot = -1;
                    }
                }
            }
            const bool split_ded = (pf.n_sp640_plans >= 2 && pf.n_sp640_plans <= 4 && pf.att_sp640_r2_extra[0] != nullptr);
            for (int p = 0; p < pf.n_sp640_plans; ++p) {
                DirectPlan* att_pl = (split_ded && p > 0) ? pf.att_sp640_r2_extra[p - 1].get() : pf.att_sp640_r2.get();
                apply_mb_deltas(att_pl, mb[mi]);
                att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                if (!sc_.cur_attn_sink) att_pl->patch_addr(2, att_sink_a);
                if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                if (pf.sp640_has_preunpack) {
                    if (use_preunpack) {
                        att_pl->patch_addr(18, preunpack_buf);
                        att_pl->patch_srf(1, 3u);
                    } else {
                        att_pl->patch_srf(1, 1u);
                    }
                }
                if (!split_ded) patch_sp640_subplan(att_pl, p, mb[mi]);
                if (pf.sp640_wave_w == 32u) cov_pf_attn_fp8_sp_calls_.fetch_add(1, std::memory_order_relaxed);
                if (cap_ticks && att_pl) {
                    att_pl->rebind_tick_slots("pf_att_sp" + std::to_string(p) + "_mb" + std::to_string(mi) +
                                              "_L" + std::to_string(l));
                }
                pre_chain.push_back(att_pl);
                flush_list.push_back(att_pl);
                if (!split_ded && pf.n_sp640_plans > 1 && (p + 1 < pf.n_sp640_plans)) {
                    flush_post_kv_mid();
                }
            }
        }
        pf.sp4_win_sync_256->patch_addr(2, sp4_win_sync_src[mi]);
        pf.sp4_win_sync_256->patch_addr(0, kv_.win_addr(l, kv_slot));
        if (kv_.compact_win) pf.sp4_win_sync_256->patch_addr(1, kv_.win_sc_addr(l, kv_slot));
        tag_tbo(pf.sp4_win_sync_256.get(), "win_sync", mi, l);
        pre_chain.push_back(pf.sp4_win_sync_256.get());
        flush_list.push_back(pf.sp4_win_sync_256.get());

        // Step A5: Post-Attn + PreAG (writes strictly to union-external mb[mi].ag_send_f8!)
        const int pa_k = (layer_dense_hilo(l, kDenseHiloBitWoa, (pf_hilo_mask_ & 8) != 0) ? 2 : 0) |
                         (layer_dense_hilo(l, kDenseHiloBitWob, (pf_hilo_mask_ & 16) != 0) ? 1 : 0);
        DirectPlan* pa_pl = pf.post_attn_var[pa_k] ? pf.post_attn_var[pa_k].get() : pf.post_attn.get();
        apply_mb_deltas(pa_pl, mb[mi]);
        for (int gr = 0; gr < kOGroups; ++gr)
            pa_pl->patch_addr(gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW);
        pa_pl->patch_addr(8, bf16_wob_addr_[l]);
        pa_pl->patch_addr(9, use_mme_hcmix ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
        pa_pl->patch_addr(10, la.hc_ffn_scale);
        pa_pl->patch_addr(11, la.hc_ffn_base);
        pa_pl->patch_addr(12, la.ffn_norm);
        if (use_hbm_fp8_dense_) {
            pa_pl->patch_addr(13, f8_woa_scale_addr_[l]);
            pa_pl->patch_addr(14, f8_wob_scale_addr_[l]);
        }
        tag_tbo(pa_pl, "post_attn", mi, l);
        pre_chain.push_back(pa_pl);
        flush_list.push_back(pa_pl);

        DirectPlan* pre_ag_pl = pf.moe_pre_ag.get();
        apply_mb_deltas(pre_ag_pl, mb[mi]);
        pre_ag_pl->patch_addr(0, la.gate_w);
        pre_ag_pl->patch_addr(1, la.gate_bias);
        tag_tbo(pre_ag_pl, "moe_pre_ag", mi, l);
        pre_chain.push_back(pre_ag_pl);
        flush_list.push_back(pre_ag_pl);

        rt_.flush_patches_fence63(flush_list);
        uint64_t seq_ag = 0u;
        if (has_tok_kv) {
            rt_.submit_overlap_chain_after_hcl(sp4_overlap_pl, tok_kv.sm3_long_so_idx, tok_kv.target_value,
                                               pre_chain, /*signal_host=*/false, &seq_ag,
                                               /*also_fence63=*/true, /*wait_lane=*/lane, /*out_lane=*/lane);
        } else {
            seq_ag = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true,
                                                 /*also_host=*/false, /*comm_lane=*/lane);
        }
        pre_chain.clear();
        flush_list.clear();

        // Step A6: Launch MoE_AG(ag_send_f8[mi] -> mb[mi].x_glob) on `lane`!
        CommStreamDesc ag_desc{};
        ag_desc.lane = static_cast<uint8_t>(lane);
        ag_desc.dep_sm3_long_so_idx = rt_.hcl_out_long_so(lane);
        ag_desc.dep_target = seq_ag;
        ag_desc.allow_rtr_elision = true;
        ag_tok[mi] = comm_->all_gather_async(mb[mi].ag_send_f8, mb[mi].x_glob,
                                             size_t(T) * 2688u, hcclBfloat16, ag_desc);
    };

    // -------------------------------------------------------------------------
    // Half-B (Phase 3 = MB0/Lane 0/Fence 62, Phase 4 = MB1/Lane 1/Fence 59):
    //   SharedUp[mi] || wait MoE_AG[mi] -> moe_route_pkt_dp + PDMA_RX ->
    //   build_flat_moe_plans(mb[mi].x_glob -> mb[mi].y_moe_glob) ->
    //   sig SM3 LongSO[mi] -> launch MoE_RS(mb[mi].y_moe_glob -> mb[mi].y_moe_sum)
    // -------------------------------------------------------------------------
    auto run_half_b = [&](int l, int mi) {
        drain_stage_d2h();
        const uint32_t lane = uint32_t(mi);
        const int sh_k = layer_dense_hilo(l, kDenseHiloBitSh13, (pf_hilo_mask_ & 32) != 0) ? 1 : 0;
        DirectPlan* sh_up_pl = (use_fp8_shared_expert_ && pf.shared_up_hilo[sh_k][mi])
                                   ? pf.shared_up_hilo[sh_k][mi].get()
                                   : pf.shared_up[mi].get();
        sh_up_pl->patch_addr(0, bf16_sh13_addr_[l]);
        if (use_fp8_shared_expert_) sh_up_pl->patch_addr(1, f8_sh13_scale_addr_[l]);

        DirectPlan* route_dp_pl = pf.moe_route_pkt_dp.get();
        apply_mb_deltas(route_dp_pl, mb[mi]);
        if (ep4_eplb_active_) route_dp_pl->patch_addr(0, eplb_lut_addr(l));

        const bool layer_wht64 = f8_143_pf && layer_uses_wht64(l);
        const bool layer_w2_hilo = f8_143_pf && layer_uses_w2_hilo(l, /*is_prefill=*/true);
        DirectPlan* gather_pl  = pf.moe_gather_flat_dp.get();
        DirectPlan* red_pl     = layer_wht64 ? pf.moe_reduce_flat_dp_wht64.get()     : pf.moe_reduce_flat_dp.get();
        DirectPlan* red_acc_pl = layer_wht64 ? pf.moe_reduce_flat_acc_dp_wht64.get() : pf.moe_reduce_flat_acc_dp.get();
        apply_mb_deltas(gather_pl, mb[mi]);
        apply_mb_deltas(red_pl, mb[mi]);
        apply_mb_deltas(red_acc_pl, mb[mi]);

        tag_tbo(sh_up_pl, "sh_up", mi, l);
        tag_tbo(route_dp_pl, "moe_route", mi, l);
        DirectPlan* b_fl[5] = {sh_up_pl, route_dp_pl, gather_pl, red_pl, red_acc_pl};
        rt_.flush_patches_fence63(b_fl);

        rt_.submit_overlap_then_route_rx(*sh_up_pl, ag_tok[mi].sm3_long_so_idx, ag_tok[mi].target_value,
                                         *route_dp_pl, sc_.moe_route_cnt, rcnt_bytes_dp, /*wait_lane=*/lane);
        rt_.wait_host_credits(1);

        // Build flat MoE schedule from PDMA_RX route counts (same exact logic as run_prefill_chunk!)
        std::memcpy(route_cnt_host, rt_.pdma_rx_data(), rcnt_bytes_dp);
        int32_t exp_cnt[384] = {};
        int all_act[384];
        int n_all_act = 0;
        for (int e = 0; e < e_loc; ++e) {
            int32_t c = 0;
            for (int p = 0; p < 24; ++p) c += route_cnt_host[p * int(rcnt_stride_pf) + e];
            exp_cnt[e] = c;
            if (c > 0) all_act[n_all_act++] = e;
        }

        DirectPlan* moe_plans[12];
        int n_moe_plans = 0;
        DirectDynMmeSet* flat_dset = nullptr;
        uint32_t flat_meta_bytes = 0u;

        if (n_all_act == 0) {
            meta_host[256] = l * e_loc;
            flat_meta_bytes = meta_bytes_pf;
            tag_tbo(red_pl, "moe_reduce", mi, l);
            moe_plans[n_moe_plans++] = red_pl;
        } else {
            std::sort(all_act, all_act + n_all_act, [&](int a, int b) {
                return (exp_cnt[a] != exp_cnt[b]) ? (exp_cnt[a] > exp_cnt[b]) : (a < b);
            });
            const bool is_hbm = (fp8_w13_addr_[l] != 0);
            const uint32_t flat_max_rows_eff = layer_wht64 ? sc_.moe_flat_max_rows_1p : sc_.moe_flat_max_rows;
            const uint32_t flat_y13_rows = sc_.moe_flat_y13_rows;
            const uint32_t kChunk = flat_sram_kchunk_;
            const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
            const uint32_t kTailSob13 = 2u * kChunk - 2u;
            const uint32_t kTailWait13 = kChunk - 2u;
            const uint64_t sb = align4k_u(rt_.sram_base());
            const uint64_t s_w13[2] = {sb, sb + w13_stride};
            const uint64_t s_w2_pair[2] = {sb, sb + 2ull * w2_stride};
            const int l_sram_off = (l - hbm_fp8_layers_) * e_loc;
            const int kHalfHbm = (e_loc + 1) / 2;

            auto padded_m = [&](int c) -> uint32_t {
                uint32_t tot = 0u;
                int rem = c;
                while (rem > 0) {
                    if (has_f8_t512 && rem > 320) { tot += 512u; rem -= 512; }
                    else if (rem > 128)           { tot += 256u; rem -= 256; }
                    else {
                        tot += (rem <= 8) ? 8u : ((rem <= 16) ? 16u : ((rem <= 32) ? 32u : ((rem <= 64) ? 64u : 128u)));
                        rem = 0;
                    }
                }
                return tot;
            };
            auto emit_w13_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, uint32_t y13_off, int cnt, uint64_t w_addr) {
                for (int off_i = 0; off_i < cnt; ) {
                    const int rem = cnt - off_i;
                    int tier = 5, step = 256;
                    if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                    else if (rem <= 8)   { tier = 0; step = 8; }
                    else if (rem <= 16)  { tier = 1; step = 16; }
                    else if (rem <= 32)  { tier = 2; step = 32; }
                    else if (rem <= 64)  { tier = 3; step = 64; }
                    else if (rem <= 128) { tier = 4; step = 128; }
                    dst.push_back({tm13_tab[tier],
                                   sc_.moe_x_exp + uint64_t(row_off + uint32_t(off_i)) * kDim,
                                   w_addr,
                                   sc_.moe_y_w13 + uint64_t(y13_off + uint32_t(off_i)) * (2ull * F_loc) * 2ull,
                                   0});
                    off_i += step;
                }
            };
            auto emit_w2_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
                const uint32_t base_w2 = layer_w2_hilo ? (2u * row_off) : row_off;
                const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
                for (int off_i = 0; off_i < cnt_w2; ) {
                    const int rem = cnt_w2 - off_i;
                    int tier = 5, step = 256;
                    if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                    else if (rem <= 8)   { tier = 0; step = 8; }
                    else if (rem <= 16)  { tier = 1; step = 16; }
                    else if (rem <= 32)  { tier = 2; step = 32; }
                    else if (rem <= 64)  { tier = 3; step = 64; }
                    else if (rem <= 128) { tier = 4; step = 128; }
                    dst.push_back({tm2_tab[tier],
                                   sc_.moe_act_exp + uint64_t(base_w2 + uint32_t(off_i)) * F_loc,
                                   w_addr,
                                   sc_.moe_y_w2 + uint64_t(base_w2 + uint32_t(off_i)) * kDim * 2ull,
                                   0});
                    off_i += step;
                }
            };

            int idx = 0;
            int sub_batch = 0;
            while (idx < n_all_act) {
                int batch_e[384];
                int n_b = 0;
                uint32_t cur_row = 0u, cur_y13 = 0u;
                while (idx < n_all_act) {
                    const int e = all_act[idx];
                    const uint32_t pm = padded_m(exp_cnt[e]);
                    if (!is_hbm && n_b > 0 && (uint32_t(n_b) % kChunk) == 0u) cur_y13 = 0u;
                    const uint32_t y_lim = is_hbm ? std::min(flat_max_rows_eff, flat_y13_rows) : flat_y13_rows;
                    if (pm > flat_max_rows_eff || pm > y_lim) {
                        throw std::runtime_error("dsv41: TBO single expert padded rows exceeds flat MoE scratch limit");
                    }
                    if (n_b > 0 && (cur_row + pm > flat_max_rows_eff || cur_y13 + pm > y_lim)) break;
                    batch_e[n_b++] = e;
                    cur_row += pm;
                    cur_y13 += pm;
                    ++idx;
                }
                const bool is_last_batch = (idx >= n_all_act);
                DirectDynMmeSet* cur_dset = nullptr;
                for (int i = 0; i < 128; ++i) {
                    meta_host[i] = -1;
                    meta_host[128 + i] = -1;
                    meta_host[384 + i] = -1;
                    meta_host[512 + i] = 0;
                    meta_host[640 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                }
                meta_host[256] = l * e_loc;

                DirectPlan* b_plans[12];
                int n_bp = 0;
                tag_tbo(gather_pl, "moe_gather", mi, l);
                b_plans[n_bp++] = gather_pl;

                if (is_hbm) {
                    j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
                    uint32_t r_off = 0u;
                    int na = 0, nb = 0;
                    for (int i = 0; i < n_b; ++i) {
                        const int e = batch_e[i];
                        const int c = exp_cnt[e];
                        const uint32_t pm = padded_m(c);
                        const bool go_b = (n_b >= 2) && ((i & 1) != 0);
                        const int mk = go_b ? (kHalfHbm + nb++) : (na++);
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(r_off);
                        meta_host[mk] = l * e_loc + e;
                        meta_host[128 + mk] = e;
                        emit_w13_jobs(go_b ? j13_b : j13_a, r_off, r_off, c, fp8_w13_addr_[l] + uint64_t(e) * w13_stride);
                        emit_w2_jobs(go_b ? j2_b : j2_a, r_off, c, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                        r_off += pm;
                    }
                    auto* dset = flat_hbm_dyn_set_.get();
                    cur_dset = dset;
                    auto* exec_4s = layer_wht64 ? flat_hbm_exec_4s_wht64_.get() : flat_hbm_exec_4s_.get();
                    auto* exec_2s = layer_wht64 ? flat_hbm_exec_2s_wht64_.get() : flat_hbm_exec_2s_.get();
                    if (cap_ticks) {
                        const std::string tag_suf = "_mb" + std::to_string(mi) + "_L" + std::to_string(l);
                        dset->set_prof_tag("pf_flat_mme" + tag_suf);
                        exec_4s->rebind_tick_slots("pf_flat_exec" + tag_suf);
                        exec_2s->rebind_tick_slots("pf_flat_exec" + tag_suf);
                    }
                    dset->reset();
                    if (nb > 0) {
                        const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                        const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                        const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.chain_sob());
                        exec_4s->set_dyn_wait(0, c13_a);
                        exec_4s->set_dyn_wait(1, c13_b);
                        exec_4s->set_dyn_host_credits(c2_a + c2_b);
                        b_plans[n_bp++] = exec_4s;
                    } else {
                        const uint32_t c13 = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c2  = dset->set_stage(1u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                        exec_2s->set_dyn_wait(0, c13);
                        exec_2s->set_dyn_host_credits(c2);
                        b_plans[n_bp++] = exec_2s;
                    }
                } else {
                    const int n_chunks = (n_b + int(kChunk) - 1) / int(kChunk);
                    uint32_t r_off = 0u, y_off = 0u;
                    for (int i = 0; i < n_b; ++i) {
                        if (i > 0 && (uint32_t(i) % kChunk) == 0u) y_off = 0u;
                        const int e = batch_e[i];
                        const uint32_t pm = padded_m(exp_cnt[e]);
                        meta_host[i] = l_sram_off + e;
                        meta_host[128 + i] = e;
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(y_off);
                        r_off += pm;
                        y_off += pm;
                    }
                    auto* dset = flat_sram_dyn_set_.get();
                    cur_dset = dset;
                    if (cap_ticks) {
                        dset->set_prof_tag("pf_flat_sram_mme_mb" + std::to_string(mi) + "_L" + std::to_string(l));
                    }
                    dset->reset();
                    for (int c = 0; c < n_chunks; ++c) {
                        const uint32_t base = uint32_t(c) * kChunk;
                        const uint32_t n_c = uint32_t(std::min<int>(int(kChunk), n_b - c * int(kChunk)));
                        auto& p13 = *(layer_wht64 ? flat_sram_w13_wht64_[c] : flat_sram_w13_[c]);
                        auto& p2  = *(layer_wht64 ? flat_sram_w2_wht64_[c]  : flat_sram_w2_[c]);
                        const uint32_t w2_deq_wait = layer_wht64 ? 48u : 24u;
                        const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                        p13.set_opt_mask(opt_m13);
                        uint32_t tail13_sigs = 0u;
                        for (uint32_t k = 0; k < n_c; ++k) {
                            const int e = batch_e[base + k];
                            const uint32_t buf = k & 1u;
                            const bool is_tail = (k + 2u >= n_c);
                            tmp_jobs.clear();
                            emit_w13_jobs(tmp_jobs, uint32_t(meta_host[384 + e]), uint32_t(meta_host[512 + e]),
                                          exp_cnt[e], s_w13[buf]);
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + kTailSob13) : (rt_.sob_base() + kChunk + k);
                            const uint32_t sig13 = dset->set_stage(base + k, tmp_jobs,
                                                                   /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(k), sig13);
                        }
                        p13.set_dyn_wait(int(kTailWait13), tail13_sigs);
                        const uint32_t n_pairs = (n_c + 1u) / 2u;
                        p2.set_opt_mask((1ull << n_pairs) - 1ull);
                        uint32_t tail2_sigs = 0u;
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const uint32_t k0 = p * 2u;
                            const int e0 = batch_e[base + k0];
                            const uint32_t buf = p & 1u;
                            const uint64_t sb_pair = s_w2_pair[buf];
                            tmp_jobs.clear();
                            emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e0]), exp_cnt[e0], sb_pair);
                            if (k0 + 1u < n_c) {
                                const int e1 = batch_e[base + k0 + 1u];
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e1]), exp_cnt[e1], sb_pair + w2_stride);
                            }
                            const bool is_tail = (p + 2u >= n_pairs);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + kPairsChunk + p);
                            const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * kPairsChunk + p,
                                                                  tmp_jobs, /*has_wait=*/true, w2_deq_wait, buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                        tag_tbo(&p13, "flat_sram_w13", mi, l);
                        tag_tbo(&p2,  "flat_sram_w2",  mi, l);
                        b_plans[n_bp++] = &p13;
                        b_plans[n_bp++] = &p2;
                    }
                }

                DirectPlan* cur_red = (sub_batch == 0) ? red_pl : red_acc_pl;
                tag_tbo(cur_red, "moe_reduce", mi, l);
                b_plans[n_bp++] = cur_red;
                if (is_last_batch) {
                    flat_dset = cur_dset;
                    flat_meta_bytes = meta_bytes_pf;
                    for (int bi = 0; bi < n_bp; ++bi) moe_plans[n_moe_plans++] = b_plans[bi];
                } else {
                    rt_.submit_dyn_upload_join_gather_chain_sync(
                        cur_dset, meta_host, sc_.moe_meta, meta_bytes_pf, /*gather_credits=*/0u,
                        std::span<DirectPlan* const>(b_plans, size_t(n_bp)));
                }
                ++sub_batch;
            }
        }

        uint64_t seq_rs = 0u;
        if (flat_dset != nullptr || flat_meta_bytes > 0u) {
            seq_rs = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                flat_dset, meta_host, sc_.moe_meta, flat_meta_bytes, /*gather_credits=*/0u,
                std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                /*also_fence63=*/true, /*also_host=*/false, /*comm_lane=*/lane);
        } else {
            seq_rs = rt_.submit_chain_signal_hcl(
                std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                /*also_fence63=*/true, /*also_host=*/false, /*comm_lane=*/lane);
        }

        CommStreamDesc rs_desc{};
        rs_desc.lane = static_cast<uint8_t>(lane);
        rs_desc.dep_sm3_long_so_idx = rt_.hcl_out_long_so(lane);
        rs_desc.dep_target = seq_rs;
        rs_tok[mi] = comm_->reduce_scatter_async(mb[mi].y_moe_glob, mb[mi].y_moe_sum,
                                                 size_t(T) * kDim, moe_ar_dt, hcclSum, rs_desc);
    };

    // 6. Execute 21-layer L0..L20 4-phase half-layer interleaved TBO schedule
    for (int l = 0; l < 21; ++l) {
        const int kv_src = Dsv41KvCache::kv_src_slot(l);
        const int ratio = Dsv41KvCache::compress_ratio(l);
        if (kv_src >= 0) {
            unpacked_kv_owner = -1;
            unpacked_kv_slot = -1;
        }
        run_half_a(l, 0);  // Phase 1: MB0 Half-A (Lane 0, Fence 62, db=0)
        run_half_a(l, 1);  // Phase 2: MB1 Half-A (Lane 1, Fence 59, db=1) || MoE_AG(MB0)
        if (l < 20) {
            run_half_b(l, 0);  // Phase 3: MB0 Half-B (Lane 0, Fence 62, db=0) || MoE_AG(MB1)
            run_half_b(l, 1);  // Phase 4: MB1 Half-B (Lane 1, Fence 59, db=1) || MoE_RS(MB0)
        }
        if (kv_src >= 0 && host_kv_.enabled()) {
            const int ing_start = pos0_m[0] / ratio;
            const int ing_count = ((ratio == 2) ? T : (2 * T)) * cfg_.world_size;
            // At l==20 there is no run_half_b host credit wait; drain Fence 63 first so KV_AG(MB1)
            // completes in HBM before syn_st_ D2H reads the coalesced MB0+MB1 rows.
            if (l == 20) {
                rt_.drain_fence63_sync();
            }
            if (host_kv_.can_ingest_stage_async(rt_, kv_, kv_src, kv_slot, ing_start, ing_count)) {
                pending_stage_d2h_credits += host_kv_.submit_ingest_stage_async(
                    rt_, syn_st_, kv_, kv_src, kv_slot, ing_start, ing_count);
            } else {
                drain_stage_d2h();
                rt_.drain_fence63_sync();
                host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, kv_slot, ing_start, ing_count);
            }
        }
    }

    drain_stage_d2h();
    rt_.drain_fence63_sync();
    comm_->synchronize();
    if (cap_ticks) {
        last_pf_tick_chunk_ms_ = now_ms() - t_cap_ticks_0;
        last_pf_tick_chunk_T_ = pair_len;
        last_pf_tick_chunk_pos0_ = pos0_m[0];
        last_pf_tick_events_ = rt_.collect_device_ticks();
    }
}

Dsv41StepResult Dsv41Engine::run_pf48_chunk(int kv_slot,
                                            const std::vector<int32_t>& token_ids,
                                            int start_pos,
                                            bool copy_logits,
                                            bool compute_logits,
                                            bool seed_dspark,
                                            int max_layers) {
    const int T_valid = int(token_ids.size());
    if (T_valid < 2 || T_valid > 48 || (T_valid & 1) != 0 || (start_pos & 1) != 0) {
        throw std::invalid_argument("dsv41: run_pf48_chunk requires even T_valid in [2..48] and even start_pos");
    }
    prepare_pf48_plans();
    auto& pf = pf48_;
    const int pf_prof = (cfg_.rank == 0) ? env_int_or("G2M_PF_PROFILE", 0) : 0;
    const double t0 = now_ms();
    double pr_prep = 0.0, pr_qkv = 0.0, pr_comp = 0.0, pr_idx = 0.0, pr_att = 0.0;
    double pr_pa_hcl = 0.0, pr_moe_d2h = 0.0, pr_moe_cpu = 0.0, pr_moe_exec = 0.0, pr_seed_head = 0.0;
    constexpr int kT = 48;
    const int e_loc = ep_local_experts();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool ag48 = use_tp4_dense_ && tp4_use_ag(kT);
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();
    max_layers = std::clamp(max_layers, 1, 40);

    // RAII guard: restore sc_.tok_active[0..47] to all 1s on exit so dspark_verify_batch / pf128_ never see stale 0s!
    struct TokActiveRestoreGuard {
        DirectRuntime& rt;
        uint64_t addr;
        ~TokActiveRestoreGuard() {
            int32_t ones[kT];
            for (int i = 0; i < kT; ++i) ones[i] = 1;
            try { rt.pdma_h2d_sync(ones, addr, uint32_t(sizeof(ones))); } catch (...) {}
        }
    } tok_active_guard{rt_, sc_.tok_active};

    if (kv_.paged_idx) {
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_slot, start_pos, start_pos + T_valid)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split during pf48 (slot=" +
                                     std::to_string(kv_slot) + ", tokens=" +
                                     std::to_string(start_pos + T_valid) + ")");
        }
        if (!ensure_idx_mapped(kv_slot, start_pos + T_valid)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted during pf48 (slot=" +
                                     std::to_string(kv_slot) + ", tokens=" +
                                     std::to_string(start_pos + T_valid) + ")");
        }
    }
    set_slot_kv_seq_len(kv_slot, std::max(slot_kv_seq_len(kv_slot), start_pos + T_valid));
    if (kv_.index_mirror) {
        ensure_idx_mirror(kv_slot, start_pos);
    }

    const int chunk_end_pos = start_pos + T_valid;
    const int stage_upg_tokens =
        (cur_prefill_total_hint_ >= chunk_end_pos && cur_prefill_total_hint_ <= kv_.stage_max_seq)
            ? cur_prefill_total_hint_
            : chunk_end_pos;
    if (host_kv_.enabled()) {
        bool local_in_st = (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) && kv_.prefill_stage_active();
        bool local_need_grow = false;
        if (local_in_st) {
            int need_r2 = 0, need_r1 = 0;
            KvGeometry::stage_caps_for_tokens(chunk_end_pos, need_r2, need_r1);
            local_need_grow = (need_r2 > kv_.stage_cmp_cap(0) || need_r1 > kv_.stage_cmp_cap(3));
        }
        if (comm_ && cfg_.world_size > 1) {
            const bool all_in_st = all_ranks_agree_and(local_in_st);
            if (!all_in_st) {
                if (local_in_st) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                }
            } else if (!all_ranks_agree_and(!local_need_grow)) {
                const bool local_grow =
                    local_need_grow
                        ? (host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                       stage_upg_tokens) &&
                           kv_.prefill_stage_active())
                        : true;
                if (!all_ranks_agree_and(local_grow)) {
                    if (kv_.prefill_stage_active()) {
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                    }
                }
            }
        } else if (local_need_grow) {
            (void)host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens);
        }
    }
    bool use_stage = host_kv_.enabled() &&
                     (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) &&
                     kv_.prefill_stage_active();
    bool linear_decode = false;
    if (host_kv_.enabled() && !use_stage && host_kv_.slot_region(kv_slot) == KvHbmRegion::Decode) {
        linear_decode = true;
        for (int s = 0; s < 4; ++s) {
            const int r = (s < 3) ? 2 : 1;
            const int end_rows = (chunk_end_pos + r - 1) / r;
            if (!host_kv_.identity_resident(s, kv_slot) || end_rows > kv_.cmp_hbm_cap(s)) {
                linear_decode = false;
                break;
            }
        }
    }
    if (host_kv_.enabled() && !use_stage && comm_ && cfg_.world_size > 1) {
        linear_decode = all_ranks_agree_and(linear_decode);
    }
    auto is_linear_cmp = [&]() -> bool { return use_stage || linear_decode; };
    auto cmp_reg = [&]() -> KvHbmRegion {
        return use_stage ? KvHbmRegion::PrefillStage : KvHbmRegion::Decode;
    };

    // Engram L1 / L14 lookup for T_valid tokens (async overlapped with embed+L0 and L1..L13; zero-pad rows T_valid..47)
    drain_c1_engram_prelaunch();
    if (!h_engram_l1_ || h_engram_l1_->size() < size_t(kT) * 6144u * 2u) {
        h_engram_l1_ = std::make_unique<HostBuffer>(dev_, size_t(std::max(kT, cfg_.max_prefill_tokens)) * 6144u * 2u);
    }
    if (!h_engram_l14_ || h_engram_l14_->size() < size_t(kT) * 6144u * 2u) {
        h_engram_l14_ = std::make_unique<HostBuffer>(dev_, size_t(std::max(kT, cfg_.max_prefill_tokens)) * 6144u * 2u);
    }
    auto& ch = comp_hist_[size_t(kv_slot)];
    engram_->push_tokens(ch, start_pos, token_ids.data(), T_valid);
    std::vector<int64_t> h_l1, h_l14;
    std::future<void> fut_l1, fut_l14;
    struct EngramFutureGuard {
        std::future<void>& f1;
        std::future<void>& f14;
        ~EngramFutureGuard() {
            if (f1.valid()) f1.wait();
            if (f14.valid()) f14.wait();
        }
    } eng_guard{fut_l1, fut_l14};
    if (max_layers > 1) {
        h_l1.resize(size_t(T_valid) * 24u);
        engram_->compute_hashes(0, ch, start_pos, T_valid, h_l1.data());
        fut_l1 = std::async(std::launch::async, [&, T_valid]() {
            engram_->prefetch_bf16(0, h_l1.data(), T_valid);
            engram_->gather_bf16(0, h_l1.data(), T_valid, h_engram_l1_->as<uint16_t>());
            if (T_valid < kT) {
                std::memset(h_engram_l1_->as<uint16_t>() + size_t(T_valid) * 6144u, 0,
                            size_t(kT - T_valid) * 6144u * sizeof(uint16_t));
            }
        });
    }
    if (max_layers > 14) {
        h_l14.resize(size_t(T_valid) * 24u);
        engram_->compute_hashes(1, ch, start_pos, T_valid, h_l14.data());
    }

    int32_t tok_pad[kT];
    int32_t pos_pad[kT];
    int32_t act_pad[kT];
    const int32_t pos_tail_h = start_pos;
    for (int t = 0; t < kT; ++t) {
        if (t < T_valid) {
            tok_pad[t] = token_ids[size_t(t)];
            pos_pad[t] = start_pos + t;
            act_pad[t] = 1;
        } else {
            tok_pad[t] = 0;
            pos_pad[t] = -6;
            act_pad[t] = 0;
        }
    }
    DirectRuntime::PdmaH2D h2ds[4] = {
        {tok_pad, sc_.tok_ids, uint32_t(sizeof(tok_pad))},
        {pos_pad, sc_.pos_buf, uint32_t(sizeof(pos_pad))},
        {&pos_tail_h, sc_.pos_tail_buf, 4u},
        {act_pad, sc_.tok_active, uint32_t(sizeof(act_pad))},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);
    if (T_valid < kT) {
        // Initialize padded c_idxs rows [T_valid..47] to -1 so >64K streaming SEG_EMPTY skips never leave stale c_idxs!
        static const std::vector<int32_t> kNegOnes(size_t(kT) * kIdxTopK, -1);
        rt_.pdma_h2d_sync(kNegOnes.data(),
                          sc_.c_idxs + uint64_t(T_valid) * kIdxTopK * 4ull,
                          uint32_t(size_t(kT - T_valid) * kIdxTopK * 4u));
    }

    pf.embed->run();
    apply_vl_embed_overwrite(start_pos, T_valid);
    int32_t vl_tok_48[kT] = {};
    for (int t = 0; t < T_valid; ++t) vl_tok_48[t] = token_ids[size_t(t)];
    const bool pf48_use_vl_route = prepare_chunk_vl_mask(vl_tok_48, start_pos, kT, /*global_sp4=*/false, /*dp_need_ag=*/false);
    if (pf48_use_vl_route) ensure_pf48_vl_route_c1();
    if (pf_prof) pr_prep = now_ms() - t0;

    const int n_att_sub = (T_valid + 15) / 16;  // 1, 2, or 3 sub-plans of 16 tokens
    const uint64_t F_loc_48 = uint64_t(moe_inter_dim());
    const uint64_t w13_stride = uint64_t(2u * F_loc_48) * kDim;
    const uint64_t w2_stride  = uint64_t(kDim) * F_loc_48;
    const MmeTemplate* tm13_tab[7] = {&mme_moe13_f8_t8_, &mme_moe13_f8_t16_, &mme_moe13_f8_t32_,
                                      &mme_moe13_f8_t64_, &mme_moe13_f8_t128_, &mme_moe13_f8_t256_, &mme_moe13_f8_t512_};
    const MmeTemplate* tm2_tab[7]  = {&mme_moe2_f8_t8_,  &mme_moe2_f8_t16_,  &mme_moe2_f8_t32_,
                                      &mme_moe2_f8_t64_,  &mme_moe2_f8_t128_,  &mme_moe2_f8_t256_,  &mme_moe2_f8_t512_};
    const uint32_t rcnt_stride_48 = use_tp_moe() ? 384u : 128u;
    const uint32_t meta_bytes_48  = use_tp_moe() ? (2688u * 4u) : (768u * 4u);
    int32_t route_cnt_host[24 * 384];
    int32_t meta_host[2688];
    std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b, tmp_jobs;
    j13_a.reserve(size_t(e_loc)); j13_b.reserve(size_t(e_loc));
    j2_a.reserve(size_t(e_loc));  j2_b.reserve(size_t(e_loc));
    tmp_jobs.reserve(16);

    auto build_pf48_flat_moe = [&](int layer_id, DirectPlan* out_plans[12], int& n_out) {
        n_out = 0;
        const bool is_hbm = (fp8_w13_addr_[layer_id] != 0);
        const bool layer_wht64 = use_moe_fp8_143_ && layer_uses_wht64(layer_id);
        const bool layer_w2_hilo = use_moe_fp8_143_ && layer_uses_w2_hilo(layer_id, /*is_prefill=*/true);
        const uint32_t flat_max_rows = layer_wht64 ? sc_.moe_flat_max_rows_1p : sc_.moe_flat_max_rows;
        const uint32_t flat_y13_rows = sc_.moe_flat_y13_rows;
        DirectPlan* gather_48  = layer_wht64 ? pf.moe_gather_flat_c1_wht64.get()     : pf.moe_gather_flat_c1.get();
        DirectPlan* red_48     = layer_wht64 ? pf.moe_reduce_flat_c1_wht64.get()     : pf.moe_reduce_flat_c1.get();
        DirectPlan* red_acc_48 = layer_wht64 ? pf.moe_reduce_flat_acc_c1_wht64.get() : pf.moe_reduce_flat_acc_c1.get();
        const uint32_t kChunk = flat_sram_kchunk_;
        const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
        const uint32_t kTailSob13 = 2u * kChunk - 2u;
        const uint32_t kTailWait13 = kChunk - 2u;
        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t s_w13[2]      = {sb, sb + (use_tp4_moe_ ? 4ull : 1ull) * w13_stride};
        const uint64_t s_w2_pair[2]  = {sb, sb + (use_tp4_moe_ ? 8ull : 2ull) * w2_stride};

        const double tl_d2h0 = pf_prof ? now_ms() : 0.0;
        rt_.pdma_d2h_sync(sc_.moe_route_cnt, route_cnt_host, 24ull * uint64_t(rcnt_stride_48) * 4ull);
        if (pf_prof) pr_moe_d2h += (now_ms() - tl_d2h0);
        int32_t exp_cnt[384] = {};
        int all_act[384];
        int n_all_act = 0;
        for (int e = 0; e < e_loc; ++e) {
            int32_t c = 0;
            for (int p = 0; p < 24; ++p) c += route_cnt_host[p * int(rcnt_stride_48) + e];
            exp_cnt[e] = c;
            if (c > 0) all_act[n_all_act++] = e;
        }
        if (n_all_act == 0) {
            const int32_t eb = layer_id * e_loc;
            rt_.pdma_h2d_sync(&eb, sc_.moe_meta + 256ull * 4ull, 4u);
            out_plans[n_out++] = red_48;
            return;
        }
        std::sort(all_act, all_act + n_all_act, [&](int a, int b) {
            return (exp_cnt[a] != exp_cnt[b]) ? (exp_cnt[a] > exp_cnt[b]) : (a < b);
        });
        auto padded_m = [&](int c) -> uint32_t {
            if (c <= 8) return 8u;
            if (c <= 16) return 16u;
            if (c <= 32) return 32u;
            return 64u;
        };
        auto emit_w13_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, uint32_t y13_off, int cnt, uint64_t w_addr) {
            const int tier = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : 3));
            dst.push_back({tm13_tab[tier],
                           sc_.moe_x_exp + uint64_t(row_off) * kDim,
                           w_addr,
                           sc_.moe_y_w13 + uint64_t(y13_off) * (2ull * F_loc_48) * 2ull,
                           0});
        };
        auto emit_w2_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
            const uint32_t base_w2 = layer_w2_hilo ? (2u * row_off) : row_off;
            const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
            const int tier = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : 4)));
            dst.push_back({tm2_tab[tier],
                           sc_.moe_act_exp + uint64_t(base_w2) * F_loc_48,
                           w_addr,
                           sc_.moe_y_w2 + uint64_t(base_w2) * kDim * 2ull,
                           0});
        };

        const int l_sram_off = (layer_id - hbm_fp8_layers_) * e_loc;
        const int kHalfHbm = (e_loc + 1) / 2;
        int idx = 0;
        int sub_batch = 0;
        while (idx < n_all_act) {
            int batch_e[384];
            int n_b = 0;
            uint32_t cur_row = 0u, cur_y13 = 0u;
            while (idx < n_all_act) {
                const int e = all_act[idx];
                const uint32_t pm = padded_m(exp_cnt[e]);
                if (!is_hbm && n_b > 0 && (uint32_t(n_b) % kChunk) == 0u) cur_y13 = 0u;
                const uint32_t y_lim = is_hbm ? std::min(flat_max_rows, flat_y13_rows) : flat_y13_rows;
                if (n_b > 0 && (cur_row + pm > flat_max_rows || cur_y13 + pm > y_lim)) break;
                batch_e[n_b++] = e;
                cur_row += pm;
                cur_y13 += pm;
                ++idx;
            }
            const bool is_last_batch = (idx >= n_all_act);
            if (use_tp_moe()) {
                for (int i = 0; i < 384; ++i) {
                    meta_host[384 + i]  = -1;
                    meta_host[768 + i]  = -1;
                    meta_host[1152 + i] = -1;
                    meta_host[1536 + i] = 0;
                    meta_host[1920 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                    meta_host[2304 + i] = 0;
                }
            } else {
                for (int i = 0; i < 128; ++i) {
                    meta_host[i] = -1;
                    meta_host[128 + i] = -1;
                    meta_host[384 + i] = -1;
                    meta_host[512 + i] = 0;
                    meta_host[640 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                }
            }
            meta_host[256] = layer_id * e_loc;

            DirectPlan* b_plans[12];
            int n_bp = 0;
            b_plans[n_bp++] = gather_48;
            if (is_hbm) {
                j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
                uint32_t r_off = 0u;
                int na = 0, nb = 0;
                for (int i = 0; i < n_b; ++i) {
                    const int e = batch_e[i];
                    const int c = exp_cnt[e];
                    const uint32_t pm = padded_m(c);
                    const bool go_b = (n_b >= 2) && ((i & 1) != 0);
                    const int mk = go_b ? (kHalfHbm + nb++) : (na++);
                    if (use_tp_moe()) {
                        meta_host[1152 + e] = int32_t(r_off);
                        meta_host[1536 + e] = int32_t(r_off);
                        meta_host[2304 + e] = int32_t(pm);
                        meta_host[384 + mk] = layer_id * e_loc + e;
                        meta_host[768 + mk] = e;
                    } else {
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(r_off);
                        meta_host[mk] = layer_id * e_loc + e;
                        meta_host[128 + mk] = e;
                    }
                    emit_w13_jobs(go_b ? j13_b : j13_a, r_off, r_off, c, fp8_w13_addr_[layer_id] + uint64_t(e) * w13_stride);
                    emit_w2_jobs(go_b ? j2_b : j2_a, r_off, c, fp8_w2_addr_[layer_id] + uint64_t(e) * w2_stride);
                    r_off += pm;
                }
                rt_.pdma_h2d_sync(meta_host, sc_.moe_meta, meta_bytes_48);
                auto* dset = flat_hbm_dyn_set_.get();
                dset->reset();
                auto* exec_4s = layer_wht64 ? flat_hbm_exec_4s_wht64_.get() : flat_hbm_exec_4s_.get();
                auto* exec_2s = layer_wht64 ? flat_hbm_exec_2s_wht64_.get() : flat_hbm_exec_2s_.get();
                if (nb > 0) {
                    const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                    const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                    const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.chain_sob());
                    dset->upload();
                    exec_4s->set_dyn_wait(0, c13_a);
                    exec_4s->set_dyn_wait(1, c13_b);
                    exec_4s->set_dyn_host_credits(c2_a + c2_b);
                    b_plans[n_bp++] = exec_4s;
                } else {
                    const uint32_t c13 = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = dset->set_stage(1u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                    dset->upload();
                    exec_2s->set_dyn_wait(0, c13);
                    exec_2s->set_dyn_host_credits(c2);
                    b_plans[n_bp++] = exec_2s;
                }
            } else {
                const int n_chunks = (n_b + int(kChunk) - 1) / int(kChunk);
                uint32_t r_off = 0u, y_off = 0u;
                for (int i = 0; i < n_b; ++i) {
                    if (i > 0 && (uint32_t(i) % kChunk) == 0u) y_off = 0u;
                    const int e = batch_e[i];
                    const uint32_t pm = padded_m(exp_cnt[e]);
                    if (use_tp_moe()) {
                        meta_host[384 + i]  = l_sram_off + e;
                        meta_host[768 + i]  = e;
                        meta_host[1152 + e] = int32_t(r_off);
                        meta_host[1536 + e] = int32_t(y_off);
                        meta_host[2304 + e] = int32_t(pm);
                    } else {
                        meta_host[i] = l_sram_off + e;
                        meta_host[128 + i] = e;
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(y_off);
                    }
                    r_off += pm;
                    y_off += pm;
                }
                rt_.pdma_h2d_sync(meta_host, sc_.moe_meta, meta_bytes_48);
                auto* dset = flat_sram_dyn_set_.get();
                dset->reset();
                for (int c = 0; c < n_chunks; ++c) {
                    const uint32_t base = uint32_t(c) * kChunk;
                    const uint32_t n_c = uint32_t(std::min<int>(int(kChunk), n_b - c * int(kChunk)));
                    auto& p13 = *(layer_wht64 ? flat_sram_w13_wht64_[c] : flat_sram_w13_[c]);
                    auto& p2  = *(layer_wht64 ? flat_sram_w2_wht64_[c]  : flat_sram_w2_[c]);
                    const uint32_t w2_deq_wait_48 = layer_wht64 ? (use_tp4_moe_ ? 192u : 48u) : 24u;
                    if (use_tp4_moe_) {
                        const uint32_t n_b13 = (n_c + 3u) / 4u;
                        p13.set_opt_mask((1ull << n_b13) - 1ull);
                        uint32_t tail13_sigs = 0u;
                        for (uint32_t b = 0; b < n_b13; ++b) {
                            const uint32_t buf = b & 1u;
                            const bool is_tail = (b + 2u >= n_b13);
                            tmp_jobs.clear();
                            for (uint32_t s = 0; s < 4u; ++s) {
                                const uint32_t k = b * 4u + s;
                                if (k >= n_c) break;
                                const int e = batch_e[base + k];
                                emit_w13_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), uint32_t(meta_host[1536 + e]),
                                              exp_cnt[e], s_w13[buf] + uint64_t(s) * w13_stride);
                            }
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + 46u) : (rt_.sob_base() + 24u + b);
                            const uint32_t sig13 = dset->set_stage(uint32_t(c) * 24u + b, tmp_jobs, true, 24u, buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(b), sig13);
                        }
                        p13.set_dyn_wait(22, tail13_sigs);
                        const uint32_t n_b2 = (n_c + 7u) / 8u;
                        p2.set_opt_mask((1ull << n_b2) - 1ull);
                        uint32_t tail2_sigs = 0u;
                        for (uint32_t p = 0; p < n_b2; ++p) {
                            const uint32_t buf = p & 1u;
                            const uint64_t sb2 = s_w2_pair[buf];
                            tmp_jobs.clear();
                            for (uint32_t s = 0; s < 8u; ++s) {
                                const uint32_t k = p * 8u + s;
                                if (k >= n_c) break;
                                const int e = batch_e[base + k];
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), exp_cnt[e],
                                             sb2 + uint64_t(s) * w2_stride);
                            }
                            const bool is_tail = (p + 2u >= n_b2);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 12u + p);
                            const uint32_t sig2 = dset->set_stage(96u + uint32_t(c) * 12u + p, tmp_jobs, true, w2_deq_wait_48, buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    } else {
                        const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                        p13.set_opt_mask(opt_m13);
                        uint32_t tail13_sigs = 0u;
                        for (uint32_t k = 0; k < n_c; ++k) {
                            const int e = batch_e[base + k];
                            const uint32_t buf = k & 1u;
                            const bool is_tail = (k + 2u >= n_c);
                            tmp_jobs.clear();
                            emit_w13_jobs(tmp_jobs, uint32_t(meta_host[384 + e]), uint32_t(meta_host[512 + e]),
                                          exp_cnt[e], s_w13[buf]);
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + kTailSob13) : (rt_.sob_base() + kChunk + k);
                            const uint32_t sig13 = dset->set_stage(base + k, tmp_jobs, true, 24u, buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(k), sig13);
                        }
                        p13.set_dyn_wait(int(kTailWait13), tail13_sigs);
                        const uint32_t n_pairs = (n_c + 1u) / 2u;
                        p2.set_opt_mask((1ull << n_pairs) - 1ull);
                        uint32_t tail2_sigs = 0u;
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const uint32_t k0 = p * 2u;
                            const int e0 = batch_e[base + k0];
                            const uint32_t buf = p & 1u;
                            const uint64_t sb_pair = s_w2_pair[buf];
                            tmp_jobs.clear();
                            emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e0]), exp_cnt[e0], sb_pair);
                            if (k0 + 1u < n_c) {
                                const int e1 = batch_e[base + k0 + 1u];
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e1]), exp_cnt[e1], sb_pair + w2_stride);
                            }
                            const bool is_tail = (p + 2u >= n_pairs);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + kPairsChunk + p);
                            const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * kPairsChunk + p,
                                                                  tmp_jobs, true, w2_deq_wait_48, buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    }
                    b_plans[n_bp++] = &p13;
                    b_plans[n_bp++] = &p2;
                }
                dset->upload();
            }
            b_plans[n_bp++] = (sub_batch == 0) ? red_48 : red_acc_48;
            if (is_last_batch) {
                for (int bi = 0; bi < n_bp; ++bi) out_plans[n_out++] = b_plans[bi];
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(b_plans, size_t(n_bp)));
            }
            ++sub_batch;
        }
    };

    std::vector<DirectPlan*> pre_chain;
    std::vector<DirectPlan*> flush_list;
    pre_chain.reserve(8);
    flush_list.reserve(8);
    auto flush_and_run_pre = [&]() {
        if (!flush_list.empty()) {
            rt_.flush_patches(flush_list);
            flush_list.clear();
        }
        if (!pre_chain.empty()) {
            rt_.run_chain(pre_chain);
            pre_chain.clear();
        }
    };
    const uint32_t trace_step_pf48 = kv_trace_.enabled() ? kv_trace_.next_step_id() : 0u;
    bool host_kv_subbatch = false;

    struct Pf48IdxJob {
        int t_base;
        uint32_t k_base;
    };
    std::vector<Pf48IdxJob> pf48_idx_jobs;
    pf48_idx_jobs.reserve(64);
    auto push_pf48_mme_idx_jobs = [&](int kv_owner_j, int ratio_j, uint32_t flags_j) {
        const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
        auto& pl = *pf.idx_mme_8192[0];
        for (size_t off = 0; off < pf48_idx_jobs.size(); off += 8u) {
            const int n_tiles = int(std::min<size_t>(8u, pf48_idx_jobs.size() - off));
            uint64_t mask = (1ull << n_tiles) - 1ull;
            const int lim = std::min(n_tiles, 6);
            for (int ti = 0; ti < lim; ++ti) {
                if (ti + 2 < n_tiles) mask |= (1ull << (8 + ti));
                else                  mask |= (1ull << (16 + ti));
            }
            pl.set_opt_mask(mask);
            if (kv_.paged_idx) {
                pl.patch_addr(8, kv_.idx_pool.pt_dev_addr(kv_owner_j));
            }
            pl.patch_srf(16, (16u << 8) | uint32_t(ratio_j));
            pl.patch_srf(17, uint32_t(ratio_j));
            pl.patch_srf(18, flags_j);
            for (int ti = 0; ti < n_tiles; ++ti) {
                const auto& jb = pf48_idx_jobs[off + size_t(ti)];
                pl.patch_addr(ti, sc_.iq + uint64_t(jb.t_base) * iq_tok_bytes);
                if (!kv_.paged_idx) {
                    pl.patch_addr(10 + ti, kv_.idx_addr(kv_owner_j, kv_slot));
                    pl.patch_addr(20 + ti, kv_.idx_sc_addr(kv_owner_j, kv_slot));
                }
                pl.patch_srf(ti, jb.k_base);
                pl.patch_srf(8 + ti, (uint32_t(kv_slot & 0xffff) << 16) | uint32_t(jb.t_base & 0xffff));
            }
            pre_chain.push_back(&pl);
            flush_list.push_back(&pl);
            if (off + size_t(n_tiles) < pf48_idx_jobs.size()) flush_and_run_pre();
        }
    };
    auto topk16_plan = [&](int ratio_j, int p_idx) -> DirectPlan* {
        const int ri = (ratio_j == 2) ? 0 : 1;
        if (p_idx == 0) return pf.idx_topk[ri].get();
        if (p_idx == 1) return pf.idx_mme_1024[ri].get();
        return pf.idx_mme_2048[ri].get();
    };
    auto att_sub_plan = [&](int ratio_j, int p_idx) -> DirectPlan* {
        if (ratio_j == 0) return pf.att_win[p_idx].get();
        if (ratio_j == 2) return pf.att_sh768_r2[p_idx].get();
        return (p_idx < 2) ? pf.att_sh768_r1[p_idx].get() : pf.att_sp640_r1.get();
    };

    for (int l = 0; l < max_layers; ++l) {
        if (l == 1) {
            const double te0 = pf_prof ? now_ms() : 0.0;
            if (fut_l1.valid()) fut_l1.get();
            rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(size_t(kT) * 6144u * 2u));
            if (pf_prof) pr_prep += (now_ms() - te0);
            if (max_layers > 14) {
                fut_l14 = std::async(std::launch::async, [&, T_valid]() {
                    engram_->prefetch_bf16(1, h_l14.data(), T_valid);
                    engram_->gather_bf16(1, h_l14.data(), T_valid, h_engram_l14_->as<uint16_t>());
                    if (T_valid < kT) {
                        std::memset(h_engram_l14_->as<uint16_t>() + size_t(T_valid) * 6144u, 0,
                                    size_t(kT - T_valid) * 6144u * sizeof(uint16_t));
                    }
                });
            }
        } else if (l == 14) {
            const double te0 = pf_prof ? now_ms() : 0.0;
            if (fut_l14.valid()) fut_l14.get();
            rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(size_t(kT) * 6144u * 2u));
            if (pf_prof) pr_prep += (now_ms() - te0);
        }

        const auto& la = laddr_[l];
        const int db = l & 1;
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_src = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const bool is_idx_src = Dsv41KvCache::is_index_source(l);

        pre_chain.clear();
        flush_list.clear();

        if (dspark_enabled_ && seed_dspark && l >= 37 && l <= 39) {
            pf.hmean->patch_srf(0, uint32_t(l - 37));
            pre_chain.push_back(pf.hmean.get());
            flush_list.push_back(pf.hmean.get());
        }
        if (l == 1 || l == 14) {
            const int eng_i = (l == 1) ? 0 : 1;
            pf.engram->patch_addr(0, (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14);
            pf.engram->patch_addr(1, bf16_engwkv_addr_[eng_i]);
            pf.engram->patch_addr(2, la.engram_qk_w);
            pre_chain.push_back(pf.engram.get());
            flush_list.push_back(pf.engram.get());
        }

        // QKV
        {
            const double ts0 = (pf_prof >= 2) ? now_ms() : 0.0;
            auto& q = *pf.qkv;
            q.patch_addr(0, bf16_hc_attn_fn_[l]);
            q.patch_addr(1, la.hc_attn_scale);
            q.patch_addr(2, la.hc_attn_base);
            q.patch_addr(3, la.attn_norm);
            q.patch_addr(4, bf16_wqa_addr_[l]);
            q.patch_addr(5, bf16_wkv_addr_[l]);
            q.patch_addr(6, la.q_norm);
            q.patch_addr(7, la.kv_norm);
            q.patch_addr(8, bf16_wqb_addr_[l]);
            q.patch_addr(9, (ratio > 0) ? cos_cmp : cos_win);
            q.patch_addr(10, (ratio > 0) ? sin_cmp : sin_win);
            q.patch_addr(11, kv_.win_addr(l, kv_slot));
            pre_chain.push_back(&q);
            flush_list.push_back(&q);
            if (pf_prof >= 2) { flush_and_run_pre(); pr_qkv += (now_ms() - ts0); }
        }

        // Compressor (writes ONLY valid rows [start_pos/ratio .. (start_pos+T_valid)/ratio - 1]; NEVER touches comp_kv_state!)
        if (kv_src >= 0) {
            const double ts0 = (pf_prof >= 2) ? now_ms() : 0.0;
            const KvHbmRegion cur_reg = cmp_reg();
            const uint32_t mod_cap = (kv_.host_offload && !use_stage) ? uint32_t(kv_.cmp_hbm_cap(kv_src)) : 0u;
            if (ratio == 2) {
                auto& cp = *pf.comp_r2;
                cp.patch_addr(0, la.comp_wkv);
                cp.patch_addr(1, la.comp_wgate);
                cp.patch_addr(2, kv_.comp_kv_addr(kv_src, kv_slot));
                cp.patch_addr(3, kv_.comp_sc_addr(kv_src, kv_slot));
                cp.patch_addr(4, la.comp_norm);
                cp.patch_addr(5, la.idx_wk);
                cp.patch_addr(6, la.idx_k_norm);
                if (kv_.paged_idx) {
                    cp.patch_addr(7, kv_.idx_pool.pt_dev_addr(kv_src));
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(7, kv_.idx_addr(kv_src, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(10, kv_.idx_sc_addr(kv_src, kv_slot));
                }
                cp.patch_addr(8, kv_.region_cmp_addr(cur_reg, kv_src, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(9, kv_.region_cmp_sc_addr(cur_reg, kv_src, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            } else {
                auto& cp = *pf.comp_r1;
                if (kv_.paged_idx) {
                    cp.patch_srf(1, slot_fold_const(kv_slot));
                } else {
                    cp.patch_addr(0, kv_.idx_addr(3, kv_slot));
                    if (kv_.compact_idx) cp.patch_addr(3, kv_.idx_sc_addr(3, kv_slot));
                }
                cp.patch_addr(1, kv_.region_cmp_addr(cur_reg, 3, kv_slot));
                if (kv_.compact_cmp) {
                    cp.patch_addr(2, kv_.region_cmp_sc_addr(cur_reg, 3, kv_slot));
                    cp.patch_srf(0, mod_cap);
                }
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            }
            // P0-8: Invalidate Route 1C sidecar pages overwritten by pf48 comp_r2/comp_r1.
            if (kv_.paged_idx && T_valid > 0) {
                r1c_invalidate_slot_pages(kv_src, kv_slot, start_pos / ratio,
                                          (start_pos + T_valid + ratio - 1) / ratio);
            }

            if (host_kv_.enabled() || (kv_.index_mirror && !kv_.stream_idx_mirror)) {
                flush_and_run_pre();
                const int c_beg = start_pos / ratio;
                const int c_cnt = ((start_pos + T_valid) / ratio) - c_beg;
                if (host_kv_.enabled() && c_cnt > 0) {
                    host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, kv_slot, c_beg, c_cnt);
                }
                if (kv_.index_mirror && !kv_.stream_idx_mirror && c_cnt > 0) {
                    sync_idx_mirror_range(kv_src, kv_slot, c_beg, c_cnt);
                }
            }
            if (pf_prof >= 2) { flush_and_run_pre(); pr_comp += (now_ms() - ts0); }
        }

        // Indexer (is_prefill=0, pos_buf[48]: padded rows skipped; supports BOTH <=64K and >64K 64K-seg streaming!)
        if (ratio > 0 && is_idx_src) {
            const double ts0 = (pf_prof >= 2) ? now_ms() : 0.0;
            const int clen_max = (ratio == 2) ? ((start_pos + T_valid) >> 1) : (start_pos + T_valid);
            const uint32_t base_cm = (ratio == 1) ? ((l == 20) ? 1u : 2u) : 0u;
            const bool do_stream = (base_cm != 2u) &&
                                   ((clen_max > 65536) || (sc_.idx_stream_cap && clen_max > int(sc_.idx_scores_stride)));
            pf.idx_prep->patch_addr(0, bf16_idxqb_addr_[l]);
            pf.idx_prep->patch_addr(1, la.idx_wproj);
            pre_chain.push_back(pf.idx_prep.get());
            flush_list.push_back(pf.idx_prep.get());

            if (pf.idx_mme_8192[0]) {
                const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                if (clen_max <= kIdxTopK) {
                    // clen <= 512: Top-K phase 1 directly emits [0..clen-1, -1..] with zero scoring!
                    for (int p = 0; p < n_att_sub; ++p) {
                        DirectPlan* tk = topk16_plan(ratio, p);
                        tk->patch_srf(0, base_cm);
                        pre_chain.push_back(tk);
                        flush_list.push_back(tk);
                    }
                } else if (base_cm == 2u) {
                    // L24..36: unpruned tokens (clen <= 16384) via idx_mme_8192[0], pruned (>16384) via cand_mme_t8!
                    const int clen_lo = start_pos + 1;
                    const int clen_hi = start_pos + T_valid;
                    if (clen_lo <= 16384) {
                        pf48_idx_jobs.clear();
                        for (int p = 0; p < n_att_sub; ++p) {
                            const int t0_w = p * 16;
                            if (start_pos + t0_w + 1 > 16384) break;
                            const int t1_w = std::min(T_valid, t0_w + 16);
                            const int w_clen = std::min(16384, start_pos + t1_w);
                            for (uint32_t kb = 0u; kb < uint32_t(w_clen); kb += 8192u) {
                                pf48_idx_jobs.push_back({t0_w, kb});
                            }
                        }
                        if (!pf48_idx_jobs.empty()) {
                            push_pf48_mme_idx_jobs(kv_owner, ratio, 0u);
                        }
                    }
                    if (clen_hi > 16384) {
                        auto& cm8 = *pf.idx_mme_4096[0];
                        int n_cm_groups = 0;
                        int cm_offs[6];
                        for (int t_off = 0; t_off < T_valid; t_off += 8) {
                            const int t_end = std::min(T_valid, t_off + 8);
                            if (start_pos + t_end > 16384) cm_offs[n_cm_groups++] = t_off;
                        }
                        for (int gi = 0; gi < n_cm_groups; ++gi) {
                            const int t_off = cm_offs[gi];
                            cm8.patch_srf(0, uint32_t(t_off) << 8);
                            cm8.patch_srf(1, slot_fold_const(kv_slot));
                            for (int k = 0; k < 8; ++k) {
                                cm8.patch_addr(k, sc_.iq + uint64_t(t_off + k) * iq_tok_bytes);
                            }
                            pre_chain.push_back(&cm8);
                            flush_list.push_back(&cm8);
                            if (gi + 1 < n_cm_groups) flush_and_run_pre();
                        }
                    }
                    for (int p = 0; p < n_att_sub; ++p) {
                        DirectPlan* tk = topk16_plan(ratio, p);
                        tk->patch_srf(0, base_cm);
                        pre_chain.push_back(tk);
                        flush_list.push_back(tk);
                    }
                } else if (do_stream) {
                    const uint32_t n_segs = (uint32_t(clen_max) + 65535u) >> 16;
                    for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                        const uint32_t seg_lo = seg << 16;
                        const uint32_t seg_hi = std::min<uint32_t>(uint32_t(clen_max), seg_lo + 65536u);
                        pf48_idx_jobs.clear();
                        for (int p = 0; p < n_att_sub; ++p) {
                            const int t0_w = p * 16;
                            const int t1_w = std::min(T_valid, t0_w + 16);
                            const uint32_t w_clen = uint32_t((ratio == 2) ? ((start_pos + t1_w) >> 1) : (start_pos + t1_w));
                            const uint32_t w_hi = std::min(w_clen, seg_hi);
                            for (uint32_t kb = seg_lo; kb < w_hi; kb += 8192u) {
                                pf48_idx_jobs.push_back({t0_w, kb});
                            }
                        }
                        if (!pf48_idx_jobs.empty()) {
                            push_pf48_mme_idx_jobs(kv_owner, ratio, 0x100u);
                        }
                        const uint32_t tk_cm = base_cm | 0x200u | (seg << 16) | ((seg + 1u == n_segs) ? 0x400u : 0u);
                        for (int p = 0; p < n_att_sub; ++p) {
                            DirectPlan* tk = topk16_plan(ratio, p);
                            tk->patch_srf(0, tk_cm);
                            pre_chain.push_back(tk);
                            flush_list.push_back(tk);
                        }
                        if (seg + 1u < n_segs) flush_and_run_pre();
                    }
                } else {
                    pf48_idx_jobs.clear();
                    for (int p = 0; p < n_att_sub; ++p) {
                        const int t0_w = p * 16;
                        const int t1_w = std::min(T_valid, t0_w + 16);
                        const uint32_t w_clen = uint32_t((ratio == 2) ? ((start_pos + t1_w) >> 1) : (start_pos + t1_w));
                        if (w_clen <= uint32_t(kIdxTopK)) continue;
                        for (uint32_t kb = 0u; kb < w_clen; kb += 8192u) {
                            pf48_idx_jobs.push_back({t0_w, kb});
                        }
                    }
                    if (!pf48_idx_jobs.empty()) {
                        push_pf48_mme_idx_jobs(kv_owner, ratio, 0u);
                    }
                    for (int p = 0; p < n_att_sub; ++p) {
                        DirectPlan* tk = topk16_plan(ratio, p);
                        tk->patch_srf(0, base_cm);
                        pre_chain.push_back(tk);
                        flush_list.push_back(tk);
                    }
                }
            } else {
                DirectPlan* idx_pl = (ratio == 2) ? pf.idx_score_r2.get() : pf.idx_score_r1.get();
                if (kv_.paged_idx) {
                    idx_pl->patch_addr(0, kv_.idx_pool.pt_dev_addr(kv_owner));
                    idx_pl->patch_srf(2, slot_fold_const(kv_slot));
                } else {
                    idx_pl->patch_addr(0, kv_.idx_addr(kv_owner, kv_slot));
                    if (kv_.compact_idx) idx_pl->patch_addr(1, kv_.idx_sc_addr(kv_owner, kv_slot));
                }
                if (do_stream) {
                    const uint32_t n_segs = (uint32_t(clen_max) + 65535u) >> 16;
                    for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                        const uint32_t sc_cm = 0x40000000u | base_cm | (seg << 16);
                        const uint32_t tk_cm = base_cm | 0x200u | (seg << 16) | ((seg + 1u == n_segs) ? 0x400u : 0u);
                        idx_pl->patch_srf(0, sc_cm);
                        idx_pl->patch_srf(1, tk_cm);
                        pre_chain.push_back(idx_pl);
                        flush_list.push_back(idx_pl);
                        if (seg + 1u < n_segs) flush_and_run_pre();
                    }
                } else {
                    idx_pl->patch_srf(0, base_cm);
                    idx_pl->patch_srf(1, base_cm);
                    pre_chain.push_back(idx_pl);
                    flush_list.push_back(idx_pl);
                }
            }

            // Host-KV Offload c_idxs remap (ONLY valid rows 0..T_valid-1!)
            if (host_kv_.enabled() && !is_linear_cmp()) {
                flush_and_run_pre();
                host_kv_subbatch = false;
                int slot_arr[kT];
                for (int ti = 0; ti < T_valid; ++ti) slot_arr[ti] = kv_slot;
                const bool remap_ok = host_kv_.try_sync_and_remap_c_idxs(
                    rt_, syn_st_, kv_, kv_owner, slot_arr, T_valid, sc_.c_idxs, l);
                if (kv_trace_.kv_file_open()) {
                    int32_t pos_arr[kT];
                    for (int ti = 0; ti < T_valid; ++ti) pos_arr[ti] = start_pos + ti;
                    trace_emit_c_idxs(trace_step_pf48, kKvTracePhasePrefill, l, kv_owner, ratio,
                                      slot_arr, pos_arr, T_valid, /*from_host_kv_cache=*/true, false);
                }
                if (comm_ && cfg_.world_size > 1) {
                    if (!all_ranks_agree_and(remap_ok)) {
                        const bool local_upg =
                            kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                        stage_upg_tokens) &&
                            kv_.prefill_stage_active();
                        if (all_ranks_agree_and(local_upg)) {
                            if (remap_ok && host_kv_.has_cached_logical_cidxs(T_valid)) {
                                host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T_valid);
                            }
                            host_kv_.record_stage_upgrade();
                            use_stage = true;
                            host_kv_subbatch = false;
                        } else {
                            if (local_upg && kv_.prefill_stage_active()) {
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                            }
                            if (!remap_ok) host_kv_subbatch = true;
                        }
                    }
                } else if (!remap_ok) {
                    if (kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens) &&
                        kv_.prefill_stage_active()) {
                        host_kv_.record_stage_upgrade();
                        use_stage = true;
                        host_kv_subbatch = false;
                    } else {
                        host_kv_subbatch = true;
                    }
                }
            } else {
                host_kv_subbatch = false;
            }
            if (pf_prof >= 2) { flush_and_run_pre(); pr_idx += (now_ms() - ts0); }
        }

        // Attention: chain pre-offset 16-token subplans p=0..n_att_sub-1 (ZERO cross-wave host syncs!)
        {
            const double ts0 = (pf_prof >= 2) ? now_ms() : 0.0;
            for (int p = 0; p < n_att_sub; ++p) {
                DirectPlan* att_pl = att_sub_plan(ratio, p);
                if (ratio > 0 && host_kv_subbatch && host_kv_.enabled() && !use_stage) {
                    flush_and_run_pre();
                    const int sub_len = std::min(16, T_valid - p * 16);
                    const bool sub_ok = host_kv_.try_remap_cached_subrange(
                        rt_, syn_st_, kv_, kv_owner, kv_slot, p * 16, sub_len, sc_.c_idxs, l, false);
                    if (!sub_ok) {
                        const bool allow_local_upg = !comm_ || cfg_.world_size <= 1;
                        if (allow_local_upg && kv_.has_prefill_stage() && stage_upg_tokens <= kv_.stage_max_seq &&
                            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, stage_upg_tokens) &&
                            kv_.prefill_stage_active()) {
                            host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T_valid);
                            host_kv_.record_stage_upgrade();
                            use_stage = true;
                            host_kv_subbatch = false;
                        } else {
                            host_kv_.try_remap_cached_subrange(
                                rt_, syn_st_, kv_, kv_owner, kv_slot, p * 16, sub_len, sc_.c_idxs, l, true);
                        }
                    }
                }
                att_pl->patch_addr(0, kv_.win_addr(l, kv_slot));
                if (ratio == 0) {
                    att_pl->patch_addr(1, la.attn_sink);
                } else {
                    const KvHbmRegion cur_reg = cmp_reg();
                    att_pl->patch_addr(1, kv_.region_cmp_addr(cur_reg, kv_owner, kv_slot));
                    att_pl->patch_addr(2, la.attn_sink);
                    if (kv_.compact_cmp) att_pl->patch_addr(3, kv_.region_cmp_sc_addr(cur_reg, kv_owner, kv_slot));
                }
                pre_chain.push_back(att_pl);
                flush_list.push_back(att_pl);
                if (ratio > 0 && host_kv_subbatch && host_kv_.enabled() && !use_stage && p + 1 < n_att_sub) {
                    flush_and_run_pre();
                }
            }
            if (pf_prof >= 2) { flush_and_run_pre(); pr_att += (now_ms() - ts0); }
        }

        // Post-Attn (wo_a + wo_b) -> TP4 AG/AR -> post_attn_b -> moe_route_c1
        {
            const double ts0 = pf_prof ? now_ms() : 0.0;
            auto& pa = *pf.post_attn;
            constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * 2ull;
            for (int gr = 0; gr < tp4_woa_grps(); ++gr) {
                pa.patch_addr(gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW);
            }
            pa.patch_addr(8, bf16_wob_addr_[l]);
            pre_chain.push_back(&pa);
            flush_list.push_back(&pa);

            auto& pab = *pf.post_attn_b;
            pab.patch_addr(0, bf16_hc_ffn_fn_[l]);
            pab.patch_addr(1, la.hc_ffn_scale);
            pab.patch_addr(2, la.hc_ffn_base);
            pab.patch_addr(3, la.ffn_norm);
            flush_list.push_back(&pab);

            auto& rt_pl = pf48_use_vl_route ? *pf.moe_route_c1_vl : *pf.moe_route_c1;
            rt_pl.patch_addr(0, la.gate_w);
            rt_pl.patch_addr(1, la.gate_bias);
            if (pf48_use_vl_route) {
                rt_pl.patch_addr(2, bias_vl_addr(l));
                if (ep4_eplb_active_) rt_pl.patch_addr(3, eplb_lut_addr(l));
            } else if (ep4_eplb_active_) {
                rt_pl.patch_addr(2, eplb_lut_addr(l));
            }
            flush_list.push_back(&rt_pl);

            pf.shared[db]->patch_addr(0, bf16_sh13_addr_[l]);
            pf.shared[db]->patch_addr(1, bf16_sh2_addr_[l]);
            flush_list.push_back(pf.shared[db].get());
            rt_.flush_patches(flush_list);
            flush_list.clear();

            if (use_t2) {
                const uint64_t seq_att = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (ag48) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kT) * kDim, hcclBfloat16);
                else      comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kT) * kDim, hcclBfloat16, hcclSum);
                const auto ev_att = comm_->record_long_so();
                DirectPlan* pab_rt[2] = {&pab, &rt_pl};
                rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                   pab_rt, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
                rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(pre_chain);
                if (comm_) {
                    if (ag48) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kT) * kDim, hcclBfloat16);
                    else      comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kT) * kDim, hcclBfloat16, hcclSum);
                    comm_->synchronize();
                }
                pab.run();
                rt_pl.run();
            }
            pre_chain.clear();
            if (pf_prof) pr_pa_hcl += (now_ms() - ts0);
        }

        // Routed Flat SRAM MoE (ONLY active tokens 0..T_valid-1!) + Shared Expert + TP4 AG/AR + post_moe
        {
            const double tm0 = pf_prof ? now_ms() : 0.0;
            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            build_pf48_flat_moe(l, moe_plans, n_moe_plans);
            const double tm1 = pf_prof ? now_ms() : 0.0;
            if (pf_prof) pr_moe_cpu += (tm1 - tm0);
            if (!is_dp2_tp4() || dp_rank_ == 0) {
                moe_plans[n_moe_plans++] = pf.shared[db].get();
                moe_plans[n_moe_plans++] = pf.add_sh_to_moe[db].get();
            }
            const bool is_last = (l == max_layers - 1);
            if (use_t2) {
                const uint64_t seq = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                    /*also_fence63=*/false, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                HclSyncInfo hcl_ev{};
                if (ag48) {
                    // Pre-union sc_.y_moe_ag; separated every layer by attn_out AG/AR on comm_ (line 5258).
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok =
                        comm_->all_gather_async(sc_.y_moe_part, sc_.y_moe_ag, size_t(kT) * kDim, hcclBfloat16, ag_desc);
                    hcl_ev = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kT) * kDim, hcclBfloat16, hcclSum);
                    hcl_ev = comm_->record_long_so();
                }
                const bool sync_this = is_last || (pf_prof >= 2);
                rt_.submit_plan_after_hcl(uint32_t(hcl_ev.long_so_index), hcl_ev.target_value,
                                          *pf.post_moe, /*signal_host=*/sync_this, nullptr, /*also_fence63=*/!sync_this);
                if (sync_this) rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                if (comm_) {
                    if (ag48) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kT) * kDim, hcclBfloat16);
                    else      comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kT) * kDim, hcclBfloat16, hcclSum);
                    comm_->synchronize();
                }
                pf.post_moe->run();
            }
            if (pf_prof) pr_moe_exec += (now_ms() - tm1);
        }
    }

    const double tsh0 = pf_prof ? now_ms() : 0.0;
    // Seed DSpark MTP context KV ring ONLY for valid tokens [0..T_valid-1] (sc_.pos_tail_buf == start_pos!)
    if (dspark_enabled_ && seed_dspark) {
        dspark_seed_prefill_context(kv_slot, T_valid);
    }

    if (!compute_logits) {
        if (pf_prof) {
            pr_seed_head = now_ms() - tsh0;
            std::printf("[dsv41][PF48_PROF] pos=%d T=%d L=%d total=%.2fms prep=%.2f qkv=%.2f comp=%.2f idx=%.2f att=%.2f pa_hcl=%.2f moe_d2h=%.2f moe_cpu=%.2f moe_ex=%.2f seed_hd=%.2f\n",
                        start_pos, T_valid, max_layers, now_ms() - t0, pr_prep, pr_qkv, pr_comp, pr_idx, pr_att,
                        pr_pa_hcl, pr_moe_d2h, pr_moe_cpu - pr_moe_d2h, pr_moe_exec, pr_seed_head);
        }
        Dsv41StepResult res;
        res.step_ms = now_ms() - t0;
        return res;
    }

    // Final norm + LM head + argmax strictly on last VALID token t = T_valid - 1!
    pf.head->patch_addr(0, sc_.h + uint64_t(T_valid - 1) * 4ull * kDim * 2ull);
    pf.head->patch_addr(1, sc_.pre_mix_a + uint64_t(T_valid - 1) * 4ull * 4ull);
    {
        DirectPlan* hp[1] = {pf.head.get()};
        rt_.flush_patches(hp);
    }
    pf.head->run();

    float best_v = -1.0e30f;
    int32_t best_i = 0;
    if (EpCommunicator* const tpc = tp_comm_eff()) {
        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
        tpc->synchronize();
        uint32_t raw[4 * 64]{};
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw, sizeof(raw));
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            int32_t idx = 0;
            std::memcpy(&v, &raw[r * 64 + 0], 4);
            std::memcpy(&idx, &raw[r * 64 + 1], 4);
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    Dsv41StepResult res;
    res.next_token = best_i;
    res.max_logit = best_v;
    res.step_ms = now_ms() - t0;
    if (pf_prof) {
        pr_seed_head = now_ms() - tsh0;
        std::printf("[dsv41][PF48_PROF] pos=%d T=%d L=%d total=%.2fms prep=%.2f qkv=%.2f comp=%.2f idx=%.2f att=%.2f pa_hcl=%.2f moe_d2h=%.2f moe_cpu=%.2f moe_ex=%.2f seed_hd=%.2f\n",
                    start_pos, T_valid, max_layers, res.step_ms, pr_prep, pr_qkv, pr_comp, pr_idx, pr_att,
                    pr_pa_hcl, pr_moe_d2h, pr_moe_cpu - pr_moe_d2h, pr_moe_exec, pr_seed_head);
    }
    if (copy_logits) {
        gather_tp4_logits(0, 1);
        download_slot_logits(0, res.logits);
    }
    return res;
}


Dsv41StepResult Dsv41Engine::prefill(const std::vector<int32_t>& token_ids,
                                     bool copy_logits,
                                     Dsv41StepDebug* dbg,
                                     std::vector<PromptTokenLogprob>* out_prompt_logprobs) {
    return prefill_slot(0, token_ids, /*dp_mode=*/false, copy_logits, dbg, out_prompt_logprobs);
}

Dsv41StepResult Dsv41Engine::prefill_slot(int slot,
                                          const std::vector<int32_t>& token_ids,
                                          bool dp_mode,
                                          bool copy_logits,
                                          Dsv41StepDebug* dbg,
                                          std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                          bool disable_replay) {
    int rmin = 0;
    return prefill_slot_range(slot, token_ids, 0, int(token_ids.size()), rmin, dp_mode, copy_logits, dbg,
                              out_prompt_logprobs, disable_replay);
}

Dsv41StepResult Dsv41Engine::prefill_slot_range(int slot,
                                                const std::vector<int32_t>& token_ids,
                                                int start_off,
                                                int end_off,
                                                int& replay_min_pos,
                                                bool dp_mode,
                                                bool copy_logits,
                                                Dsv41StepDebug* dbg,
                                                std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                                bool disable_replay) {
    return prefill_slot_range(slot, token_ids.data(), int(token_ids.size()), start_off, end_off, replay_min_pos,
                              dp_mode, copy_logits, dbg, out_prompt_logprobs, disable_replay);
}

Dsv41StepResult Dsv41Engine::prefill_slot_range(int slot,
                                                const int32_t* token_ids,
                                                int total,
                                                int start_off,
                                                int end_off,
                                                int& replay_min_pos,
                                                bool dp_mode,
                                                bool copy_logits,
                                                Dsv41StepDebug* dbg,
                                                std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                                bool disable_replay,
                                                bool allow_cross_slice_ov128) {
    auto _llm_step_guard = scoped_llm_step_guard();
    drain_c1_commit();
    if (!token_ids || total <= 0 || total > kv_max_pos())
        throw std::invalid_argument("dsv41: prefill token_ids length out of [1..kv_max_pos]");
    if (start_off < 0 || start_off >= end_off || end_off > total || (start_off & 1) != 0)
        throw std::invalid_argument("dsv41: invalid prefill_slot_range offsets");
    if (kv_.index_mirror && idx_mirror_slot_ == slot) {
        idx_mirror_slot_ = -1;
    }
    if (start_off > 0 && host_kv_.enabled()) {
        // Phase 4A W4 (§0 #3): Rewind any over-committed EOS/speculative rows >= start_off before incremental prefill
        // (no-op on forward chunked slices where valid_len <= start_off).
        host_kv_.truncate_slot_valid_len(slot, start_off);
    }
    if (out_prompt_logprobs && start_off == 0) {
        out_prompt_logprobs->clear();
        out_prompt_logprobs->reserve(size_t(std::max(0, total - 1)));
    }
    // Phase 4A W2/W3: Dual-mode continuation & chunked prefill elastic PrefillStage borrow/release.
    struct PrefillTotalHintGuard {
        int& ref;
        int prev;
        explicit PrefillTotalHintGuard(int& r, int v) : ref(r), prev(r) { ref = v; }
        ~PrefillTotalHintGuard() { ref = prev; }
    } total_hint_guard(cur_prefill_total_hint_, total);
    bool stage_borrow_denied = false;
    const bool is_dummy_sink = (slot >= 0 && slot == dummy_sink_slot_ && kv_.idx_pool.has_sink_frame());
    if (host_kv_.enabled()) {
        const bool already_owns_stage = (host_kv_.stage_owner_slot() == slot) && kv_.prefill_stage_active();
        const int dec_min_cap = decode_linear_token_cap();
        const bool want_stage = !is_dummy_sink && kv_.has_prefill_stage() &&
            (already_owns_stage ||
             BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                 start_off, total - start_off, dec_min_cap, kv_.stage_max_seq));
        if (want_stage) {
            const bool local_ok = host_kv_.ensure_slot_region(
                rt_, syn_st_, kv_, slot, KvHbmRegion::PrefillStage, total) && kv_.prefill_stage_active();
            const bool ok = dp_mode ? local_ok : all_ranks_agree_and(local_ok);
            if (!ok) {
                if (local_ok && kv_.prefill_stage_active()) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
                }
                stage_borrow_denied = true;
            }
        } else {
            if (!dp_mode) (void)all_ranks_agree_and(false);
            if (host_kv_.slot_region(slot) != KvHbmRegion::Decode) {
                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
            }
        }
    }
    // Exception-safe release of PrefillStage back to Decode on error (or on final slice completion below).
    struct PrefillStageGuard {
        Dsv41Engine* eng;
        int slot;
        bool release_on_exit;
        ~PrefillStageGuard() {
            if (release_on_exit && eng->host_kv_.enabled() && eng->host_kv_.stage_owner_slot() == slot) {
                try {
                    eng->host_kv_.ensure_slot_region(eng->rt_, eng->syn_st_, eng->kv_, slot, KvHbmRegion::Decode);
                } catch (...) {}
            }
        }
    } stage_guard{this, slot, /*release_on_exit=*/true};
    const int chunk_sz = std::min(kWinSize, cfg_.max_prefill_tokens) & ~1;
    const bool pf48_mme_ok =
        mme_hcmix_t48_.signal_count > 0 &&
        (use_bf16_wqkv_ ? (mme_wqa_s1792_t48_.signal_count > 0 && mme_wkv_s1792_t48_.signal_count > 0)
                        : (mme_wqa_t48_.signal_count > 0 && mme_wkv_t48_.signal_count > 0)) &&
        mme_wqb_tp4_t48_.signal_count > 0 && mme_woa_s8_t48_.signal_count > 0 && mme_wob_tp4_t48_.signal_count > 0 &&
        mme_sh13_tp4_t48_.signal_count > 0 && mme_sh2_tp4_t48_.signal_count > 0 && mme_engwkv_t48_.signal_count > 0 &&
        mme_idxqb_t48_.signal_count > 0 && mme_gate_t48_.signal_count > 0 && mme_comp_t48_.signal_count > 0 &&
        mme_comp_bf16_t48_.signal_count > 0 && mme_p_idxwk_64_.signal_count > 0 &&
        mme_att_qk_16_256_.signal_count > 0 && mme_att_pv_16_256_.signal_count > 0 &&
        mme_att_qk_16_640_.signal_count > 0 && mme_att_pv_16_640_.signal_count > 0 &&
        mme_moe13_f8_t8_.signal_count > 0 && mme_moe13_f8_t16_.signal_count > 0 &&
        mme_moe13_f8_t32_.signal_count > 0 && mme_moe13_f8_t64_.signal_count > 0 &&
        mme_moe2_f8_t8_.signal_count > 0 && mme_moe2_f8_t16_.signal_count > 0 &&
        mme_moe2_f8_t32_.signal_count > 0 && mme_moe2_f8_t64_.signal_count > 0 &&
        mme_moe2_f8_t128_.signal_count > 0 && mme_lmhead_tp4_t1_.signal_count > 0;
    // Check `!dbg` (uniform pointer across ranks!) rather than `!dbg->enabled` to avoid rank-0-only `--check-layers` HCCL deadlock!
    const bool pf48_profile_ok =
        comm_ != nullptr && cfg_.world_size == 4 && pf48_mme_ok &&
        use_tp4_dense_ && use_hbm_bf16_dense_ && !use_hbm_fp8_dense_ && !use_fp8_shared_expert_ &&
        !use_fp8_wqa_ && !use_fp8_wkv_ && !use_fp8_engwkv_ && !use_mxfp8_engwkv_ && !use_fp8_idxqb_ &&
        !use_hbm_fp8_moe_ && use_sram_fp8_moe_ && use_moe_fp8_143_ && use_pf_paged_moe_ &&
        !kv_.compact_win && !dfly2_enabled_ && rt_.sram_usable() >= kDsv41HighSramMinUsable &&
        !dp_mode && !disable_replay && !out_prompt_logprobs && (dbg == nullptr);
    auto can_use_pf48 = [&](int cur_off) -> bool {
        return pf48_profile_ok && ((cur_off & 1) == 0) &&
               (replay_min_pos <= 0 || cur_off >= replay_min_pos + kWinSize - 1);
    };
    const int e_loc = ep_local_experts();
    const bool hbm_pf_ok = !(is_dp2_tp4() && dp_mode) && use_hbm_bf16_dense_ && use_hbm_fp8_moe_ &&
                           (use_tp8_moe_ || (e_loc >= 48 && e_loc <= 64)) && rt_.sram_usable() >= (45ull << 20);
    const bool sram_pf_ok = !dp_mode && !use_hbm_fp8_moe_ && use_sram_fp8_moe_ &&
                            (use_tp4_moe_ || (e_loc >= 96 && e_loc <= 128)) &&
                            use_hbm_bf16_dense_ && rt_.sram_usable() >= kDsv41HighSramMinUsable;
    const bool fast_pf128 = (chunk_sz == kWinSize) && (!dbg || !dbg->enabled) && (hbm_pf_ok || sram_pf_ok);
    const bool fast_pf256 = fast_pf128 && (cfg_.max_prefill_tokens >= kWinCap);
    // W4.9 Landmine #3 fix: in dp_mode=true (multi-DP ResumeParked / CMD_PREFILL_DP), synchronize
    // short-dynamic vs chunked-pf kernel selection via all_ranks_agree_and so owner and dummy ranks
    // NEVER diverge into incompatible HCL collectives!
    const bool local_short_dyn =
        (start_off == 0 && end_off == total && total <= chunk_sz &&
         !(total >= 8 && can_use_pf48(0)) && !(dp_mode && fast_pf128 && total == chunk_sz));
    const bool take_short_dyn = (dp_mode && comm_ && cfg_.world_size > 1)
        ? all_ranks_agree_and(local_short_dyn)
        : local_short_dyn;
    if (take_short_dyn) {
        if (int(comp_hist_[size_t(slot)].size()) > total) {
            comp_hist_[size_t(slot)].resize(size_t(total));
        }
        const int score_n = (out_prompt_logprobs && total > 1) ? (total - 1) : 0;
        const int32_t* score_tgts = (score_n > 0) ? (token_ids + 1) : nullptr;
        std::vector<int32_t> short_ids(token_ids, token_ids + total);
        auto res = run_forward_dynamic(slot, short_ids, /*start_pos=*/0, /*is_prefill=*/true, dp_mode,
                                       copy_logits, dbg, /*compute_logits=*/true, /*seed_dspark=*/true,
                                       score_tgts, score_n, out_prompt_logprobs);
        stage_guard.release_on_exit = false;
        if (host_kv_.enabled() && host_kv_.stage_owner_slot() == slot) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
        }
        if (is_dp2_tp4() && !dp_mode && slot == 0 && dp_rank_ == 1) {
            c1_g1_hist_ = comp_hist_[0];
            c1_g1_prev_pos_ = -1;
        }
        return res;
    }
    const double t_all = now_ms();
    if (!fast_pf128 || pf_lookahead_slot_ != slot) {
        drain_pf_lookahead();
    }
    if (fast_pf128) {
        // Pre-push full prompt compressed history once so chunk c+1 L1 Engram can prefetch read-only behind chunk c's L14..L39!
        // Phase 4A W4 (§0 #3): Always truncate/overwrite comp_hist_[slot] when new_prompt <= old_committed or suffix
        // differs (e.g., ResumeParked rewinding past EOS/speculative tokens) so stale tokens never pollute Engram L1/L14.
        auto& ch = comp_hist_[size_t(slot)];
        const int old_sz = int(ch.size());
        bool need_rewrite = (old_sz != total);
        if (!need_rewrite) {
            const int chk_end = std::min(total, end_off + 8192);
            for (int i = start_off; i < chk_end; ++i) {
                const int32_t cid = engram_->compress_token(token_ids[i]);
                if (ch[size_t(i)] != cid) {
                    need_rewrite = true;
                    break;
                }
            }
        }
        if (need_rewrite) {
            drain_pf_lookahead();
            if (old_sz > total) ch.resize(size_t(total));
            const int push_from = (old_sz < start_off) ? 0 : start_off;
            engram_->push_tokens(ch, push_from, token_ids + push_from, total - push_from);
        }
        pf_lookahead_slot_ = slot;
    } else {
        auto& ch = comp_hist_[size_t(slot)];
        if (int(ch.size()) > total) ch.resize(size_t(total));
        if (start_off > 0 && int(ch.size()) < start_off) {
            engram_->push_tokens(ch, 0, token_ids, start_off);
        }
    }
    PrefillEngramLookahead& lookahead = pf_lookahead_;
    const int raw_replay_tail = (!disable_replay && !out_prompt_logprobs && !dp_mode && (!dbg || !dbg->enabled) && fast_pf128)
                                    ? env_int_or("G2M_DECODER_REPLAY_TAIL", 256)
                                    : 0;
    // Decouple YOCO replay tail from kWinCap (256): floor at kWinSize (128) and align to even parity for r2 compression.
    const int replay_tail = (raw_replay_tail > 0) ? std::max(kWinSize, (raw_replay_tail + 1) & ~1) : 0;
    const int tail_start = (replay_tail > 0 && total > replay_tail)
                               ? ((total - replay_tail) & ~1)
                               : ((replay_tail > 0) ? 0 : total);
    const bool sp4_ok = (!use_tp4_dense_ || tp4_fsdp_sp4_enabled_) && (cfg_.world_size == 4 || cfg_.world_size == 8) &&
                        comm_ && fast_pf256 && !dp_mode && !disable_replay && !out_prompt_logprobs && (!dbg || !dbg->enabled) &&
                        (replay_tail >= kWinSize);
    const bool sp4_mme_idx_ok = (!kv_.compact_idx || kv_.index_mirror);
    const bool sp4_2048_ok = sp4_ok && sp4_mme_idx_ok && (pf_macro_T_ >= 2048);
    const bool sp4_1024_ok = sp4_ok && (pf_macro_T_ >= 1024);
    const bool sp4_512_ok = sp4_ok && (pf_macro_T_ == 512 || (cfg_.world_size == 8 && pf_macro_T_ >= 512) || (use_tp4_dense_ && !kv_.host_offload && pf_macro_T_ >= 512));
    const bool sp4_256_ok = sp4_ok && !use_tp4_dense_;
    const bool sp4_128_ok = sp4_ok && !use_tp4_dense_ && fast_pf128 && use_pf_sp4_512_tail_;
    const int sp4_macro_2048 = cfg_.world_size * 2048;    // 8192 (4-card)
    const int sp4_macro_1024 = cfg_.world_size * 1024;    // 4096 (4-card) or 8192 (8-card)
    const int sp4_macro_512 = cfg_.world_size * 512;      // 2048 (4-card) or 4096 (8-card)
    const int sp4_macro = cfg_.world_size * kWinCap;      // 1024 (4-card) or 2048 (8-card)
    const int sp4_macro_128 = cfg_.world_size * kWinSize; //  512 (4-card) or 1024 (8-card)
    Dsv41StepResult last_res;
    auto sp4_hk_no_wrap = [&](int cur_off, int macro) -> bool {
        if (!host_kv_.enabled()) return true;
        const KvHbmRegion reg = host_kv_.slot_region(slot);
        const int hr1 = kv_.region_cmp_cap(reg, 3);
        const int hr2 = kv_.region_cmp_cap(reg, 0);
        if (reg == KvHbmRegion::PrefillStage) {
            return (cur_off + macro <= hr1) && (((cur_off + macro) >> 1) <= hr2);
        }
        // In Decode/Solo, SP4 is safe only while strictly linearly resident within HBM cap
        // (prevents wrapped-Decode SP4 multi-rank R_dec overflow & HCCL divergence).
        const bool all_id = host_kv_.identity_resident(0, slot) && host_kv_.identity_resident(1, slot) &&
                            host_kv_.identity_resident(2, slot) && host_kv_.identity_resident(3, slot);
        return all_id && (cur_off + macro <= hr1) && (((cur_off + macro) >> 1) <= hr2);
    };
    auto need_force_dyn_no_stage = [&](int cur_off, int chunk_toks = kWinSize) -> bool {
        const bool in_st = host_kv_.enabled() &&
                           (host_kv_.slot_region(slot) == KvHbmRegion::PrefillStage) &&
                           kv_.prefill_stage_active();
        const bool all_id = !host_kv_.enabled() || in_st ||
                            (host_kv_.identity_resident(0, slot) && host_kv_.identity_resident(1, slot) &&
                             host_kv_.identity_resident(2, slot) && host_kv_.identity_resident(3, slot));
        return BorrowAndParkPolicy::should_force_dyn_no_stage_w2(
            host_kv_.enabled(), in_st, kv_.has_prefill_stage() && !stage_borrow_denied, total, kv_.stage_max_seq,
            cur_off, chunk_toks, kv_.hbm_cmp_r1, kv_.hbm_cmp_r2, all_id, kIdxTopK);
    };
    auto sp4_overshoot = [&](int cur_off, int macro, int lim_end) -> int {
        const bool linear_ok = !host_kv_.enabled() ||
            (host_kv_.slot_region(slot) == KvHbmRegion::PrefillStage) ||
            (cur_off + macro <= kv_.cmp_hbm_cap(3) && ((cur_off + macro) >> 1) <= kv_.cmp_hbm_cap(0) &&
             host_kv_.identity_resident(0, slot) && host_kv_.identity_resident(1, slot) &&
             host_kv_.identity_resident(2, slot) && host_kv_.identity_resident(3, slot));
        if (!use_pf_sp4_overshoot_ || !linear_ok || ((tail_start & 1) != 0)) {
            return 0;
        }
        if (cur_off >= tail_start || cur_off + macro <= tail_start || cur_off + macro > lim_end) return 0;
        const int ov = (cur_off + macro) - tail_start;
        const int max_ov = std::min(kWinCap, macro / 4);
        return (ov > 0 && ov <= max_ov && macro >= kWinCap + ov) ? ov : 0;
    };
    // Lookahead checks against `total` so cross-slice save points (e.g. 8192 stride) preserve 100% L1 Engram overlap,
    // EXCEPT for small active anti-stall slices (end_off - start_off < min_sp_macro, e.g. Gate 9 active_slice=512)
    // where SP macro buckets cannot fire and lookahead must match pf256/pf128 chunks instead of wasting SP8 lookaheads!
    const int min_sp_macro_la = sp4_128_ok ? sp4_macro_128
                              : (sp4_256_ok ? sp4_macro
                              : (sp4_512_ok ? sp4_macro_512
                              : (sp4_1024_ok ? sp4_macro_1024 : sp4_macro_2048)));
    const int la_sp_lim = (end_off < total && (end_off - start_off) < min_sp_macro_la) ? end_off : total;
    auto set_next_lookahead = [&](int next_off) {
        if (next_off >= total || need_force_dyn_no_stage(next_off)) {
            lookahead.next_chunk_pos = -1;
            lookahead.next_chunk_len = 0;
            return;
        }
        if (sp4_2048_ok && ((next_off % kWinCap) == 0) && sp4_hk_no_wrap(next_off, sp4_macro_2048) && next_off + sp4_macro_2048 <= la_sp_lim &&
            (next_off + sp4_macro_2048 <= tail_start || sp4_overshoot(next_off, sp4_macro_2048, la_sp_lim) > 0)) {
            lookahead.next_chunk_pos = next_off + cfg_.rank * 2048;
            lookahead.next_chunk_len = 2048;
        } else if (sp4_1024_ok && ((next_off % kWinCap) == 0) && sp4_hk_no_wrap(next_off, sp4_macro_1024) && next_off + sp4_macro_1024 <= la_sp_lim &&
                   (next_off + sp4_macro_1024 <= tail_start || sp4_overshoot(next_off, sp4_macro_1024, la_sp_lim) > 0)) {
            lookahead.next_chunk_pos = next_off + cfg_.rank * 1024;
            lookahead.next_chunk_len = 1024;
        } else if (sp4_512_ok && ((next_off % kWinCap) == 0) && sp4_hk_no_wrap(next_off, sp4_macro_512) && next_off + sp4_macro_512 <= la_sp_lim &&
                   (next_off + sp4_macro_512 <= tail_start || sp4_overshoot(next_off, sp4_macro_512, la_sp_lim) > 0)) {
            lookahead.next_chunk_pos = next_off + cfg_.rank * 512;
            lookahead.next_chunk_len = 512;
        } else if (sp4_256_ok && ((next_off % kWinCap) == 0) && sp4_hk_no_wrap(next_off, sp4_macro) && next_off + sp4_macro <= la_sp_lim &&
                   (next_off + sp4_macro <= tail_start || sp4_overshoot(next_off, sp4_macro, la_sp_lim) > 0)) {
            lookahead.next_chunk_pos = next_off + cfg_.rank * kWinCap;
            lookahead.next_chunk_len = kWinCap;
        } else if (sp4_128_ok && ((next_off % kWinCap) == 0) && sp4_hk_no_wrap(next_off, sp4_macro_128) && next_off + sp4_macro_128 <= la_sp_lim &&
                   (next_off + sp4_macro_128 <= tail_start || sp4_overshoot(next_off, sp4_macro_128, la_sp_lim) > 0)) {
            lookahead.next_chunk_pos = next_off + cfg_.rank * kWinSize;
            lookahead.next_chunk_len = kWinSize;
        } else {
            const int next_rem = total - next_off;
            const int next_budget = (fast_pf128 && next_off < tail_start && (tail_start - next_off) >= kWinSize)
                                        ? std::min(next_rem, tail_start - next_off)
                                        : next_rem;
            if (fast_pf256 && next_budget >= kWinCap && ((next_off % kWinCap) == 0 || !sp4_ok || next_off >= tail_start)) {
                lookahead.next_chunk_pos = next_off;
                lookahead.next_chunk_len = kWinCap;
            } else if (fast_pf128 && next_budget >= kWinSize && ((next_off % kWinCap) == 0 || !sp4_ok || next_off >= tail_start)) {
                lookahead.next_chunk_pos = next_off;
                lookahead.next_chunk_len = kWinSize;
            } else {
                lookahead.next_chunk_pos = -1;
                lookahead.next_chunk_len = 0;
            }
        }
    };
    for (int off = start_off; off < end_off; ) {
        const bool local_in_stage = host_kv_.enabled() && (host_kv_.slot_region(slot) == KvHbmRegion::PrefillStage) &&
                                    kv_.prefill_stage_active();
        const bool in_stage = (!dp_mode && host_kv_.enabled() && comm_ && cfg_.world_size > 1)
                                  ? all_ranks_agree_and(local_in_stage)
                                  : local_in_stage;
        if (local_in_stage && !in_stage) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
        }
        const bool local_force_dyn = need_force_dyn_no_stage(off, kWinSize);
        const bool local_force_dyn_256 = need_force_dyn_no_stage(off, kWinCap);
        const bool force_dyn_no_stage = (dp_mode && comm_ && cfg_.world_size > 1)
                                            ? !all_ranks_agree_and(!local_force_dyn)
                                            : local_force_dyn;
        const bool force_dyn_no_stage_256 = (dp_mode && comm_ && cfg_.world_size > 1)
                                                ? !all_ranks_agree_and(!local_force_dyn_256)
                                                : local_force_dyn_256;
        auto try_sp4_macro = [&](bool ok, Prefill128Plans& pf_plan, int loc_T, int macro) -> bool {
            if (!ok || force_dyn_no_stage || ((off % kWinCap) != 0) || !sp4_hk_no_wrap(off, macro) || (off + macro > end_off)) return false;
            int ov = 0;
            if (off + macro > tail_start) {
                ov = sp4_overshoot(off, macro, end_off);
                if (ov <= 0) return false;
            }
            const int next_off = (ov > 0) ? tail_start : (off + macro);
            const int my_pos = off + cfg_.rank * loc_T;
            replay_min_pos = next_off;
            set_next_lookahead(next_off);
            std::vector<int32_t> slice(token_ids + my_pos, token_ids + my_pos + loc_T);
            const int min_sp4_step = sp4_128_ok ? sp4_macro_128 : (sp4_256_ok ? sp4_macro : macro);
            const bool is_last_sp4 = (next_off >= tail_start) || (next_off + min_sp4_step > end_off);
            pf_tick_capture_armed_ = pf_tick_capture_last_chunk_ && rt_.device_tick_enabled() && is_last_sp4;
            last_res = run_prefill_chunk(pf_plan, loc_T, slot, slice, /*start_pos=*/my_pos, /*dp_mode=*/false,
                                         /*copy_logits=*/false, /*compute_logits=*/false, /*seed_dspark=*/false,
                                         &lookahead, nullptr, 0, nullptr, /*max_layers=*/21, /*replay_min_pos=*/0,
                                         /*sp4_mode=*/true, /*sp4_win_sync_back=*/ov);
            pf_tick_capture_armed_ = false;
            off = next_off;
            return true;
        };
        if (!pf_tbo_enabled_ && try_sp4_macro(sp4_2048_ok, pf2048_, 2048, sp4_macro_2048)) continue;
        // Wave 3B-P2: 8-card Fence 59 2x1024 (16,384-tok) half-layer interleaved Prefill TBO pair.
        // Falls through cleanly to single-lane 1x1024 on <16K tails, VL spans, interior SWA capture, or non-linear KV.
        if (pf_tbo_enabled_ && sp4_1024_ok && !use_pf_union_attn_ &&
            (!active_vl_spans_ || active_vl_spans_->empty())) {
            const bool pair_no_wrap = sp4_hk_no_wrap(off, 2 * sp4_macro_1024);
            const int ov_mb1 = (off + 2 * sp4_macro_1024 > tail_start && off + sp4_macro_1024 <= tail_start)
                                   ? sp4_overshoot(off + sp4_macro_1024, sp4_macro_1024, end_off)
                                   : 0;
            const bool local_tbo_cand = should_dispatch_pf_tbo_pair({
                pf_tbo_enabled_, sp4_1024_ok, force_dyn_no_stage, off, end_off, tail_start,
                sp4_macro_1024, kWinCap, pair_no_wrap, ov_mb1 > 0
            }) && interior_cap_pos_.empty();
            const bool can_tbo_pair = all_ranks_agree_and(local_tbo_cand);
            if (can_tbo_pair) {
                drain_pf_lookahead();
                const int next_off = (ov_mb1 > 0) ? tail_start : (off + 2 * sp4_macro_1024);
                const int my_pos0 = off + cfg_.rank * 1024;
                const int my_pos1 = off + sp4_macro_1024 + cfg_.rank * 1024;
                replay_min_pos = next_off;
                set_next_lookahead(next_off);
                std::vector<int32_t> slice0(token_ids + my_pos0, token_ids + my_pos0 + 1024);
                std::vector<int32_t> slice1(token_ids + my_pos1, token_ids + my_pos1 + 1024);
                const int min_sp4_step = sp4_128_ok ? sp4_macro_128 : (sp4_256_ok ? sp4_macro : sp4_macro_1024);
                const bool is_last_sp4 = (next_off >= tail_start) || (next_off + min_sp4_step > end_off);
                pf_tick_capture_armed_ = pf_tick_capture_last_chunk_ && rt_.device_tick_enabled() && is_last_sp4;
                run_prefill_tbo_pair(pf1024_, 1024, slot, slice0, my_pos0, slice1, my_pos1, ov_mb1);
                pf_tick_capture_armed_ = false;
                off = next_off;
                continue;
            }
        }
        if (try_sp4_macro(sp4_1024_ok, pf1024_, 1024, sp4_macro_1024)) continue;
        if (try_sp4_macro(sp4_512_ok,  pf512_,  512,  sp4_macro_512))  continue;
        if (try_sp4_macro(sp4_256_ok,  pf256_,  kWinCap, sp4_macro))   continue;
        if (try_sp4_macro(sp4_128_ok, pf128_, kWinSize, sp4_macro_128)) continue;
        const int rem_slice = end_off - off;
        const int rem_budget = (fast_pf128 && off < tail_start && (tail_start - off) >= kWinSize)
                                   ? std::min(rem_slice, tail_start - off)
                                   : rem_slice;
        // When PrefillStage is available as an overflow safety net (run_forward_dynamic auto-upgrades on R_dec overflow),
        // avoid chopping short multi-turn continuations (e.g. 16K+18 tokens) into multiple slow 8-token dynamic passes!
        // Cross-rank ALL-AND consensus prevents free_frames() skew across DP ranks from diverging chunk size `n` (HCCL deadlock).
        // Strictly guarded by `!dp_mode`: in `dp_mode=true` (multi-DP ResumeParked), non-owner dummy ranks have
        // `start_off==0 && total<=chunk_sz` and return early before entering this loop!
        const bool local_stage_can_upgrade =
            !is_dummy_sink && !stage_borrow_denied && kv_.has_prefill_stage() && total <= kv_.stage_max_seq &&
            (host_kv_.stage_owner_slot() < 0 || host_kv_.stage_owner_slot() == slot) &&
            (!kv_.paged_idx || kv_.idx_pool.allocator().free_frames() >= KvGeometry::stage_frames_for(total));
        int dyn_cap = chunk_sz;
        bool stage_can_upgrade = local_stage_can_upgrade;
        if (dp_mode && comm_ && cfg_.world_size > 1) {
            // In dp_mode=true multi-DP prefills (ResumeParked / isolated DP prefill), synchronize
            // dyn_cap across all ranks so a pressured peer rank can never diverge chunk size `n`.
            const bool dp_dyn_full =
                all_ranks_agree_and(!host_kv_.enabled() || in_stage || local_stage_can_upgrade);
            stage_can_upgrade = dp_dyn_full;
            dyn_cap = dp_dyn_full
                          ? chunk_sz
                          : std::max(2, std::min(chunk_sz, (std::min(kv_.hbm_cmp_r2, kv_.hbm_cmp_r1) / kIdxTopK) & ~1));
        } else {
            stage_can_upgrade =
                (!dp_mode && host_kv_.enabled() && !in_stage)
                    ? all_ranks_agree_and(local_stage_can_upgrade)
                    : local_stage_can_upgrade;
            dyn_cap = (host_kv_.enabled() && !in_stage && !stage_can_upgrade)
                          ? std::max(2, std::min(chunk_sz, (std::min(kv_.hbm_cmp_r2, kv_.hbm_cmp_r1) / kIdxTopK) & ~1))
                          : chunk_sz;
        }
        int n = (!force_dyn_no_stage_256 && fast_pf256 && rem_budget >= kWinCap)
                    ? kWinCap
                    : ((!force_dyn_no_stage && fast_pf128 && rem_budget >= kWinSize) ? kWinSize : std::min(dyn_cap, rem_budget));
        // Phase 2 Step 2.2: Zero-dyn overlap-pf128 alignment for unaligned full_40l continuations!
        // Eliminates slow 21L TPC GEMV alignment (~900 ms) via at most 2-3 fast pf128_(21L) chunks (~25 ms each),
        // unlocking 4-card pf256/pf1024/pf2048(sp4) whenever >=1024 encoder tokens remain after alignment.
        if (!force_dyn_no_stage && (off % kWinCap) != 0 && sp4_ok && fast_pf128 && off < tail_start) {
            const int min_sp4_macro = sp4_128_ok ? sp4_macro_128 : (sp4_256_ok ? sp4_macro : (sp4_512_ok ? sp4_macro_512 : sp4_macro_1024));
            const int align_rem = kWinCap - (off % kWinCap);  // even in [2 .. 254]
            const int next_256 = off + align_rem;
            if (align_rem >= kWinSize) {
                if (next_256 <= end_off && next_256 + min_sp4_macro <= tail_start) {
                    n = kWinSize;
                }
            } else if (off - start_off >= kWinSize && next_256 <= end_off && next_256 + min_sp4_macro <= tail_start) {
                const int s0 = next_256 - kWinSize;  // even, s0 >= start_off + 2 -> [s0-127..s0-1] 100% in win_kv[0..20]!
                drain_pf_lookahead();
                replay_min_pos = next_256;
                set_next_lookahead(next_256);
                std::vector<int32_t> slice(token_ids + s0, token_ids + next_256);
                last_res = run_prefill_chunk(pf128_, kWinSize, slot, slice, /*start_pos=*/s0, /*dp_mode=*/false,
                                             /*copy_logits=*/false, /*compute_logits=*/false, /*seed_dspark=*/false,
                                             &lookahead, nullptr, 0, nullptr, /*max_layers=*/21, /*replay_min_pos=*/0);
                off = next_256;
                continue;
            } else if (off - start_off < kWinSize && next_256 + kWinCap <= end_off &&
                       next_256 + kWinCap + min_sp4_macro <= tail_start) {
                // Step forward 128 tokens first so win_kv[0..20] holds >=262 rows before overlap-pf128 alignment!
                n = kWinSize;
            }
        }
        // Issue #5 P0-3 (Option A): Final tail overlap-pf256(40L) on PrefillStage (>64K) reuses 8K MME idx tiles
        // (+0 B HBM, +0 B code_pool), strictly guarded by (off - s0) <= kWinSize so win_kv[s0-127..s0-1] is 100% intact.
        if (!force_dyn_no_stage_256 && fast_pf256 && end_off == total && total > 65536 && in_stage &&
            rem_slice >= 8 && rem_slice < kWinCap &&
            !dp_mode && !disable_replay && !out_prompt_logprobs && (!dbg || !dbg->enabled) &&
            (off > start_off || allow_cross_slice_ov128)) {
            const int s0 = (total - kWinCap) & ~1;
            const bool win_ok = (s0 <= off) && ((off - s0) <= kWinSize);
            const bool base_ok = (s0 >= start_off) ||
                                 (allow_cross_slice_ov128 && s0 >= 0 && (start_off - s0) <= kWinSize);
            if (win_ok && base_ok && s0 >= replay_min_pos) {
                const bool is_last_ov = (s0 + kWinCap == total);
                drain_pf_lookahead();
                set_next_lookahead(s0 + kWinCap);
                std::vector<int32_t> slice(token_ids + s0, token_ids + s0 + kWinCap);
                last_res = run_prefill_chunk(pf256_, kWinCap, slot, slice, /*start_pos=*/s0, /*dp_mode=*/dp_mode,
                                             is_last_ov && copy_logits, /*compute_logits=*/is_last_ov,
                                             /*seed_dspark=*/true, &lookahead, nullptr, 0, nullptr,
                                             /*max_layers=*/40, /*replay_min_pos=*/replay_min_pos);
                off = s0 + kWinCap;
                continue;
            }
        }
        // Issue #5 P0-3 (Option A): When total > 64K on PrefillStage and off sits [2..127] tokens before
        // s0 = (total - 256) & ~1 (e.g. delta=1038 leaving rem_slice=270), advance one encoder-only pf128_(21L)
        // step so the next iteration enters safe overlap-pf256_(40L) with (off' - s0) < 128 and win_kv 100% intact.
        if (!force_dyn_no_stage_256 && !force_dyn_no_stage && fast_pf256 && fast_pf128 &&
            end_off == total && total > 65536 && in_stage &&
            !dp_mode && !disable_replay && !out_prompt_logprobs && (!dbg || !dbg->enabled) &&
            (replay_tail > 0) && ((off & 1) == 0)) {
            const int s0 = (total - kWinCap) & ~1;
            if (off < s0 && s0 <= tail_start && (off + kWinSize) > s0 && (off + kWinSize) < total &&
                s0 >= start_off && s0 >= replay_min_pos) {
                drain_pf_lookahead();
                replay_min_pos = s0;
                set_next_lookahead(s0);
                std::vector<int32_t> slice(token_ids + off, token_ids + off + kWinSize);
                last_res = run_prefill_chunk(pf128_, kWinSize, slot, slice, /*start_pos=*/off, /*dp_mode=*/false,
                                             /*copy_logits=*/false, /*compute_logits=*/false, /*seed_dspark=*/false,
                                             &lookahead, nullptr, 0, nullptr, /*max_layers=*/21, /*replay_min_pos=*/0);
                off += kWinSize;
                continue;
            }
        }
        // Final tail overlap-pf128(40L): replaces slow run_forward_dynamic(8..127, 40L) (~1-2s TPC GEMV)
        // with fast MME pf128_(40L) (~65ms) on [s0..s0+127] where s0=(total-128)&~1 (leaves 0 or 1 tok for MME T=1)!
        // Must guard `!disable_replay` (not only `!out_prompt_logprobs`) because non-owner ranks pass
        // `out_prompt_logprobs=nullptr, disable_replay=true` during `prompt_logprobs` scoring!
        if (!force_dyn_no_stage && fast_pf128 && end_off == total && rem_slice >= 8 && rem_slice < kWinSize &&
            !dp_mode && !disable_replay && !out_prompt_logprobs && (!dbg || !dbg->enabled) &&
            (off > start_off || allow_cross_slice_ov128)) {
            const int s0 = (total - kWinSize) & ~1;
            const bool base_ok = (s0 >= start_off) || (allow_cross_slice_ov128 && s0 >= 0 && (start_off - s0) < kWinSize);
            if (base_ok && s0 >= replay_min_pos) {
                const bool is_last_ov = (s0 + kWinSize == total);
                drain_pf_lookahead();
                set_next_lookahead(s0 + kWinSize);
                std::vector<int32_t> slice(token_ids + s0, token_ids + s0 + kWinSize);
                last_res = run_prefill_chunk(pf128_, kWinSize, slot, slice, /*start_pos=*/s0, /*dp_mode=*/dp_mode,
                                             is_last_ov && copy_logits, /*compute_logits=*/is_last_ov,
                                             /*seed_dspark=*/true, &lookahead, nullptr, 0, nullptr,
                                             /*max_layers=*/40, /*replay_min_pos=*/replay_min_pos);
                off = s0 + kWinSize;
                continue;
            }
        }
        // Wave 2.2: Forward-only padded MME micro-bucket pf48_ for short tails (T_valid in [8..127]):
        //   Strictly forward from `off` (NEVER rewinds s0 < start_off into a restored Radix prefix!),
        //   eliminating slow run_forward_dynamic(8..127, 40L) (~200 ms CPU+TPC GEMV) on 16K Multi-Turn & short prompts!
        if (rem_slice >= 8 && n < kWinSize && can_use_pf48(off)) {
            int pf48_cap = std::min({48, dyn_cap & ~1, rem_slice & ~1});
            if (host_kv_.enabled() && !in_stage && pf48_cap >= 8) {
                const int pf48_dec_cap = (std::min(kv_.hbm_cmp_r2, kv_.hbm_cmp_r1) / kIdxTopK) & ~1;
                if (pf48_dec_cap < 16) {
                    // When R_dec < 16*512 rows, a 16-token host_kv_subbatch would overflow HBM hot-row cache unless
                    // either all rows are linearly resident in Decode or PrefillStage upgrade succeeds upfront!
                    const bool dec_lin_ok =
                        host_kv_.identity_resident(0, slot) && host_kv_.identity_resident(1, slot) &&
                        host_kv_.identity_resident(2, slot) && host_kv_.identity_resident(3, slot) &&
                        (off + pf48_cap <= kv_.cmp_hbm_cap(3)) &&
                        (((off + pf48_cap) >> 1) <= kv_.cmp_hbm_cap(0));
                    const bool all_dec_lin_ok = all_ranks_agree_and(dec_lin_ok);
                    if (!all_dec_lin_ok) {
                        bool local_upgraded = false;
                        if (stage_can_upgrade) {
                            local_upgraded = host_kv_.ensure_slot_region(
                                                 rt_, syn_st_, kv_, slot, KvHbmRegion::PrefillStage, total) &&
                                             kv_.prefill_stage_active();
                        }
                        const bool all_upgraded = all_ranks_agree_and(local_upgraded);
                        if (all_upgraded) {
                            host_kv_.record_stage_upgrade();
                        } else {
                            if (local_upgraded && kv_.prefill_stage_active()) {
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
                            }
                            pf48_cap = std::min(pf48_cap, pf48_dec_cap);
                        }
                    }
                }
            }
            const int n_pf48 = pf48_cap;
            if (n_pf48 >= 8) {
                const bool is_last_48 = (off + n_pf48 == total);
                const bool need_dspark_48 = (off + n_pf48 > total - kWinSize);
                const bool skip_dec_48 = (replay_tail > 0) && (off + n_pf48 <= tail_start) && !is_last_48 && !need_dspark_48;
                if (skip_dec_48) replay_min_pos = off + n_pf48;
                const int max_l48 = skip_dec_48 ? 21 : 40;
                drain_pf_lookahead();
                std::vector<int32_t> slice(token_ids + off, token_ids + off + n_pf48);
                last_res = run_pf48_chunk(slot, slice, /*start_pos=*/off,
                                          is_last_48 && copy_logits, /*compute_logits=*/is_last_48,
                                          /*seed_dspark=*/need_dspark_48, max_l48);
                if (fast_pf128) pf_lookahead_slot_ = slot;
                off += n_pf48;
                continue;
            }
        }
        const bool is_last = (off + n == total);
        const bool need_dspark = (off + n > total - kWinSize);
        const int score_n = out_prompt_logprobs ? (is_last ? (n - 1) : n) : 0;
        const int32_t* score_tgts = (score_n > 0) ? (token_ids + off + 1) : nullptr;
        const bool skip_decoder = (replay_tail > 0) && (off + n <= tail_start) && !is_last && !need_dspark;
        if (skip_decoder) replay_min_pos = off + n;
        const int max_layers = skip_decoder ? 21 : 40;
        const int rmin = skip_decoder ? 0 : replay_min_pos;
        std::vector<int32_t> slice(token_ids + off, token_ids + off + n);
        const bool use_pf256_step = (dp_mode && comm_ && cfg_.world_size > 1)
            ? all_ranks_agree_and(fast_pf256 && n == kWinCap)
            : (fast_pf256 && n == kWinCap);
        const bool use_pf128_step = (!use_pf256_step) &&
            ((dp_mode && comm_ && cfg_.world_size > 1)
                ? all_ranks_agree_and(fast_pf128 && n == kWinSize)
                : (fast_pf128 && n == kWinSize));
        if (use_pf256_step) {
            set_next_lookahead(off + n);
            last_res = run_prefill_chunk(pf256_, kWinCap, slot, slice, /*start_pos=*/off, dp_mode,
                                         is_last && copy_logits, /*compute_logits=*/is_last,
                                         /*seed_dspark=*/need_dspark, &lookahead,
                                         score_tgts, score_n, out_prompt_logprobs,
                                         max_layers, rmin);
        } else if (use_pf128_step) {
            set_next_lookahead(off + n);
            last_res = run_prefill_chunk(pf128_, kWinSize, slot, slice, /*start_pos=*/off, dp_mode,
                                         is_last && copy_logits, /*compute_logits=*/is_last,
                                         /*seed_dspark=*/need_dspark, &lookahead,
                                         score_tgts, score_n, out_prompt_logprobs,
                                         max_layers, rmin);
        } else {
            drain_pf_lookahead();
            last_res = run_forward_dynamic(slot, slice, /*start_pos=*/off, /*is_prefill=*/true, dp_mode,
                                           is_last && copy_logits,
                                           (is_last || (dbg && dbg->capture_act_stats)) ? dbg : nullptr,
                                           /*compute_logits=*/is_last, /*seed_dspark=*/need_dspark,
                                           score_tgts, score_n, out_prompt_logprobs,
                                           max_layers, rmin);
            if (fast_pf128) pf_lookahead_slot_ = slot;
        }
        off += n;
    }
    if (end_off >= total || !fast_pf128) {
        drain_pf_lookahead();
    }
    stage_guard.release_on_exit = false;
    if (host_kv_.enabled() && end_off >= total && host_kv_.stage_owner_slot() == slot) {
        // Hold PrefillStage across chunked slices until final slice completes, then park cleanly to Decode (0 DMA for >R_dec).
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot, KvHbmRegion::Decode);
    }
    set_slot_kv_seq_len(slot, end_off);
    if (is_dp2_tp4() && !dp_mode && slot == 0 && dp_rank_ == 1) {
        c1_g1_hist_ = comp_hist_[0];
        c1_g1_prev_pos_ = -1;
    }
    last_res.step_ms = now_ms() - t_all;
    return last_res;
}

Dsv41StepResult Dsv41Engine::prefill_slot_hetero_dp(int slot,
                                                    int dummy_slot,
                                                    const int32_t* token_ids,
                                                    int start_off,
                                                    int valid_len,
                                                    int bucket_len,
                                                    const int32_t* dp_valid_lens,
                                                    int dp_groups_n,
                                                    bool is_final,
                                                    bool copy_logits,
                                                    int& replay_min_pos) {
    auto _llm_step_guard = scoped_llm_step_guard();
    drain_c1_commit();
    drain_pf_lookahead();
    if (bucket_len <= 0 || (bucket_len % 4) != 0) {
        throw std::invalid_argument("dsv41: prefill_slot_hetero_dp requires bucket_len > 0 and % 4 == 0 (got " +
                                    std::to_string(bucket_len) + ")");
    }
    if (is_dp2_tp4() && bucket_len > 256) {
        throw std::invalid_argument("dsv41: DP2xTP4 hetero DP prefill bucket_len capped at 256 (got " +
                                    std::to_string(bucket_len) + ")");
    }
    const bool is_real_rank = (slot >= 0 && slot != dummy_slot && valid_len > 0 && token_ids != nullptr);
    const int eff_slot = is_real_rank ? slot : dummy_slot;
    const int eff_valid = is_real_rank ? std::clamp(valid_len, 0, bucket_len) : 0;
    const int eff_start = is_real_rank ? start_off : 0;
    if (is_real_rank && ((eff_start & 1) != 0 || (eff_valid < bucket_len && (eff_valid & 1) != 0))) {
        throw std::invalid_argument("dsv41: prefill_slot_hetero_dp requires even start_off and even partial valid_len");
    }
    if (kv_.index_mirror && idx_mirror_slot_ == eff_slot) {
        idx_mirror_slot_ = -1;
    }
    if (is_real_rank && eff_start > 0 && host_kv_.enabled()) {
        host_kv_.truncate_slot_valid_len(eff_slot, eff_start);
    }
    const double t_all = now_ms();
    const int e_loc = ep_local_experts();
    const bool hbm_pf_ok = !is_dp2_tp4() && use_hbm_bf16_dense_ && use_hbm_fp8_moe_ &&
                           (use_tp8_moe_ || (e_loc >= 48 && e_loc <= 64)) && rt_.sram_usable() >= (45ull << 20);
    const bool use_pf256 = hbm_pf_ok && (cfg_.max_prefill_tokens >= kWinCap) && ((bucket_len % kWinCap) == 0);
    const bool use_pf128 = !use_pf256 && hbm_pf_ok && ((bucket_len % kWinSize) == 0);
    const int step_T = use_pf256 ? kWinCap : (use_pf128 ? kWinSize : bucket_len);

    Dsv41StepResult final_res;
    bool captured_final = false;
    std::vector<int32_t> chunk_toks(static_cast<size_t>(step_T), 0);
    std::vector<int32_t> chunk_dp_vl(static_cast<size_t>(std::max(1, dp_groups_n)), 0);

    for (int boff = 0; boff < bucket_len; boff += step_T) {
        const int loc_v = is_real_rank ? std::clamp(eff_valid - boff, 0, step_T) : 0;
        const bool chunk_real = is_real_rank && (loc_v > 0);
        const int run_slot = chunk_real ? eff_slot : dummy_slot;
        const int run_pos = chunk_real ? (eff_start + boff) : 0;
        std::fill(chunk_toks.begin(), chunk_toks.end(), 0);
        if (chunk_real) {
            std::memcpy(chunk_toks.data(), token_ids + boff, size_t(loc_v) * sizeof(int32_t));
        }
        for (int r = 0; r < dp_groups_n; ++r) {
            const int rv = (dp_valid_lens != nullptr) ? int(dp_valid_lens[r]) : bucket_len;
            chunk_dp_vl[size_t(r)] = std::clamp(rv - boff, 0, step_T);
        }
        const bool is_rank_final_chunk = chunk_real && is_final && (boff + loc_v == eff_valid);
        const bool want_dspark_seed = chunk_real && is_final && ((boff + loc_v) > (eff_valid - kWinSize));
        Dsv41StepResult step_res;
        if (use_pf256) {
            step_res = run_prefill_chunk(pf256_, kWinCap, run_slot, chunk_toks, run_pos, /*dp_mode=*/true,
                                         is_rank_final_chunk && copy_logits, /*compute_logits=*/is_rank_final_chunk,
                                         /*seed_dspark=*/want_dspark_seed, nullptr, nullptr, 0, nullptr,
                                         /*max_layers=*/40, replay_min_pos, /*sp4_mode=*/false, 0,
                                         /*valid_len_override=*/loc_v, chunk_dp_vl.data(), dp_groups_n);
        } else if (use_pf128) {
            step_res = run_prefill_chunk(pf128_, kWinSize, run_slot, chunk_toks, run_pos, /*dp_mode=*/true,
                                         is_rank_final_chunk && copy_logits, /*compute_logits=*/is_rank_final_chunk,
                                         /*seed_dspark=*/want_dspark_seed, nullptr, nullptr, 0, nullptr,
                                         /*max_layers=*/40, replay_min_pos, /*sp4_mode=*/false, 0,
                                         /*valid_len_override=*/loc_v, chunk_dp_vl.data(), dp_groups_n);
        } else {
            step_res = run_forward_dynamic(run_slot, chunk_toks, run_pos, /*is_prefill=*/true, /*dp_mode=*/true,
                                           is_rank_final_chunk && copy_logits, nullptr,
                                           /*compute_logits=*/is_rank_final_chunk, /*seed_dspark=*/want_dspark_seed,
                                           nullptr, 0, nullptr, /*max_layers=*/40, replay_min_pos,
                                           /*valid_len_override=*/chunk_real ? loc_v : 0);
        }
        if (is_rank_final_chunk) {
            final_res = std::move(step_res);
            captured_final = true;
        }
    }

    if (is_real_rank) {
        const int new_end = eff_start + eff_valid;
        if (int(comp_hist_[size_t(eff_slot)].size()) > new_end) {
            comp_hist_[size_t(eff_slot)].resize(size_t(new_end));
        }
        set_slot_kv_seq_len(eff_slot, new_end);
    }
    if (!captured_final) {
        final_res.next_token = 0;
        final_res.max_logit = 0.0f;
    }
    final_res.step_ms = now_ms() - t_all;
    return final_res;
}


}  // namespace g2m
