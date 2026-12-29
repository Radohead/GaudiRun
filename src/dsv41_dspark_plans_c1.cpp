// DSpark C1 single-stream primary verification and draft plan builders.
#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::prepare_dspark_c1() {
    if (!dspark_enabled_ && !dfly2_enabled_) throw std::runtime_error("dsv41: speculative drafter not enabled");
    auto& dc = dspark_c1_;
    if (dc.built) return;
    const uint64_t cp_c1_start = rt_.code_pool_used_bytes();

    c1_dense_1pass_ = 1;
    use_c1_async_engram_ = true;
    c1_kcap_stats_.enabled = false;
    c1_kcap_stats_.rank = cfg_.rank;
    c1_kcap_stats_.kcap = c1_sram_kcap_;
    if (cfg_.rank == 0) {
        std::printf("[dsv41] C1 A4 config: dense_1pass=%d sram_kcap=%d async_engram=%d kcap_stats=%d\n",
                    c1_dense_1pass_, c1_sram_kcap_, use_c1_async_engram_ ? 1 : 0,
                    c1_kcap_stats_.enabled ? 1 : 0);
    }

    // 1. Verify plans (T=6, slot 0, replicated AllReduce)
    dc.verify_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, kVerifyK),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, kVerifyK),
            t2(sc_.pre_mix_a, DType::F32, 4, kVerifyK),
        };
        dc.verify_embed->add_tpc_grid(k_.embed_init, t_em, {}, {uint32_t(40 * kVerifyK), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) dc.verify_embed->set_prof_tag("c1_embed");
        dc.verify_embed->prepare();
    }
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const uint32_t e_loc_u = uint32_t(ep_local_experts());
    const bool c1_sram_moe_capable = use_t2 && use_sram_fp8_moe_ && use_hbm_bf16_dense_ &&
                                     (use_tp4_moe_ || (e_loc_u >= 96u && e_loc_u <= 128u)) &&
                                     (rt_.sram_usable() >= kDsv41HighSramMinUsable);
    const bool zb_ep8_ok = use_t2 && use_hbm_fp8_moe_ && (hbm_fp8_layers_ == 40) && use_hbm_bf16_dense_;
    C1ZbF32Input c1_zb_in{};
    c1_zb_in.cfg_zero_bounce = use_c1_zero_bounce_;
    c1_zb_in.use_sram_moe = c1_sram_moe_capable;
    c1_zb_in.use_moe_fp8_143 = use_moe_fp8_143_;
    c1_zb_in.zb_ep8_ok = zb_ep8_ok;
    c1_zb_in.use_p4_fused_path = use_p4_fused_path_;
    c1_zb_in.use_tp4_dense = use_tp4_dense_;
    c1_zb_in.use_hcl_fp32 = use_hcl_fp32_;
    c1_zb_in.world_size = cfg_.world_size;
    c1_zb_in.zb_supports_f32_collectives = resolve_c1_zb_supports_f32_collectives(use_tp4_dense_, use_tp4_moe_);
    const C1ZbF32Decision c1_zb_dec = resolve_c1_zb_and_f32_collectives(c1_zb_in);
    dc.use_zero_bounce = c1_zb_dec.use_zero_bounce;
    dc.use_sram_moe = c1_zb_dec.keep_sram_moe;
    if (cfg_.rank == 0 && c1_zb_dec.f32_preempted_zb) {
        std::printf("[dsv41] C1: --hcl-fp32=1 disables BF16-only zero-bounce -> c1_ver_f32=%d (explicit precision-over-ZB policy)\n",
                    c1_zb_dec.c1_ver_f32 ? 1 : 0);
    }
    const uint64_t y_moe_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;

    dc.direct_shared = dc.use_zero_bounce && tp4_sh_direct();
    const int c1_sram_l0 = c1_zb_sram_start();
    const bool c1_defer_hc = use_tp4_dense_ && dc.use_zero_bounce && !use_fp8_shared_expert_;
    const bool c1_zb_mme = c1_defer_hc && use_c1_mega_mhc_ && use_moe_fp8_143_ &&
                           (hbm_fp8_layers_ > 0) && !cfg_.c1_exact_moe &&
                           (e_loc_u >= 16u) && ((e_loc_u & 3u) == 0u) &&
                           (k_.c1_zb_gather_qman != 0) &&
                           (mme_moe13_f8_t16_.signal_count > 0) && (mme_moe2_f8_t16_.signal_count > 0) &&
                           (!any_wht64_hbm() || mme_moe2_f8_t8_.signal_count > 0);
    uint64_t c1_qbase = 0ull;
    uint64_t c1_cfg_base = 0ull;
    uint64_t c1_lw_addr = 0ull;
    const uint32_t zb_eloc_c1 = use_tp_moe() ? 48u : e_loc_u;
    uint32_t kC1ZbQmanBytes = (zb_eloc_c1 > 64u) ? 65536u : 32768u;
    if (c1_zb_mme) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t e_half = (zb_eloc_c1 / 2u) & ~3u;
        const uint32_t e_b = zb_eloc_c1 - e_half;
        auto build_c1_zb_mme_variant = [&](bool wht64,
                                           std::unique_ptr<DirectDynMmeSet>& out_dset,
                                           uint64_t& out_qbase,
                                           uint64_t& out_cfg,
                                           uint64_t* out_lw,
                                           std::unique_ptr<DirectPlan>& out_exec) {
            // Allocate QMAN ECBs + cfg (+ optional layer_w table) inside SCAL hbm_pool (+0 B synapse_free!)
            out_dset = std::make_unique<DirectDynMmeSet>(rt_, 4u, 4u, /*max_code_bytes=*/kC1ZbQmanBytes + (out_lw ? 2048u : 1024u));
            if (rt_.device_tick_enabled()) out_dset->set_prof_tag(wht64 ? "c1_zb_mme_wht64" : "c1_zb_mme");
            out_dset->reset();
            out_qbase = out_dset->code_dev_addr();
            out_cfg   = out_qbase + kC1ZbQmanBytes;
            if (out_lw) {
                *out_lw = out_cfg + 512u;
                uint32_t tbl[40 * 4] = {};
                for (int l = 0; l < 40; ++l) {
                    tbl[l * 4 + 0] = uint32_t(fp8_w13_addr_[l]);
                    tbl[l * 4 + 1] = uint32_t(fp8_w13_addr_[l] >> 32);
                    tbl[l * 4 + 2] = uint32_t(fp8_w2_addr_[l]);
                    tbl[l * 4 + 3] = uint32_t(fp8_w2_addr_[l] >> 32);
                }
                rt_.pdma_h2d_sync(tbl, *out_lw, sizeof(tbl));
            }

            const MmeTemplate& tm2_zb = wht64 ? mme_moe2_f8_t8_ : mme_moe2_f8_t16_;
            uint32_t off_b = 0u;
            const DevMmeStageInfo s13_a = out_dset->init_device_stage(
                0u, mme_moe13_f8_t16_, out_qbase + off_b, e_half, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t base13_a_u32 = off_b / 4u;
            off_b += s13_a.total_bytes;

            const DevMmeStageInfo s13_b = out_dset->init_device_stage(
                1u, mme_moe13_f8_t16_, out_qbase + off_b, e_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
            const uint32_t base13_b_u32 = off_b / 4u;
            off_b += s13_b.total_bytes;

            const DevMmeStageInfo s2_a = out_dset->init_device_stage(
                2u, tm2_zb, out_qbase + off_b, e_half, /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
            const uint32_t base2_a_u32 = off_b / 4u;
            off_b += s2_a.total_bytes;

            const DevMmeStageInfo s2_b = out_dset->init_device_stage(
                3u, tm2_zb, out_qbase + off_b, e_b, /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
            const uint32_t base2_b_u32 = off_b / 4u;
            off_b += s2_b.total_bytes;
            if (off_b > kC1ZbQmanBytes) {
                throw std::runtime_error("dsv41: c1_zb_qman_buf overflow (" + std::to_string(off_b) + ")");
            }
            uint32_t chk4[4] = {};
            rt_.pdma_d2h_sync(out_qbase, chk4, sizeof(chk4));
            if ((chk4[1] >> 24) != 0x82u) {
                throw std::runtime_error("dsv41: c1_zb_qman_buf header verify failed");
            }

            constexpr uint32_t kC1MCap = 16u;
            const uint32_t kC1MCapW2 = wht64 ? 8u : 16u;
            const uint32_t x_str_u32   = uint32_t(uint64_t(kC1MCap) * uint64_t(kDim));
            const uint32_t y13_str_u32 = uint32_t(uint64_t(kC1MCap) * uint64_t(2u * F_loc) * 2ull);
            const uint32_t act_str_u32 = uint32_t(uint64_t(kC1MCapW2) * uint64_t(F_loc));
            const uint32_t y2_str_u32  = uint32_t(uint64_t(kC1MCapW2) * uint64_t(kDim) * 2ull);
            const uint32_t w13_str_u32 = uint32_t(uint64_t(2u * F_loc) * uint64_t(kDim));
            const uint32_t w2_str_u32  = uint32_t(uint64_t(kDim) * uint64_t(F_loc));
            uint32_t cfg_h[32] = {};
            cfg_h[0]  = base13_a_u32 + s13_a.off0_u32;
            cfg_h[1]  = base13_a_u32 + s13_a.off1_u32;
            cfg_h[2]  = base13_b_u32 + s13_b.off0_u32;
            cfg_h[3]  = base13_b_u32 + s13_b.off1_u32;
            cfg_h[4]  = base2_a_u32  + s2_a.off0_u32;
            cfg_h[5]  = base2_a_u32  + s2_a.off1_u32;
            cfg_h[6]  = base2_b_u32  + s2_b.off0_u32;
            cfg_h[7]  = base2_b_u32  + s2_b.off1_u32;
            cfg_h[8]  = uint32_t(sc_.moe_x_exp);
            cfg_h[9]  = uint32_t(sc_.moe_x_exp >> 32);
            cfg_h[10] = x_str_u32;
            cfg_h[11] = uint32_t(sc_.moe_y_w13);
            cfg_h[12] = uint32_t(sc_.moe_y_w13 >> 32);
            cfg_h[13] = y13_str_u32;
            cfg_h[14] = uint32_t(sc_.moe_act_exp);
            cfg_h[15] = uint32_t(sc_.moe_act_exp >> 32);
            cfg_h[16] = act_str_u32;
            cfg_h[17] = uint32_t(sc_.moe_y_w2);
            cfg_h[18] = uint32_t(sc_.moe_y_w2 >> 32);
            cfg_h[19] = y2_str_u32;
            cfg_h[20] = w13_str_u32;
            cfg_h[21] = w2_str_u32;
            cfg_h[22] = e_half;
            cfg_h[23] = zb_eloc_c1;
            cfg_h[24] = (zb_eloc_c1 < 96u) ? 1u : 0u;
            cfg_h[25] = use_tp_moe() ? e_loc_u : 0u;
            rt_.pdma_h2d_sync(cfg_h, out_cfg, sizeof(cfg_h));

            const uint32_t tp_sw_flags = use_tp_w13_tb() ? 0x1800u : (use_tp_moe() ? 0x800u : 0u);  // indirect_ge | optional fixed_m_plane
            const uint32_t sw_w2_bits = 0x600u | (wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : 0x100u);  // flat(0x400) | w13_hilo(0x200) | (wht ? 0x2000/0x4000 : w2_hilo 0x100)
            out_exec = std::make_unique<DirectPlan>(rt_);
            auto& zp = *out_exec;
            zp.add_dyn_mme(out_dset.get(), 0u, -1, 0, 3);  // w13[A] -> sob 0 (+2)
            zp.add_dyn_mme(out_dset.get(), 1u, -1, 1, 2);  // w13[B] -> sob 1 (+2)
            DirectTpcTensor t_swa[8] = {
                use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * kC1MCap, e_half)
                                : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, kC1MCap, e_half),
                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, F_loc, kC1MCapW2, e_half),
                t3(sc_.moe_exp_as, DType::F32, 64, kC1MCap, e_half),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 512u : 384u),
            };
            const uint32_t sw_psh = (e_half <= 24u) ? 2u : 1u;
            const uint32_t s_swa[3] = {f32_bits(kSwigluLimit), 0u, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swa, s_swa, {24u, 1, 1, 1, 1}, 0, 24, 0, 2u, 2,
                            0xa, {}, 0, {}, 3);
            DirectTpcTensor t_swb[8] = {
                use_tp_w13_tb() ? t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, F_loc, 2u * kC1MCap, e_b)
                                : t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, 2u * F_loc, kC1MCap, e_b),
                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_b),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t3(sc_.moe_act_exp + uint64_t(e_half) * act_str_u32, DType::U8, F_loc, kC1MCapW2, e_b),
                t3(sc_.moe_exp_as + uint64_t(e_half) * 64ull * uint64_t(kC1MCap) * 4ull, DType::F32, 64, kC1MCap, e_b),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 512u : 384u),
            };
            const uint32_t s_swb[3] = {f32_bits(kSwigluLimit), e_half, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swb, s_swb, {24u, 1, 1, 1, 1}, 0, 24, 1, 2u, 3,
                            0xa, {}, 0, {}, 2);
            zp.add_dyn_mme(out_dset.get(), 2u, 2, 4, 3);    // w2[A] -> sob 4 (+2)
            zp.add_dyn_mme(out_dset.get(), 3u, 3, 4, 2);    // w2[B] -> sob 4 (+2)
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, kC1MCapW2, zb_eloc_c1),
                t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                t3(sc_.moe_exp_as, DType::F32, 64, kC1MCap, zb_eloc_c1),
                t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                t2(y_moe_dst, DType::BF16, kDim, uint32_t(kVerifyK)),
                use_tp_moe() ? t1(sc_.moe_meta + 320ull * 4ull, DType::I32, 128u)
                             : t1(sc_.moe_meta, DType::I32, 384u),
            };
            const bool c1_packed_ag_init = is_dp2_tp4() && c1_use_ep8_ag();
            const uint32_t rd_acc_bit = (c1_direct_sh_owner() && !c1_packed_ag_init) ? 0x100u : 0u;
            const uint32_t rd_ind_bit = use_tp_moe() ? 0x800u : 0u;
            const uint32_t s_rd[2] = {2u | rd_acc_bit | (wht64 ? 0u : 0x200u) | rd_ind_bit, uint32_t(-1)};
            zp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(kVerifyK) << 2, 1, 1, 1, 1}, 0, 24, 4, 4u, -1,
                            0xa, {}, 0, {}, 3);
            if (rt_.device_tick_enabled()) zp.set_prof_tag(wht64 ? "c1_zb_mme_exec_wht64" : "c1_zb_mme_exec");
            zp.prepare();
        };
        const bool all_hbm_w = all_hbm_wht64();
        const bool mixed_hbm_w = mixed_hbm_wht64();
        build_c1_zb_mme_variant(all_hbm_w, dc.c1_zb_dyn_set, c1_qbase, c1_cfg_base, &c1_lw_addr, dc.c1_zb_mme_exec);
        dc.c1_zb_qman_bytes   = kC1ZbQmanBytes;
        dc.c1_zb_qman_addr    = c1_qbase;
        dc.c1_zb_cfg_addr     = c1_cfg_base;
        dc.c1_zb_layer_w_addr = c1_lw_addr;
        if (mixed_hbm_w) {
            build_c1_zb_mme_variant(true, dc.c1_zb_dyn_set_wht64, dc.c1_zb_qman_addr_wht64,
                                    dc.c1_zb_cfg_addr_wht64, nullptr, dc.c1_zb_mme_exec_wht64);
        }
        dc.use_c1_zb_mme = true;
    }
    const bool c1_ver_f32 = c1_zb_dec.c1_ver_f32;
    const bool c1_mega_seam_b = use_c1_mega_mhc_ && use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) &&
                                use_p4_fused_path_;
    const bool c1_ver_ag  = use_small_t_ag_ && (cfg_.world_size > 1) && !c1_ver_f32 &&
                            (use_tp4_dense_ || c1_mega_seam_b || !use_fp8_sh2_);
    dc.c1_ver_ag = c1_ver_ag;
    const bool t6_idx_cap = use_hbm_bf16_dense_ && (rt_.sram_usable() >= (45ull << 20)) &&
                            (kv_.max_cmp_r2 >= 8192) && (!kv_.compact_idx || kv_.index_mirror);
    dc.c1_fuse_pm_pre = use_t2 && dc.use_zero_bounce && rt_.chain_enabled() && use_tp4_dense_ && c1_mega_seam_b &&
                        t6_idx_cap && !use_fp8_wqa_ && !use_fp8_wkv_ && !use_fp8_shared_expert_ && !c1_ver_f32 &&
                        (k_.mega_mhc_s24 != 0);
    // W7.0 FG3b: DB-template B1_c1 hc_ffn/post_attn on ALL 4c 1M Track C configs (max_slots >= 16, host_offload),
    // reclaiming ~4.6 MiB on prod --max-slots 16 (and keeping --max-slots 64 cleanly <= 56 MiB & ev=0!).
    // On 8c and 4c 128K low-concurrency configs, keep B1_c1 100% static (0 per-layer PDMA patch overhead!).
    const bool c1_cp_tight = kv_.host_offload && !is_dp2_tp4() && (cfg_.max_slots >= 16);
    const bool use_c1_hc_db = c1_cp_tight && use_t2 && dc.use_zero_bounce && rt_.chain_enabled() && use_tp4_dense_ && c1_defer_hc;
    if (use_tp4_dense_ && c1_defer_hc) {
        if (use_c1_hc_db) {
            for (int db = 0; db < 2; ++db) {
                dc.verify_hc_ffn_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_hc_ffn(*dc.verify_hc_ffn_db[db], db, kVerifyK, /*db_patch=*/true);
                if (rt_.device_tick_enabled()) dc.verify_hc_ffn_db[db]->set_prof_tag("c1_hc_ffn_db" + std::to_string(db));
                dc.verify_hc_ffn_db[db]->prepare();
            }
        } else {
            for (int l = 0; l < 40; ++l) {
                dc.verify_hc_ffn[l] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_hc_ffn(*dc.verify_hc_ffn[l], l, kVerifyK, /*db_patch=*/false);
                if (rt_.device_tick_enabled()) dc.verify_hc_ffn[l]->set_prof_tag("c1_hc_ffn_L" + std::to_string(l));
                dc.verify_hc_ffn[l]->prepare();
            }
        }
    }
    uint64_t c1_sram_qbase = 0ull;
    uint64_t c1_sram_cfg_base = 0ull;
    uint32_t c1_sram_qman_bytes = 0u;
    if (dc.use_zero_bounce && c1_sram_l0 < 40 && use_tp4_moe_) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        constexpr uint32_t k_sram = 36u;
        constexpr uint32_t n_b13  = 9u;
        constexpr uint32_t n_b2   = 5u;
        constexpr uint32_t kSramQmanB = 98304u;
        dc.c1_sram_tp4_dyn_set = std::make_unique<DirectDynMmeSet>(rt_, n_b13 + n_b2, n_b13 + n_b2, kSramQmanB + 1024u);
        if (rt_.device_tick_enabled()) dc.c1_sram_tp4_dyn_set->set_prof_tag("c1_sram_tp4");
        dc.c1_sram_tp4_dyn_set->reset();
        c1_sram_qbase      = dc.c1_sram_tp4_dyn_set->code_dev_addr();
        c1_sram_cfg_base   = c1_sram_qbase + kSramQmanB;
        c1_sram_qman_bytes = kSramQmanB;
        dc.c1_sram_tp4_qman_addr  = c1_sram_qbase;
        dc.c1_sram_tp4_cfg_addr   = c1_sram_cfg_base;
        dc.c1_sram_tp4_qman_bytes = kSramQmanB;

        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t kW13SlotB = uint64_t(2u * F_loc) * uint64_t(kDim);
        const uint64_t kW2SlotB  = uint64_t(kDim) * uint64_t(F_loc);
        const uint64_t s_w13[2]  = {sb, sb + 4ull * kW13SlotB};
        const uint64_t s_w2[2]   = {s_w13[n_b13 & 1u], s_w13[(n_b13 & 1u) ^ 1u]};

        const int s_mme13_penult = int(2u * n_b13 - 2u);
        const int s_mme13_last   = int(2u * n_b13 - 1u);
        const int s_deq2_base    = int(2u * n_b13 + 1u);
        const int s_mme2_base    = s_deq2_base + int(n_b2);
        const int s_swb          = s_mme2_base + int(n_b2 > 2u ? (n_b2 - 2u) : 0u);
        const int s_w2_tail      = s_swb + 1;

        uint32_t cfg_h[64] = {};
        uint32_t off_b = 0u;
        for (uint32_t b = 0; b < n_b13; ++b) {
            const uint32_t f_buf = ((b & 1u) == 0u) ? 3u : 2u;
            const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                            : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
            const DevMmeStageInfo si = dc.c1_sram_tp4_dyn_set->init_device_stage(
                b, mme_moe13_f8_t8_, c1_sram_qbase + off_b, 4u, /*has_wait=*/true, 24u, f_buf,
                rt_.sob_base() + uint32_t(s_mme));
            cfg_h[b]       = off_b / 4u + si.off0_u32;
            cfg_h[12u + b] = off_b / 4u + si.off1_u32;
            off_b += si.total_bytes;
        }
        for (uint32_t p = 0; p < n_b2; ++p) {
            const uint32_t f_buf = (((n_b13 + p) & 1u) == 0u) ? 3u : 2u;
            const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
            const DevMmeStageInfo si = dc.c1_sram_tp4_dyn_set->init_device_stage(
                n_b13 + p, mme_moe2_f8_t8_, c1_sram_qbase + off_b, 8u, /*has_wait=*/true, 24u, f_buf,
                rt_.sob_base() + uint32_t(s_mme));
            cfg_h[24u + p] = off_b / 4u + si.off0_u32;
            cfg_h[30u + p] = off_b / 4u + si.off1_u32;
            off_b += si.total_bytes;
        }
        if (off_b > kSramQmanB) {
            throw std::runtime_error("dsv41: c1_sram_tp4 qman overflow (" + std::to_string(off_b) + ")");
        }
        cfg_h[36] = uint32_t(sc_.moe_x_exp);
        cfg_h[37] = uint32_t(sc_.moe_x_exp >> 32);
        cfg_h[38] = uint32_t(8ull * uint64_t(kDim));
        cfg_h[39] = uint32_t(sc_.moe_y_w13);
        cfg_h[40] = uint32_t(sc_.moe_y_w13 >> 32);
        cfg_h[41] = uint32_t(8ull * uint64_t(2u * F_loc) * 2ull);
        cfg_h[42] = uint32_t(sc_.moe_act_exp);
        cfg_h[43] = uint32_t(sc_.moe_act_exp >> 32);
        cfg_h[44] = uint32_t(8ull * uint64_t(F_loc));
        cfg_h[45] = uint32_t(sc_.moe_y_w2);
        cfg_h[46] = uint32_t(sc_.moe_y_w2 >> 32);
        cfg_h[47] = uint32_t(8ull * uint64_t(kDim) * 2ull);
        cfg_h[48] = uint32_t(s_w13[0]);
        cfg_h[49] = uint32_t(s_w13[0] >> 32);
        cfg_h[50] = uint32_t(kW13SlotB);
        cfg_h[51] = uint32_t(s_w13[1]);
        cfg_h[52] = uint32_t(s_w13[1] >> 32);
        cfg_h[53] = n_b13;
        cfg_h[54] = uint32_t(s_w2[0]);
        cfg_h[55] = uint32_t(s_w2[0] >> 32);
        cfg_h[56] = uint32_t(kW2SlotB);
        cfg_h[57] = uint32_t(s_w2[1]);
        cfg_h[58] = uint32_t(s_w2[1] >> 32);
        cfg_h[59] = n_b2;
        cfg_h[60] = k_sram;
        rt_.pdma_h2d_sync(cfg_h, c1_sram_cfg_base, sizeof(cfg_h));
    }
    const bool use_c1_pa_db = c1_cp_tight && use_t2 && dc.use_zero_bounce && rt_.chain_enabled() && use_tp4_dense_ && c1_defer_hc &&
                              use_c1_mega_mhc_;
    if (use_c1_pa_db) {
        if (c1_zb_mme && hbm_fp8_layers_ > 0) {
            for (int db = 0; db < 2; ++db) {
                dc.verify_post_attn_mme_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*dc.verify_post_attn_mme_db[db], std::min(hbm_fp8_layers_ - 1, db),
                                            /*B_local=*/1, /*c1_zb_sram=*/false, false, false, 0, 0u, 0u,
                                            /*db_patch=*/true, /*for_dp=*/false, /*defer_hc_ffn=*/true,
                                            /*c1_zb_mme=*/true, c1_qbase, c1_cfg_base, 0, c1_lw_addr, kC1ZbQmanBytes);
                if (rt_.device_tick_enabled()) {
                    dc.verify_post_attn_mme_db[db]->set_prof_tag("c1_pa_mme_db" + std::to_string(db));
                }
                dc.verify_post_attn_mme_db[db]->prepare();
            }
        }
        if (c1_sram_l0 < 40) {
            for (int db = 0; db < 2; ++db) {
                dc.verify_post_attn_sram_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*dc.verify_post_attn_sram_db[db], std::min(39, c1_sram_l0 + db),
                                            /*B_local=*/1, /*c1_zb_sram=*/true, false, false, 0, 0u, 0u,
                                            /*db_patch=*/true, /*for_dp=*/false, /*defer_hc_ffn=*/true,
                                            /*c1_zb_mme=*/false,
                                            use_tp4_moe_ ? c1_sram_qbase : 0ull,
                                            use_tp4_moe_ ? c1_sram_cfg_base : 0ull,
                                            0, 0ull, use_tp4_moe_ ? c1_sram_qman_bytes : 32768u);
                if (rt_.device_tick_enabled()) {
                    dc.verify_post_attn_sram_db[db]->set_prof_tag("c1_pa_sram_db" + std::to_string(db));
                }
                dc.verify_post_attn_sram_db[db]->prepare();
            }
        }
    }
    for (int l = 0; l < 40; ++l) {
        if (is_dp2_tp4() && dp_rank_ == 1) {
            const bool fuse_pm_g1 = dc.c1_fuse_pm_pre && (l > 0) && (l != 1) && (l != 14);
            dc.verify_pre_g1[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre_g1(*dc.verify_pre_g1[l], l, kVerifyK, fuse_pm_g1);
            if (rt_.device_tick_enabled()) dc.verify_pre_g1[l]->set_prof_tag("c1_pre_g1_L" + std::to_string(l));
            dc.verify_pre_g1[l]->prepare();
        }
        if (use_tp4_dense_) {
            const bool pa_covered_mme  = use_c1_pa_db && c1_zb_mme && (l < hbm_fp8_layers_);
            const bool pa_covered_sram = use_c1_pa_db && dc.use_zero_bounce && (l >= c1_sram_l0);
            if (!pa_covered_mme && !pa_covered_sram) {
                const bool is_sram_l = dc.use_zero_bounce && l >= c1_sram_l0;
                const bool is_mme_l  = c1_zb_mme && (l < hbm_fp8_layers_);
                const bool l_wht_mme = is_mme_l && layer_uses_wht64(l) && (dc.c1_zb_mme_exec_wht64 != nullptr);
                dc.verify_post_attn[l] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*dc.verify_post_attn[l], l, /*B_local=*/1,
                                            is_sram_l,
                                            false, false, 0, 0u, 0u, false, false, c1_defer_hc,
                                            is_mme_l,
                                            (is_sram_l && use_tp4_moe_) ? c1_sram_qbase
                                                                        : (l_wht_mme ? dc.c1_zb_qman_addr_wht64 : c1_qbase),
                                            (is_sram_l && use_tp4_moe_) ? c1_sram_cfg_base
                                                                        : (l_wht_mme ? dc.c1_zb_cfg_addr_wht64 : c1_cfg_base),
                                            0,
                                            (is_sram_l && use_tp4_moe_) ? 0ull : c1_lw_addr,
                                            (is_sram_l && use_tp4_moe_) ? c1_sram_qman_bytes : kC1ZbQmanBytes);
                if (rt_.device_tick_enabled()) dc.verify_post_attn[l]->set_prof_tag("c1_post_attn_L" + std::to_string(l));
                dc.verify_post_attn[l]->prepare();
            }
        }
        if (dc.use_zero_bounce) {
            if (!dc.direct_shared) {
                dc.verify_shared_dn[l] = std::make_unique<DirectPlan>(rt_);
                // On c1_zb_mode==1 (l<c1_sram_l0), sh13 overlapped behind vMoE; on SRAM layers run full sh13+sw+sh2 behind HCL!
                emit_verify_layer_shared(*dc.verify_shared_dn[l], l, kVerifyK,
                                         /*skip_sh13=*/(l < c1_sram_l0));
                if (rt_.device_tick_enabled()) dc.verify_shared_dn[l]->set_prof_tag("c1_shared_dn_L" + std::to_string(l));
                dc.verify_shared_dn[l]->prepare();
            }
        } else if (dc.use_sram_moe) {
            dc.verify_shared_up_g[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared_up_gather(*dc.verify_shared_up_g[l], l, kVerifyK);
            dc.verify_shared_up_g[l]->prepare();

            dc.verify_shared_dn[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared_dn(*dc.verify_shared_dn[l], l, kVerifyK);
            dc.verify_shared_dn[l]->prepare();
        } else {
            auto& dl = dc.verify_layers[l];
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared(*dl.shared, l, kVerifyK, /*skip_sh13=*/!use_tp4_dense_ && use_hbm_bf16_dense_);
            dl.shared->prepare();
        }
    }
    if (dc.use_zero_bounce) {
        if (c1_sram_l0 < 40 && use_tp4_moe_) {
            const int l_sram = c1_sram_l0;
            const uint32_t F_loc = uint32_t(moe_inter_dim());
            constexpr uint32_t k_sram = 36u;
            constexpr uint32_t n_b13  = 9u;
            constexpr uint32_t n_b2   = 5u;
            const uint32_t m_cap = 8u;
            const uint64_t sb = align4k_u(rt_.sram_base());
            const uint64_t kW13SlotB  = uint64_t(2u * F_loc) * uint64_t(kDim);
            const uint64_t s_w13[2]   = {sb, sb + 4ull * kW13SlotB};
            const uint64_t s_w2[2]    = {s_w13[n_b13 & 1u], s_w13[(n_b13 & 1u) ^ 1u]};
            const uint64_t y13_stride = uint64_t(m_cap) * uint64_t(2u * F_loc) * 2ull;
            const uint32_t e_all      = uint32_t(40 - l_sram) * e_loc_u;
            const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
            const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
            const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
            const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];

            const int s_mme13_penult = int(2u * n_b13 - 2u);
            const int s_mme13_last   = int(2u * n_b13 - 1u);
            const int s_swa          = int(2u * n_b13);
            const int s_deq2_base    = int(2u * n_b13 + 1u);
            const int s_mme2_base    = s_deq2_base + int(n_b2);
            const int s_swb          = s_mme2_base + int(n_b2 > 2u ? (n_b2 - 2u) : 0u);
            const int s_w2_tail      = s_swb + 1;

            dc.c1_zb_w13 = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *dc.c1_zb_w13;
                if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                for (uint32_t b = 0; b < n_b13; ++b) {
                    const uint32_t buf = b & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(b);
                    const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                                    : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
                    const int w_deq = (b < 2u) ? -1 : int(n_b13 + (b - 2u));
                    const uint32_t c_deq = (b < 2u) ? 0u : 2u;

                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                        t1(sc_.moe_meta, DType::I32, 128u),
                        t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                    };
                    const uint32_t sd[3] = {b * 4u, 4u, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq, 0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(dc.c1_sram_tp4_dyn_set.get(), b, s_deq, s_mme, f_buf);
                }

                const uint32_t k_swa = (n_b13 - 2u) * 4u;  // 28
                DirectTpcTensor t_swa[8] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, m_cap, k_swa),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                };
                const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, 0u};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {k_swa, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swa);

                for (uint32_t p = 0; p < n_b2; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (((n_b13 + p) & 1u) == 0u) ? 3 : 2;
                    const int s_deq = s_deq2_base + int(p);
                    const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
                    const int w_deq = (p == 0u) ? s_mme13_penult
                                    : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));

                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                        t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, 128u),
                        t3(s_w2[buf], DType::U8, kDim, F_loc, 8u),
                    };
                    const uint32_t sd[3] = {p * 8u, 8u, 2u};
                    pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                                    0, 24, w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(dc.c1_sram_tp4_dyn_set.get(), n_b13 + p, s_deq, s_mme, f_buf);

                    if (p == 1u) {
                        const uint32_t k_rem = k_sram - k_swa;  // 8
                        DirectTpcTensor t_swb[8] = {
                            t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2u * F_loc, m_cap, k_rem),
                            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                            t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                            t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                            t2(sc_.moe_meta, DType::I32, 128u, 2u),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                        };
                        const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, k_rem, 1u};
                        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {2u * k_rem, 1, 1, 1, 1},
                                        0, 24, -1, 0u, s_swb);
                    }
                }

                const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
                DirectTpcTensor t_rd[7] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, k_sram),
                    t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                    t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                    t2(y_moe_dst, DType::BF16, kDim, uint32_t(kVerifyK)),
                    t1(sc_.moe_meta, DType::I32, 128u),
                };
                const uint32_t s_rd[2] = {2u | c1_rd_acc | 0x800u /*indirect_ge=1*/, 0u};
                pl.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(kVerifyK) << 2, 1, 1, 1, 1},
                                0, 24, s_w2_tail, 4u, -1, 0xa, {}, 0, {}, 3);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("c1_zb_sram_tp4");
                pl.prepare();
            }
            if (any_wht64_sram()) {
                dc.c1_zb_w13_wht64 = std::make_unique<DirectPlan>(rt_);
                auto& pl = *dc.c1_zb_w13_wht64;
                if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                const uint64_t kW2SlotB = uint64_t(kDim) * uint64_t(F_loc);
                const uint32_t ks_wht = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, /*write_cscale=*/false, /*slot_idx=*/0);
                for (uint32_t b = 0; b < n_b13; ++b) {
                    const uint32_t buf = b & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(b);
                    const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                                    : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
                    const int w_deq = (b < 2u) ? -1 : int(n_b13 + (b - 2u));
                    const uint32_t c_deq = (b < 2u) ? 0u : 2u;

                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                        t1(sc_.moe_meta, DType::I32, 128u),
                        t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                    };
                    const uint32_t sd[3] = {b * 4u, 4u, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq, 0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(dc.c1_sram_tp4_dyn_set.get(), b, s_deq, s_mme, f_buf);
                }

                const uint32_t k_swa = (n_b13 - 2u) * 4u;  // 28
                DirectTpcTensor t_swa[8] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, m_cap, k_swa),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                };
                const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_)};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {k_swa, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swa);

                for (uint32_t p = 0; p < n_b2; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (((n_b13 + p) & 1u) == 0u) ? 3 : 2;
                    const int s_deq = s_deq2_base + int(p);
                    const int s_tmp = s_w2_tail + 1 + int(p);
                    const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
                    const int w_deq = (p == 0u) ? s_mme13_penult
                                    : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));

                    for (uint32_t s = 0; s < 8u; ++s) {
                        DirectTpcTensor td[5] = {
                            t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                            t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                            t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                            t1(sc_.moe_meta, DType::I32, 128u),
                            t2(s_w2[buf] + uint64_t(s) * kW2SlotB, DType::U8, kDim, F_loc),
                        };
                        const uint32_t sd[3] = {0u, p * 8u + s, ks_wht};
                        const int ws = (s == 0u) ? w_deq : ((s == 7u) ? s_tmp : -1);
                        const uint32_t wc = (s == 0u) ? 2u : ((s == 7u) ? (7u * 24u) : 0u);
                        const int ss = (s == 7u) ? s_deq : s_tmp;
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1},
                                        0, 24, ws, wc, ss, 0xa, {}, 0, {}, f_buf);
                    }
                    pl.add_dyn_mme(dc.c1_sram_tp4_dyn_set.get(), n_b13 + p, s_deq, s_mme, f_buf);

                    if (p == 1u) {
                        const uint32_t k_rem = k_sram - k_swa;  // 8
                        DirectTpcTensor t_swb[8] = {
                            t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2u * F_loc, m_cap, k_rem),
                            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                            t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                            t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                            t2(sc_.moe_meta, DType::I32, 128u, 2u),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                        };
                        const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, k_rem, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 1u};
                        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {2u * k_rem, 1, 1, 1, 1},
                                        0, 24, -1, 0u, s_swb);
                    }
                }

                const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
                DirectTpcTensor t_rd[7] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, k_sram),
                    t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                    t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                    t2(y_moe_dst, DType::BF16, kDim, uint32_t(kVerifyK)),
                    t1(sc_.moe_meta, DType::I32, 128u),
                };
                const uint32_t s_rd[2] = {2u | c1_rd_acc | 0x800u /*indirect_ge=1*/, 0u};
                pl.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(kVerifyK) << 2, 1, 1, 1, 1},
                                0, 24, s_w2_tail, 4u, -1, 0xa, {}, 0, {}, 3);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("c1_zb_sram_tp4_wht64");
                pl.prepare();
            }
            dc.c1_zb_w2.reset();
            dc.c1_zb_reduce_ovf.reset();
        } else if (c1_sram_l0 < 40) {
            const int l_sram = c1_sram_l0;
            const uint32_t k_sram = uint32_t(c1_sram_kcap_);
            const uint32_t p_sram = k_sram / 2u;
            const uint32_t m_cap = 8u;
            const bool c1_w2_hilo = use_moe_w2_hilo_ && (mme_moe2_f8_t16_.signal_count > 0);
            const uint32_t m_cap_w2 = c1_w2_hilo ? 16u : 8u;
            const MmeTemplate& tm2 = c1_w2_hilo ? mme_moe2_f8_t16_ : mme_moe2_f8_t8_;
            const uint32_t sw_hilo = c1_w2_hilo ? 0x100u : 0u;
            const uint32_t rd_hilo = c1_w2_hilo ? 0x200u : 0u;
            const uint64_t sb = align4k_u(rt_.sram_base());
            constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
            constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);
            const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
            const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
            const uint64_t x_stride      = uint64_t(m_cap) * uint64_t(kDim);
            const uint64_t y13_stride    = uint64_t(m_cap) * uint64_t(2 * kInterDim) * 2ull;
            const uint64_t a_stride      = uint64_t(m_cap_w2) * uint64_t(kInterDim);
            const uint64_t y2_stride     = uint64_t(m_cap_w2) * uint64_t(kDim) * 2ull;
            const uint32_t e_all         = uint32_t(40 - l_sram) * e_loc_u;
            const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
            const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
            const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
            const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];

            // Single Fused Zero-Bounce C1 SRAM MoE DirectPlan (P9-1 v3 + Wave 1B: mme13[k-1] || deq2[0] ping-pong overlap!)
            const int s_mme13_penult = int(2u * k_sram - 2u);
            const int s_mme13_last   = int(2u * k_sram - 1u);
            const int s_swa          = int(2u * k_sram);
            const int s_deq2_base    = int(2u * k_sram + 1u);
            const int s_mme2_base    = s_deq2_base + int(p_sram);
            const int s_swb          = s_mme2_base + int(p_sram > 2u ? (p_sram - 2u) : 0u);
            const int s_w2_tail      = s_swb + 1;
            const int s_ovf_up       = s_swb + 2;

            dc.c1_zb_w13 = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *dc.c1_zb_w13;
                if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                for (uint32_t k = 0; k < k_sram; ++k) {
                    const uint32_t buf = k & 1u;
                    const int s_deq = int(k);
                    const int s_mme = (k + 2u < k_sram) ? int(k_sram + k)
                                    : ((k + 2u == k_sram) ? s_mme13_penult : s_mme13_last);
                    const int w_deq = (k < 2u) ? -1 : int(k_sram + (k - 2u));
                    const uint32_t c_deq = (k < 2u) ? 0u : mme_moe13_f8_t8_.signal_count;

                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc_u),
                        t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                    };
                    const uint32_t sd[3] = {0u, k, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq);
                    pl.end_mme_stage();
                    pl.add_mme(mme_moe13_f8_t8_, sc_.moe_x_exp + uint64_t(k) * x_stride,
                               s_w13[buf], sc_.moe_y_w13 + uint64_t(k) * y13_stride,
                               0, s_deq, 24u, s_mme);
                }

                // Wave A SwiGLU (experts 0..k_sram-3): completely hidden behind mme13[k_sram-2, k_sram-1]!
                const uint32_t k_swa = k_sram - 2u;
                DirectTpcTensor t_swa[8] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, k_swa),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2, e_loc_u),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                };
                const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, 0x400u | sw_hilo | 2u};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {24u, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swa);

                for (uint32_t p = 0; p < p_sram; ++p) {
                    const uint32_t buf = p & 1u;
                    const int s_deq = s_deq2_base + int(p);
                    const int s_mme = (p + 2u < p_sram) ? (s_mme2_base + int(p)) : s_w2_tail;
                    // Ping-pong overlap: deq2[0] uses s_w2_pair[0] (=s_w13[0]) -> wait ONLY mme13[k-2],
                    // overlapping 100% with mme13[k-1]! deq2[1] uses s_w2_pair[1] (=s_w13[1]) -> wait mme13[k-1].
                    const int w_deq = (p == 0u) ? s_mme13_penult
                                    : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));
                    const uint32_t c_deq = (p < 2u) ? mme_moe13_f8_t8_.signal_count
                                                    : (2u * tm2.signal_count);

                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc_u),
                        t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                    };
                    const uint32_t sd[2] = {p * 2u, 3u};
                    pl.add_tpc_grid(k_.mxfp4_deq2_f8_143, td, sd, {20u * 3u * 2u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq);
                    pl.end_mme_stage();
                    const uint32_t k0 = p * 2u;
                    const uint32_t k1 = p * 2u + 1u;
                    pl.add_mme(tm2, sc_.moe_act_exp + uint64_t(k0) * a_stride,
                               s_w2_pair[buf], sc_.moe_y_w2 + uint64_t(k0) * y2_stride,
                               0, s_deq, 24u, s_mme);
                    pl.add_mme(tm2, sc_.moe_act_exp + uint64_t(k1) * a_stride,
                               s_w2_pair[buf] + kW2Bytes, sc_.moe_y_w2 + uint64_t(k1) * y2_stride,
                               0, -1, 0u, s_mme);

                    // Wave B SwiGLU (last 2 experts k_sram-2, k_sram-1): guaranteed after mme13[k-1] via deq2[1], hidden behind mme2[0..1]!
                    if (p == 1u) {
                        DirectTpcTensor t_swb[8] = {
                            t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2 * kInterDim, m_cap, 2u),
                            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_meta, DType::I32, 128u, 2u),
                            t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2, e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                        };
                        const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, 2u, 0x400u | sw_hilo | 3u};
                        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {24u, 1, 1, 1, 1},
                                        0, 24, -1, 0u, s_swb);
                    }
                }

                // Overlap conditional overflow up+dn on idle TPCs behind final W2 MME pair (0 us on >95% layers!)
                const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                if (use_moe_fp8_143_) {
                    const uint64_t ovf_act_f8 = sc_.moe_act;
                    const uint64_t ovf_act_sc =
                        align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kTopK) * uint64_t(kVerifyK));
                    DirectTpcTensor t_up[11] = {
                        t2(sc_.x_glob_fp8, DType::U8, kDim, uint32_t(kVerifyK)),
                        t2(sc_.moe_x_scale, DType::F32, 64u, uint32_t(kVerifyK)),
                        t2(sc_.moe_grp, DType::I32, 384, 4),
                        t1(sc_.moe_route_cnt, DType::I32, 64),
                        t2(sc_.top_w, DType::F32, kTopK, uint32_t(kVerifyK)),
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                        t3(ovf_act_f8, DType::U8, kInterDim, kTopK, uint32_t(kVerifyK)),
                        t3(ovf_act_sc, DType::F32, 32u, kTopK, uint32_t(kVerifyK)),
                    };
                    pl.add_tpc_grid(k_.mxfp4_vmoe_f8_up, t_up, s_lim, {24u, 1, 1, 1, 1}, 0, 24, -1, 0u, s_ovf_up);

                    DirectTpcTensor t_dn[9] = {
                        t3(ovf_act_f8, DType::U8, kInterDim, kTopK, uint32_t(kVerifyK)),
                        t3(ovf_act_sc, DType::F32, 32u, kTopK, uint32_t(kVerifyK)),
                        t2(sc_.moe_grp, DType::I32, 384, 4),
                        t1(sc_.moe_route_cnt, DType::I32, 64),
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                        t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, uint32_t(kVerifyK)),
                    };
                    pl.add_tpc_grid(k_.mxfp4_vmoe_f8_dn, t_dn, {}, {24u, 1, 1, 1, 1}, 0, 24, s_ovf_up, 24u, s_w2_tail);
                } else {
                    DirectTpcTensor t_up[7] = {
                        t2(sc_.x_norm, DType::BF16, kDim, uint32_t(kVerifyK)),
                        t2(sc_.moe_grp, DType::I32, 384, 4),
                        t1(sc_.moe_route_cnt, DType::I32, 64),
                        t2(sc_.top_w, DType::F32, kTopK, uint32_t(kVerifyK)),
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, uint32_t(kVerifyK)),
                    };
                    pl.add_tpc_grid(k_.mxfp4_vmoe_up, t_up, s_lim, {24u, 1, 1, 1, 1}, 0, 24, -1, 0u, s_ovf_up);

                    DirectTpcTensor t_dn[6] = {
                        t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, uint32_t(kVerifyK)),
                        t2(sc_.moe_grp, DType::I32, 384, 4),
                        t1(sc_.moe_route_cnt, DType::I32, 64),
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, uint32_t(kVerifyK)),
                    };
                    pl.add_tpc_grid(k_.mxfp4_vmoe_dn, t_dn, {}, {24u, 1, 1, 1, 1}, 0, 24, s_ovf_up, 24u, s_w2_tail);
                }

                const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
                const DType zb_y_dt = c1_ver_f32 ? DType::F32 : DType::BF16;
                const uint32_t zb_rd_f32 = c1_ver_f32 ? 0x400u : 0u;
                DirectTpcTensor t_rd[10] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2, e_loc_u),
                    t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                    t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                    t2(y_moe_dst, zb_y_dt, kDim, uint32_t(kVerifyK)),
                    t1(sc_.moe_meta, DType::I32, 384u),
                    t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, uint32_t(kVerifyK)),
                    t2(sc_.idx_glob, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t1(sc_.moe_route_cnt, DType::I32, 64),
                };
                const uint32_t s_rd[2] = {2u | c1_rd_acc | rd_hilo | zb_rd_f32 | 0x800u /*indirect_ge=1*/, 0u};
                pl.add_tpc_grid(k_.moe_mme_reduce_f8_ovf, t_rd, s_rd, {uint32_t(kVerifyK) << 2, 1, 1, 1, 1},
                                0, 24, s_w2_tail, 4u * tm2.signal_count + 24u, -1);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("c1_zb_sram_moe");
                pl.prepare();
            }
            if (any_wht64_sram()) {
                dc.c1_zb_w13_wht64 = std::make_unique<DirectPlan>(rt_);
                auto& pl = *dc.c1_zb_w13_wht64;
                if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                const uint32_t m_cap_w2_w = 8u;
                const MmeTemplate& tm2_w = mme_moe2_f8_t8_;
                const uint64_t a_stride_w  = uint64_t(m_cap_w2_w) * uint64_t(kInterDim);
                const uint64_t y2_stride_w = uint64_t(m_cap_w2_w) * uint64_t(kDim) * 2ull;
                const uint32_t ks_wht = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, /*write_cscale=*/false, /*slot_idx=*/0);
                for (uint32_t k = 0; k < k_sram; ++k) {
                    const uint32_t buf = k & 1u;
                    const int s_deq = int(k);
                    const int s_mme = (k + 2u < k_sram) ? int(k_sram + k)
                                    : ((k + 2u == k_sram) ? s_mme13_penult : s_mme13_last);
                    const int w_deq = (k < 2u) ? -1 : int(k_sram + (k - 2u));
                    const uint32_t c_deq = (k < 2u) ? 0u : mme_moe13_f8_t8_.signal_count;

                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc_u),
                        t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                    };
                    const uint32_t sd[3] = {0u, k, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq);
                    pl.end_mme_stage();
                    pl.add_mme(mme_moe13_f8_t8_, sc_.moe_x_exp + uint64_t(k) * x_stride,
                               s_w13[buf], sc_.moe_y_w13 + uint64_t(k) * y13_stride,
                               0, s_deq, 24u, s_mme);
                }

                const uint32_t k_swa = k_sram - 2u;
                DirectTpcTensor t_swa[8] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, k_swa),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2_w, e_loc_u),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                };
                const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 0x400u | 2u};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {24u, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swa);

                for (uint32_t p = 0; p < p_sram; ++p) {
                    const uint32_t buf = p & 1u;
                    const int s_deq = s_deq2_base + int(p);
                    const int s_mme = (p + 2u < p_sram) ? (s_mme2_base + int(p)) : s_w2_tail;
                    const int w_deq = (p == 0u) ? s_mme13_penult
                                    : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));
                    const uint32_t c_deq = (p < 2u) ? mme_moe13_f8_t8_.signal_count
                                                    : (2u * tm2_w.signal_count);
                    const uint32_t k0 = p * 2u;
                    const uint32_t k1 = p * 2u + 1u;
                    DirectTpcTensor td0[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc_u),
                        t2(s_w2_pair[buf], DType::U8, kDim, kInterDim),
                    };
                    const uint32_t sd0[3] = {0u, k0, ks_wht};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td0, sd0, {20u * 3u, 1, 1, 1, 1},
                                    0, 24, w_deq, c_deq, s_deq);
                    DirectTpcTensor td1[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc_u),
                        t2(s_w2_pair[buf] + kW2Bytes, DType::U8, kDim, kInterDim),
                    };
                    const uint32_t sd1[3] = {0u, k1, ks_wht};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td1, sd1, {20u * 3u, 1, 1, 1, 1},
                                    0, 24, -1, 0u, s_deq);
                    pl.end_mme_stage();
                    pl.add_mme(tm2_w, sc_.moe_act_exp + uint64_t(k0) * a_stride_w,
                               s_w2_pair[buf], sc_.moe_y_w2 + uint64_t(k0) * y2_stride_w,
                               0, s_deq, 48u, s_mme);
                    pl.add_mme(tm2_w, sc_.moe_act_exp + uint64_t(k1) * a_stride_w,
                               s_w2_pair[buf] + kW2Bytes, sc_.moe_y_w2 + uint64_t(k1) * y2_stride_w,
                               0, -1, 0u, s_mme);

                    if (p == 1u) {
                        DirectTpcTensor t_swb[8] = {
                            t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2 * kInterDim, m_cap, 2u),
                            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_meta, DType::I32, 128u, 2u),
                            t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2_w, e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                        };
                        const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, 2u, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 0x400u | 3u};
                        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {24u, 1, 1, 1, 1},
                                        0, 24, -1, 0u, s_swb);
                    }
                }

                // Overflow (>k_sram experts): use exact BF16 mxfp4_vmoe_up/dn (reads raw MXFP4, never rotated w2_c_code!)
                const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                DirectTpcTensor t_up[7] = {
                    t2(sc_.x_norm, DType::BF16, kDim, uint32_t(kVerifyK)),
                    t2(sc_.moe_grp, DType::I32, 384, 4),
                    t1(sc_.moe_route_cnt, DType::I32, 64),
                    t2(sc_.top_w, DType::F32, kTopK, uint32_t(kVerifyK)),
                    t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                    t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                    t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, uint32_t(kVerifyK)),
                };
                pl.add_tpc_grid(k_.mxfp4_vmoe_up, t_up, s_lim, {24u, 1, 1, 1, 1}, 0, 24, -1, 0u, s_ovf_up);
                DirectTpcTensor t_dn[6] = {
                    t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, uint32_t(kVerifyK)),
                    t2(sc_.moe_grp, DType::I32, 384, 4),
                    t1(sc_.moe_route_cnt, DType::I32, 64),
                    t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                    t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                    t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, uint32_t(kVerifyK)),
                };
                pl.add_tpc_grid(k_.mxfp4_vmoe_dn, t_dn, {}, {24u, 1, 1, 1, 1}, 0, 24, s_ovf_up, 24u, s_w2_tail);

                const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
                const DType zb_y_dt = c1_ver_f32 ? DType::F32 : DType::BF16;
                const uint32_t zb_rd_f32 = c1_ver_f32 ? 0x400u : 0u;
                DirectTpcTensor t_rd[10] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2_w, e_loc_u),
                    t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                    t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                    t2(y_moe_dst, zb_y_dt, kDim, uint32_t(kVerifyK)),
                    t1(sc_.moe_meta, DType::I32, 384u),
                    t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, uint32_t(kVerifyK)),
                    t2(sc_.idx_glob, DType::I32, kTopK, uint32_t(kVerifyK)),
                    t1(sc_.moe_route_cnt, DType::I32, 64),
                };
                const uint32_t s_rd[2] = {2u | c1_rd_acc | zb_rd_f32 | 0x800u /*indirect_ge=1*/, 0u};
                pl.add_tpc_grid(k_.moe_mme_reduce_f8_ovf, t_rd, s_rd, {uint32_t(kVerifyK) << 2, 1, 1, 1, 1},
                                0, 24, s_w2_tail, 4u * tm2_w.signal_count + 24u, -1);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("c1_zb_sram_moe_wht64");
                pl.prepare();
            }
            dc.c1_zb_w2.reset();
            dc.c1_zb_reduce_ovf.reset();
        }
        if (cfg_.rank == 0) {
            std::printf("[dsv41] C1 P9-1 Zero-Bounce SRAM Ping-Pong MoE ready: hbmL=%d/40 c1_sram_l0=%d c1_zb_mme=%d kcap=%d w2_hilo=%d small_t_ag=%d chain_commit=%d journal=%d code_pool=%.1f MiB\n",
                        hbm_fp8_layers_, c1_sram_l0, dc.use_c1_zb_mme ? 1 : 0, c1_sram_kcap_,
                        (use_moe_w2_hilo_ && !use_tp4_moe_ && (mme_moe2_f8_t16_.signal_count > 0)) ? 1 : 0,
                        use_small_t_ag_ ? 1 : 0, use_c1_chain_commit_ ? 1 : 0, use_c6_journal_ ? 1 : 0,
                        double(rt_.code_pool_used_bytes()) / double(1ull << 20));
        }
    } else if (dc.use_sram_moe) {
        dc.moe_gather = std::make_unique<DirectPlan>(rt_);
        emit_moe_gather_plan(*dc.moe_gather, kVerifyK, 8u, uint32_t(kTopK), e_loc_u, /*high_sram=*/true, 0, 0, /*fp8_143=*/use_moe_fp8_143_);
        dc.moe_gather->prepare();
        dc.sram_dyn_set = std::make_unique<DirectDynMmeSet>(rt_, 160u, 256u, 768u << 10);
        emit_sram_moe_chunks(kVerifyK, 8u, y_moe_dst, dc.sram_dyn_set.get(),
                             dc.sram_w13, dc.sram_w2, dc.sram_reduce, /*k_chunk=*/24u);
        if (any_wht64_sram()) {
            emit_sram_moe_chunks(kVerifyK, 8u, y_moe_dst, dc.sram_dyn_set.get(),
                                 dc.sram_w13_wht64, dc.sram_w2_wht64, dc.sram_reduce_wht64, /*k_chunk=*/24u,
                                 /*w2_hilo_override=*/0, /*reduce_accum=*/false, /*use_wht64=*/true);
        }
        if (hbm_fp8_layers_ > 0) {
            dc.dyn_moe_set = std::make_unique<DirectDynMmeSet>(rt_, 2u, 64u, 256u << 10);
            auto build_c1_dyn_exec = [&](bool wht64, std::unique_ptr<DirectPlan>& out_pl) {
                out_pl = std::make_unique<DirectPlan>(rt_);
                auto& pe = *out_pl;
                pe.add_dyn_mme(dc.dyn_moe_set.get(), 0u, -1, 0);
                pe.set_next_dyn_wait(0);
                if (use_moe_fp8_143_) {
                    const bool hilo_l = !wht64 && use_moe_w2_hilo_;
                    const uint32_t c1_m_cap_w2 = hilo_l ? 16u : 8u;
                    const uint32_t sw_w2_bits = wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : (hilo_l ? 0x100u : 0u);
                    const uint32_t rd_hilo_bit = hilo_l ? 0x200u : 0u;
                    const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
                    const uint32_t rd_f32_bit = use_hcl_fp32_ ? 0x400u : 0u;
                    DirectTpcTensor t_sw[8] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, 8u, e_loc_u),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2 * kInterDim, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, c1_m_cap_w2, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, 1u | sw_w2_bits};
                    pe.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {2u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(dc.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, c1_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                        t2(y_moe_dst, y_out_dt, kDim, uint32_t(kVerifyK)),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_rd[2] = {rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    pe.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(kVerifyK), 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                } else {
                    DirectTpcTensor t_sw[4] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, 8u, e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, 8u, e_loc_u),
                    };
                    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                    pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(dc.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
                    const uint32_t rd_f32_bit = use_hcl_fp32_ ? 0x400u : 0u;
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, 8u, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(kVerifyK)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(kVerifyK)),
                        t2(y_moe_dst, y_out_dt, kDim, uint32_t(kVerifyK)),
                    };
                    const uint32_t s_rd[1] = {rd_f32_bit};
                    pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(kVerifyK), 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                }
                pe.prepare();
            };
            build_c1_dyn_exec(all_hbm_wht64(), dc.dyn_moe_exec);
            if (mixed_hbm_wht64()) {
                build_c1_dyn_exec(true, dc.dyn_moe_exec_wht64);
            }
        }
        if (cfg_.rank == 0) {
            std::printf("[dsv41] C1 Active-Only SRAM Ping-Pong MoE ready: hbmL=%d/40 w2_hilo=%d hcl_fp32=%d code_pool=%.1f MiB\n",
                        hbm_fp8_layers_, use_moe_w2_hilo_ ? 1 : 0, use_hcl_fp32_ ? 1 : 0,
                        double(rt_.code_pool_used_bytes()) / double(1ull << 20));
        }
    }
    if (c1_mega_seam_b) {
        const uint32_t UT = uint32_t(kVerifyK);
        const bool c1_1p_safe = (c1_dense_1pass_ >= 1);
        const bool hilo_qkv = use_hbm_fp8_dense_hilo_ && !c1_1p_safe;
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
        const uint32_t W = uint32_t(cfg_.world_size);
        const bool c1_packed_ag = is_dp2_tp4() && dc.use_c1_zb_mme && c1_use_ep8_ag() && c1_ver_ag;
        const uint32_t c1_ag_stride_e = 2u * UT * uint32_t(kDim);
        const uint64_t c1_packed_aux_addr = sc_.y_moe_ag + uint64_t(UT) * uint64_t(kDim) * 2ull;

        for (int l = 0; l < 40; ++l) {
            const int next_l = l + 1;
            const bool do_norm = (next_l < 40) && (next_l != 1) && (next_l != 14);
            if (dc.c1_fuse_pm_pre && do_norm) continue;  // Fused directly as Stage 0 of verify_pre[next_l] / idx_a / pre_g1!
            dc.verify_post_moe_l[l] = std::make_unique<DirectPlan>(rt_);
            if (!do_norm && !(use_fp8_sh2_ && c1_ver_ag && !use_tp4_dense_)) {
                if (c1_packed_ag) {
                    DirectTpcTensor t_sub_p = t3(sc_.y_moe_ag, DType::BF16, kDim, UT, W);
                    t_sub_p.strides[0] = 1u; t_sub_p.strides[1] = kDim; t_sub_p.strides[2] = c1_ag_stride_e;
                    DirectTpcTensor t_aux_p = t3(c1_packed_aux_addr, DType::BF16, kDim, UT, uint32_t(tp_size_));
                    t_aux_p.strides[0] = 1u; t_aux_p.strides[1] = kDim; t_aux_p.strides[2] = c1_ag_stride_e;
                    DirectTpcTensor t_hp[6] = {
                        t_sub_p,
                        t_aux_p,
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t2(sc_.hc_post, DType::F32, 4, UT),
                        t2(sc_.hc_comb, DType::F32, 16, UT),
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                    };
                    const uint32_t s_hp[1] = {1u /*aux*/ | 4u /*ag_reduce*/ | 32u /*aux_ag*/};
                    dc.verify_post_moe_l[l]->add_tpc_grid(k_.hc_post, t_hp, s_hp, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                } else {
                    emit_layer_post_moe(*dc.verify_post_moe_l[l], l, kVerifyK, c1_ver_f32,
                                        use_tp4_dense_ ? false : use_fp8_sh2_,
                                        -1, c1_ver_ag && (use_tp4_dense_ || !use_fp8_sh2_), false,
                                        use_tp4_dense_ ? -1 : (layer_sh_hilo(l, kVerifyK) ? 1 : 0),
                                        false, /*no_aux=*/use_tp4_dense_);
                }
            } else {
                const bool add_aux = !use_tp4_dense_ || c1_packed_ag;
                const bool sh_hilo = use_fp8_sh2_ && layer_sh_hilo(l, kVerifyK);
                const uint32_t hm_sh = sh_hilo ? 2u : 1u;
                const std::string nlp = do_norm ? ("l" + std::to_string(next_l)) : "l0";
                const uint64_t sub_addr = c1_ver_ag ? sc_.y_moe_ag : sc_.y_moe_sum;
                DirectTpcTensor t_sub = c1_ver_ag
                    ? t3(sub_addr, DType::BF16, kDim, UT, W)
                    : t2(sub_addr, c1_ver_f32 ? DType::F32 : DType::BF16, kDim, UT);
                DirectTpcTensor t_aux = c1_packed_ag
                    ? t3(c1_packed_aux_addr, DType::BF16, kDim, UT, uint32_t(tp_size_))
                    : t2(sc_.s_out, DType::BF16, kDim, (add_aux ? hm_sh : 1u) * UT);
                if (c1_packed_ag) {
                    t_sub.strides[0] = 1u; t_sub.strides[1] = kDim; t_sub.strides[2] = c1_ag_stride_e;
                    t_aux.strides[0] = 1u; t_aux.strides[1] = kDim; t_aux.strides[2] = c1_ag_stride_e;
                }
                const bool hilo_qkv_n = do_norm ? layer_dense_hilo(next_l, kDenseHiloBitWqkv, hilo_qkv) : hilo_qkv;
                const uint32_t hm_qkv_n = hilo_qkv_n ? 2u : 1u;
                DirectTpcTensor t_mm_b[13] = {
                    t_sub,
                    t_aux,
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    (add_aux && !c1_packed_ag && use_fp8_sh2_) ? t1(f8_sh2_scale_addr_[l], DType::F32, kDim)
                                                               : t1(sc_.dense_x_scale_b, DType::F32, 64u),
                    (add_aux && !c1_packed_ag && use_fp8_sh2_) ? t2(sc_.sh_act_scale, DType::F32, 64u, UT)
                                                               : t2(sc_.dense_x_scale_b, DType::F32, 64u, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t1(shared_w_->addr(nlp + ".attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv_n * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t mm_b_flags = (add_aux ? 1u /*MM_AUX*/ : 0u)
                    | ((add_aux && !c1_packed_ag && use_fp8_sh2_) ? 4u /*MM_SCALE_AUX*/ : 0u)
                    | ((add_aux && !c1_packed_ag && sh_hilo) ? 8u /*MM_SUB_HILO*/ : 0u)
                    | (c1_ver_ag ? 16u /*MM_AG_REDUCE*/ : 0u)
                    | (do_norm ? 32u /*MM_DO_NORM*/ : 0u)
                    | (do_norm ? 64u /*MM_OUT_BF16*/ : 0u)
                    | ((do_norm && need_xnorm_f8) ? 128u /*MM_OUT_F8*/ : 0u)
                    | ((do_norm && need_xnorm_f8 && hilo_qkv_n) ? 256u /*MM_OUT_HILO*/ : 0u)
                    | (c1_ver_f32 ? 512u /*MM_F32_SUB*/ : 0u)
                    | (c1_packed_ag ? 1024u /*MM_AUX_AG*/ : 0u);
                const uint32_t s_mm_b[2] = {mm_b_flags, f32_bits(kNormEps)};
                dc.verify_post_moe_l[l]->add_tpc_grid(k_.mega_mhc_f8, t_mm_b, s_mm_b,
                                                      {UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            }
            if (rt_.device_tick_enabled()) dc.verify_post_moe_l[l]->set_prof_tag("c1_post_moe_L" + std::to_string(l));
            dc.verify_post_moe_l[l]->prepare();
        }
    } else if (use_fp8_sh2_ && !use_tp4_dense_) {
        for (int l = 0; l < 40; ++l) {
            dc.verify_post_moe_l[l] = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_moe(*dc.verify_post_moe_l[l], l, kVerifyK, c1_ver_f32, /*fp8_sh2=*/true,
                                -1, false, false, layer_sh_hilo(l, kVerifyK) ? 1 : 0);
            if (rt_.device_tick_enabled()) dc.verify_post_moe_l[l]->set_prof_tag("c1_post_moe_L" + std::to_string(l));
            dc.verify_post_moe_l[l]->prepare();
        }
    } else {
        dc.verify_post_moe = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*dc.verify_post_moe, 0, kVerifyK, c1_ver_f32, /*fp8_sh2=*/false, -1, c1_ver_ag,
                            false, -1, false, /*no_aux=*/use_tp4_dense_);
        if (rt_.device_tick_enabled()) dc.verify_post_moe->set_prof_tag("c1_post_moe");
        dc.verify_post_moe->prepare();
    }
    // Phase 4A W1 CL-5: build C1 ctx buckets lazily on first verify (avoids ~4.4 MiB unused cb=0 in long-ctx serving).
    dc.verify_head = std::make_unique<DirectPlan>(rt_);
    dc.verify_head_is_two_stage = emit_lmhead_plan(*dc.verify_head, kVerifyK,
                                                   use_tp4_dense_ ? mme_lmhead_tp4_t6_ : mme_lmhead_t6_,
                                                   use_tp4_dense_ ? &mme_lmhead_tp4_f8_t6_ : &mme_lmhead_f8_t8_);
    if (rt_.device_tick_enabled()) dc.verify_head->set_prof_tag("c1_lmhead");
    dc.verify_head->prepare();
    dc.verify_argmax_reduce = std::make_unique<DirectPlan>(rt_);
    if (use_tp4_dense_) {
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, 1),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, uint32_t(tp4_vocab())),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
            t3(sc_.tp4_ag_recv, DType::F32, 64, uint32_t(kVerifyK), 4u),
            t3(sc_.argmax_idx, DType::I32, 64, 24, uint32_t(kVerifyK)),
            t1(sc_.markov_prev, DType::I32, 64u),
            t1(sc_.dfly_out_toks, DType::I32, uint32_t(kVerifyK)),
        };
        const uint32_t s_rd[2] = {uint32_t(-1), 4u /*mode=4: 4-way TP4 on-device argmax reduce*/};
        dc.verify_argmax_reduce->add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd,
                                              {uint32_t(kVerifyK), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) dc.verify_argmax_reduce->set_prof_tag("c1_argmax_rd");
        dc.verify_argmax_reduce->prepare();
    } else {
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, 1),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
            t3(sc_.argmax_val, DType::F32, 64, 24, uint32_t(kVerifyK)),
            t3(sc_.argmax_idx, DType::I32, 64, 24, uint32_t(kVerifyK)),
            t1(sc_.dfly_out_toks, DType::I32, uint32_t(kVerifyK)),
            t1(sc_.markov_prev, DType::I32, 64u),
        };
        const uint32_t s_rd[2] = {0u, 1u /*mode=1: 24-way on-device argmax reduce*/};
        dc.verify_argmax_reduce->add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd,
                                              {uint32_t(kVerifyK), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) dc.verify_argmax_reduce->set_prof_tag("c1_argmax_rd");
        dc.verify_argmax_reduce->prepare();
    }

    // 2. Commit plan (B_local=1, T=6) + Phase 3C Tree Branch-B KV Fixup plan
    if (!(is_dp2_tp4() && dp_rank_ == 1)) {
        dc.commit_plan = std::make_unique<DirectPlan>(rt_);
        emit_commit_plan(*dc.commit_plan, /*B_local=*/1, /*single_slot_c1=*/true);
        dc.commit_plan->prepare();
    }
    if (!dfly2_enabled_ && (!host_kv_.enabled() || kv_.has_c1_linear_region()) &&
        !(is_dp2_tp4() && dp_rank_ == 1)) {
        dc.c1_tree_fixup_b = std::make_unique<DirectPlan>(rt_);
        auto& pf = *dc.c1_tree_fixup_b;
        const uint64_t ctrl_a = use_c1_chain_commit_ ? sc_.commit_pos_buf : sc_.pos_buf;
        auto add_rc = [&](uint64_t addr, uint32_t row_bytes, uint32_t cap, uint32_t ctrl_off, uint32_t mod_cap) {
            DirectTpcTensor t_rc[3] = {
                t2(addr, DType::I32, row_bytes / 4u, cap),
                t1(ctrl_a, DType::I32, 64u),
                t_idx_pt_legacy(ctrl_a),
            };
            const uint32_t s_rc[3] = {ctrl_off, mod_cap, 0u};
            pf.add_tpc_grid(k_.kv_row_copy, t_rc, s_rc, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        };
        auto add_rc_paged = [&](uint64_t pool_addr, uint32_t row_bytes, int s_idx, uint32_t ctrl_off) {
            DirectTpcTensor t_buf = t3(pool_addr, DType::I32, row_bytes / 4u,
                                       uint32_t(KvGeometry::kPageRows),
                                       uint32_t(kv_.idx_pool.total_frames()));
            t_buf.strides[2] = uint32_t(KvGeometry::kFrameI32Stride);
            DirectTpcTensor t_rc[3] = {
                t_buf,
                t1(ctrl_a, DType::I32, 64u),
                t_idx_pt(kv_, s_idx, ctrl_a),
            };
            const uint32_t s_rc[3] = {ctrl_off, 0u, 0u /*slot_b=0 for C1*/};
            pf.add_tpc_grid(k_.kv_row_copy, t_rc, s_rc, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        };
        const uint32_t win_rb = uint32_t(kv_.win_row_bytes());
        const uint32_t win_sc_rb = uint32_t(kv_.win_sc_row_bytes());
        for (int l = 0; l < 40; ++l) {
            add_rc(kv_.win_addr(l, 0), win_rb, uint32_t(kWinCap), 16u, uint32_t(kWinCap));
            if (kv_.compact_win) {
                add_rc(kv_.win_sc_addr(l, 0), win_sc_rb, uint32_t(kWinCap), 16u, uint32_t(kWinCap));
            }
        }
        const uint32_t cmp_rb = uint32_t(kv_.cmp_row_bytes());
        const uint32_t cmp_sc_rb = uint32_t(kv_.cmp_sc_row_bytes());
        const uint32_t idx_rb = uint32_t(kv_.idx_row_bytes());
        const uint32_t idx_sc_rb = uint32_t(kv_.idx_sc_row_bytes());
        for (int s = 0; s < 4; ++s) {
            const uint32_t ctrl_off = (s < 3) ? 32u : 16u;  // 32=r2 (L2/8/14), 16=r1 (L20) — room for -2 pair-list!
            const uint32_t cap = uint32_t(kv_.c1_linear_cap(s));
            const uint32_t icap = uint32_t(kv_.cmp_logical_cap(s));
            // Post-9C L5: opt_id=0 gates HBM cmp_kv/cmp_sc fixup (skipped via opt_mask=0 when host_offload=1
            // uses per-layer remap + Host-RAM relocate_committed_rows, keeping +0 B HBM & +0 B code_pool!).
            pf.set_opt_id(0);
            add_rc(kv_.c1_linear_kv_addr(s), cmp_rb, cap, ctrl_off, 0u);
            if (kv_.compact_cmp) add_rc(kv_.c1_linear_kv_sc_addr(s), cmp_sc_rb, cap, ctrl_off, 0u);
            pf.set_opt_id(-1);
            if (kv_.paged_idx) {
                add_rc_paged(kv_.idx_pool.pool_base_addr(), idx_rb, s, ctrl_off);
                if (kv_.compact_idx) add_rc_paged(kv_.idx_pool.pool_sc_base_addr(), idx_sc_rb, s, ctrl_off);
            } else {
                add_rc(kv_.idx_addr(s, 0), idx_rb, icap, ctrl_off, 0u);
                if (kv_.compact_idx) add_rc(kv_.idx_sc_addr(s, 0), idx_sc_rb, icap, ctrl_off, 0u);
            }
            if (kv_.index_mirror && !kv_.stream_idx_mirror) {
                add_rc(kv_.idx_mirror(s), uint32_t(kIdxDim * 2), icap, ctrl_off, 0u);
            }
        }
        pf.prepare();
    }

    // 3. Draft plans (DFly2-B6 OR DSpark MTP 0..2)
    if (dfly2_enabled_) {
        prepare_dfly2_c1();
        dc.built = true;
        return;
    }

    // DSpark Draft plans (T=5, 3 MTP layers, replicated AllReduce, 5 Markov steps)
    dc.draft_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, kBlockSize),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
            t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
        };
        dc.draft_embed->add_tpc_grid(k_.embed_init, t_em, {}, {uint32_t(40 * kBlockSize), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) dc.draft_embed->set_prof_tag("drf_embed");
        dc.draft_embed->prepare();
    }
    dc.draft_direct_shared = tp4_sh_direct();
    dc.use_draft_tp_mme = false;
    // Wave 4A Blade 3d: Build 4-stage QMAN DirectDynMmeSet + draft_tp_mme_exec BEFORE draft_post_attn/pre_moe
    // so c1_zb_gather_qman binds live draft_tp_qman_addr / draft_tp_cfg_addr / draft_tp_layer_w_addr!
    if (use_draft_tp_moe_ && (mme_mtp_moe13_f8_t16_.signal_count > 0) &&
        (mme_mtp_moe2_f8_t16_.signal_count > 0) && (k_.c1_zb_gather_qman != 0) &&
        (fp8_mtp_w13_addr_[0] != 0) && (fp8_mtp_w2_addr_[0] != 0) &&
        (sc_.moe_x_exp != 0) && (sc_.moe_y_w13 != 0) && (sc_.moe_act_exp != 0) && (sc_.moe_y_w2 != 0)) {
        const bool use_tb = draft_tp_moe_layout_.use_w13_tb;
        const uint64_t sw_kern = use_tb ? k_.moe_mme_swiglu_f8_tp : k_.moe_mme_swiglu_f8;
        if (sw_kern != 0 && k_.moe_mme_reduce_f8 != 0) {
            constexpr uint32_t kDraftTpQmanBytes = 32768u;
            constexpr uint32_t kDraftMCap = 16u;
            const uint32_t zb_eloc = draft_tp_moe_layout_.zb_eloc;  // 16
            const uint32_t e_half = draft_tp_moe_layout_.e_half;    // 8
            const uint32_t e_b = zb_eloc - e_half;                  // 8
            const uint32_t F_loc = uint32_t(draft_tp_moe_layout_.f_loc);  // 576 (4c) or 288 (8c)
            const uint32_t e_orig = uint32_t(kMtpExperts);          // 128

            dc.draft_tp_dyn_set = std::make_unique<DirectDynMmeSet>(rt_, 4u, 4u, kDraftTpQmanBytes + 1024u);
            if (rt_.device_tick_enabled()) dc.draft_tp_dyn_set->set_prof_tag("draft_tp_mme");
            dc.draft_tp_dyn_set->reset();
            dc.draft_tp_qman_addr    = dc.draft_tp_dyn_set->code_dev_addr();
            dc.draft_tp_cfg_addr     = dc.draft_tp_qman_addr + kDraftTpQmanBytes;
            dc.draft_tp_layer_w_addr = dc.draft_tp_cfg_addr + 512u;

            uint32_t tbl[3 * 4] = {};
            for (int m = 0; m < 3; ++m) {
                tbl[m * 4 + 0] = uint32_t(fp8_mtp_w13_addr_[m]);
                tbl[m * 4 + 1] = uint32_t(fp8_mtp_w13_addr_[m] >> 32);
                tbl[m * 4 + 2] = uint32_t(fp8_mtp_w2_addr_[m]);
                tbl[m * 4 + 3] = uint32_t(fp8_mtp_w2_addr_[m] >> 32);
            }
            rt_.pdma_h2d_sync(tbl, dc.draft_tp_layer_w_addr, sizeof(tbl));

            uint32_t off_b = 0u;
            const DevMmeStageInfo s13_a = dc.draft_tp_dyn_set->init_device_stage(
                0u, mme_mtp_moe13_f8_t16_, dc.draft_tp_qman_addr + off_b, e_half, false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t base13_a_u32 = off_b / 4u;
            off_b += s13_a.total_bytes;

            const DevMmeStageInfo s13_b = dc.draft_tp_dyn_set->init_device_stage(
                1u, mme_mtp_moe13_f8_t16_, dc.draft_tp_qman_addr + off_b, e_b, false, 0u, 2u, rt_.sob_base() + 1u);
            const uint32_t base13_b_u32 = off_b / 4u;
            off_b += s13_b.total_bytes;

            const DevMmeStageInfo s2_a = dc.draft_tp_dyn_set->init_device_stage(
                2u, mme_mtp_moe2_f8_t16_, dc.draft_tp_qman_addr + off_b, e_half, true, 24u, 3u, rt_.sob_base() + 4u);
            const uint32_t base2_a_u32 = off_b / 4u;
            off_b += s2_a.total_bytes;

            const DevMmeStageInfo s2_b = dc.draft_tp_dyn_set->init_device_stage(
                3u, mme_mtp_moe2_f8_t16_, dc.draft_tp_qman_addr + off_b, e_b, true, 24u, 2u, rt_.sob_base() + 4u);
            const uint32_t base2_b_u32 = off_b / 4u;
            off_b += s2_b.total_bytes;
            if (off_b > kDraftTpQmanBytes) {
                throw std::runtime_error("dsv41: draft_tp_qman_buf overflow (" + std::to_string(off_b) + ")");
            }

            const uint32_t x_str_u32   = uint32_t(uint64_t(kDraftMCap) * uint64_t(kDim));
            const uint32_t y13_str_u32 = uint32_t(uint64_t(kDraftMCap) * uint64_t(2u * F_loc) * 2ull);
            const uint32_t act_str_u32 = uint32_t(uint64_t(kDraftMCap) * uint64_t(F_loc));
            const uint32_t y2_str_u32  = uint32_t(uint64_t(kDraftMCap) * uint64_t(kDim) * 2ull);
            const uint32_t w13_str_u32 = uint32_t(uint64_t(2u * F_loc) * uint64_t(kDim));
            const uint32_t w2_str_u32  = uint32_t(uint64_t(kDim) * uint64_t(F_loc));
            uint32_t cfg_h[32] = {};
            cfg_h[0]  = base13_a_u32 + s13_a.off0_u32;
            cfg_h[1]  = base13_a_u32 + s13_a.off1_u32;
            cfg_h[2]  = base13_b_u32 + s13_b.off0_u32;
            cfg_h[3]  = base13_b_u32 + s13_b.off1_u32;
            cfg_h[4]  = base2_a_u32  + s2_a.off0_u32;
            cfg_h[5]  = base2_a_u32  + s2_a.off1_u32;
            cfg_h[6]  = base2_b_u32  + s2_b.off0_u32;
            cfg_h[7]  = base2_b_u32  + s2_b.off1_u32;
            cfg_h[8]  = uint32_t(sc_.moe_x_exp);
            cfg_h[9]  = uint32_t(sc_.moe_x_exp >> 32);
            cfg_h[10] = x_str_u32;
            cfg_h[11] = uint32_t(sc_.moe_y_w13);
            cfg_h[12] = uint32_t(sc_.moe_y_w13 >> 32);
            cfg_h[13] = y13_str_u32;
            cfg_h[14] = uint32_t(sc_.moe_act_exp);
            cfg_h[15] = uint32_t(sc_.moe_act_exp >> 32);
            cfg_h[16] = act_str_u32;
            cfg_h[17] = uint32_t(sc_.moe_y_w2);
            cfg_h[18] = uint32_t(sc_.moe_y_w2 >> 32);
            cfg_h[19] = y2_str_u32;
            cfg_h[20] = w13_str_u32;
            cfg_h[21] = w2_str_u32;
            cfg_h[22] = e_half;
            cfg_h[23] = zb_eloc;
            cfg_h[24] = 1u;      // split2=1 (grid = zb_eloc/2 = 8)
            cfg_h[25] = e_orig;  // TP indirect mode over all 128 MTP experts
            rt_.pdma_h2d_sync(cfg_h, dc.draft_tp_cfg_addr, sizeof(cfg_h));

            const uint32_t tp_sw_flags = use_tb ? 0x1800u : 0x800u;  // indirect_ge | optional fixed_m_plane
            const uint32_t sw_w2_bits  = 0x700u;                     // flat(0x400) | w13_hilo(0x200) | w2_hilo(0x100)
            const uint32_t sw_psh      = 2u;
            dc.draft_tp_mme_exec = std::make_unique<DirectPlan>(rt_);
            auto& zp = *dc.draft_tp_mme_exec;
            zp.add_dyn_mme(dc.draft_tp_dyn_set.get(), 0u, -1, 0, 3);
            zp.add_dyn_mme(dc.draft_tp_dyn_set.get(), 1u, -1, 1, 2);
            DirectTpcTensor t_swa[8] = {
                use_tb ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * kDraftMCap, e_half)
                       : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, kDraftMCap, e_half),
                t2(mtp_w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 3u * e_orig),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, F_loc, kDraftMCap, e_half),
                t3(sc_.moe_exp_as, DType::F32, 64, kDraftMCap, e_half),
                t1(sc_.moe_meta, DType::I32, 512u),
            };
            const uint32_t s_swa[3] = {f32_bits(kSwigluLimit), 0u, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(sw_kern, t_swa, s_swa, {24u, 1, 1, 1, 1}, 0, 24, 0, 2u, 2, 0xa, {}, 0, {}, 3);
            DirectTpcTensor t_swb[8] = {
                use_tb ? t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, F_loc, 2u * kDraftMCap, e_b)
                       : t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, 2u * F_loc, kDraftMCap, e_b),
                t2(mtp_w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 3u * e_orig),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_b),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t3(sc_.moe_act_exp + uint64_t(e_half) * act_str_u32, DType::U8, F_loc, kDraftMCap, e_b),
                t3(sc_.moe_exp_as + uint64_t(e_half) * 64ull * uint64_t(kDraftMCap) * 4ull, DType::F32, 64, kDraftMCap, e_b),
                t1(sc_.moe_meta, DType::I32, 512u),
            };
            const uint32_t s_swb[3] = {f32_bits(kSwigluLimit), e_half, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(sw_kern, t_swb, s_swb, {24u, 1, 1, 1, 1}, 0, 24, 1, 2u, 3, 0xa, {}, 0, {}, 2);
            zp.add_dyn_mme(dc.draft_tp_dyn_set.get(), 2u, 2, 4, 3);
            zp.add_dyn_mme(dc.draft_tp_dyn_set.get(), 3u, 3, 4, 2);

            const uint64_t y_moe_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, kDraftMCap, zb_eloc),
                t2(mtp_w2_c_scale_addr_[0], DType::BF16, kDim, 3u * e_orig),
                t3(sc_.moe_exp_as, DType::F32, 64, kDraftMCap, zb_eloc),
                t2(sc_.idx_local, DType::I32, kMtpTopK, kBlockSize),
                t3(sc_.moe_tok_em, DType::I32, 64, kMtpTopK, kBlockSize),
                t2(y_moe_dst, DType::BF16, kDim, kBlockSize),
                t1(sc_.moe_meta + 320ull * 4ull, DType::I32, 128u),
            };
            // DP2xTP4: only c1_direct_sh_owner() (dp_rank==0) writes sh2 into sc_.y_moe_part;
            // dp_rank==1 MUST use rd_acc_bit=0 so moe_mme_reduce_f8 overwrites instead of accumulating stale garbage!
            const uint32_t rd_acc_bit = (use_tp4_dense_ && c1_direct_sh_owner()) ? 0x100u : 0u;
            const uint32_t s_rd[2] = {2u | rd_acc_bit | 0x200u | 0x800u, uint32_t(-1)};
            zp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(kBlockSize) << 2, 1, 1, 1, 1}, 0, 24, 4, 4u, -1,
                            0xa, {}, 0, {}, 3);
            if (rt_.device_tick_enabled()) zp.set_prof_tag("draft_tp_mme_exec");
            zp.prepare();
            dc.use_draft_tp_mme = true;
        }
    }
    if (use_draft_tp_moe_ && !dc.use_draft_tp_mme) {
        throw std::runtime_error(
            "dsv41: fail-closed: use_draft_tp_moe_ is active (TP-sliced MTP weights) but draft_tp_mme_exec failed to build");
    }
    for (int m = 0; m < 3; ++m) {
        auto& dl = dc.draft_layers[m];
        if (is_dp2_tp4() && dp_rank_ == 1) {
            dc.draft_pre_g1[m] = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_pre_g1(*dc.draft_pre_g1[m], m, kBlockSize);
            if (rt_.device_tick_enabled()) dc.draft_pre_g1[m]->set_prof_tag("drf_pre_g1_M" + std::to_string(m));
            dc.draft_pre_g1[m]->prepare();
        } else {
            dl.pre_moe[0] = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_pre(*dl.pre_moe[0], m, /*B_local=*/1, /*include_c1_moe=*/!use_tp4_dense_);
            if (rt_.device_tick_enabled()) dl.pre_moe[0]->set_prof_tag("drf_pre_M" + std::to_string(m));
            dl.pre_moe[0]->prepare();
        }

        if (use_tp4_dense_) {
            dc.draft_post_attn[m] = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_post_attn(*dc.draft_post_attn[m], m, /*B_local=*/1);
            if (rt_.device_tick_enabled()) dc.draft_post_attn[m]->set_prof_tag("drf_post_attn_M" + std::to_string(m));
            dc.draft_post_attn[m]->prepare();
        }

        if (!dc.draft_direct_shared) {
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_shared(*dl.shared, m, kBlockSize, /*skip_sh13=*/!use_tp4_dense_ && use_hbm_bf16_dense_);
            if (rt_.device_tick_enabled()) dl.shared->set_prof_tag("drf_shared_M" + std::to_string(m));
            dl.shared->prepare();
        }
    }
    dc.draft_post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*dc.draft_post_moe, 0, kBlockSize, false, false, -1,
                        c1_use_ep8_ag(), false, -1, false,
                        /*no_aux=*/use_tp4_dense_);
    if (rt_.device_tick_enabled()) dc.draft_post_moe->set_prof_tag("drf_post_moe");
    dc.draft_post_moe->prepare();
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    const MmeTemplate& c1_drf_lm_f8 = use_tp4_dense_ ? mme_lmhead_tp4_f8_t6_ : mme_lmhead_f8_t8_;
    const MmeTemplate& c1_drf_lm_bf = use_tp4_dense_ ? mme_lmhead_tp4_t5_    : mme_lmhead_t5_;
    const MmeTemplate& c1_drf_mk    = use_tp4_dense_ ? mme_markov_tp4_t1_    : mme_markov_t1_;
    dc.draft_head_base = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
            t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
            t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        dc.draft_head_base->add_tpc_grid(k_.final_norm, t_fn, s_eps, {uint32_t(kBlockSize), 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        if (draft_fp8_head_ && fp8_head_addr_ != 0) {
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.dfly_h_corr, DType::U8, kDim, kBlockSize),
            };
            const uint32_t s_q[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
            dc.draft_head_base->add_tpc_grid(k_.dfly_add3, t_q, s_q, {uint32_t(kBlockSize), 1, 1, 1, 1}, 0, 24,
                                             0, uint32_t(kBlockSize), 1);
            dc.draft_head_base->add_mme(c1_drf_lm_f8, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, 0,
                                        1, uint32_t(kBlockSize), -1);
        } else {
            dc.draft_head_base->add_mme(c1_drf_lm_bf, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0,
                                        0, uint32_t(kBlockSize), -1);
        }
        dc.draft_head_base->prepare();
    }
    const uint32_t c1_mk_flags = (draft_fp8_head_ && fp8_head_addr_ != 0) ? 2u : 0u;
    const bool emit_conf_head = mtp_conf_debug_ &&
                                (mtp2_conf_proj_addr_ != 0) && (k_.conf_head != 0);
    for (int step = 0; step < kBlockSize; ++step) {
        DirectTpcTensor t_me[3] = {
            t1(sc_.markov_prev, DType::I32, 1),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, 1),
        };
        DirectTpcTensor t_ma[4] = {
            t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
            t2(sc_.markov_bias, DType::F32, V_loc, 1),
            t3(sc_.argmax_val, DType::F32, 64, 24, 1),
            t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
        };
        if (!use_tp4_dense_) {
            dc.draft_markov[step] = std::make_unique<DirectPlan>(rt_);
            auto& pm = *dc.draft_markov[step];
            pm.add_tpc_grid(k_.markov_embed, t_me, {}, {2u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
            pm.add_mme(c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                       0, 2u, 1);
            uint32_t wait_c1_mk = c1_drf_mk.signal_count;
            if (emit_conf_head) {
                DirectTpcTensor t_cf[5] = {
                    t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                    t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                    t2(sc_.markov_emb, DType::BF16, 256, 1),
                    t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                    t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, 1u),
                };
                const uint32_t s_cf[2] = {uint32_t(step), f32_bits(1.0f / mtp_conf_temp_[size_t(step)])};
                pm.add_tpc_grid(k_.conf_head, t_cf, s_cf, {1u, 1, 1, 1, 1}, 0, 24, 0, 2u, 1);
                wait_c1_mk += 1u;
            }
            const uint32_t s_ma[4] = {V_loc, uint32_t(step), c1_mk_flags, v_off};
            pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u, 1, 1, 1, 1}, 0, 24,
                            1, wait_c1_mk, 2);
            DirectTpcTensor t_rd[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                t1(sc_.markov_prev, DType::I32, 1),
                t1(sc_.dfly_out_toks, DType::I32, kBlockSize),
            };
            const uint32_t s_rd[2] = {uint32_t(step), 1u};
            pm.add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd, {1u, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
            pm.prepare();
        }

        // Leviathan top-192 (DP4) / top-48 packed per rank -> 192 gathered (TP4)
        dc.draft_markov_logits[step] = std::make_unique<DirectPlan>(rt_);
        auto& pml = *dc.draft_markov_logits[step];
        pml.add_tpc_grid(k_.markov_embed, t_me, {}, {2u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        pml.add_mme(c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                    0, 2u, 1);
        const uint32_t s_mal[4] = {V_loc, uint32_t(step), c1_mk_flags | 4u, v_off};
        pml.add_tpc_grid(k_.markov_add_argmax, t_ma, s_mal, {24u, 1, 1, 1, 1}, 0, 24,
                         1, c1_drf_mk.signal_count, use_tp4_dense_ ? 2 : -1);
        if (use_tp4_dense_) {
            DirectTpcTensor t_m5[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                t1(sc_.markov_prev, DType::I32, 1),
                t2(sc_.tp4_mk_part, DType::F32, 64, 6),
            };
            const uint32_t s_m5[2] = {0u, 5u};
            pml.add_tpc_grid(k_.dfly_cand_lmhead, t_m5, s_m5, {1u, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
        }
        pml.prepare();
    }

    if (use_tp4_dense_) {
        auto build_tp4_c1_step0 = [&](DirectPlan& p0, bool stochastic) {
            SobTracker sob;
            const int s_fn = sob.next_sob++;
            uint32_t c_fn = 0u;
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
            };
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            c_fn += sob.add_tpc_into(p0, k_.final_norm, t_fn, s_eps, uint32_t(kBlockSize), -1, 0u, s_fn,
                                     uint32_t(kBlockSize), {}, {}, -1, /*tpc_start=*/0u);
            DirectTpcTensor t_me[3] = {
                t1(sc_.markov_prev, DType::I32, 1),
                t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
                t2(sc_.markov_emb, DType::BF16, 256, 1),
            };
            c_fn += sob.add_tpc_into(p0, k_.markov_embed, t_me, {}, 2u, -1, 0u, s_fn,
                                     2u, {}, {}, -1, /*tpc_start=*/6u);

            const int s_lm = sob.next_sob++;
            uint32_t c_lm = 0u;
            if (draft_fp8_head_ && fp8_head_addr_ != 0) {
                const int s_q = sob.next_sob++;
                DirectTpcTensor t_q[4] = {
                    t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                    t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                    t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                    t2(sc_.dfly_h_corr, DType::U8, kDim, kBlockSize),
                };
                const uint32_t s_qa[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
                const uint32_t c_q = sob.add_tpc_into(p0, k_.dfly_add3, t_q, s_qa, uint32_t(kBlockSize), s_fn, c_fn, s_q);
                c_lm += sob.add_mme_into(p0, c1_drf_lm_f8, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, s_q, c_q, s_lm);
            } else {
                c_lm += sob.add_mme_into(p0, c1_drf_lm_bf, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, s_fn, c_fn, s_lm);
            }
            c_lm += sob.add_mme_into(p0, c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                                     sc_.markov_bias, -1, 0u, s_lm);
            if (emit_conf_head) {
                DirectTpcTensor t_cf0[5] = {
                    t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                    t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                    t2(sc_.markov_emb, DType::BF16, 256, 1),
                    t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                    t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, 1u),
                };
                const uint32_t s_cf0[2] = {0u, f32_bits(1.0f / mtp_conf_temp_[0])};
                c_lm += sob.add_tpc_into(p0, k_.conf_head, t_cf0, s_cf0, 1u, s_fn, c_fn, s_lm);
            }
            sob.last_sob = s_lm;
            sob.last_credits = c_lm;

            DirectTpcTensor t_ma[4] = {
                t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
                t2(sc_.markov_bias, DType::F32, V_loc, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_ma[4] = {V_loc, 0u, stochastic ? (c1_mk_flags | 4u) : (c1_mk_flags | 8u), v_off};
            sob.add_tpc(p0, k_.markov_add_argmax, t_ma, s_ma, 24u);

            DirectTpcTensor t_rd[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                t1(sc_.markov_prev, DType::I32, 1),
                stochastic ? t2(sc_.tp4_mk_part, DType::F32, 64, 6)
                           : t2(sc_.tp4_ag_part, DType::F32, 64, 1),
            };
            const uint32_t s_rd[2] = {0u, stochastic ? 5u : 6u};
            sob.add_tpc(p0, k_.dfly_cand_lmhead, t_rd, s_rd, 1u, /*is_final=*/true);
            p0.prepare();
        };

        dc.draft_head_step0 = std::make_unique<DirectPlan>(rt_);
        if (rt_.device_tick_enabled()) dc.draft_head_step0->set_prof_tag("drf_head_s0");
        build_tp4_c1_step0(*dc.draft_head_step0, false);
        dc.draft_head_stoch_step0 = std::make_unique<DirectPlan>(rt_);
        build_tp4_c1_step0(*dc.draft_head_stoch_step0, true);

        for (int step = 1; step < kBlockSize; ++step) {
            // Greedy step: 4->1 reduce(step-1) -> embed -> markov(step) -> markov_add -> 24->1 mode 3
            dc.draft_markov_tp4[step - 1] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pm = *dc.draft_markov_tp4[step - 1];
                DirectTpcTensor t_r4[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                    t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                    t3(sc_.tp4_ag_recv, DType::F32, 64, 1, 4),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.markov_prev, DType::I32, 1),
                    t1(sc_.dfly_out_toks, DType::I32, 64u),
                };
                const uint32_t s_r4[2] = {uint32_t(step - 1), 7u};
                pm.add_tpc_grid(k_.dfly_cand_lmhead, t_r4, s_r4, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);

                DirectTpcTensor t_me[3] = {
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
                    t2(sc_.markov_emb, DType::BF16, 256, 1),
                };
                pm.add_tpc_grid(k_.markov_embed, t_me, {}, {2u, 1, 1, 1, 1}, 0, 24, 0, 1u, 1);

                pm.add_mme(c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                           1, 2u, 2);
                uint32_t wait_mk = c1_drf_mk.signal_count;
                if (emit_conf_head) {
                    DirectTpcTensor t_cf[5] = {
                        t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                        t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                        t2(sc_.markov_emb, DType::BF16, 256, 1),
                        t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                        t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, 1u),
                    };
                    const uint32_t s_cf[2] = {uint32_t(step), f32_bits(1.0f / mtp_conf_temp_[size_t(step)])};
                    pm.add_tpc_grid(k_.conf_head, t_cf, s_cf, {1u, 1, 1, 1, 1}, 0, 24, 1, 2u, 2);
                    wait_mk += 1u;
                }
                DirectTpcTensor t_ma[4] = {
                    t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
                    t2(sc_.markov_bias, DType::F32, V_loc, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                };
                const uint32_t s_ma[4] = {V_loc, uint32_t(step), c1_mk_flags | ((step == 3) ? 16u : 0u), v_off};
                pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u, 1, 1, 1, 1}, 0, 24, 2, wait_mk, 3);

                DirectTpcTensor t_m3[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                    t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(sc_.tp4_ag_part, DType::F32, 64, 1),
                };
                const uint32_t s_m3[2] = {0u, 3u};
                pm.add_tpc_grid(k_.dfly_cand_lmhead, t_m3, s_m3, {1u, 1, 1, 1, 1}, 0, 24, 3, 24u, -1);
                if (rt_.device_tick_enabled()) pm.set_prof_tag("drf_markov_s" + std::to_string(step));
                pm.prepare();
            }

            // Stochastic step: sample_top192(step-1) -> embed -> markov(step) -> markov_add(topk8) -> mode 5
            dc.draft_markov_stoch_tp4[step - 1] = std::make_unique<DirectPlan>(rt_);
            {
                auto& ps = *dc.draft_markov_stoch_tp4[step - 1];
                DirectTpcTensor t_ms[8] = {
                    t3(sc_.tp4_mk_ag, DType::F32, 64, 24, 1),
                    t3(sc_.tp4_mk_ag + 128ull, DType::I32, 64, 24, 1),
                    t1(sc_.draft_stoch_params, DType::F32, 64),
                    t1(sc_.markov_prev, DType::I32, 64),
                    t1(sc_.draft_stoch_out, DType::I32, 64),
                    t2(sc_.draft_stoch_out + 256ull, DType::F32, 192, kBlockSize),
                    t2(sc_.draft_stoch_out + 4096ull, DType::I32, 192, kBlockSize),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                };
                const uint32_t s_ms[1] = {uint32_t(step - 1)};
                ps.add_tpc_grid(k_.markov_sample_top192, t_ms, s_ms, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);

                DirectTpcTensor t_me[3] = {
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
                    t2(sc_.markov_emb, DType::BF16, 256, 1),
                };
                ps.add_tpc_grid(k_.markov_embed, t_me, {}, {2u, 1, 1, 1, 1}, 0, 24, 0, 1u, 1);

                ps.add_mme(c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                           1, 2u, 2);

                DirectTpcTensor t_ma[4] = {
                    t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
                    t2(sc_.markov_bias, DType::F32, V_loc, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                };
                const uint32_t s_ma[4] = {V_loc, uint32_t(step), c1_mk_flags | 4u | ((step == 3) ? 16u : 0u), v_off};
                ps.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u, 1, 1, 1, 1}, 0, 24,
                                2, c1_drf_mk.signal_count, 3);

                DirectTpcTensor t_m5[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                    t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(sc_.tp4_mk_part, DType::F32, 64, 6),
                };
                const uint32_t s_m5[2] = {0u, 5u};
                ps.add_tpc_grid(k_.dfly_cand_lmhead, t_m5, s_m5, {1u, 1, 1, 1, 1}, 0, 24, 3, 24u, -1);
                ps.prepare();
            }
        }

        dc.draft_markov_tp4_fin = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_r4[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                t3(sc_.tp4_ag_recv, DType::F32, 64, 1, 4),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                t1(sc_.markov_prev, DType::I32, 1),
                t1(sc_.dfly_out_toks, DType::I32, 64u),
            };
            const uint32_t s_r4[2] = {4u, 7u};
            dc.draft_markov_tp4_fin->add_tpc_grid(k_.dfly_cand_lmhead, t_r4, s_r4, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            if (rt_.device_tick_enabled()) dc.draft_markov_tp4_fin->set_prof_tag("drf_markov_fin");
            dc.draft_markov_tp4_fin->prepare();
        }

        dc.draft_markov_stoch_tp4_fin = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_ms[8] = {
                t3(sc_.tp4_mk_ag, DType::F32, 64, 24, 1),
                t3(sc_.tp4_mk_ag + 128ull, DType::I32, 64, 24, 1),
                t1(sc_.draft_stoch_params, DType::F32, 64),
                t1(sc_.markov_prev, DType::I32, 64),
                t1(sc_.draft_stoch_out, DType::I32, 64),
                t2(sc_.draft_stoch_out + 256ull, DType::F32, 192, kBlockSize),
                t2(sc_.draft_stoch_out + 4096ull, DType::I32, 192, kBlockSize),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_ms[1] = {4u};
            dc.draft_markov_stoch_tp4_fin->add_tpc_grid(k_.markov_sample_top192, t_ms, s_ms, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            dc.draft_markov_stoch_tp4_fin->prepare();
        }

        // Phase 8 W1.1: Unified 0Tr-FGCB-Tree TP4 5-round exact full-vocab dynamic Best-First draft plans (~14 KiB code_pool!)
        if (mme_markov_tp4_t4_.signal_count > 0) {
            dc.draft_tree_step0 = std::make_unique<DirectPlan>(rt_);
            {
                auto& p0 = *dc.draft_tree_step0;
                SobTracker sob;
                const int s_fn = sob.next_sob++;
                uint32_t c_fn = 0u;
                DirectTpcTensor t_fn[4] = {
                    t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                    t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                    t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
                    t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                };
                const uint32_t s_eps[1] = {f32_bits(kNormEps)};
                c_fn += sob.add_tpc_into(p0, k_.final_norm, t_fn, s_eps, uint32_t(kBlockSize), -1, 0u, s_fn);
                DirectTpcTensor t_me[3] = {
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
                    t2(sc_.markov_emb, DType::BF16, 256, 1),
                };
                c_fn += sob.add_tpc_into(p0, k_.markov_embed, t_me, {}, 2u, -1, 0u, s_fn);

                const int s_lm = sob.next_sob++;
                uint32_t c_lm = 0u;
                if (draft_fp8_head_ && fp8_head_addr_ != 0) {
                    const int s_q = sob.next_sob++;
                    DirectTpcTensor t_q[4] = {
                        t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                        t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                        t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                        t2(sc_.dfly_h_corr, DType::U8, kDim, kBlockSize),
                    };
                    const uint32_t s_qa[3] = {0u, 2u, f32_bits(8.0f)};
                    const uint32_t c_q = sob.add_tpc_into(p0, k_.dfly_add3, t_q, s_qa, uint32_t(kBlockSize), s_fn, c_fn, s_q);
                    c_lm += sob.add_mme_into(p0, c1_drf_lm_f8, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, s_q, c_q, s_lm);
                } else {
                    c_lm += sob.add_mme_into(p0, c1_drf_lm_bf, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, s_fn, c_fn, s_lm);
                }
                c_lm += sob.add_mme_into(p0, c1_drf_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                                         sc_.markov_bias, -1, 0u, s_lm);
                sob.last_sob = s_lm;
                sob.last_credits = c_lm;

                DirectTpcTensor t_ma[4] = {
                    t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
                    t2(sc_.markov_bias, DType::F32, V_loc, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                };
                const uint32_t s_ma[4] = {V_loc, 0u, c1_mk_flags | 32u, v_off};
                sob.add_tpc(p0, k_.markov_add_argmax, t_ma, s_ma, 24u);

                DirectTpcTensor t_tr[3] = {
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t3(sc_.tp4_ag_part, DType::F32, 64, 1, 1),
                };
                const uint32_t s_tr[1] = {1u};
                sob.add_tpc(p0, k_.tree_topk_reduce, t_tr, s_tr, 1u, /*is_final=*/true);
                if (rt_.device_tick_enabled()) p0.set_prof_tag("drf_tree_s0");
                p0.prepare();
            }

            for (int step = 1; step < kBlockSize; ++step) {
                dc.draft_tree_step[step - 1] = std::make_unique<DirectPlan>(rt_);
                auto& pm = *dc.draft_tree_step[step - 1];
                const uint32_t b_prev = (step == 1) ? 1u : 4u;
                DirectTpcTensor t_tb[4] = {
                    t3(sc_.tp4_ag_recv, DType::F32, 64, b_prev, 4),
                    t2(sc_.dfly_cand_ids, DType::F32, 64, 64),
                    t1(sc_.markov_prev, DType::I32, 64),
                    t2(sc_.draft_stoch_out, DType::F32, 64, 32),
                };
                const uint32_t s_tb[1] = {uint32_t(step - 1)};
                pm.add_tpc_grid(k_.tree_build, t_tb, s_tb, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);

                DirectTpcTensor t_me[3] = {
                    t1(sc_.markov_prev, DType::I32, 4),
                    t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
                    t2(sc_.markov_emb, DType::BF16, 256, 4),
                };
                pm.add_tpc_grid(k_.markov_embed, t_me, {}, {8u, 1, 1, 1, 1}, 0, 24, 0, 1u, 1);

                pm.add_mme(mme_markov_tp4_t4_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                           1, 8u, 2);

                DirectTpcTensor t_ma[4] = {
                    t3(sc_.logits, DType::F32, V_loc, kBlockSize, 1),
                    t2(sc_.markov_bias, DType::F32, V_loc, 4),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 4),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 4),
                };
                const uint32_t s_ma[4] = {V_loc, uint32_t(step), c1_mk_flags | 32u, v_off};
                pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {96u, 1, 1, 1, 1}, 0, 24,
                                2, mme_markov_tp4_t4_.signal_count, 3);

                DirectTpcTensor t_tr[3] = {
                    t3(sc_.argmax_val, DType::F32, 64, 24, 4),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 4),
                    t3(sc_.tp4_ag_part, DType::F32, 64, 4, 1),
                };
                const uint32_t s_tr[1] = {1u};
                pm.add_tpc_grid(k_.tree_topk_reduce, t_tr, s_tr, {4u, 1, 1, 1, 1}, 0, 24, 3, 24u, -1);
                if (rt_.device_tick_enabled()) pm.set_prof_tag("drf_tree_s" + std::to_string(step));
                pm.prepare();
            }

            dc.draft_tree_fin = std::make_unique<DirectPlan>(rt_);
            {
                DirectTpcTensor t_tb[4] = {
                    t3(sc_.tp4_ag_recv, DType::F32, 64, 4, 4),
                    t2(sc_.dfly_cand_ids, DType::F32, 64, 64),
                    t1(sc_.markov_prev, DType::I32, 64),
                    t2(sc_.draft_stoch_out, DType::F32, 64, 32),
                };
                const uint32_t s_tb[1] = {4u};
                dc.draft_tree_fin->add_tpc_grid(k_.tree_build, t_tb, s_tb, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                if (rt_.device_tick_enabled()) dc.draft_tree_fin->set_prof_tag("drf_tree_fin");
                dc.draft_tree_fin->prepare();
            }
        }

        dc.built = true;
        return;
    }

    // P9-1 v3: Single-plan fused draft_head_base + 5x Markov steps (0 inter-plan SCAL barriers + step-0 markov overlapped!)
    // Wave 2B: Exact stochastic mirror `draft_head_fused_stoch` performing top-192 softmax+top_k/top_p+sampling on device!
    auto build_draft_head_fused = [&](DirectPlan& pf, bool stochastic) {
        SobTracker sob;
        const int s_fn = sob.next_sob++;
        uint32_t c_fn = 0u;
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
            t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
            t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        c_fn += sob.add_tpc_into(pf, k_.final_norm, t_fn, s_eps, uint32_t(kBlockSize), -1, 0u, s_fn);

        // Overlap step-0 markov_embed (2 TPCs) right alongside final_norm (5 TPCs)!
        DirectTpcTensor t_me[3] = {
            t1(sc_.markov_prev, DType::I32, 1),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, 1),
        };
        c_fn += sob.add_tpc_into(pf, k_.markov_embed, t_me, {}, 2u, -1, 0u, s_fn);

        const int s_lm = sob.next_sob++;
        uint32_t c_lm = 0u;
        if (draft_fp8_head_ && fp8_head_addr_ != 0) {
            const int s_q = sob.next_sob++;
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.dfly_h_corr, DType::U8, kDim, kBlockSize),
            };
            const uint32_t s_qa[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
            const uint32_t c_q = sob.add_tpc_into(pf, k_.dfly_add3, t_q, s_qa, uint32_t(kBlockSize), s_fn, c_fn, s_q);
            c_lm += sob.add_mme_into(pf, mme_lmhead_f8_t8_, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, s_q, c_q, s_lm);
        } else {
            c_lm += sob.add_mme_into(pf, mme_lmhead_t5_, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, s_fn, c_fn, s_lm);
        }
        // Step-0 markov head immediately follows LM head on MME FIFO (zero extra monitor!)
        c_lm += sob.add_mme_into(pf, mme_markov_t1_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                                 sc_.markov_bias, -1, 0u, s_lm);
        if (emit_conf_head) {
            DirectTpcTensor t_cf0[5] = {
                t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                t2(sc_.markov_emb, DType::BF16, 256, 1),
                t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, 1u),
            };
            const uint32_t s_cf0[2] = {0u, f32_bits(1.0f / mtp_conf_temp_[0])};
            c_lm += sob.add_tpc_into(pf, k_.conf_head, t_cf0, s_cf0, 1u, s_fn, c_fn, s_lm);
        }
        sob.last_sob = s_lm;
        sob.last_credits = c_lm;

        for (int step = 0; step < kBlockSize; ++step) {
            if (step > 0) {
                sob.add_tpc(pf, k_.markov_embed, t_me, {}, 2u);
                const int s_emb = sob.last_sob;
                const uint32_t c_emb = sob.last_credits;
                sob.add_mme(pf, mme_markov_t1_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias);
                if (emit_conf_head) {
                    DirectTpcTensor t_cf[5] = {
                        t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
                        t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
                        t2(sc_.markov_emb, DType::BF16, 256, 1),
                        t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                        t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, 1u),
                    };
                    const uint32_t s_cf[2] = {uint32_t(step), f32_bits(1.0f / mtp_conf_temp_[size_t(step)])};
                    sob.last_credits += sob.add_tpc_into(pf, k_.conf_head, t_cf, s_cf, 1u, s_emb, c_emb, sob.last_sob);
                }
            }
            DirectTpcTensor t_ma[4] = {
                t3(sc_.logits, DType::F32, kVocab, kBlockSize, 1),
                t2(sc_.markov_bias, DType::F32, kVocab, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t ma_fl = stochastic
                ? (c1_mk_flags | 4u | ((step == 3) ? 16u : 0u))
                : (c1_mk_flags | ((step == 0) ? 8u : 0u) | ((step == 3) ? 16u : 0u));
            const uint32_t s_ma[4] = {uint32_t(kVocab), uint32_t(step), ma_fl, 0u};
            sob.add_tpc(pf, k_.markov_add_argmax, t_ma, s_ma, 24u);

            if (stochastic) {
                DirectTpcTensor t_ms[8] = {
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.draft_stoch_params, DType::F32, 64),
                    t1(sc_.markov_prev, DType::I32, 64),
                    t1(sc_.draft_stoch_out, DType::I32, 64),
                    t2(sc_.draft_stoch_out + 256ull, DType::F32, 192, kBlockSize),
                    t2(sc_.draft_stoch_out + 4096ull, DType::I32, 192, kBlockSize),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                };
                const uint32_t s_ms[1] = {uint32_t(step)};
                sob.add_tpc(pf, k_.markov_sample_top192, t_ms, s_ms, 1u, /*is_final=*/(step + 1 == kBlockSize));
            } else {
                DirectTpcTensor t_rd[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, kVocab),
                    t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.markov_prev, DType::I32, 1),
                    t2(sc_.tp4_ag_part, DType::F32, 64, 1),
                };
                const uint32_t s_rd[2] = {0u, (step == 0) ? 6u : 3u};
                sob.add_tpc(pf, k_.dfly_cand_lmhead, t_rd, s_rd, 1u);

                DirectTpcTensor t_tr[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, kVocab),
                    t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
                    t3(sc_.tp4_ag_part, DType::F32, 64, 1, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.markov_prev, DType::I32, 1),
                    t1(sc_.dfly_out_toks, DType::I32, 64u),
                };
                const uint32_t s_tr[2] = {uint32_t(step), 7u};
                sob.add_tpc(pf, k_.dfly_cand_lmhead, t_tr, s_tr, 1u, /*is_final=*/(step + 1 == kBlockSize));
            }
        }
        pf.prepare();
    };
    dc.draft_head_fused = std::make_unique<DirectPlan>(rt_);
    build_draft_head_fused(*dc.draft_head_fused, false);
    dc.draft_head_fused_stoch = std::make_unique<DirectPlan>(rt_);
    build_draft_head_fused(*dc.draft_head_fused_stoch, true);

    // Phase 8 W1.1: Unified 0Tr-FGCB-Tree single-plan fused 5-round exact full-vocab tree builder (DP8 / 1-card!)
    if (mme_markov_t4_.signal_count > 0) {
        dc.draft_tree_fused = std::make_unique<DirectPlan>(rt_);
        auto& pf = *dc.draft_tree_fused;
        SobTracker sob;
        const int s_fn = sob.next_sob++;
        uint32_t c_fn = 0u;
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, kBlockSize),
            t2(sc_.pre_mix_a, DType::F32, 4, kBlockSize),
            t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        c_fn += sob.add_tpc_into(pf, k_.final_norm, t_fn, s_eps, uint32_t(kBlockSize), -1, 0u, s_fn);
        DirectTpcTensor t_me0[3] = {
            t1(sc_.markov_prev, DType::I32, 1),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, 1),
        };
        c_fn += sob.add_tpc_into(pf, k_.markov_embed, t_me0, {}, 2u, -1, 0u, s_fn);

        const int s_lm = sob.next_sob++;
        uint32_t c_lm = 0u;
        if (draft_fp8_head_ && fp8_head_addr_ != 0) {
            const int s_q = sob.next_sob++;
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.h_norm, DType::BF16, kDim, kBlockSize),
                t2(sc_.dfly_h_corr, DType::U8, kDim, kBlockSize),
            };
            const uint32_t s_qa[3] = {0u, 2u, f32_bits(8.0f)};
            const uint32_t c_q = sob.add_tpc_into(pf, k_.dfly_add3, t_q, s_qa, uint32_t(kBlockSize), s_fn, c_fn, s_q);
            c_lm += sob.add_mme_into(pf, mme_lmhead_f8_t8_, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, s_q, c_q, s_lm);
        } else {
            c_lm += sob.add_mme_into(pf, mme_lmhead_t5_, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, s_fn, c_fn, s_lm);
        }
        c_lm += sob.add_mme_into(pf, mme_markov_t1_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                                 sc_.markov_bias, -1, 0u, s_lm);
        sob.last_sob = s_lm;
        sob.last_credits = c_lm;

        const uint64_t tree_recv = sc_.dfly_cand_ids + 32768ull;
        DirectTpcTensor t_me4[3] = {
            t1(sc_.markov_prev, DType::I32, 4),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, 4),
        };
        for (int step = 0; step < kBlockSize; ++step) {
            const uint32_t b_cur = (step == 0) ? 1u : 4u;
            if (step > 0) {
                sob.add_tpc(pf, k_.markov_embed, t_me4, {}, 8u);
                sob.add_mme(pf, mme_markov_t4_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias);
            }
            DirectTpcTensor t_ma[4] = {
                t3(sc_.logits, DType::F32, kVocab, kBlockSize, 1),
                t2(sc_.markov_bias, DType::F32, kVocab, b_cur),
                t3(sc_.argmax_val, DType::F32, 64, 24, b_cur),
                t3(sc_.argmax_idx, DType::I32, 64, 24, b_cur),
            };
            const uint32_t s_ma[4] = {uint32_t(kVocab), uint32_t(step), c1_mk_flags | 32u, 0u};
            sob.add_tpc(pf, k_.markov_add_argmax, t_ma, s_ma, 24u * b_cur);

            DirectTpcTensor t_tr[3] = {
                t3(sc_.argmax_val, DType::F32, 64, 24, b_cur),
                t3(sc_.argmax_idx, DType::I32, 64, 24, b_cur),
                t3(tree_recv, DType::F32, 64, b_cur, 4),
            };
            const uint32_t s_tr[1] = {4u};
            sob.add_tpc(pf, k_.tree_topk_reduce, t_tr, s_tr, b_cur);

            DirectTpcTensor t_tb[4] = {
                t3(tree_recv, DType::F32, 64, b_cur, 4),
                t2(sc_.dfly_cand_ids, DType::F32, 64, 64),
                t1(sc_.markov_prev, DType::I32, 64),
                t2(sc_.draft_stoch_out, DType::F32, 64, 32),
            };
            const uint32_t s_tb[1] = {uint32_t(step)};
            sob.add_tpc(pf, k_.tree_build, t_tb, s_tb, 1u, /*is_final=*/(step + 1 == kBlockSize));
        }
        if (rt_.device_tick_enabled()) pf.set_prof_tag("drf_tree_fused");
        pf.prepare();
    }

    dc.built = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        const int64_t delta_b = int64_t(cp_after) - int64_t(cp_c1_start);
        std::printf("[dsv41][CODE_POOL] bucket=B1_c1 phase=base cb=-1 delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    double(delta_b) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}


}  // namespace g2m
