#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

Dsv41DraftResult Dsv41Engine::dspark_draft_c1(int32_t anchor_tok, int next_pos, int force_tree) {
    if (dfly2_enabled_) {
        drain_c1_commit();
        return dfly2_draft_c1(anchor_tok, next_pos);
    }
    prepare_dspark_c1();
    auto& dc = dspark_c1_;
    const double t0 = now_ms();

    int32_t draft_in[kBlockSize] = {anchor_tok, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId};
    int32_t draft_pos[kBlockSize] = {next_pos, next_pos + 1, next_pos + 2, next_pos + 3, next_pos + 4};
    int32_t npos = next_pos;
    int32_t prev_tok = anchor_tok;
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    const bool solo_avail = !host_kv_.enabled() || !kv_.has_solo_region() || !kv_.paged_idx ||
                            kv_.idx_pool.can_borrow_solo_now(KvGeometry::kSoloFrames, 1);
    const bool tree_hw_ok = next_pos >= 0 && next_pos <= c1_tree_max_pos() &&
                            (g1 || !host_kv_.enabled() || (kv_.has_c1_linear_region() && solo_avail));
    const int allow_tree = (force_tree < 0 || !tree_hw_ok)
        ? 0
        : ((force_tree > 0) ? 2 : ((g1 ? c1_tree_supported() : c1_tree_supported_for(0, next_pos)) ? 1 : 0));
    uint32_t tree_cfg[4] = {
        uint32_t(allow_tree),
        f32_bits(c1_tree_max_p1_),
        f32_bits(c1_tree_min_p2_),
        f32_bits(c1_tree_min_ratio_),
    };
    static const uint16_t kZeroAttnDraft[kBlockSize * kDim] = {};
    DirectRuntime::PdmaH2D h2ds[6] = {
        {draft_in, sc_.tok_ids, sizeof(draft_in)},
        {draft_pos, sc_.pos_buf, sizeof(draft_pos)},
        {&npos, sc_.next_pos_buf, 4u},
        {&prev_tok, sc_.markov_prev, 4u},
        {tree_cfg, sc_.dfly_out_toks + 6ull * 4ull, sizeof(tree_cfg)},
        {kZeroAttnDraft, sc_.attn_out_part, uint32_t(sizeof(kZeroAttnDraft))},
    };
    const std::span<const DirectRuntime::PdmaH2D> h2ds_sp(h2ds, g1 ? 6u : 5u);

    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_ag = c1_use_ep8_ag();
    const bool c1_att_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(kBlockSize);
    const bool chain_c1 = use_c1_chain_commit_ && use_t2 && rt_.chain_enabled();

    DirectPlan* mk_chain[6] = {
        dc.draft_head_base.get(),
        dc.draft_markov[0].get(), dc.draft_markov[1].get(), dc.draft_markov[2].get(),
        dc.draft_markov[3].get(), dc.draft_markov[4].get(),
    };
    Dsv41DraftResult res;
    res.draft_tokens.resize(kBlockSize);

    if (use_tp4_dense_) {
        if (chain_c1) {
            rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        } else {
            drain_c1_commit();
            rt_.pdma_h2d_scatter_sync(h2ds_sp);
            dc.draft_embed->run();
        }
        uint64_t seq_mk = 0;
        bool has_pend_drf_ffn = false;
        uint32_t pend_drf_so = 0u;
        uint64_t pend_drf_val = 0ull;
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            DirectPlan* pre_p = g1 ? dc.draft_pre_g1[m].get() : dl.pre_moe[0].get();
            if (use_t2) {
                uint64_t seq_att = 0;
                if (has_pend_drf_ffn) {
                    DirectPlan* mch[2] = {dc.draft_post_moe.get(), pre_p};
                    rt_.submit_overlap_chain_after_hcl(nullptr, pend_drf_so, pend_drf_val,
                                                        mch, /*signal_host=*/false, &seq_att, /*also_fence63=*/true);
                    has_pend_drf_ffn = false;
                } else if (chain_c1 && m == 0) {
                    DirectPlan* pre0[2] = {dc.draft_embed.get(), pre_p};
                    seq_att = rt_.submit_chain_signal_hcl(pre0, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq_att = rt_.submit_plan_signal_hcl(*pre_p, /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (c1_att_ag) {
                    comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = comm_->record_long_so();

                uint64_t seq_ffn = 0;
                DirectPlan* ffn_ch[3];
                int n_ffn = 0;
                ffn_ch[n_ffn++] = dc.draft_post_attn[m].get();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) ffn_ch[n_ffn++] = dc.draft_tp_mme_exec.get();
                if (dl.shared && !g1) ffn_ch[n_ffn++] = dl.shared.get();
                if (n_ffn > 1) {
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_ch, size_t(n_ffn)),
                                                        /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dc.draft_post_attn[m], /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                HclSyncInfo ev_ffn{};
                if (use_ag) {
                    // Pre-union sc_.y_moe_ag; separated every layer by attn_out AG/AR on comm_.
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok = comm_->all_gather_async(
                        sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16, ag_desc);
                    ev_ffn = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    ev_ffn = comm_->record_long_so();
                }
                if (m < 2) {
                    pend_drf_so = uint32_t(ev_ffn.long_so_index);
                    pend_drf_val = ev_ffn.target_value;
                    has_pend_drf_ffn = true;
                } else if (m == 2 && use_t2_tp) {
                    DirectPlan* tail[2] = {dc.draft_post_moe.get(), dc.draft_head_step0.get()};
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                        tail, /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *dc.draft_post_moe, /*signal_host=*/(m == 2 && !use_t2_tp), nullptr, /*also_fence63=*/true);
                }
            } else {
                pre_p->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (c1_att_ag) {
                        comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_attn[m]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (dl.shared && !g1) dl.shared->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_moe->run();
            }
        }
        if (use_t2 && use_t2_tp) {
            for (int s = 0; s < 4; ++s) {
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
                const auto ev_mk = tpc->record_long_so();
                rt_.submit_plan_after_hcl(uint32_t(ev_mk.long_so_index), ev_mk.target_value,
                                          *dc.draft_markov_tp4[s], /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
            }
            tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
            const auto ev_fin = tpc->record_long_so();
            rt_.submit_plan_after_hcl(uint32_t(ev_fin.long_so_index), ev_fin.target_value,
                                      *dc.draft_markov_tp4_fin, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
            rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
            c1_deferred_d2h_credits_ = 0u;
        } else {
            if (use_t2) {
                rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
                c1_deferred_d2h_credits_ = 0u;
            }
            dc.draft_head_step0->run();
            for (int s = 0; s < 4; ++s) {
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
                tpc->synchronize();
                dc.draft_markov_tp4[s]->run();
            }
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
            tpc->synchronize();
            dc.draft_markov_tp4_fin->run();
        }
        c1_commit_pending_ = false;
        int32_t out6[6]{};
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, out6, uint32_t(sizeof(out6)));
        for (int k = 0; k < kBlockSize; ++k) res.draft_tokens[size_t(k)] = out6[k];
        res.is_tree = (out6[5] != 0);
        if (cfg_.engram_l1_prelaunch && !g1) {
            const int32_t vtoks6[6] = {anchor_tok, out6[0], out6[1], out6[2], out6[3], out6[4]};
            const SpecTreeTopology pre_tr = res.is_tree
                ? SpecTreeTopology::make_legacy_s6_tree(vtoks6, next_pos)
                : SpecTreeTopology::make_linear(vtoks6, kVerifyK, next_pos);
            prelaunch_c1_engram(pre_tr, next_pos, kVerifyK, g1);
        }
        finish_draft_conf(rt_, sc_.mtp_conf, false,
                          (mtp2_conf_proj_addr_ != 0 && k_.conf_head != 0),
                          mtp_conf_debug_, cfg_.rank, 1, res.conf_probs);
        res.draft_ms = now_ms() - t0;
        return res;
    }

    if (chain_c1) {
        // Zero-bounce Commit -> Draft hardware chain (0 intermediate host waits + fused 20B D2H)!
        rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            uint64_t seq = 0;
            DirectPlan* pre_ch[3];
            int n_pre = 0;
            if (m == 0) pre_ch[n_pre++] = dc.draft_embed.get();
            pre_ch[n_pre++] = dl.pre_moe[0].get();
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) pre_ch[n_pre++] = dc.draft_tp_mme_exec.get();
            if (n_pre > 1) {
                seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(pre_ch, size_t(n_pre)),
                                                  /*also_fence63=*/true, /*also_host=*/false);
            } else {
                seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            if (use_ag) {
                comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
            } else {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
            }
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *dc.draft_post_moe, /*signal_host=*/false, nullptr, /*also_fence63=*/true);
        }
        DirectPlan* fused_p = dc.draft_head_fused.get();
        const uint64_t prior_d2h = c1_deferred_d2h_credits_;
        c1_deferred_d2h_credits_ = 0u;
        int32_t out6[6]{};
        rt_.run_chain_then_pdma_rx_sync(std::span<DirectPlan* const>(&fused_p, 1), sc_.dfly_out_toks,
                                        out6, uint32_t(sizeof(out6)), prior_d2h);
        for (int k = 0; k < kBlockSize; ++k) res.draft_tokens[size_t(k)] = out6[k];
        res.is_tree = (out6[5] != 0);
        c1_commit_pending_ = false;
        if (cfg_.engram_l1_prelaunch && !g1) {
            const int32_t vtoks6[6] = {anchor_tok, out6[0], out6[1], out6[2], out6[3], out6[4]};
            const SpecTreeTopology pre_tr = res.is_tree
                ? SpecTreeTopology::make_legacy_s6_tree(vtoks6, next_pos)
                : SpecTreeTopology::make_linear(vtoks6, kVerifyK, next_pos);
            prelaunch_c1_engram(pre_tr, next_pos, kVerifyK, g1);
        }
        finish_draft_conf(rt_, sc_.mtp_conf, false,
                          (mtp2_conf_proj_addr_ != 0 && k_.conf_head != 0),
                          mtp_conf_debug_, cfg_.rank, 1, res.conf_probs);
        res.draft_ms = now_ms() - t0;
        return res;
    }

    drain_c1_commit();
    rt_.pdma_h2d_scatter_sync(h2ds_sp);
    dc.draft_embed->run();

    if (use_t2) {
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            const bool is_last = (m == 2);
            uint64_t seq = 0;
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) {
                DirectPlan* pre_ch[2] = {dl.pre_moe[0].get(), dc.draft_tp_mme_exec.get()};
                seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(pre_ch, 2),
                                                  /*also_fence63=*/true, /*also_host=*/false);
            } else {
                seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            if (use_ag) {
                comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
            } else {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
            }
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *dc.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
        }
        rt_.wait_host_credits(1);
    } else {
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            dl.pre_moe[0]->run();
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
            if (cfg_.world_size > 1 && comm_) {
                if (use_ag) {
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                dl.shared->run();
                comm_->synchronize();
            } else {
                dl.shared->run();
            }
            dc.draft_post_moe->run();
        }
    }

    // Hardware-chained base LM head + 5 sequential Markov steps (ZERO host syncs + 1 single 24-byte PDMA D2H!)
    if (dc.draft_head_fused) {
        dc.draft_head_fused->run();
        int32_t out6[6]{};
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, out6, uint32_t(sizeof(out6)));
        for (int k = 0; k < kBlockSize; ++k) res.draft_tokens[size_t(k)] = out6[k];
        res.is_tree = (out6[5] != 0);
    } else {
        rt_.run_chain(mk_chain);
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.draft_tokens.data(), uint32_t(kBlockSize * 4));
    }
    if (cfg_.engram_l1_prelaunch && !g1) {
        const int32_t vtoks6[6] = {anchor_tok, res.draft_tokens[0], res.draft_tokens[1],
                                   res.draft_tokens[2], res.draft_tokens[3], res.draft_tokens[4]};
        const SpecTreeTopology pre_tr = res.is_tree
            ? SpecTreeTopology::make_legacy_s6_tree(vtoks6, next_pos)
            : SpecTreeTopology::make_linear(vtoks6, kVerifyK, next_pos);
        prelaunch_c1_engram(pre_tr, next_pos, kVerifyK, g1);
    }
    finish_draft_conf(rt_, sc_.mtp_conf, false,
                      (mtp2_conf_proj_addr_ != 0 && k_.conf_head != 0),
                      mtp_conf_debug_, cfg_.rank, 1, res.conf_probs);
    res.draft_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::dspark_draft_c1_backbone(int32_t anchor_tok, int next_pos) {
    drain_c1_engram_prelaunch();
    prepare_dspark_c1();
    auto& dc = dspark_c1_;

    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    int32_t draft_in[kBlockSize] = {anchor_tok, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId};
    int32_t draft_pos[kBlockSize] = {next_pos, next_pos + 1, next_pos + 2, next_pos + 3, next_pos + 4};
    int32_t npos = next_pos;
    static const uint16_t kZeroAttnDraft[kBlockSize * kDim] = {};
    DirectRuntime::PdmaH2D h2ds[4] = {
        {draft_in, sc_.tok_ids, sizeof(draft_in)},
        {draft_pos, sc_.pos_buf, sizeof(draft_pos)},
        {&npos, sc_.next_pos_buf, 4u},
        {kZeroAttnDraft, sc_.attn_out_part, uint32_t(sizeof(kZeroAttnDraft))},
    };
    const std::span<const DirectRuntime::PdmaH2D> h2ds_sp(h2ds, g1 ? 4u : 3u);

    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_ag = c1_use_ep8_ag();
    const bool c1_att_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(kBlockSize);
    const bool chain_c1 = use_c1_chain_commit_ && use_t2 && rt_.chain_enabled();

    if (use_tp4_dense_) {
        if (chain_c1) {
            rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        } else {
            drain_c1_commit();
            rt_.pdma_h2d_scatter_sync(h2ds_sp);
            dc.draft_embed->run();
        }
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            DirectPlan* pre_p = g1 ? dc.draft_pre_g1[m].get() : dl.pre_moe[0].get();
            if (use_t2) {
                uint64_t seq_att = 0;
                if (chain_c1 && m == 0) {
                    DirectPlan* pre0[2] = {dc.draft_embed.get(), pre_p};
                    seq_att = rt_.submit_chain_signal_hcl(pre0, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq_att = rt_.submit_plan_signal_hcl(*pre_p, /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (c1_att_ag) {
                    comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = comm_->record_long_so();

                uint64_t seq_ffn = 0;
                DirectPlan* ffn_ch[3];
                int n_ffn = 0;
                ffn_ch[n_ffn++] = dc.draft_post_attn[m].get();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) ffn_ch[n_ffn++] = dc.draft_tp_mme_exec.get();
                if (dl.shared && !g1) ffn_ch[n_ffn++] = dl.shared.get();
                if (n_ffn > 1) {
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_ch, size_t(n_ffn)),
                                                        /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dc.draft_post_attn[m], /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                HclSyncInfo ev_ffn{};
                if (use_ag) {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok = comm_->all_gather_async(
                        sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16, ag_desc);
                    ev_ffn = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    ev_ffn = comm_->record_long_so();
                }
                rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                          *dc.draft_post_moe, /*signal_host=*/(m == 2), nullptr, /*also_fence63=*/true);
            } else {
                pre_p->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (c1_att_ag) {
                        comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_attn[m]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (dl.shared && !g1) dl.shared->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_moe->run();
            }
        }
        if (use_t2) {
            rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
            c1_deferred_d2h_credits_ = 0u;
        }
        c1_commit_pending_ = false;
        dc.draft_head_base->run();
        return;
    }

    if (chain_c1) {
        rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            uint64_t seq = 0;
            DirectPlan* pre_ch[3];
            int n_pre = 0;
            if (m == 0) pre_ch[n_pre++] = dc.draft_embed.get();
            pre_ch[n_pre++] = dl.pre_moe[0].get();
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) pre_ch[n_pre++] = dc.draft_tp_mme_exec.get();
            if (n_pre > 1) {
                seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(pre_ch, size_t(n_pre)),
                                                  /*also_fence63=*/true, /*also_host=*/false);
            } else {
                seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            if (use_ag) {
                comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
            } else {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
            }
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *dc.draft_post_moe, /*signal_host=*/(m == 2), nullptr, /*also_fence63=*/true);
        }
        rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
        c1_deferred_d2h_credits_ = 0u;
        c1_commit_pending_ = false;
    } else {
        drain_c1_commit();
        rt_.pdma_h2d_scatter_sync(h2ds_sp);
        dc.draft_embed->run();
        if (use_t2) {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                uint64_t seq = 0;
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) {
                    DirectPlan* pre_ch[2] = {dl.pre_moe[0].get(), dc.draft_tp_mme_exec.get()};
                    seq = rt_.submit_chain_signal_hcl(pre_ch, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (use_ag) {
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev = comm_->record_long_so();
                rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                                 *dc.draft_post_moe, /*signal_host=*/(m == 2), nullptr, /*also_fence63=*/true);
            }
            rt_.wait_host_credits(1);
        } else {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                dl.pre_moe[0]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    dl.shared->run();
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                }
                dc.draft_post_moe->run();
            }
        }
    }
    dc.draft_head_base->run();
}

void Dsv41Engine::dspark_draft_c1_stochastic(int32_t anchor_tok, int next_pos,
                                             float temperature, int top_k, float top_p,
                                             const float u5[5], int32_t out_toks[5],
                                             float out_probs[5 * 192], int32_t out_ids[5 * 192],
                                             bool* out_is_tree, int force_tree) {
    prepare_dspark_c1();
    auto& dc = dspark_c1_;

    int32_t draft_in[kBlockSize] = {anchor_tok, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId};
    int32_t draft_pos[kBlockSize] = {next_pos, next_pos + 1, next_pos + 2, next_pos + 3, next_pos + 4};
    int32_t npos = next_pos;
    int32_t prev_tok = anchor_tok;
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    const bool solo_avail = !host_kv_.enabled() || !kv_.has_solo_region() || !kv_.paged_idx ||
                            kv_.idx_pool.can_borrow_solo_now(KvGeometry::kSoloFrames, 1);
    const bool tree_hw_ok = next_pos >= 0 && next_pos <= c1_tree_max_pos() &&
                            (g1 || !host_kv_.enabled() || (kv_.has_c1_linear_region() && solo_avail));
    const int allow_tree = (force_tree < 0 || !tree_hw_ok)
        ? 0
        : ((force_tree > 0) ? 2 : ((g1 ? c1_tree_supported() : c1_tree_supported_for(0, next_pos)) ? 1 : 0));
    uint32_t stoch_params[16] = {};
    stoch_params[0] = f32_bits(1.0f / temperature);
    stoch_params[1] = uint32_t(std::max(0, top_k));
    stoch_params[2] = f32_bits(top_p);
    stoch_params[3] = f32_bits(20.0f);
    for (int k = 0; k < 5; ++k) stoch_params[4 + k] = f32_bits(u5[k]);
    stoch_params[10] = uint32_t(allow_tree);
    stoch_params[11] = f32_bits(c1_tree_max_p1_);
    stoch_params[12] = f32_bits(c1_tree_min_p2_);
    stoch_params[13] = f32_bits(c1_tree_min_ratio_);

    static const uint16_t kZeroAttnDraft[kBlockSize * kDim] = {};
    DirectRuntime::PdmaH2D h2ds[6] = {
        {draft_in, sc_.tok_ids, sizeof(draft_in)},
        {draft_pos, sc_.pos_buf, sizeof(draft_pos)},
        {&npos, sc_.next_pos_buf, 4u},
        {&prev_tok, sc_.markov_prev, 4u},
        {stoch_params, sc_.draft_stoch_params, sizeof(stoch_params)},
        {kZeroAttnDraft, sc_.attn_out_part, uint32_t(sizeof(kZeroAttnDraft))},
    };
    const std::span<const DirectRuntime::PdmaH2D> h2ds_sp(h2ds, g1 ? 6u : 5u);

    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_ag = c1_use_ep8_ag();
    const bool c1_att_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(kBlockSize);
    const bool chain_c1 = use_c1_chain_commit_ && use_t2 && rt_.chain_enabled();
    alignas(64) uint8_t raw_out[8192];

    if (use_tp4_dense_) {
        if (chain_c1) {
            rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        } else {
            drain_c1_commit();
            rt_.pdma_h2d_scatter_sync(h2ds_sp);
            dc.draft_embed->run();
        }
        uint64_t seq_mk = 0;
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            DirectPlan* pre_p = g1 ? dc.draft_pre_g1[m].get() : dl.pre_moe[0].get();
            if (use_t2) {
                uint64_t seq_att = 0;
                if (chain_c1 && m == 0) {
                    DirectPlan* pre0[2] = {dc.draft_embed.get(), pre_p};
                    seq_att = rt_.submit_chain_signal_hcl(pre0, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq_att = rt_.submit_plan_signal_hcl(*pre_p, /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (c1_att_ag) {
                    comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = comm_->record_long_so();

                uint64_t seq_ffn = 0;
                DirectPlan* ffn_ch[3];
                int n_ffn = 0;
                ffn_ch[n_ffn++] = dc.draft_post_attn[m].get();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) ffn_ch[n_ffn++] = dc.draft_tp_mme_exec.get();
                if (dl.shared && !g1) ffn_ch[n_ffn++] = dl.shared.get();
                if (n_ffn > 1) {
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_ch, size_t(n_ffn)),
                                                        /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dc.draft_post_attn[m], /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                HclSyncInfo ev_ffn{};
                if (use_ag) {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok = comm_->all_gather_async(
                        sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16, ag_desc);
                    ev_ffn = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    ev_ffn = comm_->record_long_so();
                }
                if (m == 2 && use_t2_tp) {
                    DirectPlan* tail[2] = {dc.draft_post_moe.get(), dc.draft_head_stoch_step0.get()};
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                        tail, /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *dc.draft_post_moe, /*signal_host=*/(m == 2 && !use_t2_tp), nullptr, /*also_fence63=*/true);
                }
            } else {
                pre_p->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (c1_att_ag) {
                        comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_attn[m]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (dl.shared && !g1) dl.shared->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_moe->run();
            }
        }
        if (use_t2 && use_t2_tp) {
            for (int s = 0; s < 4; ++s) {
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
                tpc->all_gather(sc_.tp4_mk_part, sc_.tp4_mk_ag, 6u * 64u, hcclFloat32);
                const auto ev_mk = tpc->record_long_so();
                rt_.submit_plan_after_hcl(uint32_t(ev_mk.long_so_index), ev_mk.target_value,
                                          *dc.draft_markov_stoch_tp4[s], /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
            }
            tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
            tpc->all_gather(sc_.tp4_mk_part, sc_.tp4_mk_ag, 6u * 64u, hcclFloat32);
            const auto ev_fin = tpc->record_long_so();
            rt_.submit_plan_after_hcl(uint32_t(ev_fin.long_so_index), ev_fin.target_value,
                                      *dc.draft_markov_stoch_tp4_fin, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
            rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
            c1_deferred_d2h_credits_ = 0u;
        } else {
            if (use_t2) {
                rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
                c1_deferred_d2h_credits_ = 0u;
            }
            dc.draft_head_stoch_step0->run();
            for (int s = 0; s < 4; ++s) {
                tpc->all_gather(sc_.tp4_mk_part, sc_.tp4_mk_ag, 6u * 64u, hcclFloat32);
                tpc->synchronize();
                dc.draft_markov_stoch_tp4[s]->run();
            }
            tpc->all_gather(sc_.tp4_mk_part, sc_.tp4_mk_ag, 6u * 64u, hcclFloat32);
            tpc->synchronize();
            dc.draft_markov_stoch_tp4_fin->run();
        }
        c1_commit_pending_ = false;
        if (cfg_.rank == 0) {
            rt_.pdma_d2h_sync(sc_.draft_stoch_out, raw_out, uint32_t(sizeof(raw_out)));
            std::memcpy(out_toks, raw_out, size_t(kBlockSize) * sizeof(int32_t));
            if (out_is_tree) {
                int32_t tf = 0;
                std::memcpy(&tf, raw_out + 5u * sizeof(int32_t), sizeof(int32_t));
                *out_is_tree = (tf != 0);
            }
            std::memcpy(out_probs, raw_out + 256u, size_t(kBlockSize) * 192u * sizeof(float));
            std::memcpy(out_ids, raw_out + 4096u, size_t(kBlockSize) * 192u * sizeof(int32_t));
        } else if (out_is_tree) {
            *out_is_tree = false;
        }
        return;
    }

    if (chain_c1) {
        rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            uint64_t seq = 0;
            DirectPlan* pre_ch[3];
            int n_pre = 0;
            if (m == 0) pre_ch[n_pre++] = dc.draft_embed.get();
            pre_ch[n_pre++] = dl.pre_moe[0].get();
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) pre_ch[n_pre++] = dc.draft_tp_mme_exec.get();
            if (n_pre > 1) {
                seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(pre_ch, size_t(n_pre)),
                                                  /*also_fence63=*/true, /*also_host=*/false);
            } else {
                seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            if (use_ag) {
                comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
            } else {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
            }
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *dc.draft_post_moe, /*signal_host=*/(cfg_.rank != 0 && m == 2),
                                             nullptr, /*also_fence63=*/true);
        }
        const uint64_t prior_d2h = c1_deferred_d2h_credits_;
        c1_deferred_d2h_credits_ = 0u;
        if (cfg_.rank == 0) {
            DirectPlan* stoch_p = dc.draft_head_fused_stoch.get();
            rt_.run_chain_then_pdma_rx_sync(std::span<DirectPlan* const>(&stoch_p, 1),
                                            sc_.draft_stoch_out, raw_out, uint32_t(sizeof(raw_out)), prior_d2h);
        } else {
            rt_.wait_host_credits(1u + prior_d2h);
        }
        c1_commit_pending_ = false;
    } else {
        drain_c1_commit();
        rt_.pdma_h2d_scatter_sync(h2ds_sp);
        dc.draft_embed->run();
        if (use_t2) {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                uint64_t seq = 0;
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) {
                    DirectPlan* pre_ch[2] = {dl.pre_moe[0].get(), dc.draft_tp_mme_exec.get()};
                    seq = rt_.submit_chain_signal_hcl(pre_ch, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (use_ag) {
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev = comm_->record_long_so();
                rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                                 *dc.draft_post_moe, /*signal_host=*/(m == 2), nullptr, /*also_fence63=*/true);
            }
            rt_.wait_host_credits(1);
        } else {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                dl.pre_moe[0]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    dl.shared->run();
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                }
                dc.draft_post_moe->run();
            }
        }
        if (cfg_.rank == 0) {
            dc.draft_head_fused_stoch->run();
            rt_.pdma_d2h_sync(sc_.draft_stoch_out, raw_out, uint32_t(sizeof(raw_out)));
        }
    }

    if (cfg_.rank == 0) {
        std::memcpy(out_toks, raw_out, size_t(kBlockSize) * sizeof(int32_t));
        if (out_is_tree) {
            int32_t tf = 0;
            std::memcpy(&tf, raw_out + 5u * sizeof(int32_t), sizeof(int32_t));
            *out_is_tree = (tf != 0);
        }
        std::memcpy(out_probs, raw_out + 256u, size_t(kBlockSize) * 192u * sizeof(float));
        std::memcpy(out_ids, raw_out + 4096u, size_t(kBlockSize) * 192u * sizeof(int32_t));
    } else if (out_is_tree) {
        *out_is_tree = false;
    }
}

void Dsv41Engine::dspark_draft_c1_markov_step(int step, int32_t prev_tok, std::vector<float>& out_logits) {
    auto& dc = dspark_c1_;
    DirectRuntime::PdmaH2D h2d{&prev_tok, sc_.markov_prev, 4u};
    rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(&h2d, 1));
    dc.draft_markov_logits[step]->run();
    out_logits.resize(size_t(kVocab));
    rt_.pdma_d2h_sync(sc_.markov_bias, out_logits.data(), uint32_t(size_t(kVocab) * sizeof(float)));
}

void Dsv41Engine::dspark_draft_c1_markov_step_topk(int step, int32_t prev_tok,
                                                   float out_vals[192], int32_t out_ids[192]) {
    auto& dc = dspark_c1_;
    DirectRuntime::PdmaH2D h2d{&prev_tok, sc_.markov_prev, 4u};
    rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(&h2d, 1));
    dc.draft_markov_logits[step]->run();
    if (EpCommunicator* tpc = tp_comm_eff(); use_tp4_dense_ && tpc) {
        tpc->all_gather(sc_.tp4_mk_part, sc_.tp4_mk_ag, 6u * 64u, hcclFloat32);
        tpc->synchronize();
        alignas(64) uint32_t raw_u[24 * 64];
        rt_.pdma_d2h_sync(sc_.tp4_mk_ag, raw_u, sizeof(raw_u));
        const float* raw_f = reinterpret_cast<const float*>(raw_u);
        const int32_t* raw_i = reinterpret_cast<const int32_t*>(raw_u);
        for (int p = 0; p < 24; ++p) {
            for (int k = 0; k < 8; ++k) {
                out_vals[p * 8 + k] = raw_f[p * 64 + k];
                out_ids[p * 8 + k] = raw_i[p * 64 + 32 + k];
            }
        }
        return;
    }
    float raw_v[24 * 64];
    int32_t raw_i[24 * 64];
    rt_.pdma_d2h_sync(sc_.argmax_val, raw_v, sizeof(raw_v));
    rt_.pdma_d2h_sync(sc_.argmax_idx, raw_i, sizeof(raw_i));
    for (int p = 0; p < 24; ++p) {
        for (int k = 0; k < 8; ++k) {
            out_vals[p * 8 + k] = raw_v[p * 64 + k];
            out_ids[p * 8 + k] = raw_i[p * 64 + k];
        }
    }
}

void Dsv41Engine::dspark_draft_c1_gen_tree(int32_t anchor_tok, int next_pos, int target_n,
                                           bool is_stoch, float temperature, int top_k, float top_p,
                                           const float* u128,
                                           SpecTreeTopology& out_tree,
                                           DraftSparseDist out_q[SpecTreeTopology::kMaxNodes],
                                           int force_mode) {
    prepare_dspark_c1();
    auto& dc = dspark_c1_;
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    int eff_target_n = (target_n >= 12 && c1_wide_supported(12)) ? 12
                     : ((target_n >= 8 && c1_wide_supported(8)) ? 8 : 6);
    auto g1_tree_ok = [&](int tn) -> bool {
        if (!c1_tree_supported()) return false;
        if (!host_kv_.enabled() || tn == kVerifyK) return true;
        const int end_p = next_pos + 2 * tn;
        return kv_.has_c1_linear_region() &&
               end_p <= kv_.c1_linear_cap(3) &&
               (end_p >> 1) <= kv_.c1_linear_cap(0);
    };
    bool tree_hw_ok = (next_pos >= 0 && next_pos <= c1_tree_max_pos()) &&
                      (g1 ? g1_tree_ok(eff_target_n) : c1_tree_supported_for(0, next_pos, eff_target_n));
    if (!tree_hw_ok && eff_target_n > 6) {
        eff_target_n = 6;
        tree_hw_ok = (next_pos >= 0 && next_pos <= c1_tree_max_pos()) &&
                     (g1 ? g1_tree_ok(6) : c1_tree_supported_for(0, next_pos, 6));
    }
    const bool allow_tree = (force_mode >= 0) && tree_hw_ok &&
                            (use_tp4_dense_ ? (dc.draft_tree_step0 != nullptr) : (dc.draft_tree_fused != nullptr));
    if (!allow_tree) eff_target_n = kVerifyK;
    const uint32_t mode_flags = uint32_t((is_stoch ? 1 : 0) | ((force_mode < 0) ? 2 : 0) | (allow_tree ? 4 : 0));

    uint32_t cfg_and_u[192] = {};
    cfg_and_u[0] = uint32_t(eff_target_n);
    cfg_and_u[1] = mode_flags;
    cfg_and_u[2] = f32_bits((is_stoch && temperature > 1e-6f) ? (1.0f / temperature) : 1.0f);
    cfg_and_u[3] = uint32_t(top_k);
    cfg_and_u[4] = f32_bits(top_p);
    cfg_and_u[5] = f32_bits(18.0f);
    cfg_and_u[6] = uint32_t(anchor_tok);
    for (int i = 0; i < 128; ++i) {
        const float uv = (is_stoch && u128) ? u128[i] : 0.5f;
        cfg_and_u[64 + i] = f32_bits(uv);
    }

    int32_t draft_in[kBlockSize] = {anchor_tok, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId, kNoiseTokenId};
    int32_t draft_pos[kBlockSize] = {next_pos, next_pos + 1, next_pos + 2, next_pos + 3, next_pos + 4};
    int32_t npos = next_pos;
    int32_t prev_tok = anchor_tok;
    static const uint16_t kZeroAttnDraft[kBlockSize * kDim] = {};
    DirectRuntime::PdmaH2D h2ds[6] = {
        {draft_in, sc_.tok_ids, sizeof(draft_in)},
        {draft_pos, sc_.pos_buf, sizeof(draft_pos)},
        {&npos, sc_.next_pos_buf, 4u},
        {&prev_tok, sc_.markov_prev, 4u},
        {cfg_and_u, sc_.dfly_cand_ids, sizeof(cfg_and_u)},
        {kZeroAttnDraft, sc_.attn_out_part, uint32_t(sizeof(kZeroAttnDraft))},
    };
    const std::span<const DirectRuntime::PdmaH2D> h2ds_sp(h2ds, g1 ? 6u : 5u);

    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_ag = c1_use_ep8_ag();
    const bool c1_att_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(kBlockSize);
    const bool chain_c1 = use_c1_chain_commit_ && use_t2 && rt_.chain_enabled();

    if (use_tp4_dense_) {
        if (chain_c1) {
            rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        } else {
            drain_c1_commit();
            rt_.pdma_h2d_scatter_sync(h2ds_sp);
            dc.draft_embed->run();
        }
        uint64_t seq_mk = 0;
        bool has_pend_drf_ffn = false;
        uint32_t pend_drf_so = 0u;
        uint64_t pend_drf_val = 0ull;
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            DirectPlan* pre_p = g1 ? dc.draft_pre_g1[m].get() : dl.pre_moe[0].get();
            if (use_t2) {
                uint64_t seq_att = 0;
                if (has_pend_drf_ffn) {
                    DirectPlan* mch[2] = {dc.draft_post_moe.get(), pre_p};
                    rt_.submit_overlap_chain_after_hcl(nullptr, pend_drf_so, pend_drf_val,
                                                        mch, /*signal_host=*/false, &seq_att, /*also_fence63=*/true);
                    has_pend_drf_ffn = false;
                } else if (chain_c1 && m == 0) {
                    DirectPlan* pre0[2] = {dc.draft_embed.get(), pre_p};
                    seq_att = rt_.submit_chain_signal_hcl(pre0, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq_att = rt_.submit_plan_signal_hcl(*pre_p, /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (c1_att_ag) {
                    comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = comm_->record_long_so();

                uint64_t seq_ffn = 0;
                DirectPlan* ffn_ch[3];
                int n_ffn = 0;
                ffn_ch[n_ffn++] = dc.draft_post_attn[m].get();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) ffn_ch[n_ffn++] = dc.draft_tp_mme_exec.get();
                if (dl.shared && !g1) ffn_ch[n_ffn++] = dl.shared.get();
                if (n_ffn > 1) {
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_ch, size_t(n_ffn)),
                                                        /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dc.draft_post_attn[m], /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                HclSyncInfo ev_ffn{};
                if (use_ag) {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok = comm_->all_gather_async(
                        sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16, ag_desc);
                    ev_ffn = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    ev_ffn = comm_->record_long_so();
                }
                if (m < 2) {
                    pend_drf_so = uint32_t(ev_ffn.long_so_index);
                    pend_drf_val = ev_ffn.target_value;
                    has_pend_drf_ffn = true;
                } else if (m == 2 && use_t2_tp) {
                    DirectPlan* tail[2] = {dc.draft_post_moe.get(), dc.draft_tree_step0.get()};
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                        tail, /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *dc.draft_post_moe, /*signal_host=*/(m == 2 && !use_t2_tp), nullptr, /*also_fence63=*/true);
                }
            } else {
                pre_p->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (c1_att_ag) {
                        comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_attn[m]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (dl.shared && !g1) dl.shared->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    comm_->synchronize();
                }
                dc.draft_post_moe->run();
            }
        }
        if (use_t2 && use_t2_tp) {
            for (int s = 0; s < 4; ++s) {
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, (s == 0) ? 64u : 256u, hcclFloat32);
                const auto ev_mk = tpc->record_long_so();
                rt_.submit_plan_after_hcl(uint32_t(ev_mk.long_so_index), ev_mk.target_value,
                                          *dc.draft_tree_step[s], /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
            }
            tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 256u, hcclFloat32);
            const auto ev_fin = tpc->record_long_so();
            rt_.submit_plan_after_hcl(uint32_t(ev_fin.long_so_index), ev_fin.target_value,
                                      *dc.draft_tree_fin, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
            rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
            c1_deferred_d2h_credits_ = 0u;
        } else {
            if (use_t2) {
                rt_.wait_host_credits(1u + c1_deferred_d2h_credits_);
                c1_deferred_d2h_credits_ = 0u;
            }
            dc.draft_tree_step0->run();
            for (int s = 0; s < 4; ++s) {
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, (s == 0) ? 64u : 256u, hcclFloat32);
                tpc->synchronize();
                dc.draft_tree_step[s]->run();
            }
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 256u, hcclFloat32);
            tpc->synchronize();
            dc.draft_tree_fin->run();
        }
        c1_commit_pending_ = false;
    } else if (chain_c1) {
        rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        for (int m = 0; m < 3; ++m) {
            auto& dl = dc.draft_layers[m];
            uint64_t seq = 0;
            DirectPlan* pre_ch[3];
            int n_pre = 0;
            if (m == 0) pre_ch[n_pre++] = dc.draft_embed.get();
            pre_ch[n_pre++] = dl.pre_moe[0].get();
            if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) pre_ch[n_pre++] = dc.draft_tp_mme_exec.get();
            if (n_pre > 1) {
                seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(pre_ch, size_t(n_pre)),
                                                  /*also_fence63=*/true, /*also_host=*/false);
            } else {
                seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
            if (use_ag) {
                comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
            } else {
                comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
            }
            const auto ev = comm_->record_long_so();
            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                             *dc.draft_post_moe, /*signal_host=*/false, nullptr, /*also_fence63=*/true);
        }
        DirectPlan* fused_p = dc.draft_tree_fused.get();
        const uint64_t prior_d2h = c1_deferred_d2h_credits_;
        c1_deferred_d2h_credits_ = 0u;
        uint32_t raw_out[25 * 64] = {};
        const uint32_t rx_bytes = is_stoch ? uint32_t(sizeof(raw_out)) : 256u;
        rt_.run_chain_then_pdma_rx_sync(std::span<DirectPlan* const>(&fused_p, 1), sc_.draft_stoch_out,
                                        raw_out, rx_bytes, prior_d2h);
        c1_commit_pending_ = false;
        int32_t hdr[64];
        std::memcpy(hdr, raw_out, 256u);
        out_tree = SpecTreeTopology{};
        const bool built_tree = (hdr[49] != 0);
        const int phys_target = built_tree ? eff_target_n : kVerifyK;
        const int actual_n = std::clamp(int(hdr[48]), 1, phys_target);
        out_tree.n_nodes = actual_n;
        out_tree.target_n = phys_target;
        for (int i = 0; i < actual_n; ++i) {
            out_tree.tok[i] = hdr[i];
            out_tree.par[i] = int8_t(hdr[16 + i]);
            out_tree.dep[i] = uint8_t(hdr[32 + i]);
        }
        out_tree.is_gen_tree = built_tree && (phys_target > 6 || !out_tree.is_linear_chain() || actual_n < phys_target || force_mode > 0);
        out_tree.build_derived(next_pos);
        if (out_q) {
            for (int u = 0; u < SpecTreeTopology::kMaxNodes; ++u) out_q[u].entries.clear();
            if (is_stoch) {
                const int n_qslots = std::clamp(int(hdr[62]), 0, 12);
                for (int u = 0; u < actual_n && u < 12; ++u) {
                    const int qs = int(hdr[50 + u]);
                    if (qs < 0 || qs >= n_qslots) continue;
                    float qp[64];
                    int32_t qi[64];
                    std::memcpy(qp, raw_out + (1 + qs * 2) * 64, 256u);
                    std::memcpy(qi, raw_out + (2 + qs * 2) * 64, 256u);
                    auto& ent = out_q[u].entries;
                    ent.reserve(64);
                    for (int j = 0; j < 64; ++j) {
                        if (qi[j] < 0 || qp[j] <= 0.0f) break;
                        ent.emplace_back(qi[j], qp[j]);
                    }
                    std::sort(ent.begin(), ent.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                }
            }
        }
        if (cfg_.engram_l1_prelaunch && !g1) {
            prelaunch_c1_engram(out_tree, next_pos, out_tree.target_n, g1);
        }
        return;
    } else {
        drain_c1_commit();
        rt_.pdma_h2d_scatter_sync(h2ds_sp);
        dc.draft_embed->run();
        if (use_t2) {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                const bool is_last = (m == 2);
                uint64_t seq = 0;
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) {
                    DirectPlan* pre_ch[2] = {dl.pre_moe[0].get(), dc.draft_tp_mme_exec.get()};
                    seq = rt_.submit_chain_signal_hcl(pre_ch, /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seq = rt_.submit_plan_signal_hcl(*dl.pre_moe[0], /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (use_ag) {
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev = comm_->record_long_so();
                rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                                 *dc.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            }
            rt_.wait_host_credits(1);
        } else {
            for (int m = 0; m < 3; ++m) {
                auto& dl = dc.draft_layers[m];
                dl.pre_moe[0]->run();
                if (dc.use_draft_tp_mme && dc.draft_tp_mme_exec) dc.draft_tp_mme_exec->run();
                if (cfg_.world_size > 1 && comm_) {
                    if (use_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kBlockSize) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kBlockSize) * kDim, hcclBfloat16, hcclSum);
                    }
                    dl.shared->run();
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                }
                dc.draft_post_moe->run();
            }
        }
        dc.draft_tree_fused->run();
    }

    uint32_t raw_out[25 * 64] = {};
    const uint32_t rx_bytes = is_stoch ? uint32_t(sizeof(raw_out)) : 256u;
    rt_.pdma_d2h_sync(sc_.draft_stoch_out, raw_out, rx_bytes);

    int32_t hdr[64];
    std::memcpy(hdr, raw_out, 256u);
    out_tree = SpecTreeTopology{};
    const bool built_tree = (hdr[49] != 0);
    const int phys_target = built_tree ? eff_target_n : kVerifyK;
    const int actual_n = std::clamp(int(hdr[48]), 1, phys_target);
    out_tree.n_nodes = actual_n;
    out_tree.target_n = phys_target;
    for (int i = 0; i < actual_n; ++i) {
        out_tree.tok[i] = hdr[i];
        out_tree.par[i] = int8_t(hdr[16 + i]);
        out_tree.dep[i] = uint8_t(hdr[32 + i]);
    }
    out_tree.is_gen_tree = built_tree && (phys_target > 6 || !out_tree.is_linear_chain() || actual_n < phys_target || force_mode > 0);
    out_tree.build_derived(next_pos);

    if (out_q) {
        for (int u = 0; u < SpecTreeTopology::kMaxNodes; ++u) out_q[u].entries.clear();
        if (is_stoch) {
            const int n_qslots = std::clamp(int(hdr[62]), 0, 12);
            for (int u = 0; u < actual_n && u < 12; ++u) {
                const int qs = int(hdr[50 + u]);
                if (qs < 0 || qs >= n_qslots) continue;
                float qp[64];
                int32_t qi[64];
                std::memcpy(qp, raw_out + (1 + qs * 2) * 64, 256u);
                std::memcpy(qi, raw_out + (2 + qs * 2) * 64, 256u);
                auto& ent = out_q[u].entries;
                ent.reserve(64);
                for (int j = 0; j < 64; ++j) {
                    if (qi[j] < 0 || qp[j] <= 0.0f) break;
                    ent.emplace_back(qi[j], qp[j]);
                }
                std::sort(ent.begin(), ent.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
        }
    }
    if (cfg_.engram_l1_prelaunch && !g1) {
        prelaunch_c1_engram(out_tree, next_pos, out_tree.target_n, g1);
    }
}

void Dsv41Engine::drain_c1_engram_prelaunch() {
    c1_engram_prelaunch_.reset_and_drain([&]() {
        if (engram_) engram_->wait_async_l14();
    });
}

void Dsv41Engine::prelaunch_c1_engram(const SpecTreeTopology& tree_in, int start_pos, int K, bool g1) {
    if (!cfg_.engram_l1_prelaunch || g1 || !engram_ || !h_engram_l1_ || !h_engram_l14_) return;
    if (K <= 0 || K > 12 || start_pos < 0) return;
    drain_c1_engram_prelaunch();
    // Mirror dspark_verify_c1_gen_tree normalization (pad toks[n_nodes..K-1] and build_derived)
    // so gen_tree/stochastic trees with n_nodes < K match the consumer's C1EngramPrelaunchKey!
    SpecTreeTopology tree = tree_in;
    if (K > kVerifyK) {
        tree.is_gen_tree = true;
        tree.target_n = K;
    }
    for (int t = tree.n_nodes; t < K; ++t) tree.tok[t] = tree.tok[0];
    tree.build_derived(start_pos);
    const auto& hist = comp_hist_[0];
    C1EngramPrelaunchKey key{};
    key.g1 = g1;
    key.start_pos = start_pos;
    key.K = K;
    key.is_tree = tree.is_gen_tree;
    key.n_nodes = tree.n_nodes;
    for (int k = 0; k < 3; ++k) {
        const int p = start_pos - 3 + k;
        key.hist_prev3[size_t(k)] = (p >= 0 && p < int(hist.size())) ? hist[size_t(p)] : -1;
    }
    for (int i = 0; i < K; ++i) {
        key.toks[size_t(i)] = tree.tok[i];
        key.par[size_t(i)] = tree.par[i];
        key.dep[size_t(i)] = int8_t(tree.dep[i]);
    }
    int64_t* const h_l1 = c1_engram_prelaunch_.h_l1_buf();
    int64_t* const h_l14 = c1_engram_prelaunch_.h_l14_buf();
    const auto& emeta = engram_->meta();
    std::vector<int32_t> mini;
    mini.reserve(4);
    if (tree.is_gen_tree) {
        for (int t = 0; t < K; ++t) {
            if (t >= tree.n_nodes) {
                std::memcpy(h_l1 + size_t(t) * 24, h_l1, 24 * sizeof(int64_t));
                std::memcpy(h_l14 + size_t(t) * 24, h_l14, 24 * sizeof(int64_t));
                continue;
            }
            const int pos_t = start_pos + int(tree.dep[t]);
            const int win_len = std::min(4, pos_t + 1);
            mini.resize(size_t(win_len));
            int cur = t;
            int steps_above_root = 0;
            for (int shift = 0; shift < win_len; ++shift) {
                int32_t cid = int32_t(emeta.pad_id);
                if (cur >= 0) {
                    cid = engram_->compress_token(tree.tok[cur]);
                    cur = int(tree.par[cur]);
                } else {
                    ++steps_above_root;
                    const int src_p = start_pos - steps_above_root;
                    cid = (src_p >= 0 && src_p < int(hist.size())) ? hist[size_t(src_p)] : -1;
                }
                mini[size_t(win_len - 1 - shift)] = cid;
            }
            engram_->compute_hashes(0, mini, win_len - 1, 1, h_l1 + size_t(t) * 24);
            engram_->compute_hashes(1, mini, win_len - 1, 1, h_l14 + size_t(t) * 24);
        }
    } else {
        // Compute linear window hashes WITHOUT mutating comp_hist_[0] (verify still pushes tokens!).
        std::vector<int32_t> lin;
        lin.resize(size_t(3 + K), -1);
        for (int k = 0; k < 3; ++k) lin[size_t(k)] = key.hist_prev3[size_t(k)];
        for (int t = 0; t < K; ++t) lin[size_t(3 + t)] = engram_->compress_token(tree.tok[t]);
        for (int t = 0; t < K; ++t) {
            const int pos_t = start_pos + t;
            const int win_len = std::min(4, pos_t + 1);
            mini.resize(size_t(win_len));
            for (int shift = 0; shift < win_len; ++shift) {
                mini[size_t(win_len - 1 - shift)] = lin[size_t(3 + t - shift)];
            }
            engram_->compute_hashes(0, mini, win_len - 1, 1, h_l1 + size_t(t) * 24);
            engram_->compute_hashes(1, mini, win_len - 1, 1, h_l14 + size_t(t) * 24);
        }
    }
    engram_->start_async_pair(h_l1, h_engram_l1_->as<uint16_t>(),
                              h_l14, h_engram_l14_->as<uint16_t>(), K);
    c1_engram_prelaunch_.mark_launched(key);
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_c1(const int32_t toks6[6], int start_pos,
                                                bool gather_sparse_topk, bool is_tree) {
    const SpecTreeTopology tr = is_tree
        ? SpecTreeTopology::make_legacy_s6_tree(toks6, start_pos)
        : SpecTreeTopology::make_linear(toks6, kVerifyK, start_pos);
    return dspark_verify_c1_gen_tree(tr, start_pos, gather_sparse_topk);
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_c1_gen_tree(const SpecTreeTopology& tree_in, int start_pos,
                                                         bool gather_sparse_topk) {
    drain_pf_lookahead();
    drain_c1_commit();
    prepare_dspark_c1();
    SpecTreeTopology tree = tree_in;
    const int req_k = std::max(tree.n_nodes, tree.target_n);
    const int K = (req_k > 8) ? 12 : ((req_k > 6) ? 8 : kVerifyK);
    if (K > kVerifyK && !c1_wide_supported(K)) {
        throw std::invalid_argument("dsv41: C1 wide tree K=" + std::to_string(K) + " not supported on this topology");
    }
    if (K > kVerifyK) {
        tree.is_gen_tree = true;
        tree.target_n = K;
    }
    for (int t = tree.n_nodes; t < K; ++t) tree.tok[t] = tree.tok[0];
    tree.build_derived(start_pos);
    bool is_tree = tree.is_gen_tree;
    const int32_t* const toks6 = tree.tok;
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    const int map_end_pos = std::max(start_pos + K,
                                     is_tree ? (((start_pos >> 1) + tree.n_r2) * 2 + 2) : (start_pos + K));
    if (!g1 && kv_.paged_idx) {
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, 0, start_pos, map_end_pos)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in dspark_verify_c1");
        }
        if (!ensure_idx_mapped(0, map_end_pos)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in dspark_verify_c1 (pos=" +
                                     std::to_string(start_pos) + ")");
        }
    }
    if (host_kv_.enabled()) {
        if (kv_.has_solo_region()) {
            bool solo_ok = g1
                ? true
                : (host_kv_.ensure_slot_region(rt_, syn_st_, kv_, 0, KvHbmRegion::Solo, 0, /*active_slots=*/1) &&
                   kv_.solo_region_active());
            if (is_dp2_tp4()) {
                solo_ok = all_ranks_agree_and(solo_ok);
            }
            if (!solo_ok) {
                if (is_tree || is_dp2_tp4()) {
                    throw std::runtime_error(is_tree
                        ? "dsv41: C1 tree verify requires SoloRegion (cannot fall back to linear B=1)"
                        : "dsv41: DP2xTP4 C1 verify requires SoloRegion (synchronized abort across all 8 ranks)");
                }
                // CL-3 cooldown or active PrefillStage denied SoloRegion -> route linear K=5 cleanly via Decode-region B=1 verify!
                drain_c1_engram_prelaunch();
                const int32_t sp = int32_t(start_pos);
                return dspark_verify_batch_impl(toks6, &sp, /*B_local=*/1, nullptr, nullptr,
                                                /*single_slot_t12=*/false, gather_sparse_topk);
            }
        } else if (!g1) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, 0, KvHbmRegion::Decode);
        }
    }
    // Phase 4A W2 B.5 + Phase 5 W1.2 Fix #1: When slot 0 resides linearly in SoloRegion (R_dec < 16384)
    // OR directly in Decode slot 0 (R_dec >= 16384) and speculative rows stay in-bounds, defer D2H ingest
    // until commit (0 per-layer remap + full C1 Zero-Bounce + full C1 Tree support under offload!).
    const int r2_need_rows = is_tree ? ((start_pos >> 1) + tree.n_r2) : ((start_pos + K) >> 1);
    const bool defer_c1_ingest = !g1 && host_kv_.enabled() && kv_.c1_linear_region_active() &&
                                 start_pos >= 0 &&
                                 (start_pos + K <= kv_.c1_linear_cap(3)) &&
                                 (r2_need_rows <= kv_.c1_linear_cap(0)) &&
                                 host_kv_.identity_resident(0, 0) && host_kv_.identity_resident(1, 0) &&
                                 host_kv_.identity_resident(2, 0) && host_kv_.identity_resident(3, 0);
    // Post-9C L5: C1 N=6 Tree is unlocked across full [0..c1_tree_max_pos()] under host_offload=1 via
    // per-layer logical-row ingest + Host-RAM relocate_committed_rows (+0 B HBM, +0 B code_pool).
    // Wide buckets (K > 6) still require defer_c1_ingest (linear SoloRegion or Decode slot 0).
    // On DP2xTP4 under host_offload, broadcast tree_hw_ok across all 8 ranks so Group 1 never diverges on Engram hashes!
    // Also require c1_tree_enabled_: when G2M_C1_TREE=0 compiled linear-only c1_attn_short_4k into L0/L1,
    // fail-closed rather than running linear softmax over a branching tree pos_buf!
    bool tree_hw_ok = c1_tree_enabled_ && start_pos >= 0 && start_pos <= c1_tree_max_pos() &&
                      (g1 || !host_kv_.enabled() ||
                       (K == kVerifyK ? kv_.c1_linear_region_active() : defer_c1_ingest));
    if (is_tree && is_dp2_tp4() && host_kv_.enabled()) {
        tree_hw_ok = all_ranks_agree_and(tree_hw_ok);
    }
    if (is_tree && !tree_hw_ok) {
        if (K > kVerifyK || !tree.is_linear_chain()) {
            throw std::runtime_error("dsv41: C1 tree verify requires tree_hw_ok");
        }
        is_tree = false;
        tree.is_gen_tree = false;
    }
    if (dfly2_enabled_) std::memcpy(dfly_verify_toks_, toks6, sizeof(int32_t) * size_t(K));
    if (use_c6_journal_) c6_journal_.begin(0, start_pos, g1 ? c1_g1_hist_.size() : comp_hist_[0].size(), toks6);
    // W7.0 FG3b: Unify C1 verify onto canonical cb=3 bounded joint plan (0 redundant cb0..cb2 builds).
    int cb = 3;
    auto& dc = dspark_c1_;
    DsparkC1Plans::C1WideBucket* wb = nullptr;
    if (K > kVerifyK) {
        ensure_dspark_c1_wide(K);
        wb = &dc.c1_wide[(K == 8) ? 0 : 1];
    } else if (!g1) {
        cb = CodePoolHysteresis::select_ctx_bucket_or_reuse(cb, dspark_c1_.ctx_built,
                                                            rt_.code_pool_used_bytes(), 4864ull << 10);
        ensure_dspark_c1_ctx(cb);
    }
    const double t0 = now_ms();
    c1_deferred_ingest_pending_ = defer_c1_ingest;
    last_verify_has_sparse_ = use_two_stage_lmhead_ && (fp8_head_addr_ != 0);
    if (K == 6) cov_verify_t6_steps_.fetch_add(1, std::memory_order_relaxed);
    else if (K == 12) cov_verify_t12_steps_.fetch_add(1, std::memory_order_relaxed);
    if (!g1) {
        const bool c1_head_two_stage = wb ? wb->verify_head_is_two_stage : dc.verify_head_is_two_stage;
        if (c1_head_two_stage) cov_two_stage_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
        else cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    // 1. Compute Engram hashes immediately (~10 us) and launch L1 gather ASYNC overlapping with verify_embed + L0!
    // Wave 4A Blade 3c: Reuse Draft->Verify pre-launched L1/L14 gather on exact key+hist match; drain on miss!
    auto& hist = g1 ? c1_g1_hist_ : comp_hist_[0];
    if (g1 && c1_g1_prev_pos_ == start_pos && start_pos > 0) {
        if (int(hist.size()) < start_pos) hist.resize(size_t(start_pos), -1);
        for (int k = 0; k < 3; ++k) {
            const int p = start_pos - 3 + k;
            if (p >= 0) hist[size_t(p)] = c1_g1_prev3_[k];
        }
    }
    C1EngramPrelaunchKey eng_req{};
    eng_req.g1 = g1;
    eng_req.start_pos = start_pos;
    eng_req.K = K;
    eng_req.is_tree = is_tree;
    eng_req.n_nodes = tree.n_nodes;
    for (int k = 0; k < 3; ++k) {
        const int p = start_pos - 3 + k;
        eng_req.hist_prev3[size_t(k)] = (p >= 0 && p < int(hist.size())) ? hist[size_t(p)] : -1;
    }
    for (int i = 0; i < K && i < 12; ++i) {
        eng_req.toks[size_t(i)] = tree.tok[i];
        eng_req.par[size_t(i)] = tree.par[i];
        eng_req.dep[size_t(i)] = int8_t(tree.dep[i]);
    }
    const bool engram_prelaunch_hit = (!g1 && cfg_.engram_l1_prelaunch)
                                          ? c1_engram_prelaunch_.try_consume_match(eng_req)
                                          : false;
    if (!engram_prelaunch_hit) {
        drain_c1_engram_prelaunch();
    }
    int64_t* const h_l1 = c1_engram_prelaunch_.h_l1_buf();
    int64_t* const h_l14 = c1_engram_prelaunch_.h_l14_buf();
    if (is_tree) {
        last_tree_b_toks_[0] = toks6[4];
        last_tree_b_toks_[1] = toks6[5];
        if (!engram_prelaunch_hit) {
            const auto& emeta = engram_->meta();
            std::vector<int32_t> mini;
            mini.reserve(4);
            for (int t = 0; t < K; ++t) {
                if (t >= tree.n_nodes) {
                    std::memcpy(h_l1 + size_t(t) * 24, h_l1, 24 * sizeof(int64_t));
                    std::memcpy(h_l14 + size_t(t) * 24, h_l14, 24 * sizeof(int64_t));
                    continue;
                }
                const int pos_t = start_pos + int(tree.dep[t]);
                const int win_len = std::min(4, pos_t + 1);
                mini.resize(size_t(win_len));
                int cur = t;
                int steps_above_root = 0;
                for (int shift = 0; shift < win_len; ++shift) {
                    int32_t cid = int32_t(emeta.pad_id);
                    if (cur >= 0) {
                        cid = engram_->compress_token(tree.tok[cur]);
                        cur = int(tree.par[cur]);
                    } else {
                        ++steps_above_root;
                        const int src_p = start_pos - steps_above_root;
                        cid = (src_p >= 0 && src_p < int(hist.size())) ? hist[size_t(src_p)] : -1;
                    }
                    mini[size_t(win_len - 1 - shift)] = cid;
                }
                engram_->compute_hashes(0, mini, win_len - 1, 1, h_l1 + size_t(t) * 24);
                engram_->compute_hashes(1, mini, win_len - 1, 1, h_l14 + size_t(t) * 24);
            }
        }
        // Keep root (+ Branch A prefix) in hist so legacy dspark_commit_c1_tree(branch=0/1) sees hist[start_pos]==anchor;
        // dspark_commit_c1_gen_tree overwrites [start_pos .. start_pos + committed - 1] with the exact winning path!
        engram_->push_tokens(hist, start_pos, toks6, std::min(tree.n_nodes, 4));
    } else {
        engram_->push_tokens(hist, start_pos, toks6, K);
        if (!engram_prelaunch_hit) {
            engram_->compute_hashes(0, hist, start_pos, K, h_l1);
            engram_->compute_hashes(1, hist, start_pos, K, h_l14);
        }
    }
    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool c1_ag = dc.c1_ver_ag;
    const bool c1_att_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(K);
    // Phase 8 W2.3 + Wave 4A Blade 3c: Persistent async L1->L14 Engram gather (reused on Draft pre-launch hit!).
    if (!engram_prelaunch_hit) {
        engram_->start_async_pair(h_l1, h_engram_l1_->as<uint16_t>(),
                                  h_l14, h_engram_l14_->as<uint16_t>(), K);
    }
    struct EngramAsyncGuard {
        const EngramTable* eng;
        ~EngramAsyncGuard() { if (eng) eng->wait_async_l14(); }
    } engram_async_guard{engram_.get()};

    int32_t pos65[65]{};
    tree.pack_pos_buf_desc(start_pos, pos65);
    pos65[64] = 0;
    const int32_t* const pos6 = pos65;
    const uint64_t active_pos_buf = is_tree ? sc_.tree_pos_buf : sc_.pos_buf;
    const uint32_t pos_upload_bytes = is_tree ? uint32_t(sizeof(pos65)) : uint32_t(K * 4);
    auto idx_clen = [&](int ratio) -> int {
        return (ratio == 2) ? (is_tree ? ((start_pos >> 1) + tree.n_r2) : ((start_pos + K) >> 1))
                            : (start_pos + K);
    };
    static constexpr int32_t kAllOnes12[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint16_t kZeroAttnVer[12 * kDim] = {};
    const bool l1_engram_uploaded = engram_prelaunch_hit && !g1 && engram_->is_async_l1_ready();
    DirectRuntime::PdmaH2D h2ds[5] = {
        {toks6, sc_.tok_ids, uint32_t(K * 4)},
        {pos65, active_pos_buf, pos_upload_bytes},
        {kAllOnes12, sc_.tok_active, uint32_t(K * 4)},
        {nullptr, 0ull, 0u},
        {nullptr, 0ull, 0u},
    };
    size_t n_h2ds = 3u;
    if (g1) {
        h2ds[n_h2ds++] = {kZeroAttnVer, sc_.attn_out_part, uint32_t(K * kDim * 2)};
    }
    if (l1_engram_uploaded) {
        h2ds[n_h2ds++] = {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(K) * 6144u * 2u};
    }
    const std::span<const DirectRuntime::PdmaH2D> h2ds_sp(h2ds, n_h2ds);

    const bool use_solo_c1 = kv_.has_solo_region();
    const uint64_t kWoaGrpW_c1 = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
    const int c1_sram_l0_all = c1_zb_sram_start();
    auto patch_c1_pre_common = [&](DirectPlan* p, int l, bool with_idx_a, bool with_attn_o) {
        if (!p) return;
        const auto& la = laddr_[l];
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        if (with_idx_a || !with_attn_o) {
            p->patch_addr(0, la.attn_norm);
            p->patch_addr(1, bf16_wqa_addr_[l]);
            p->patch_addr(2, bf16_wkv_addr_[l]);
            p->patch_addr(3, la.hc_attn_fn);
            p->patch_addr(4, f8_wqa_scale_addr_[l]);
            p->patch_addr(5, la.q_norm);
            p->patch_addr(6, bf16_wqb_addr_[l]);
            p->patch_addr(7, f8_wkv_scale_addr_[l]);
            p->patch_addr(8, la.kv_norm);
            p->patch_addr(9, kv_.win_kv_addr[l]);
            if (kv_.compact_win) p->patch_addr(10, kv_.win_kv_sc_addr[l]);
            p->patch_addr(11, la.hc_attn_scale);
            p->patch_addr(12, la.hc_attn_base);
            p->patch_addr(13, f8_wqb_scale_addr_[l]);
        }
        if (with_idx_a) {
            p->patch_addr(32, bf16_idxqb_addr_[l]);
            p->patch_addr(33, f8_idxqb_scale_addr_[l]);
            p->patch_addr(34, la.idx_wproj);
        }
        if (with_attn_o) {
            p->patch_addr(9, kv_.win_kv_addr[l]);
            if (kv_.compact_win) p->patch_addr(10, kv_.win_kv_sc_addr[l]);
            p->patch_addr(14, use_solo_c1 ? kv_.solo_cmp_addr(kv_owner) : kv_.cmp_kv_addr[kv_owner]);
            p->patch_addr(15, use_solo_c1 ? kv_.solo_cmp_sc_addr(kv_owner) : kv_.cmp_kv_sc_addr[kv_owner]);
            p->patch_addr(16, la.attn_sink);
            p->patch_addr(17, bf16_woa_addr_[l]);
            p->patch_addr(18, bf16_woa_addr_[l] + kWoaGrpW_c1);
            p->patch_addr(19, f8_woa_scale_addr_[l]);
            p->patch_addr(20, bf16_wob_addr_[l]);
            p->patch_addr(21, f8_wob_scale_addr_[l]);
            if (!use_tp4_dense_) {
                for (int gr = 2; gr < tp4_woa_grps(); ++gr) {
                    p->patch_addr(20 + gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW_c1);
                }
                p->patch_addr(28, la.hc_ffn_fn);
                p->patch_addr(29, la.hc_ffn_scale);
                p->patch_addr(30, la.hc_ffn_base);
                p->patch_addr(31, la.ffn_norm);
                p->patch_addr(35, la.gate_w);
                p->patch_addr(36, la.gate_bias);
                if (ep4_eplb_active_) {
                    p->patch_addr(37, eplb_lut_addr(l));
                    p->patch_srf(10, eplb_route_e_start(l, K, uint32_t(ep_e_start_default())));
                }
                if (l >= c1_sram_l0_all) {
                    p->patch_srf(11, uint32_t((l - c1_sram_l0_all) * ep_local_experts()));
                } else if (fp8_w13_addr_[l] != 0) {
                    p->patch_addr(38, bf16_sh13_addr_[l]);
                    p->patch_addr(39, fp8_w13_addr_[l]);
                    p->patch_addr(41, fp8_w2_addr_[l]);
                    if (use_moe_fp8_143_) {
                        if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                            throw std::logic_error("dsv41: fail-closed: C1 DB f8_vmoe_up patch does not support WHT-32 (rot=2)");
                        }
                        p->patch_addr(40, w13_c_scale_addr_[l]);
                        p->patch_addr(42, w2_c_scale_addr_[l]);
                        p->patch_srf(12, f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit));
                    }
                }
            }
        }
    };
    static constexpr int kIdxSrcOrdToLayer[8] = {2, 8, 14, 20, 24, 28, 32, 36};
    auto pl_embed       = [&]() -> DirectPlan* { return wb ? wb->verify_embed.get() : dc.verify_embed.get(); };
    auto pl_pre         = [&](int l) -> DirectPlan* {
        DirectPlan* p_static = wb ? wb->verify_pre[l].get() : dc.verify_pre[l][cb].get();
        if (p_static) {
            patch_plan_pos_buf(p_static, active_pos_buf);
            return p_static;
        }
        const int ratio_l = Dsv41KvCache::compress_ratio(l);
        DirectPlan* p = wb
            ? ((ratio_l == 2) ? wb->verify_pre_r2_db[l & 1].get() : wb->verify_pre_r1_db[l & 1].get())
            : ((ratio_l == 2) ? dc.verify_pre_r2_db[l & 1].get() : dc.verify_pre_r1_db[l & 1].get());
        if (p) {
            patch_c1_pre_common(p, l, /*with_idx_a=*/false, /*with_attn_o=*/true);
            p->patch_addr(0, laddr_[l].attn_norm);
            p->patch_addr(1, bf16_wqa_addr_[l]);
            p->patch_addr(2, bf16_wkv_addr_[l]);
            p->patch_addr(3, laddr_[l].hc_attn_fn);
            p->patch_addr(4, f8_wqa_scale_addr_[l]);
            p->patch_addr(5, laddr_[l].q_norm);
            p->patch_addr(6, bf16_wqb_addr_[l]);
            p->patch_addr(7, f8_wkv_scale_addr_[l]);
            p->patch_addr(8, laddr_[l].kv_norm);
            p->patch_addr(11, laddr_[l].hc_attn_scale);
            p->patch_addr(12, laddr_[l].hc_attn_base);
            p->patch_addr(13, f8_wqb_scale_addr_[l]);
            patch_plan_pos_buf(p, active_pos_buf);
            if (rt_.device_tick_enabled()) p->rebind_tick_slots((wb ? "c1w_pre_L" : "c1_pre_L") + std::to_string(l));
        }
        return p;
    };
    auto pl_pre_g1      = [&](int l) -> DirectPlan* {
        DirectPlan* p = wb ? wb->verify_pre_g1[l].get() : dc.verify_pre_g1[l].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_a       = [&](int ii) -> DirectPlan* {
        DirectPlan* p_static = wb ? wb->verify_pre_idx_a[ii].get() : dc.verify_pre_idx_a[ii].get();
        if (p_static) {
            patch_plan_pos_buf(p_static, active_pos_buf);
            return p_static;
        }
        DirectPlan* p = wb ? wb->verify_pre_idx_a_r1_db[ii & 1].get() : dc.verify_pre_idx_a_r1_db[ii & 1].get();
        if (p && ii >= 0 && ii < 8) {
            const int l = kIdxSrcOrdToLayer[ii];
            patch_c1_pre_common(p, l, /*with_idx_a=*/true, /*with_attn_o=*/false);
            patch_plan_pos_buf(p, active_pos_buf);
            if (rt_.device_tick_enabled()) p->rebind_tick_slots((wb ? "c1w_idx_a_L" : "c1_idx_a_L") + std::to_string(l));
        }
        return p;
    };
    auto pl_idx_topk    = [&](int ii) -> DirectPlan* {
        DirectPlan* p = wb ? wb->verify_pre_idx_topk[ii].get() : dc.verify_pre_idx_topk[ii].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_b       = [&](int ii) -> DirectPlan* {
        DirectPlan* p_static = wb ? wb->verify_pre_idx_b[ii].get() : dc.verify_pre_idx_b[ii].get();
        if (p_static) {
            patch_plan_pos_buf(p_static, active_pos_buf);
            return p_static;
        }
        DirectPlan* p = wb
            ? ((ii < 3) ? wb->verify_pre_idx_b_r2_db[ii & 1].get() : wb->verify_pre_idx_b_r1_db[ii & 1].get())
            : ((ii < 3) ? dc.verify_pre_idx_b_r2_db[ii & 1].get() : dc.verify_pre_idx_b_r1_db[ii & 1].get());
        if (p && ii >= 0 && ii < 8) {
            const int l = kIdxSrcOrdToLayer[ii];
            patch_c1_pre_common(p, l, /*with_idx_a=*/false, /*with_attn_o=*/true);
            patch_plan_pos_buf(p, active_pos_buf);
            if (rt_.device_tick_enabled()) p->rebind_tick_slots((wb ? "c1w_idx_b_L" : "c1_idx_b_L") + std::to_string(l));
        }
        return p;
    };
    auto pl_idx_4096    = [&](int ii) -> DirectPlan* {
        DirectPlan* p = wb ? wb->idx_mme_4096[ii].get() : dc.idx_mme_t6_4096[ii].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_64k     = [&](int sl) -> DirectPlan* {
        DirectPlan* p = wb ? wb->idx_mme_64k[sl].get() : dc.idx_mme_t6_64k[sl].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_pruned  = [&]() -> DirectPlan* {
        DirectPlan* p = wb ? wb->idx_mme_pruned.get() : dc.idx_mme_t6_pruned.get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_tail    = [&](int sl) -> DirectPlan* {
        DirectPlan* p = wb ? wb->idx_tail[sl].get() : dc.idx_tail_t6[sl].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_idx_strm    = [&](int sl) -> DirectPlan* {
        DirectPlan* p = wb ? wb->idx_topk_stream[sl].get() : dc.idx_topk_stream_t6[sl].get();
        patch_plan_pos_buf(p, active_pos_buf);
        return p;
    };
    auto pl_post_attn   = [&](int l) -> DirectPlan* {
        DirectPlan* p_static = wb ? wb->verify_post_attn[l].get() : dc.verify_post_attn[l].get();
        if (p_static) return p_static;
        DirectPlan* p = nullptr;
        uint32_t srf1 = 0u;
        if (l < hbm_fp8_layers_) {
            p = wb ? wb->verify_post_attn_mme_db[l & 1].get() : dc.verify_post_attn_mme_db[l & 1].get();
            srf1 = uint32_t(l);
        } else if (l >= c1_sram_l0_all) {
            p = wb ? wb->verify_post_attn_sram_db[l & 1].get() : dc.verify_post_attn_sram_db[l & 1].get();
            srf1 = uint32_t((l - c1_sram_l0_all) * ep_local_experts());
        }
        if (p) {
            const auto& la = laddr_[l];
            p->patch_addr(0, la.ffn_norm);
            p->patch_addr(1, la.gate_w);
            if (c1_direct_sh_owner()) p->patch_addr(2, bf16_sh13_addr_[l]);
            p->patch_addr(3, la.gate_bias);
            if (ep4_eplb_active_) p->patch_addr(4, eplb_lut_addr(l));
            if (c1_direct_sh_owner()) p->patch_addr(5, bf16_sh2_addr_[l]);
            p->patch_srf(0, eplb_route_e_start(l, K, uint32_t(ep_e_start_default())));
            p->patch_srf(1, srf1);
            if (l < hbm_fp8_layers_) {
                if (wb && wb->c1_zb_mme_exec_wht64) {
                    const bool l_wht = layer_uses_wht64(l);
                    p->patch_addr(8, l_wht ? wb->c1_zb_qman_addr_wht64 : wb->c1_zb_qman_addr);
                    p->patch_addr(9, l_wht ? wb->c1_zb_cfg_addr_wht64  : wb->c1_zb_cfg_addr);
                } else if (!wb && dc.c1_zb_mme_exec_wht64) {
                    const bool l_wht = layer_uses_wht64(l);
                    p->patch_addr(8, l_wht ? dc.c1_zb_qman_addr_wht64 : dc.c1_zb_qman_addr);
                    p->patch_addr(9, l_wht ? dc.c1_zb_cfg_addr_wht64  : dc.c1_zb_cfg_addr);
                }
            }
            if (rt_.device_tick_enabled()) p->rebind_tick_slots((wb ? "c1w_pa_L" : "c1_post_attn_L") + std::to_string(l));
        }
        return p;
    };
    auto pl_hc_ffn      = [&](int l) -> DirectPlan* {
        DirectPlan* p = wb ? wb->verify_hc_ffn_for(l) : dc.verify_hc_ffn_for(l);
        const bool is_db = p && (wb ? !wb->verify_hc_ffn[l] : !dc.verify_hc_ffn[l]);
        if (is_db) {
            const auto& la = laddr_[l];
            p->patch_addr(0, la.hc_ffn_fn);
            p->patch_addr(1, la.hc_ffn_scale);
            p->patch_addr(2, la.hc_ffn_base);
            if (rt_.device_tick_enabled()) {
                p->rebind_tick_slots((wb ? "c1w_hc_ffn_L" : "c1_hc_ffn_L") + std::to_string(l));
            }
        }
        return p;
    };
    auto pl_shared_dn   = [&](int l) -> DirectPlan* { return wb ? wb->verify_shared_dn[l].get() : dc.verify_shared_dn[l].get(); };
    auto pl_zb_mme      = [&](int l) -> DirectPlan* {
        if (wb) return (layer_uses_wht64(l) && wb->c1_zb_mme_exec_wht64) ? wb->c1_zb_mme_exec_wht64.get() : wb->c1_zb_mme_exec.get();
        return (layer_uses_wht64(l) && dc.c1_zb_mme_exec_wht64) ? dc.c1_zb_mme_exec_wht64.get() : dc.c1_zb_mme_exec.get();
    };
    auto pl_zb_w13      = [&](int l) -> DirectPlan* {
        if (wb) return (layer_uses_wht64(l) && wb->c1_zb_w13_wht64) ? wb->c1_zb_w13_wht64.get() : wb->c1_zb_w13.get();
        return (layer_uses_wht64(l) && dc.c1_zb_w13_wht64) ? dc.c1_zb_w13_wht64.get() : dc.c1_zb_w13.get();
    };
    auto pl_post_moe    = [&](int l) -> DirectPlan* {
        DirectPlan* p = wb ? wb->verify_post_moe_for(l) : dc.verify_post_moe_for(l);
        if (wb && p && !wb->verify_post_moe_l[l] && wb->verify_post_moe_db[0] &&
            (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
            p->patch_addr(0, laddr_[l + 1].attn_norm);
            if (rt_.device_tick_enabled()) p->rebind_tick_slots("c1w_post_moe_L" + std::to_string(l));
        }
        return p;
    };
    auto pl_head        = [&]() -> DirectPlan* { return wb ? wb->verify_head.get() : dc.verify_head.get(); };
    auto pl_argmax      = [&]() -> DirectPlan* { return wb ? wb->verify_argmax_reduce.get() : dc.verify_argmax_reduce.get(); };

    const bool use_t6_mme = !g1 && (cb == 3) && (pl_idx_a(0) != nullptr);
    if (wb && use_t6_mme && ((start_pos + K > 4096) || (use_route1c_ && !wb->idx_mme_4096[0])) && !wb->idx_mme_64k[0]) {
        ensure_c1_wide_mme_idx_plans((K == 8) ? 0 : 1, K, /*need_long=*/true);
    }
    if (use_t6_mme && kv_.index_mirror) {
        ensure_idx_mirror(0, start_pos);
    }
    const uint32_t c1_isc_st = dsv41_c1_idx_scores_stride(use_route3b_, sc_.idx_scores_stride, sc_.idx_scores_stride_dp);
    const bool c1_has_r3b = dsv41_c1_has_r3b_tail(use_route3b_, sc_.idx_scores_stride_dp);
    const uint32_t c1_strm_cap = dsv41_c1_stream_idx_seg_cap(kv_.stream_idx_mirror, c1_isc_st, c1_has_r3b);
    const bool fast_4k_mme = use_t6_mme && !kv_.stream_idx_mirror && !use_route1c_ && (start_pos + K <= 4096);
    auto patch_t6_128k = [&](int slot, uint64_t ik_base, int ratio, uint32_t base_k, uint32_t n_tiles, uint32_t max_cmp_l,
                             bool local_mir = false, int kv_owner = 3, int kv_slot = 0, int layer_l = 20,
                             bool do_stream = false) {
        auto& pl = *pl_idx_64k(slot);
        uint64_t mask = (n_tiles >= 64u) ? ~uint64_t(0) : ((1ull << n_tiles) - 1ull);
        const uint32_t lim = std::min<uint32_t>(n_tiles, 14u);
        for (uint32_t ti = 0; ti < lim; ++ti) {
            if (ti + 2u < n_tiles) mask |= (1ull << (16u + ti));
            else                   mask |= (1ull << (32u + ti));
        }
        pl.set_opt_mask(mask);
        pl.patch_srf(66, dsv41_c1_idx_reduce_flags(use_route3b_, use_route1c_, cfg_.route3b_l20_only,
                                                   sc_.idx_scores_stride_dp, layer_l, do_stream));
        if (use_route1c_) {
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t ko = base_k + ti * 8192u;
                const int phys = kv_.idx_pool.phys_frame(kv_owner, kv_slot, int(ko >> 13));
                pl.patch_addr(int(ti), r1c_f8_addr(phys));
                pl.patch_addr(16 + int(ti), r1c_ksc_addr(phys));
                pl.patch_srf(int(ti), ko);
            }
            pl.patch_addr(32, kv_.idx_pool.pt_dev_addr(kv_owner));
            pl.patch_srf(16, uint32_t(ratio));
            return;
        }
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            const uint32_t k_loc = ti * 8192u;
            const uint32_t ko = base_k + k_loc;
            const uint64_t ka = local_mir
                                    ? (ik_base + uint64_t(k_loc) * kIdxDim * 2ull)
                                    : ((ko + 8192u <= max_cmp_l) ? (ik_base + uint64_t(ko) * kIdxDim * 2ull) : ik_base);
            pl.patch_addr(int(ti), ka);
            pl.patch_srf(int(ti), ko);
        }
        pl.patch_srf(16, uint32_t(ratio));
    };
    auto patch_t6_tail = [&](int slot, uint64_t ik_base, int ratio, uint32_t j_start) {
        auto& pl = *pl_idx_tail(slot);
        pl.patch_addr(0, ik_base);
        pl.patch_srf(0, uint32_t(ratio));
        pl.patch_srf(2, j_start << 2);
    };
    auto patch_r1c_4096 = [&](int ii, int kv_owner, int phys, int l) {
        DirectPlan* p4k = pl_idx_4096(ii);
        p4k->patch_addr(0, r1c_f8_addr(phys));
        p4k->patch_addr(1, r1c_ksc_addr(phys));
        if (kv_.paged_idx) p4k->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
        p4k->patch_srf(66, dsv41_c1_idx_reduce_flags(
                               use_route3b_, /*use_route1c=*/true, cfg_.route3b_l20_only,
                               sc_.idx_scores_stride_dp, l, /*do_stream=*/false));
    };
    int r1c_l20_1p_phys = -1, r1c_l20_1p_clen = -1;
    int r1c_l20_2p_p0 = -1, r1c_l20_2p_p1 = -1, r1c_l20_2p_clen = -1;
    auto run_t6_stream_idx = [&](DirectPlan* pl_a, int l, int kv_owner, int ratio, int clen,
                                 uint64_t ik_base, uint32_t max_cmp_l,
                                 DirectPlan** out_arr, int& out_n, bool use_f63_patch = false) -> bool {
        const bool do_stream = use_pf_stream_idx_ && (clen > int(c1_strm_cap));
        const uint32_t seg_sz = do_stream ? 65536u : c1_strm_cap;
        const uint32_t n_segs = do_stream ? ((uint32_t(clen) + 65535u) >> 16) : 1u;
        if (use_route1c_) {
            if (pl_a) pl_a->run();
            const int p0_now = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
            const int p1_now = (clen > 8192) ? kv_.idx_pool.phys_frame(kv_owner, 0, 1) : -1;
            const bool skip_l24_unpack = (l > 20) && (clen <= 16384) &&
                                         (r1c_l20_2p_clen == clen) && (r1c_l20_2p_p0 == p0_now) &&
                                         (r1c_l20_2p_p1 == p1_now) && (p0_now >= 0);
            for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                const uint32_t k_seg = seg << 16;
                const uint32_t seg_len = std::min<uint32_t>(seg_sz, uint32_t(clen) - k_seg);
                const uint32_t n_tiles = (seg_len + 8191u) / 8192u;
                if (skip_l24_unpack) {
                    if (seg == 0u) {
                        if (DirectPlan* iq_p = r1c_ensure_iq_plan(K)) iq_p->run();
                    }
                } else {
                    r1c_run_c1_prepare(kv_owner, 0, k_seg, n_tiles, clen, ratio, /*run_iq=*/(seg == 0u), /*T_iq=*/K);
                }
                patch_t6_128k(0, ik_base, ratio, k_seg, n_tiles, max_cmp_l, true, kv_owner, 0, l, do_stream);
                const bool is_last = (seg + 1u == n_segs);
                DirectPlan* local_arr[4];
                DirectPlan** dst = is_last ? out_arr : local_arr;
                int n_loc = 0;
                int& n_ref = is_last ? out_n : n_loc;
                dst[n_ref++] = pl_idx_64k(0);
                if (do_stream) {
                    const uint32_t nf_flag = (is_last && n_segs > 1u) ? 0x400u : 0u;
                    pl_idx_strm(0)->patch_srf(0, uint32_t(ratio));
                    pl_idx_strm(0)->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                    dst[n_ref++] = pl_idx_strm(0);
                }
                if (!is_last) {
                    rt_.run_chain(std::span<DirectPlan* const>(local_arr, size_t(n_loc)));
                }
            }
            if (l == 20 && clen <= 16384 && kv_.paged_idx && r1c_pool_ && p0_now >= 0) {
                r1c_l20_2p_p0 = p0_now;
                r1c_l20_2p_p1 = p1_now;
                r1c_l20_2p_clen = clen;
            }
            return do_stream;
        }
        if (kv_.stream_idx_mirror) {
            // idx_unpack_seg_ is single-buffered; stream segments sequentially and chain the final one into out_arr.
            for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                const uint32_t k_seg = seg << 16;
                const uint32_t seg_len = std::min<uint32_t>(65536u, uint32_t(clen) - k_seg);
                const uint32_t mme_end_loc = ((seg_len + 8191u) / 8192u) * 8192u;
                patch_t6_128k(0, ik_base, ratio, k_seg, mme_end_loc / 8192u, max_cmp_l, true, kv_owner, 0, l, do_stream);
                patch_idx_unpack_seg(kv_owner, 0, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                const bool is_last = (seg + 1u == n_segs);
                DirectPlan* local_arr[5];
                DirectPlan** dst = is_last ? out_arr : local_arr;
                int n_loc = 0;
                int& n_ref = is_last ? out_n : n_loc;
                if (seg == 0u) dst[n_ref++] = pl_a;
                dst[n_ref++] = idx_unpack_seg_[0].get();
                dst[n_ref++] = pl_idx_64k(0);
                if (do_stream) {
                    const uint32_t nf_flag = (is_last && n_segs > 1u) ? 0x400u : 0u;
                    pl_idx_strm(0)->patch_srf(0, uint32_t(ratio));
                    pl_idx_strm(0)->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                    dst[n_ref++] = pl_idx_strm(0);
                }
                if (!is_last) {
                    rt_.run_chain(std::span<DirectPlan* const>(local_arr, size_t(n_loc)));
                }
            }
            return do_stream;
        }
        // Double-buffered 2-segment pairing (!kv_.stream_idx_mirror && do_stream):
        // Execute mme[0]->topk[0]->mme[1]->topk[1] in strict order (mme[0]/[1] share sc_.idx_scores), chaining final pair into out_arr.
        for (uint32_t seg = 0u; seg < n_segs; seg += 2u) {
            auto patch_seg = [&](int slot, uint32_t s_idx) {
                const uint32_t k_seg = s_idx << 16;
                const uint32_t seg_len = std::min<uint32_t>(seg_sz, uint32_t(clen) - k_seg);
                const uint32_t mme_end_loc = ((seg_len + 8191u) / 8192u) * 8192u;
                patch_t6_128k(slot, ik_base, ratio, k_seg, mme_end_loc / 8192u, max_cmp_l, false, kv_owner, 0, l, do_stream);
                if (do_stream) {
                    const uint32_t nf_flag = (s_idx + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                    pl_idx_strm(slot)->patch_srf(0, uint32_t(ratio));
                    pl_idx_strm(slot)->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (s_idx << 16));
                }
            };
            patch_seg(0, seg);
            const bool has1 = (seg + 1u < n_segs);
            if (has1) patch_seg(1, seg + 1u);
            const bool is_last = (seg + 2u >= n_segs);
            if (use_f63_patch && is_last && seg == 0u) {
                DirectPlan* dirty[4];
                size_t nd = 0;
                dirty[nd++] = pl_idx_64k(0);
                if (do_stream) dirty[nd++] = pl_idx_strm(0);
                if (has1) {
                    dirty[nd++] = pl_idx_64k(1);
                    if (do_stream) dirty[nd++] = pl_idx_strm(1);
                }
                rt_.flush_patches_fence63(std::span<DirectPlan* const>(dirty, nd));
            }
            DirectPlan* local_arr[6];
            int n_loc = 0;
            DirectPlan** dst = is_last ? out_arr : local_arr;
            int& n_ref = is_last ? out_n : n_loc;
            if (seg == 0u) dst[n_ref++] = pl_a;
            dst[n_ref++] = pl_idx_64k(0);
            if (do_stream) dst[n_ref++] = pl_idx_strm(0);
            if (has1) {
                dst[n_ref++] = pl_idx_64k(1);
                if (do_stream) dst[n_ref++] = pl_idx_strm(1);
            }
            if (!is_last) {
                rt_.run_chain(std::span<DirectPlan* const>(local_arr, size_t(n_loc)));
            }
        }
        return do_stream;
    };
    bool pre_patched_scorer[4] = {false, false, false, false};
    auto layer_idx_patch_masks = [&](int l, uint32_t& mme_m, uint32_t& tail_m) {
        mme_m = 0u; tail_m = 0u;
        const int ii = use_t6_mme ? index_source_ordinal(l) : -1;
        if (ii < 0) return;
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int clen = idx_clen(ratio);
        if (clen <= kIdxTopK) return;
        if (l > 20 && clen > 16384) return;
        const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
        const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
        // Lane B18: Single-page Route 1C (clen <= 8192) chains pl_a -> iq -> unpack_c1 -> idx_{4096,64k}
        // via device-ordered flush_patches_fence63 with ZERO synchronous DirectPlan::run() or host drain_ring!
        if (use_route1c_ && clen <= 8192) {
            if (dsv41_c1_route1c_single_page_chain_eligible(use_route1c_, rt_.chain_enabled(), clen)) return;
            if (l > 20 || clen <= 4096) return;
            mme_m = (1u << (ii & 1));
            return;
        }
        // Phase 8 W2.3 + Wave 4A SSOT: When !stream_idx_mirror && !use_route1c_ && clen <= 131072 && chain_enabled,
        // L14 & L20 patch via device-ordered flush_patches_fence63 (zero host drain_ring stall!).
        // Route 1C (>8192) uses synchronous DirectPlan::run() inside run_t6_stream_idx so it MUST drain_ring().
        if (dsv41_c1_f63_idx_patch_eligible(rt_.chain_enabled(), kv_.stream_idx_mirror, use_route1c_, clen)) return;
        if (need_mir_stream) {
            mme_m = 3u;
            tail_m = 3u;
            return;
        }
        if (l > 20 || clen <= 4096) return;
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        if (pre_patched_scorer[kv_owner]) return;
        const int slot = ii & 1;  // L2/L14 -> 0, L8/L20 -> 1
        const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
        if (clen <= tail4k_max) { tail_m = (1u << slot); return; }
        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
        uint32_t rem = uint32_t(clen) - mme_end;
        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
        if (mme_end <= 131072u) {
            mme_m = (1u << slot);
            if (rem > 0u) tail_m = (1u << slot);
        } else {
            mme_m = 3u;  // multi-chunk uses both [0] and [1]
            if (rem > 0u) tail_m = 1u;
        }
    };

    const uint32_t trace_step = kv_trace_.enabled() ? kv_trace_.next_step_id() : 0u;
    const bool need_hk_cb3_host = !g1 && host_kv_.enabled() && (!defer_c1_ingest || !use_t6_mme || kv_trace_.enabled());
    auto push_idx_tail = [&](DirectPlan** arr, int& n, int idx, int l_cur, bool did_topk) {
        const uint64_t opt_m = did_topk ? 0ull : ~uint64_t(0);
        if (pl_idx_topk(idx)) {
            const bool need_dfly = dfly2_enabled_ && (l_cur == 28 || l_cur == 32 || l_cur == 36);
            if (!did_topk || need_dfly) {
                pl_idx_topk(idx)->set_opt_mask(opt_m);
                arr[n++] = pl_idx_topk(idx);
            }
        } else {
            pl_idx_b(idx)->set_opt_mask(opt_m);
        }
        arr[n++] = pl_idx_b(idx);
    };
    auto run_idx_tail = [&](int idx) {
        if (pl_idx_topk(idx)) {
            pl_idx_topk(idx)->set_opt_mask(~uint64_t(0));
            pl_idx_topk(idx)->run();
        } else {
            pl_idx_b(idx)->set_opt_mask(~uint64_t(0));
        }
        pl_idx_b(idx)->run();
    };
    auto run_hk_cb3_stage = [&](int l, int ii_raw) {
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        if (use_t6_mme) {
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const int clen = idx_clen(ratio);
            const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
            const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
            const uint64_t ik_base = kv_.index_mirror
                                         ? (use_mir_slice ? kv_.idx_mirror_slice(kv_owner) : kv_.idx_mirror(kv_owner))
                                         : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
            if (clen <= kIdxTopK) {
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[2] = {pl_idx_a(ii_raw), pl_idx_topk(ii_raw)};
                rt_.run_chain(arr);
            } else if (l > 20 && clen > 16384) {
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[3] = {pl_idx_a(ii_raw), pl_idx_pruned(),
                                      pl_idx_topk(ii_raw)};
                rt_.run_chain(arr);
            } else if (use_route1c_ && clen <= 8192) {
                const bool use_4k = dsv41_c1_route1c_use_4k_fast_path(use_route1c_, clen, pl_idx_4096(ii_raw) != nullptr);
                DirectPlan* iq_p = r1c_ensure_iq_plan(K);
                DirectPlan* unp_p = nullptr;
                const int slot = (l > 20) ? 1 : (ii_raw & 1);
                const int phys = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
                const bool need_unpack = (l <= 20) || (phys < 0) || (phys != r1c_l20_1p_phys) || (clen != r1c_l20_1p_clen);
                if (need_unpack) {
                    unp_p = r1c_prepare_unpack_c1_plan(kv_owner, 0, 0u, clen, phys, ratio, active_pos_buf);
                    if (unp_p != nullptr) {
                        r1c_cache_.mark_invalid(phys);
                        ++r1c_tail_unpacks_;
                        ++r1c_c1_calls_;
                        if (l == 20 && phys >= 0) {
                            r1c_l20_1p_phys = phys;
                            r1c_l20_1p_clen = clen;
                        }
                    }
                }
                DirectPlan* dirty[2];
                size_t nd = 0;
                if (unp_p) dirty[nd++] = unp_p;
                if (use_4k) {
                    patch_r1c_4096(ii_raw, kv_owner, phys, l);
                    dirty[nd++] = pl_idx_4096(ii_raw);
                } else {
                    patch_t6_128k(slot, ik_base, ratio, 0u, 1u, max_cmp_l, true, kv_owner, 0, l, false);
                    dirty[nd++] = pl_idx_64k(slot);
                }
                if (nd > 0) rt_.flush_patches(std::span<DirectPlan* const>(dirty, nd));
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[6];
                int na = 0;
                arr[na++] = pl_idx_a(ii_raw);
                if (iq_p) arr[na++] = iq_p;
                if (unp_p) arr[na++] = unp_p;
                arr[na++] = use_4k ? pl_idx_4096(ii_raw) : pl_idx_64k(slot);
                arr[na++] = pl_idx_topk(ii_raw);
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            } else if (need_mir_stream) {
                DirectPlan* hk_arr[8];
                int hk_n = 0;
                const bool did_topk = run_t6_stream_idx(pl_idx_a(ii_raw), l, kv_owner, ratio, clen, ik_base, max_cmp_l, hk_arr, hk_n);
                const bool need_dfly = dfly2_enabled_ && (l == 28 || l == 32 || l == 36);
                if (!did_topk || need_dfly) {
                    pl_idx_topk(ii_raw)->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                    hk_arr[hk_n++] = pl_idx_topk(ii_raw);
                }
                rt_.run_chain(std::span<DirectPlan* const>(hk_arr, size_t(hk_n)));
            } else if (clen <= 4096) {
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[4];
                int na = 0;
                arr[na++] = pl_idx_a(ii_raw);
                if (use_mir_slice && l <= 20) {
                    patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                    arr[na++] = idx_unpack_seg_[kv_owner].get();
                }
                arr[na++] = pl_idx_4096(ii_raw);
                arr[na++] = pl_idx_topk(ii_raw);
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            } else if (clen <= tail4k_max) {
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                patch_t6_tail(0, ik_base, ratio, 4096u);
                DirectPlan* arr[5];
                int na = 0;
                arr[na++] = pl_idx_a(ii_raw);
                if (use_mir_slice && l <= 20) {
                    patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                    arr[na++] = idx_unpack_seg_[kv_owner].get();
                }
                arr[na++] = pl_idx_4096(ii_raw);
                arr[na++] = pl_idx_tail(0);
                arr[na++] = pl_idx_topk(ii_raw);
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            } else {
                pl_idx_topk(ii_raw)->set_opt_mask(~uint64_t(0));
                uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                uint32_t rem = uint32_t(clen) - mme_end;
                if (rem > 512u || mme_end == 0u) {
                    mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u;
                    rem = 0u;
                }
                bool first_pair = true;
                for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                    const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                    patch_t6_128k(0, ik_base, ratio, bk, nt0, max_cmp_l, /*local_mir=*/use_mir_slice, kv_owner, 0, l);
                    const bool has1 = (bk + 131072u < mme_end);
                    if (has1) {
                        const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                        patch_t6_128k(1, ik_base, ratio, bk + 131072u, nt1, max_cmp_l, /*local_mir=*/use_mir_slice, kv_owner, 0, l);
                    }
                    const bool is_last = (bk + 262144u >= mme_end);
                    DirectPlan* p_arr[6];
                    int pna = 0;
                    if (first_pair) {
                        p_arr[pna++] = pl_idx_a(ii_raw);
                        if (use_mir_slice && l <= 20) {
                            patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                            p_arr[pna++] = idx_unpack_seg_[kv_owner].get();
                        }
                    }
                    p_arr[pna++] = pl_idx_64k(0);
                    if (has1) p_arr[pna++] = pl_idx_64k(1);
                    if (is_last) {
                        if (rem > 0u) {
                            patch_t6_tail(0, ik_base, ratio, mme_end);
                            p_arr[pna++] = pl_idx_tail(0);
                        }
                        p_arr[pna++] = pl_idx_topk(ii_raw);
                    }
                    rt_.run_chain(std::span<DirectPlan* const>(p_arr, size_t(pna)));
                    first_pair = false;
                }
            }
        } else {
            pl_idx_topk(ii_raw)->run();
        }
        static constexpr int kSlot0_12[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        auto ingest_c1_rows = [&](int src_i, int ratio_i) {
            if (is_tree) {
                int lrows[12];
                int n_rows = 0;
                for (int k = 0; k < K; ++k) {
                    const int p = pos6[k];
                    if (p < 0) continue;
                    if (ratio_i == 2) {
                        if ((p & 1) == 0) continue;
                        const int r2o = int(tree.r2_off[k]);
                        if (r2o < 0) continue;
                        lrows[n_rows++] = (start_pos >> 1) + r2o;
                    } else {
                        lrows[n_rows++] = start_pos + k;
                    }
                }
                host_kv_.ingest_logical_rows(rt_, kv_, src_i, 0, lrows, n_rows);
            } else {
                host_kv_.ingest_positions(rt_, kv_, src_i, 0, pos6, K, ratio_i);
            }
        };
        if (!defer_c1_ingest) {
            uint32_t ing_c = 0u;
            if (kv_src_l >= 0) {
                if (is_tree) {
                    // Tree commits relocate logical rows (host logical-row ingest, 0 host_sob D2H credits).
                    ingest_c1_rows(kv_src_l, ratio);
                } else {
                    ing_c = host_kv_.ingest_positions_batch_async(rt_, kv_, kv_src_l, 0, nullptr, pos6, 1, K, ratio);
                }
            }
            host_kv_.sync_and_remap_c_idxs_fence63(rt_, syn_st_, kv_, kv_owner, kSlot0_12, K, sc_.c_idxs, l, ing_c);
        }
        if (kv_trace_.kv_file_open()) {
            int32_t comm_s[12], comm_r[12];
            int n_comm = 0;
            if (kv_src_l >= 0) {
                for (int k = 0; k < K; ++k) {
                    const int p = pos6[k];
                    if (p < 0) continue;
                    if (ratio == 2) {
                        if (p & 1) {
                            const int r2l = is_tree ? ((tree.r2_off[k] >= 0) ? ((start_pos >> 1) + int(tree.r2_off[k])) : -1) : (p >> 1);
                            if (r2l >= 0) { comm_s[n_comm] = 0; comm_r[n_comm] = r2l; ++n_comm; }
                        }
                    } else {
                        comm_s[n_comm] = 0; comm_r[n_comm] = is_tree ? (start_pos + k) : p; ++n_comm;
                    }
                }
            }
            trace_emit_c_idxs(trace_step, kKvTracePhaseVerify, l, kv_owner, ratio,
                              kSlot0_12, pos6, K, /*from_host_kv_cache=*/!defer_c1_ingest,
                              /*capture_cand_blocks=*/(l == 20 && start_pos > 16384),
                              comm_s, comm_r, n_comm);
        }
    };
    auto ingest_c1_short_rows = [&](int src_i, int ratio_i, int n_k) {
        if (is_tree) {
            int lrows[12];
            int n_rows = 0;
            for (int k = 0; k < n_k; ++k) {
                const int p = pos6[k];
                if (p < 0) continue;
                if (ratio_i == 2) {
                    if ((p & 1) == 0) continue;
                    const int r2o = int(tree.r2_off[k]);
                    if (r2o < 0) continue;
                    lrows[n_rows++] = (start_pos >> 1) + r2o;
                } else {
                    lrows[n_rows++] = start_pos + k;
                }
            }
            host_kv_.ingest_logical_rows(rt_, kv_, src_i, 0, lrows, n_rows);
        } else {
            host_kv_.ingest_positions(rt_, kv_, src_i, 0, pos6, n_k, ratio_i);
        }
    };

    if (use_t2 && dc.use_zero_bounce) {
        // P9-1 Hardware Zero-Bounce C1 Verify Chain (0 per-layer host bounces across all 40 layers!)
        const bool prof_c1 = (cfg_.rank == 0) && (env_int_or("G2M_SRAM_PROFILE", 0) != 0);
        static bool s_c1_deep_done = false;
        const bool prof_c1_deep = use_tp4_dense_ && (env_int_or("G2M_SRAM_PROFILE", 0) >= 2) &&
                                  (start_pos >= 3500) && !s_c1_deep_done;
        if (prof_c1_deep) s_c1_deep_done = true;
        double dp_pre_idx_us = 0.0, dp_pre_oth_us = 0.0, dp_ag1_us = 0.0, dp_pa_us = 0.0, dp_ag2_post_us = 0.0;
        double dp_eng1_us = 0.0, dp_eng14_us = 0.0;
        double p_h2d_us = 0.0, p_eng_us = 0.0, p_drain_us = 0.0, p_strm_us = 0.0, p_hk_us = 0.0, p_sub_us = 0.0, p_head_us = 0.0;
        int p_drain_cnt = 0, p_unpack_cnt = 0;
        const double pt_h2d0 = prof_c1 ? now_ms() : 0.0;
        if (c1_deferred_d2h_credits_ > 0u) {
            rt_.wait_host_credits(c1_deferred_d2h_credits_);
            c1_deferred_d2h_credits_ = 0u;
        }
        if (use_c1_chain_commit_ && rt_.chain_enabled()) {
            rt_.submit_pdma_h2d_scatter_fence63(h2ds_sp);
        } else {
            drain_c1_commit();
            rt_.pdma_h2d_scatter_sync(h2ds_sp);
        }
        // Phase 4B W1.2 (#2B): Pre-patch & coalesce-flush idx_unpack_seg_[0..3] (4x4 MiB slices of stream_idx_mirror)
        // and non-colliding idx_tail_t6/idx_mme_t6_64k slots BEFORE l=0 while ring_credits==0 (zero host_sob collision!).
        if (use_t6_mme && !need_hk_cb3_host && !use_route1c_) {
            DirectPlan* pre_flush[10];
            int n_pf = 0;
            uint32_t pre_mme_m = 0u, pre_tail_m = 0u;
            static constexpr int kIdxSrcLayers[4] = {2, 8, 14, 20};
            for (int k = 0; k < 4; ++k) {
                const int sl = kIdxSrcLayers[k];
                const int ii_s = index_source_ordinal(sl);
                const int ratio = Dsv41KvCache::compress_ratio(sl);
                const int kv_owner = Dsv41KvCache::kv_owner_slot(sl);
                const int clen = idx_clen(ratio);
                if (clen <= kIdxTopK) continue;
                const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
                const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
                if (need_mir_stream) continue;
                const uint64_t ik_base = kv_.index_mirror
                                             ? (use_mir_slice ? kv_.idx_mirror_slice(kv_owner) : kv_.idx_mirror(kv_owner))
                                             : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                if (use_mir_slice) {
                    patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                    pre_flush[n_pf++] = idx_unpack_seg_[kv_owner].get();
                }
                if (clen <= 4096) continue;
                const int slot = ii_s & 1;
                const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
                const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                if (clen <= tail4k_max) {
                    if ((pre_tail_m & (1u << slot)) == 0u) {
                        patch_t6_tail(slot, ik_base, ratio, 4096u);
                        pre_flush[n_pf++] = pl_idx_tail(slot);
                        pre_tail_m |= (1u << slot);
                        pre_patched_scorer[kv_owner] = true;
                    }
                } else {
                    uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                    uint32_t rem = uint32_t(clen) - mme_end;
                    if (rem > 512u || mme_end == 0u) {
                        mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u;
                        rem = 0u;
                    }
                    if (mme_end <= 131072u && ((pre_mme_m & (1u << slot)) == 0u) &&
                        (rem == 0u || (pre_tail_m & (1u << slot)) == 0u)) {
                        patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, /*local_mir=*/use_mir_slice, kv_owner, 0, sl);
                        pre_flush[n_pf++] = pl_idx_64k(slot);
                        pre_mme_m |= (1u << slot);
                        if (rem > 0u) {
                            patch_t6_tail(slot, ik_base, ratio, mme_end);
                            pre_flush[n_pf++] = pl_idx_tail(slot);
                            pre_tail_m |= (1u << slot);
                        }
                        pre_patched_scorer[kv_owner] = true;
                    }
                }
            }
            if (n_pf > 0) {
                rt_.flush_patches(std::span<DirectPlan* const>(pre_flush, size_t(n_pf)));
            }
        }
        if (prof_c1) p_h2d_us += (now_ms() - pt_h2d0) * 1000.0;
        uint64_t ring_credits = 0;
        const int credit_stride = c1_credit_stride_;
        uint32_t used_mme_m = 0u, used_tail_m = 0u;
        // Phase 8 W2.3: Merge post_moe(l) + pre(l+1) into ONE submit_overlap_chain_after_hcl SCAL submission!
        const bool fused_pm = !wb && dc.c1_fuse_pm_pre;
        bool has_pend_post = false;
        DirectPlan* pend_hc_p = nullptr;
        DirectPlan* pend_pm_p = nullptr;
        uint32_t pend_hcl_so = 0u;
        uint64_t pend_hcl_val = 0ull;
        bool has_unwaited_f63 = (use_c1_chain_commit_ && rt_.chain_enabled());
        auto flush_pend_post = [&](bool sync_f63 = false) {
            if (!has_pend_post) return;
            if (!pend_pm_p) {
                rt_.submit_overlap_then_join_hcl_only(pend_hc_p, pend_hcl_so, pend_hcl_val, /*signal_host=*/false);
            } else if (pend_hc_p) {
                rt_.submit_overlap_then_join_hcl(*pend_hc_p, pend_hcl_so, pend_hcl_val,
                                                 *pend_pm_p, /*signal_host=*/false, nullptr, /*also_fence63=*/true);
            } else {
                rt_.submit_plan_after_hcl(pend_hcl_so, pend_hcl_val,
                                          *pend_pm_p, /*signal_host=*/false, nullptr, /*also_fence63=*/true);
            }
            has_pend_post = false;
            has_unwaited_f63 = true;
            if (sync_f63) {
                rt_.drain_fence63_sync();
                has_unwaited_f63 = false;
            }
        };
        auto drain_ring = [&]() {
            const bool had_pend = has_pend_post;
            if (had_pend) flush_pend_post(false);
            if (ring_credits > 0) {
                const double td0 = prof_c1 ? now_ms() : 0.0;
                rt_.wait_host_credits(ring_credits);
                if (prof_c1) {
                    p_drain_us += (now_ms() - td0) * 1000.0;
                    ++p_drain_cnt;
                }
                ring_credits = 0;
                used_mme_m = 0u;
                used_tail_m = 0u;
            }
            if (had_pend || has_unwaited_f63) {
                rt_.drain_fence63_sync();
                has_unwaited_f63 = false;
                used_mme_m = 0u;
                used_tail_m = 0u;
            }
        };

        for (int l = 0; l < 40; ++l) {
            if (l == 1) {
                if (!l1_engram_uploaded) {
                    const double te0 = (prof_c1 || prof_c1_deep) ? now_ms() : 0.0;
                    engram_->wait_async_l1();
                    if (use_c1_async_engram_ && rt_.chain_enabled()) {
                        const DirectRuntime::PdmaH2D eng_l1[1] = {
                            {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(K) * 6144u * 2u},
                        };
                        rt_.submit_pdma_h2d_scatter_fence63(eng_l1);
                        has_unwaited_f63 = true;
                    } else {
                        syn_st_.upload(*h_engram_l1_, 0, *sc_.arena, sc_.engram_emb_l1 - sc_.arena->address(),
                                       uint64_t(K) * 6144ull * 2ull);
                        syn_st_.synchronize();
                    }
                    if (prof_c1) p_eng_us += (now_ms() - te0) * 1000.0;
                    if (prof_c1_deep) dp_eng1_us += (now_ms() - te0) * 1000.0;
                }
            } else if (l == 14) {
                const double te0 = (prof_c1 || prof_c1_deep) ? now_ms() : 0.0;
                // Phase 8 W2.3: L14 Engram already gathered asynchronously on persistent worker -> 0 us CPU stall!
                engram_->wait_async_l14();
                if (use_c1_async_engram_ && rt_.chain_enabled()) {
                    const DirectRuntime::PdmaH2D eng_l14[1] = {
                        {h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(K) * 6144u * 2u},
                    };
                    rt_.submit_pdma_h2d_scatter_fence63(eng_l14);
                    has_unwaited_f63 = true;
                } else {
                    syn_st_.upload(*h_engram_l14_, 0, *sc_.arena, sc_.engram_emb_l14 - sc_.arena->address(),
                                   uint64_t(K) * 6144ull * 2ull);
                    syn_st_.synchronize();
                }
                if (prof_c1) p_eng_us += (now_ms() - te0) * 1000.0;
                if (prof_c1_deep) dp_eng14_us += (now_ms() - te0) * 1000.0;
            }

            const int ii_raw = (!g1 && cb == 3) ? index_source_ordinal(l) : -1;
            const int ii = use_t6_mme ? ii_raw : -1;
            const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
            const int ratio_l = Dsv41KvCache::compress_ratio(l);
            const bool hk_cb3 = need_hk_cb3_host && (cb == 3) && (ii_raw >= 0);
            const bool hk_short = !g1 && host_kv_.enabled() && !defer_c1_ingest && (cb < 3) && (kv_src_l >= 0);
            DirectPlan* pre_arr[16];
            int np = 0;
            if (l == 0) pre_arr[np++] = pl_embed();
            if (g1) {
                pre_arr[np++] = pl_pre_g1(l);
            } else if (hk_cb3) {
                drain_ring();
                const double thk0 = prof_c1 ? now_ms() : 0.0;
                run_hk_cb3_stage(l, ii_raw);
                if (prof_c1) p_hk_us += (now_ms() - thk0) * 1000.0;
                DirectPlan* ib_p = pl_idx_b(ii_raw);
                if (ib_p && (wb ? !wb->verify_pre_idx_b[ii_raw] : !dc.verify_pre_idx_b[ii_raw])) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(&ib_p, 1));
                }
                pre_arr[np++] = ib_p;
            } else if (ii >= 0) {
                const int ratio = Dsv41KvCache::compress_ratio(l);
                const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                const int clen = idx_clen(ratio);
                const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
                const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
                const uint64_t ik_base = kv_.index_mirror
                                             ? (use_mir_slice ? kv_.idx_mirror_slice(kv_owner) : kv_.idx_mirror(kv_owner))
                                             : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                const int slot = (l > 20) ? 1 : (ii & 1);
                const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
                if (clen <= kIdxTopK) {
                    pre_arr[np++] = pl_idx_a(ii);
                    push_idx_tail(pre_arr, np, ii, l, false);
                } else if (l > 20 && clen > 16384) {
                    pre_arr[np++] = pl_idx_a(ii);
                    pre_arr[np++] = pl_idx_pruned();
                    push_idx_tail(pre_arr, np, ii, l, false);
                } else if (use_route1c_ && clen <= 8192) {
                    // Lane B18: Single-page Route 1C fast path:
                    //   - clen <= 4096 short-circuits to N=4096 pl_idx_4096(ii)
                    //   - clen <= 8192 chains pl_a -> iq_p -> [unp_p on l<=20] -> idx_{4096,64k} via Fence 63
                    //     with ZERO host drain_ring, ZERO synchronous DirectPlan::run(), and ZERO L24..36 re-unpacks!
                    const bool use_4k = dsv41_c1_route1c_use_4k_fast_path(use_route1c_, clen, pl_idx_4096(ii) != nullptr);
                    const bool use_f63 = dsv41_c1_route1c_single_page_chain_eligible(use_route1c_, rt_.chain_enabled(), clen);
                    DirectPlan* iq_p = r1c_ensure_iq_plan(K);
                    DirectPlan* unp_p = nullptr;
                    const int phys = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
                    const bool need_unpack = (l <= 20) || (phys < 0) || (phys != r1c_l20_1p_phys) || (clen != r1c_l20_1p_clen);
                    if (need_unpack) {
                        unp_p = r1c_prepare_unpack_c1_plan(kv_owner, 0, 0u, clen, phys, ratio, active_pos_buf);
                        if (unp_p != nullptr) {
                            r1c_cache_.mark_invalid(phys);
                            ++r1c_tail_unpacks_;
                            ++r1c_c1_calls_;
                            if (r1c_c1_calls_ == 1 || r1c_c1_calls_ == 8 || r1c_c1_calls_ == 64 || (r1c_c1_calls_ % 256) == 0) {
                                print_r1c_stats();
                            }
                            if (l == 20 && phys >= 0) {
                                r1c_l20_1p_phys = phys;
                                r1c_l20_1p_clen = clen;
                            }
                            if (prof_c1) ++p_unpack_cnt;
                        }
                    }
                    if (use_f63) flush_pend_post(false);
                    else drain_ring();
                    DirectPlan* dirty[2];
                    size_t nd = 0;
                    if (unp_p) dirty[nd++] = unp_p;
                    if (use_4k) {
                        patch_r1c_4096(ii, kv_owner, phys, l);
                        dirty[nd++] = pl_idx_4096(ii);
                    } else {
                        patch_t6_128k(slot, ik_base, ratio, 0u, 1u, max_cmp_l, true, kv_owner, 0, l, false);
                        dirty[nd++] = pl_idx_64k(slot);
                        if (!use_f63) used_mme_m |= (1u << slot);
                    }
                    if (nd > 0) {
                        if (use_f63) rt_.flush_patches_fence63(std::span<DirectPlan* const>(dirty, nd));
                        else         rt_.flush_patches(std::span<DirectPlan* const>(dirty, nd));
                    }
                    pre_arr[np++] = pl_idx_a(ii);
                    if (iq_p) pre_arr[np++] = iq_p;
                    if (unp_p) pre_arr[np++] = unp_p;
                    pre_arr[np++] = use_4k ? pl_idx_4096(ii) : pl_idx_64k(slot);
                    push_idx_tail(pre_arr, np, ii, l, false);
                } else if (need_mir_stream) {
                    const bool f63_strm = dsv41_c1_f63_idx_patch_eligible(rt_.chain_enabled(), kv_.stream_idx_mirror, use_route1c_, clen);
                    if (!f63_strm) drain_ring();
                    else flush_pend_post(false);
                    const double ts0 = prof_c1 ? now_ms() : 0.0;
                    const bool did_topk = run_t6_stream_idx(pl_idx_a(ii), l, kv_owner, ratio, clen, ik_base, max_cmp_l,
                                                            pre_arr, np, f63_strm);
                    if (prof_c1) {
                        p_strm_us += (now_ms() - ts0) * 1000.0;
                        if (kv_.stream_idx_mirror) ++p_unpack_cnt;
                    }
                    push_idx_tail(pre_arr, np, ii, l, did_topk);
                    if (!f63_strm) { used_mme_m |= 3u; used_tail_m |= 1u; }
                } else if (clen <= 4096) {
                    pre_arr[np++] = pl_idx_a(ii);
                    if (use_mir_slice && l <= 20) {
                        pre_arr[np++] = idx_unpack_seg_[kv_owner].get();
                        if (prof_c1) ++p_unpack_cnt;
                    }
                    pre_arr[np++] = pl_idx_4096(ii);
                    push_idx_tail(pre_arr, np, ii, l, false);
                } else if (clen <= tail4k_max) {
                    if (l <= 20) {
                        if (!pre_patched_scorer[kv_owner]) {
                            const bool f63_t = rt_.chain_enabled() && !kv_.stream_idx_mirror;
                            if (!f63_t) drain_ring();
                            else flush_pend_post(false);
                            patch_t6_tail(slot, ik_base, ratio, 4096u);
                            if (f63_t) {
                                DirectPlan* pt = pl_idx_tail(slot);
                                rt_.flush_patches_fence63(std::span<DirectPlan* const>(&pt, 1));
                            }
                        }
                        if (!rt_.chain_enabled() || kv_.stream_idx_mirror) used_tail_m |= (1u << slot);
                    }
                    pre_arr[np++] = pl_idx_a(ii);
                    if (use_mir_slice && l <= 20) {
                        pre_arr[np++] = idx_unpack_seg_[kv_owner].get();
                        if (prof_c1) ++p_unpack_cnt;
                    }
                    pre_arr[np++] = pl_idx_4096(ii);
                    pre_arr[np++] = pl_idx_tail(slot);
                    push_idx_tail(pre_arr, np, ii, l, false);
                } else {
                    uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                    uint32_t rem = uint32_t(clen) - mme_end;
                    if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                    if (mme_end <= 131072u) {
                        if (l <= 20) {
                            const bool f63_64 = dsv41_c1_f63_idx_patch_eligible(rt_.chain_enabled(), kv_.stream_idx_mirror, use_route1c_, clen);
                            if (!pre_patched_scorer[kv_owner]) {
                                if (!f63_64) drain_ring();
                                else flush_pend_post(false);
                                patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, /*local_mir=*/use_mir_slice, kv_owner, 0, l);
                                if (rem > 0u) patch_t6_tail(slot, ik_base, ratio, mme_end);
                                if (f63_64) {
                                    DirectPlan* dirty[2];
                                    size_t nd = 0;
                                    dirty[nd++] = pl_idx_64k(slot);
                                    if (rem > 0u) dirty[nd++] = pl_idx_tail(slot);
                                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(dirty, nd));
                                }
                            }
                            if (!f63_64) {
                                used_mme_m |= (1u << slot);
                                if (rem > 0u) used_tail_m |= (1u << slot);
                            }
                        }
                        pre_arr[np++] = pl_idx_a(ii);
                        if (use_mir_slice && l <= 20) {
                            pre_arr[np++] = idx_unpack_seg_[kv_owner].get();
                            if (prof_c1) ++p_unpack_cnt;
                        }
                        pre_arr[np++] = pl_idx_64k(slot);
                        if (rem > 0u) pre_arr[np++] = pl_idx_tail(slot);
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else {
                        drain_ring();
                        bool first_pair = true;
                        for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                            const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                            patch_t6_128k(0, ik_base, ratio, bk, nt0, max_cmp_l, false, kv_owner, 0, l);
                            const bool has1 = (bk + 131072u < mme_end);
                            if (has1) {
                                const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                                patch_t6_128k(1, ik_base, ratio, bk + 131072u, nt1, max_cmp_l, false, kv_owner, 0, l);
                            }
                            const bool is_last = (bk + 262144u >= mme_end);
                            if (is_last) {
                                np = 0;
                                if (first_pair) pre_arr[np++] = pl_idx_a(ii);
                                pre_arr[np++] = pl_idx_64k(0);
                                if (has1) pre_arr[np++] = pl_idx_64k(1);
                                if (rem > 0u) { patch_t6_tail(0, ik_base, ratio, mme_end); pre_arr[np++] = pl_idx_tail(0); }
                                push_idx_tail(pre_arr, np, ii, l, false);
                            } else {
                                DirectPlan* p_arr[4];
                                int pna = 0;
                                if (first_pair) p_arr[pna++] = pl_idx_a(ii);
                                p_arr[pna++] = pl_idx_64k(0);
                                if (has1) p_arr[pna++] = pl_idx_64k(1);
                                rt_.run_chain(std::span<DirectPlan* const>(p_arr, size_t(pna)));
                                used_mme_m = 0u; used_tail_m = 0u;
                            }
                            first_pair = false;
                        }
                        used_mme_m |= 3u;
                        if (rem > 0u) used_tail_m |= 1u;
                    }
                }
            } else {
                DirectPlan* pre_p = pl_pre(l);
                if (pre_p && (wb ? !wb->verify_pre[l] : !dc.verify_pre[l][cb]) && !has_pend_post) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(&pre_p, 1));
                }
                pre_arr[np++] = pre_p;
            }

            if (!g1 && !hk_cb3 && ii >= 0 && !has_pend_post && np > 0) {
                DirectPlan* db_fl[2];
                size_t ndf = 0;
                if (wb ? !wb->verify_pre_idx_a[ii] : !dc.verify_pre_idx_a[ii]) {
                    db_fl[ndf++] = wb ? wb->verify_pre_idx_a_r1_db[ii & 1].get() : dc.verify_pre_idx_a_r1_db[ii & 1].get();
                }
                if (wb ? !wb->verify_pre_idx_b[ii] : !dc.verify_pre_idx_b[ii]) {
                    db_fl[ndf++] = wb
                        ? ((ii < 3) ? wb->verify_pre_idx_b_r2_db[ii & 1].get() : wb->verify_pre_idx_b_r1_db[ii & 1].get())
                        : ((ii < 3) ? dc.verify_pre_idx_b_r2_db[ii & 1].get() : dc.verify_pre_idx_b_r1_db[ii & 1].get());
                }
                if (ndf > 0) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(db_fl, ndf));
                }
            }

            const int c1_sram_l0 = c1_zb_sram_start();
            if (!use_tp4_dense_ && l >= c1_sram_l0 && pl_zb_w13(l)) {
                pre_arr[np++] = pl_zb_w13(l);
                if (!wb && dc.c1_zb_w2) pre_arr[np++] = dc.c1_zb_w2.get();
                if (!wb && dc.c1_zb_reduce_ovf) pre_arr[np++] = dc.c1_zb_reduce_ovf.get();
            }

            const double tsub0 = (prof_c1 || prof_c1_deep) ? now_ms() : 0.0;
            uint64_t seq = 0;
            if (has_pend_post) {
                DirectPlan* merged[17];
                int nm = 0;
                if (pend_pm_p) merged[nm++] = pend_pm_p;
                for (int k = 0; k < np; ++k) merged[nm++] = pre_arr[k];
                rt_.submit_overlap_chain_after_hcl(
                    pend_hc_p, pend_hcl_so, pend_hcl_val,
                    std::span<DirectPlan* const>(merged, size_t(nm)),
                    /*signal_host=*/false, &seq, /*also_fence63=*/true);
                has_pend_post = false;
            } else {
                seq = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(pre_arr, size_t(np)), /*also_fence63=*/!prof_c1_deep, /*also_host=*/prof_c1_deep);
            }
            if (prof_c1_deep) {
                rt_.wait_host_credits(1);
                const double dt = (now_ms() - tsub0) * 1000.0;
                if (ii >= 0) dp_pre_idx_us += dt; else dp_pre_oth_us += dt;
            }

            uint32_t nm = 0u, nt = 0u;
            if (l + 1 < 40) layer_idx_patch_masks(l + 1, nm, nt);
            const bool next_conflicts = ((used_mme_m & nm) != 0u) || ((used_tail_m & nt) != 0u);
            const bool next_hk_cb3 = need_hk_cb3_host && (cb == 3) && (l + 1 < 40) &&
                                     (index_source_ordinal(l + 1) >= 0);
            const bool kcap_sample_l = c1_kcap_stats_.enabled && (l >= c1_sram_l0) && (pl_zb_w13(l) != nullptr);
            const bool want_host = prof_c1_deep || next_conflicts || next_hk_cb3 || hk_short || kcap_sample_l ||
                                   (prof_c1 && l == 39) ||
                                   (((l + 1) % credit_stride == 0) && (l < 39));

            if (use_tp4_dense_) {
                const double tag10 = prof_c1_deep ? now_ms() : 0.0;
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (c1_att_ag) {
                    comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(K) * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(K) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = comm_->record_long_so();
                if (prof_c1_deep) {
                    comm_->synchronize();
                    dp_ag1_us += (now_ms() - tag10) * 1000.0;
                }

                const double tpa0 = prof_c1_deep ? now_ms() : 0.0;
                DirectPlan* pa_p = pl_post_attn(l);
                if (pa_p && (wb ? !wb->verify_post_attn[l] : !dc.verify_post_attn[l])) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(&pa_p, 1));
                }
                DirectPlan* ffn_arr[5];
                int nf = 0;
                ffn_arr[nf++] = pa_p;
                if (l < hbm_fp8_layers_ && pl_zb_mme(l)) ffn_arr[nf++] = pl_zb_mme(l);
                if (l >= c1_sram_l0 && pl_zb_w13(l)) {
                    ffn_arr[nf++] = pl_zb_w13(l);
                    if (!wb && dc.c1_zb_w2) ffn_arr[nf++] = dc.c1_zb_w2.get();
                    if (!wb && dc.c1_zb_reduce_ovf) ffn_arr[nf++] = dc.c1_zb_reduce_ovf.get();
                }
                if (pl_shared_dn(l)) ffn_arr[nf++] = pl_shared_dn(l);
                uint64_t seq_ffn = 0;
                if (nf == 1) {
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *ffn_arr[0], /*signal_host=*/prof_c1_deep, &seq_ffn, /*also_fence63=*/!prof_c1_deep);
                } else {
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_arr, size_t(nf)),
                                                        /*signal_host=*/prof_c1_deep, &seq_ffn, /*also_fence63=*/!prof_c1_deep);
                }
                if (prof_c1_deep) {
                    rt_.wait_host_credits(1);
                    dp_pa_us += (now_ms() - tpa0) * 1000.0;
                }
                const double tag20 = prof_c1_deep ? now_ms() : 0.0;
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                HclSyncInfo ev_ffn{};
                if (c1_ag) {
                    // Pre-union sc_.y_moe_ag; separated every layer by attn_out AG/AR on comm_.
                    const size_t ag2_rows = (is_dp2_tp4() && dc.use_c1_zb_mme && c1_use_ep8_ag()) ? size_t(2 * K) : size_t(K);
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    const CommToken tok =
                        comm_->all_gather_async(sc_.y_moe_part, sc_.y_moe_ag, ag2_rows * kDim, hcclBfloat16, ag_desc);
                    ev_ffn = HclSyncInfo{uint64_t(tok.sm3_long_so_idx), tok.target_value, nullptr};
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(K) * kDim, hcclBfloat16, hcclSum);
                    ev_ffn = comm_->record_long_so();
                }
                DirectPlan* hc_p = pl_hc_ffn(l);
                const bool next_fused = fused_pm && (l < 39) && (l + 1 != 1) && (l + 1 != 14);
                DirectPlan* pm_p = next_fused ? nullptr : pl_post_moe(l);
                DirectPlan* post_dirty[2];
                size_t n_pd = 0;
                if (hc_p && (wb ? !wb->verify_hc_ffn[l] : !dc.verify_hc_ffn[l])) post_dirty[n_pd++] = hc_p;
                if (wb && pm_p && !wb->verify_post_moe_l[l] && wb->verify_post_moe_db[0] &&
                    (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
                    post_dirty[n_pd++] = pm_p;
                }
                if (n_pd > 0) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(post_dirty, n_pd));
                }
                const bool can_defer_post = (l < 39) && !prof_c1_deep && !want_host &&
                                            (l + 1 != 1) && (l + 1 != 14);
                if (can_defer_post) {
                    pend_hc_p = hc_p;
                    pend_pm_p = pm_p;
                    pend_hcl_so = uint32_t(ev_ffn.long_so_index);
                    pend_hcl_val = ev_ffn.target_value;
                    has_pend_post = true;
                } else if (next_fused) {
                    rt_.submit_overlap_then_join_hcl_only(hc_p, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                          /*signal_host=*/want_host);
                } else if (hc_p) {
                    rt_.submit_overlap_then_join_hcl(*hc_p, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                     *pm_p, /*signal_host=*/want_host, nullptr, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *pm_p, /*signal_host=*/want_host, nullptr, /*also_fence63=*/true);
                }
                if (prof_c1_deep) {
                    rt_.wait_host_credits(1);
                    dp_ag2_post_us += (now_ms() - tag20) * 1000.0;
                }
            } else {
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (c1_ag) {
                    const size_t ag2_rows = (is_dp2_tp4() && dc.use_c1_zb_mme && c1_use_ep8_ag()) ? size_t(2 * K) : size_t(K);
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, ag2_rows * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(K) * kDim,
                                      use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16, hcclSum);
                }
                const auto ev = comm_->record_long_so();
                DirectPlan* pm_p = pl_post_moe(l);
                if (wb && pm_p && !wb->verify_post_moe_l[l] && wb->verify_post_moe_db[0] &&
                    (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
                    rt_.flush_patches_fence63(std::span<DirectPlan* const>(&pm_p, 1));
                }
                rt_.submit_overlap_then_join_hcl(*pl_shared_dn(l), uint32_t(ev.long_so_index), ev.target_value,
                                                 *pm_p, /*signal_host=*/want_host, nullptr, /*also_fence63=*/true);
            }
            if (prof_c1) p_sub_us += (now_ms() - tsub0) * 1000.0;
            if (want_host && !prof_c1_deep) {
                has_unwaited_f63 = false;
                ++ring_credits;
                if (next_conflicts || next_hk_cb3 || hk_short || kcap_sample_l) {
                    drain_ring();
                    if (hk_short) {
                        ingest_c1_short_rows(kv_src_l, ratio_l, K);
                    }
                    if (kcap_sample_l) {
                        int32_t n_ovf = 0;
                        int32_t meta0[24] = {};
                        rt_.pdma_d2h_sync(sc_.moe_route_cnt, &n_ovf, 4u);
                        const int cap = std::clamp(c1_sram_kcap_, 1, 24);
                        rt_.pdma_d2h_sync(sc_.moe_meta, meta0, uint32_t(cap) * 4u);
                        int n_sram = 0;
                        for (int k = 0; k < cap; ++k) {
                            if (meta0[k] >= 0) ++n_sram;
                        }
                        int n_hits = 0;
                        if (n_ovf > 0) {
                            int32_t takes[384] = {};
                            const int n_rd = std::min<int>(n_ovf, 384);
                            rt_.pdma_d2h_sync(sc_.moe_grp + 384ull * 4ull, takes, uint32_t(n_rd) * 4u);
                            for (int g = 0; g < n_rd; ++g) n_hits += takes[g];
                        }
                        c1_kcap_stats_.record(n_sram, n_ovf, n_hits);
                    }
                } else if (ring_credits >= 2) {
                    rt_.wait_host_credits(1);
                    --ring_credits;
                }
            } else if (!prof_c1_deep) {
                has_unwaited_f63 = true;
            }
        }

        if (prof_c1_deep) {
            std::printf("  [C1_DEEP_PROF r=%d pos=%d smir=%d] pre_idx8=%.0f pre_oth32=%.0f ag1=%.0f post_attn=%.0f ag2_post=%.0f eng1=%.0f eng14=%.0f sum=%.0f us\n",
                        cfg_.rank, start_pos, kv_.stream_idx_mirror ? 1 : 0,
                        dp_pre_idx_us, dp_pre_oth_us, dp_ag1_us, dp_pa_us, dp_ag2_post_us,
                        dp_eng1_us, dp_eng14_us,
                        dp_pre_idx_us + dp_pre_oth_us + dp_ag1_us + dp_pa_us + dp_ag2_post_us + dp_eng1_us + dp_eng14_us);
            std::fflush(stdout);
        }
        if (use_tp4_dense_) {
            double p_tail_us = 0.0;
            if (prof_c1) {
                const double tt0 = now_ms();
                drain_ring();
                p_tail_us = (now_ms() - tt0) * 1000.0;
            } else if (!use_c1_chain_commit_ || !rt_.chain_enabled()) {
                drain_ring();
            }
            const double thead0 = prof_c1 ? now_ms() : 0.0;
            tp4_sparse_rows_ = 0;
            const bool fast_sparse_ag = gather_sparse_topk && use_two_stage_lmhead_ &&
                                        fp8_head_addr_ != 0 && lmhead_k_part_ > 0 && lmhead_k_part_ <= 63;
            if (fast_sparse_ag) {
                const size_t n_elems = size_t(K) * 24u * 64u;
                if (use_t2_tp) {
                    const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*pl_head(), /*also_fence63=*/true, /*also_host=*/false);
                    tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
                } else {
                    drain_ring();
                    pl_head()->run();
                }
                tpc->all_gather(sc_.argmax_val, sc_.tp4_ag_val, n_elems, hcclFloat32);
                tpc->all_gather(sc_.argmax_idx, sc_.tp4_ag_idx, n_elems, hcclInt32);
                if (ring_credits > 0) rt_.wait_host_credits(ring_credits);
                tpc->synchronize();
                tp4_sparse_rows_ = K;
                Dsv41VerifyResult res;
                res.target_tokens.assign(size_t(K), 0);
                c1_kcap_stats_.step_done();
                c1_commit_pending_ = false;
                res.verify_ms = now_ms() - t0;
                if (prof_c1) {
                    p_head_us = (now_ms() - thead0) * 1000.0;
                    static int c1_pc = 0;
                    if (++c1_pc % 4 == 0) {
                        std::printf("  [C1_PROF pos=%d cb=%d smir=%d def_ing=%d] tot=%.0f us | h2d=%.0f eng=%.0f drain=%.0f(n=%d) strm=%.0f(unp=%d) hk=%.0f sub_hcl=%.0f tail=%.0f head=%.0f\n",
                                    start_pos, cb, kv_.stream_idx_mirror ? 1 : 0, defer_c1_ingest ? 1 : 0,
                                    res.verify_ms * 1000.0, p_h2d_us, p_eng_us, p_drain_us, p_drain_cnt,
                                    p_strm_us, p_unpack_cnt, p_hk_us, p_sub_us, p_tail_us, p_head_us);
                    }
                }
                return res;
            }
            if (use_t2_tp) {
                const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*pl_head(), /*also_fence63=*/true, /*also_host=*/false);
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(K) * 64u, hcclFloat32);
                const auto ev_vh = tpc->record_long_so();
                rt_.submit_plan_after_hcl(uint32_t(ev_vh.long_so_index), ev_vh.target_value,
                                          *pl_argmax(), /*signal_host=*/true, nullptr, /*also_fence63=*/true);
                rt_.wait_host_credits(ring_credits + 1);
            } else {
                drain_ring();
                pl_head()->run();
                tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(K) * 64u, hcclFloat32);
                tpc->synchronize();
                pl_argmax()->run();
            }
            Dsv41VerifyResult res;
            res.target_tokens.resize(size_t(K));
            rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.target_tokens.data(), uint32_t(K * 4));
            resolve_bounded_lmhead_fallbacks(K, res.target_tokens);
            if (gather_sparse_topk) gather_tp4_verify_topk(K);
            c1_kcap_stats_.step_done();
            c1_commit_pending_ = false;
            res.verify_ms = now_ms() - t0;
            if (prof_c1) {
                p_head_us = (now_ms() - thead0) * 1000.0;
                static int c1_pc = 0;
                if (++c1_pc % 4 == 0) {
                    std::printf("  [C1_PROF pos=%d cb=%d smir=%d def_ing=%d] tot=%.0f us | h2d=%.0f eng=%.0f drain=%.0f(n=%d) strm=%.0f(unp=%d) hk=%.0f sub_hcl=%.0f tail=%.0f head=%.0f\n",
                                start_pos, cb, kv_.stream_idx_mirror ? 1 : 0, defer_c1_ingest ? 1 : 0,
                                res.verify_ms * 1000.0, p_h2d_us, p_eng_us, p_drain_us, p_drain_cnt,
                                p_strm_us, p_unpack_cnt, p_hk_us, p_sub_us, p_tail_us, p_head_us);
                }
            }
            return res;
        }
        if (use_c1_chain_commit_ && rt_.chain_enabled()) {
            double p_tail_us = 0.0;
            if (prof_c1) {
                const double tt0 = now_ms();
                drain_ring();
                p_tail_us = (now_ms() - tt0) * 1000.0;
            }
            const double thead0 = prof_c1 ? now_ms() : 0.0;
            Dsv41VerifyResult res;
            res.target_tokens.resize(kVerifyK);
            DirectPlan* tail[2] = {dc.verify_head.get(), dc.verify_argmax_reduce.get()};
            rt_.run_chain_then_pdma_rx_sync(tail, sc_.dfly_out_toks, res.target_tokens.data(),
                                            uint32_t(kVerifyK * 4), ring_credits);
            c1_kcap_stats_.step_done();
            c1_commit_pending_ = false;
            res.verify_ms = now_ms() - t0;
            if (prof_c1) {
                p_head_us = (now_ms() - thead0) * 1000.0;
                static int c1_pc = 0;
                if (++c1_pc % 4 == 0) {
                    std::printf("  [C1_PROF pos=%d cb=%d smir=%d def_ing=%d] tot=%.0f us | h2d=%.0f eng=%.0f drain=%.0f(n=%d) strm=%.0f(unp=%d) hk=%.0f sub_hcl=%.0f tail=%.0f head=%.0f\n",
                                start_pos, cb, kv_.stream_idx_mirror ? 1 : 0, defer_c1_ingest ? 1 : 0,
                                res.verify_ms * 1000.0, p_h2d_us, p_eng_us, p_drain_us, p_drain_cnt,
                                p_strm_us, p_unpack_cnt, p_hk_us, p_sub_us, p_tail_us, p_head_us);
                }
            }
            return res;
        }
        drain_ring();
        c1_kcap_stats_.step_done();
        c1_commit_pending_ = false;
    } else {
        drain_c1_commit();
        rt_.pdma_h2d_scatter_sync(h2ds_sp);
        dc.verify_embed->run();

        const int chunks[4][2] = {{0, 1}, {1, 14}, {14, 27}, {27, 40}};
        for (int ci = 0; ci < 4; ++ci) {
            const int l0 = chunks[ci][0], l1 = chunks[ci][1];
            if (l0 == 1) {
                if (!l1_engram_uploaded) {
                    engram_->wait_async_l1();
                    rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(kVerifyK * 6144 * 2));
                }
            } else if (l0 == 14) {
                engram_->wait_async_l14();
                rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(kVerifyK * 6144 * 2));
            }

            if (use_t2 && dc.use_sram_moe) {
            const int e_loc = ep_local_experts();
            const uint32_t m_cap = 8u;
            const uint64_t sb = align4k_u(rt_.sram_base());
            constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
            constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);
            const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
            const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
            const uint64_t x_stride   = uint64_t(m_cap) * uint64_t(kDim);
            const uint64_t w13_stride = uint64_t(2 * kInterDim) * uint64_t(kDim);
            const uint64_t y13_stride = uint64_t(m_cap) * uint64_t(2 * kInterDim) * 2ull;
            const uint64_t w2_stride  = uint64_t(kDim) * uint64_t(kInterDim);
            auto join_credits_for = [&](int l) -> uint32_t {
                return 24u + (use_fp8_shared_expert_
                                  ? pick_ver_f8_sh(use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_, kVerifyK,
                                                   layer_sh_hilo(l, kVerifyK))
                                        .signal_count
                                  : (use_tp4_dense_ ? mme_sh13_tp4_t6_.signal_count : mme_sh13_t6_.signal_count));
            };
            int32_t raw_cnt[128];
            int32_t active_e[128];
            int32_t meta_host[260] = {};
            std::vector<DirectMmeJob> j13, j2;
            j13.reserve(40);
            j2.reserve(40);
            const bool drain_chunk = (ci > 0);
            uint32_t used_mme_m = 0u, used_tail_m = 0u;
            for (int l = l0; l < l1; ++l) {
                const int ii_raw = (cb == 3) ? index_source_ordinal(l) : -1;
                const int ii = use_t6_mme ? ii_raw : -1;
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                const bool hk_cb3 = need_hk_cb3_host && (cb == 3) && (ii_raw >= 0);
                const bool hk_short = host_kv_.enabled() && !defer_c1_ingest && (cb < 3) && (kv_src_l >= 0);
                DirectPlan* pre_arr[16];
                int np = 0;
                if (hk_cb3) {
                    run_hk_cb3_stage(l, ii_raw);
                    pre_arr[np++] = dc.verify_pre_idx_b[ii_raw].get();
                } else if (ii >= 0) {
                    const int ratio = Dsv41KvCache::compress_ratio(l);
                    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                    const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                    const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                    const int clen = idx_clen(ratio);
                    const int slot = (l > 20) ? 1 : (ii & 1);
                    if (clen <= kIdxTopK) {
                        pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else if (l > 20 && clen > 16384) {
                        pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                        pre_arr[np++] = dc.idx_mme_t6_pruned.get();
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else if (use_route1c_ && clen <= 8192) {
                        const bool use_4k = dsv41_c1_route1c_use_4k_fast_path(use_route1c_, clen, dc.idx_mme_t6_4096[ii] != nullptr);
                        DirectPlan* iq_p = r1c_ensure_iq_plan(kVerifyK);
                        DirectPlan* unp_p = nullptr;
                        const int phys = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
                        const bool need_unpack = (l <= 20) || (phys < 0) || (phys != r1c_l20_1p_phys) || (clen != r1c_l20_1p_clen);
                        if (need_unpack) {
                            unp_p = r1c_prepare_unpack_c1_plan(kv_owner, 0, 0u, clen, phys, ratio, active_pos_buf);
                            if (unp_p != nullptr) {
                                r1c_cache_.mark_invalid(phys);
                                ++r1c_tail_unpacks_;
                                ++r1c_c1_calls_;
                                if (l == 20 && phys >= 0) {
                                    r1c_l20_1p_phys = phys;
                                    r1c_l20_1p_clen = clen;
                                }
                            }
                        }
                        DirectPlan* dirty[2];
                        size_t nd = 0;
                        if (unp_p) dirty[nd++] = unp_p;
                        if (use_4k) {
                            patch_r1c_4096(ii, kv_owner, phys, l);
                            dirty[nd++] = dc.idx_mme_t6_4096[ii].get();
                        } else {
                            patch_t6_128k(slot, ik_base, ratio, 0u, 1u, max_cmp_l, true, kv_owner, 0, l, false);
                            dirty[nd++] = dc.idx_mme_t6_64k[slot].get();
                            used_mme_m |= (1u << slot);
                        }
                        if (nd > 0) rt_.flush_patches(std::span<DirectPlan* const>(dirty, nd));
                        pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                        if (iq_p) pre_arr[np++] = iq_p;
                        if (unp_p) pre_arr[np++] = unp_p;
                        pre_arr[np++] = use_4k ? dc.idx_mme_t6_4096[ii].get() : dc.idx_mme_t6_64k[slot].get();
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else if ((use_pf_stream_idx_ && clen > int(c1_strm_cap)) || kv_.stream_idx_mirror || use_route1c_) {
                        const bool did_topk = run_t6_stream_idx(dc.verify_pre_idx_a[ii].get(), l, kv_owner, ratio, clen, ik_base, max_cmp_l, pre_arr, np);
                        push_idx_tail(pre_arr, np, ii, l, did_topk);
                        used_mme_m |= 3u; used_tail_m |= 1u;
                    } else if (clen <= 4096) {
                        pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                        pre_arr[np++] = dc.idx_mme_t6_4096[ii].get();
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else if (clen <= 4096 + 512) {
                        if (l <= 20) { patch_t6_tail(slot, ik_base, ratio, 4096u); used_tail_m |= (1u << slot); }
                        pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                        pre_arr[np++] = dc.idx_mme_t6_4096[ii].get();
                        pre_arr[np++] = dc.idx_tail_t6[slot].get();
                        push_idx_tail(pre_arr, np, ii, l, false);
                    } else {
                        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                        uint32_t rem = uint32_t(clen) - mme_end;
                        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                        if (mme_end <= 131072u) {
                            if (l <= 20) {
                                patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, false, kv_owner, 0, l);
                                used_mme_m |= (1u << slot);
                                if (rem > 0u) { patch_t6_tail(slot, ik_base, ratio, mme_end); used_tail_m |= (1u << slot); }
                            }
                            pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                            pre_arr[np++] = dc.idx_mme_t6_64k[slot].get();
                            if (rem > 0u) pre_arr[np++] = dc.idx_tail_t6[slot].get();
                            push_idx_tail(pre_arr, np, ii, l, false);
                        } else {
                            bool first_pair = true;
                            for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                                patch_t6_128k(0, ik_base, ratio, bk, nt0, max_cmp_l, false, kv_owner, 0, l);
                                const bool has1 = (bk + 131072u < mme_end);
                                if (has1) {
                                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                                    patch_t6_128k(1, ik_base, ratio, bk + 131072u, nt1, max_cmp_l, false, kv_owner, 0, l);
                                }
                                const bool is_last = (bk + 262144u >= mme_end);
                                if (is_last) {
                                    np = 0;
                                    if (first_pair) pre_arr[np++] = dc.verify_pre_idx_a[ii].get();
                                    pre_arr[np++] = dc.idx_mme_t6_64k[0].get();
                                    if (has1) pre_arr[np++] = dc.idx_mme_t6_64k[1].get();
                                    if (rem > 0u) { patch_t6_tail(0, ik_base, ratio, mme_end); pre_arr[np++] = dc.idx_tail_t6[0].get(); }
                                    push_idx_tail(pre_arr, np, ii, l, false);
                                } else {
                                    DirectPlan* p_arr[4];
                                    int pna = 0;
                                    if (first_pair) p_arr[pna++] = dc.verify_pre_idx_a[ii].get();
                                    p_arr[pna++] = dc.idx_mme_t6_64k[0].get();
                                    if (has1) p_arr[pna++] = dc.idx_mme_t6_64k[1].get();
                                    rt_.run_chain(std::span<DirectPlan* const>(p_arr, size_t(pna)));
                                    used_mme_m = 0u; used_tail_m = 0u;
                                }
                                first_pair = false;
                            }
                            used_mme_m |= 3u;
                            if (rem > 0u) used_tail_m |= 1u;
                        }
                    }
                } else {
                    pre_arr[np++] = pl_pre(l);
                }

                const uint32_t rcnt_stride_c1 = use_tp_moe() ? 384u : 128u;
                rt_.submit_chain_route_rx_gather_sh(std::span<DirectPlan* const>(pre_arr, size_t(np)),
                                                   sc_.moe_route_cnt, rcnt_stride_c1 * 24u * 4u,
                                                   *dc.moe_gather, *dc.verify_shared_up_g[l]);
                rt_.wait_host_credits(1);
                host_kv_.mark_fence63_drained();

                const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                for (int e = 0; e < e_loc; ++e) raw_cnt[e] = 0;
                for (int p = 0; p < 24; ++p) {
                    const int32_t* row = rcnt + p * int(rcnt_stride_c1);
                    for (int e = 0; e < e_loc; ++e) raw_cnt[e] += row[e];
                }
                if (kv_trace_.enabled()) {
                    kv_trace_.record_moe_counts(l, raw_cnt, e_loc, kVerifyK, /*is_decode=*/true);
                }

                const bool layer_wht64 = layer_uses_wht64(l);
                const bool layer_w2_hilo = layer_uses_w2_hilo(l, /*is_prefill=*/false);
                const uint32_t m_cap_w2_l = layer_w2_hilo ? 16u : 8u;
                const uint64_t a_stride_l  = uint64_t(m_cap_w2_l) * uint64_t(kInterDim);
                const uint64_t y2_stride_l = uint64_t(m_cap_w2_l) * uint64_t(kDim) * 2ull;

                uint64_t seq = 0;
                if (fp8_w13_addr_[l] != 0) {
                    const MmeTemplate& tm13_p = use_moe_fp8_143_ ? mme_moe13_f8_t8_ : mme_moe13_fp8_t8_;
                    const MmeTemplate& tm2_p  = use_moe_fp8_143_ ? mme_moe2_f8_t8_  : mme_moe2_fp8_t8_;
                    j13.clear(); j2.clear();
                    for (int e = 0; e < e_loc; ++e) {
                        if (raw_cnt[e] <= 0) continue;
                        j13.push_back({&tm13_p, sc_.moe_x_exp + uint64_t(e) * x_stride,
                                       fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                       sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0});
                        if (!layer_w2_hilo || raw_cnt[e] <= 4) {
                            j2.push_back({&tm2_p, sc_.moe_act_exp + uint64_t(e) * a_stride_l,
                                          fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                          sc_.moe_y_w2 + uint64_t(e) * y2_stride_l, 0});
                        }
                    }
                    if (layer_w2_hilo) {
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnt[e] <= 4) continue;
                            j2.push_back({&mme_moe2_f8_t16_, sc_.moe_act_exp + uint64_t(e) * a_stride_l,
                                          fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                          sc_.moe_y_w2 + uint64_t(e) * y2_stride_l, 0});
                        }
                    }
                    if (j13.empty()) {
                        j13.push_back({&tm13_p, sc_.moe_x_exp, fp8_w13_addr_[l], sc_.moe_y_w13, 0});
                        j2.push_back({&tm2_p, sc_.moe_act_exp, fp8_w2_addr_[l], sc_.moe_y_w2, 0});
                    }
                    dc.dyn_moe_set->reset();
                    const uint32_t c13 = dc.dyn_moe_set->set_stage(0u, j13, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = dc.dyn_moe_set->set_stage(1u, j2,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                    DirectPlan* ep = (layer_wht64 && dc.dyn_moe_exec_wht64) ? dc.dyn_moe_exec_wht64.get() : dc.dyn_moe_exec.get();
                    ep->set_dyn_wait(0, c13);
                    ep->set_dyn_wait(1, c2);
                    const uint32_t join_credits = join_credits_for(l);
                    if (use_moe_fp8_143_) {
                        const int32_t eb = l * e_loc;
                        seq = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            dc.dyn_moe_set.get(), &eb, sc_.moe_meta + 256ull * 4ull, 4u,
                            join_credits, std::span<DirectPlan* const>(&ep, 1),
                            /*also_fence63=*/true, /*also_host=*/false);
                    } else {
                        seq = rt_.submit_dyn_upload_join_gather_signal_hcl(dc.dyn_moe_set.get(), join_credits,
                                                                            *ep, /*also_fence63=*/true, /*also_host=*/false);
                    }
                } else {
                    int n_act = 0;
                    for (int e = 0; e < e_loc; ++e) {
                        if (raw_cnt[e] > 0) active_e[n_act++] = e;
                    }
                    const int l_off = (l - hbm_fp8_layers_) * e_loc;
                    for (int i = 0; i < n_act; ++i) {
                        meta_host[i] = l_off + active_e[i];
                        meta_host[128 + i] = active_e[i];
                    }
                    for (int i = n_act; i < 128; ++i) {
                        meta_host[i] = -1;
                        meta_host[128 + i] = -1;
                    }
                    meta_host[256] = l * e_loc;
                    dc.sram_dyn_set->reset();
                    const auto& tm13_c1 = use_moe_fp8_143_ ? mme_moe13_f8_t8_ : mme_moe13_fp8_t8_;
                    const auto& tm2_c1  = use_moe_fp8_143_ ? mme_moe2_f8_t8_  : mme_moe2_fp8_t8_;
                    const bool use_wht_sram_l = layer_wht64 && (dc.sram_reduce_wht64 != nullptr);
                    const uint32_t w2_deq_wait = use_wht_sram_l ? 48u : 24u;
                    DirectPlan* sram_red_l = use_wht_sram_l ? dc.sram_reduce_wht64.get() : dc.sram_reduce.get();
                    const uint32_t join_credits = join_credits_for(l);
                    if (n_act == 0) {
                        seq = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            nullptr, nullptr, 0, 0u, join_credits,
                            std::span<DirectPlan* const>(&sram_red_l, 1), /*also_fence63=*/true, /*also_host=*/false);
                    } else {
                        constexpr uint32_t kChunkC1 = 24u;
                        constexpr uint32_t kPairsC1 = kChunkC1 / 2u;
                        const int n_chunks = (n_act + int(kChunkC1) - 1) / int(kChunkC1);
                        DirectPlan* chain[5];
                        int n_plans = 0;
                        for (int c = 0; c < n_chunks; ++c) {
                            const uint32_t base = uint32_t(c) * kChunkC1;
                            const uint32_t n_c = uint32_t(std::min<int>(int(kChunkC1), n_act - int(base)));
                            auto& p13 = *(use_wht_sram_l ? dc.sram_w13_wht64[c] : dc.sram_w13[c]);
                            auto& p2  = *(use_wht_sram_l ? dc.sram_w2_wht64[c]  : dc.sram_w2[c]);
                            p13.set_opt_mask((n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull));
                            uint32_t tail13_sigs = 0;
                            for (uint32_t k = 0; k < n_c; ++k) {
                                const uint32_t e = uint32_t(active_e[base + k]);
                                const uint32_t buf = k & 1u;
                                const bool is_tail = (k + 2u >= n_c);
                                const DirectMmeJob jm13{&tm13_c1, sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                        s_w13[buf], sc_.moe_y_w13 + uint64_t(k) * y13_stride, 0};
                                const uint32_t sob13 = is_tail ? (rt_.sob_base() + 94u) : (rt_.sob_base() + 48u + k);
                                const uint32_t sig13 = dc.sram_dyn_set->set_stage(base + k, std::span<const DirectMmeJob>(&jm13, 1),
                                                                                  /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13);
                                if (is_tail) tail13_sigs += sig13;
                                else         p13.set_dyn_wait(int(k), sig13);
                            }
                            p13.set_dyn_wait(46, tail13_sigs);
                            const uint32_t n_pairs = (n_c + 1u) / 2u;
                            p2.set_opt_mask((1ull << n_pairs) - 1ull);
                            uint32_t tail2_sigs = 0;
                            for (uint32_t p = 0; p < n_pairs; ++p) {
                                const uint32_t k0 = p * 2u;
                                const uint32_t e0 = uint32_t(active_e[base + k0]);
                                const uint32_t buf = p & 1u;
                                const uint64_t sb_pair = s_w2_pair[buf];
                                DirectMmeJob jobs2[2];
                                size_t nj = 1;
                                const MmeTemplate* tm2_0 = (layer_w2_hilo && raw_cnt[e0] > 4) ? &mme_moe2_f8_t16_ : &tm2_c1;
                                jobs2[0] = {tm2_0, sc_.moe_act_exp + uint64_t(e0) * a_stride_l,
                                            sb_pair, sc_.moe_y_w2 + uint64_t(e0) * y2_stride_l, 0};
                                if (k0 + 1u < n_c) {
                                    const uint32_t e1 = uint32_t(active_e[base + k0 + 1u]);
                                    const MmeTemplate* tm2_1 = (layer_w2_hilo && raw_cnt[e1] > 4) ? &mme_moe2_f8_t16_ : &tm2_c1;
                                    jobs2[1] = {tm2_1, sc_.moe_act_exp + uint64_t(e1) * a_stride_l,
                                                sb_pair + kW2Bytes, sc_.moe_y_w2 + uint64_t(e1) * y2_stride_l, 0};
                                    nj = 2;
                                }
                                const bool is_tail = (p + 2u >= n_pairs);
                                const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 24u + p);
                                const uint32_t sig2 = dc.sram_dyn_set->set_stage(uint32_t(e_loc) + uint32_t(c) * kPairsC1 + p,
                                                                                 std::span<const DirectMmeJob>(jobs2, nj),
                                                                                 /*has_wait=*/true, w2_deq_wait, buf ? 2u : 3u, sob2);
                                if (is_tail) tail2_sigs += sig2;
                                else         p2.set_dyn_wait(int(p), sig2);
                            }
                            p2.set_dyn_host_credits(tail2_sigs);
                            chain[n_plans++] = &p13;
                            chain[n_plans++] = &p2;
                        }
                        chain[n_plans++] = sram_red_l;
                        seq = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            dc.sram_dyn_set.get(), meta_host, sc_.moe_meta, uint32_t(sizeof(meta_host)),
                            join_credits, std::span<DirectPlan* const>(chain, size_t(n_plans)),
                            /*also_fence63=*/true, /*also_host=*/false);
                    }
                }

                uint32_t nm = 0u, nt = 0u;
                if (l + 1 < l1) layer_idx_patch_masks(l + 1, nm, nt);
                const bool next_conflicts = ((used_mme_m & nm) != 0u) || ((used_tail_m & nt) != 0u);
                const bool next_hk_cb3 = need_hk_cb3_host && (cb == 3) && (l + 1 < l1) &&
                                         (index_source_ordinal(l + 1) >= 0);
                const bool is_chunk_end = (drain_chunk && (l + 1 == l1)) || next_conflicts || next_hk_cb3 || hk_short;

                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (c1_ag) {
                    const size_t ag2_rows = (is_dp2_tp4() && dc.use_c1_zb_mme && c1_use_ep8_ag()) ? size_t(2 * kVerifyK) : size_t(kVerifyK);
                    comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, ag2_rows * kDim, hcclBfloat16);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kVerifyK) * kDim,
                                      use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16, hcclSum);
                }
                const auto ev = comm_->record_long_so();
                rt_.submit_overlap_then_join_hcl(*dc.verify_shared_dn[l], uint32_t(ev.long_so_index), ev.target_value,
                                                 *dc.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                if (is_chunk_end) {
                    rt_.wait_host_credits(1);
                    host_kv_.mark_fence63_drained();
                    used_mme_m = 0u; used_tail_m = 0u;
                    if (hk_short) ingest_c1_short_rows(kv_src_l, ratio_l, kVerifyK);
                }
            }
        } else if (use_t2) {
            const bool drain_chunk = (ci > 0);
            uint32_t used_mme_m = 0u, used_tail_m = 0u;
            for (int l = l0; l < l1; ++l) {
                auto& dl = dc.verify_layers[l];
                const int ii_raw = (!g1 && cb == 3) ? index_source_ordinal(l) : -1;
                const int ii = use_t6_mme ? ii_raw : -1;
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                const bool hk_cb3 = need_hk_cb3_host && (cb == 3) && (ii_raw >= 0);
                const bool hk_short = !g1 && host_kv_.enabled() && !defer_c1_ingest && (cb < 3) && (kv_src_l >= 0);

                uint64_t seq = 0;
                if (g1) {
                    seq = rt_.submit_plan_signal_hcl(*dc.verify_pre_g1[l], /*also_fence63=*/true, /*also_host=*/false);
                } else if (hk_cb3) {
                    run_hk_cb3_stage(l, ii_raw);
                    seq = rt_.submit_plan_signal_hcl(*dc.verify_pre_idx_b[ii_raw], /*also_fence63=*/true, /*also_host=*/false);
                } else if (ii >= 0) {
                    const int ratio = Dsv41KvCache::compress_ratio(l);
                    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                    const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                    const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                    const int clen = idx_clen(ratio);
                    const int slot = (l > 20) ? 1 : (ii & 1);
                    if (clen <= kIdxTopK) {
                        DirectPlan* arr[4];
                        int na = 0;
                        arr[na++] = dc.verify_pre_idx_a[ii].get();
                        push_idx_tail(arr, na, ii, l, false);
                        seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                    } else if (l > 20 && clen > 16384) {
                        DirectPlan* arr[5];
                        int na = 0;
                        arr[na++] = dc.verify_pre_idx_a[ii].get();
                        arr[na++] = dc.idx_mme_t6_pruned.get();
                        push_idx_tail(arr, na, ii, l, false);
                        seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                    } else if ((use_pf_stream_idx_ && clen > int(c1_strm_cap)) || kv_.stream_idx_mirror || use_route1c_) {
                        DirectPlan* arr[10];
                        int na = 0;
                        const bool did_topk = run_t6_stream_idx(dc.verify_pre_idx_a[ii].get(), l, kv_owner, ratio, clen, ik_base, max_cmp_l, arr, na);
                        push_idx_tail(arr, na, ii, l, did_topk);
                        seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                        used_mme_m |= 3u; used_tail_m |= 1u;
                    } else if (clen <= 4096) {
                        DirectPlan* arr[5];
                        int na = 0;
                        arr[na++] = dc.verify_pre_idx_a[ii].get();
                        arr[na++] = dc.idx_mme_t6_4096[ii].get();
                        push_idx_tail(arr, na, ii, l, false);
                        seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                    } else if (clen <= 4096 + 512) {
                        if (l <= 20) { patch_t6_tail(slot, ik_base, ratio, 4096u); used_tail_m |= (1u << slot); }
                        DirectPlan* arr[6];
                        int na = 0;
                        arr[na++] = dc.verify_pre_idx_a[ii].get();
                        arr[na++] = dc.idx_mme_t6_4096[ii].get();
                        arr[na++] = dc.idx_tail_t6[slot].get();
                        push_idx_tail(arr, na, ii, l, false);
                        seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                    } else {
                        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                        uint32_t rem = uint32_t(clen) - mme_end;
                        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                        if (mme_end <= 131072u) {
                            if (l <= 20) {
                                patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, false, kv_owner, 0, l);
                                used_mme_m |= (1u << slot);
                                if (rem > 0u) { patch_t6_tail(slot, ik_base, ratio, mme_end); used_tail_m |= (1u << slot); }
                            }
                            DirectPlan* arr[6];
                            int na = 0;
                            arr[na++] = dc.verify_pre_idx_a[ii].get();
                            arr[na++] = dc.idx_mme_t6_64k[slot].get();
                            if (rem > 0u) arr[na++] = dc.idx_tail_t6[slot].get();
                            push_idx_tail(arr, na, ii, l, false);
                            seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                        } else {
                            bool first_pair = true;
                            for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                                patch_t6_128k(0, ik_base, ratio, bk, nt0, max_cmp_l, false, kv_owner, 0, l);
                                const bool has1 = (bk + 131072u < mme_end);
                                if (has1) {
                                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                                    patch_t6_128k(1, ik_base, ratio, bk + 131072u, nt1, max_cmp_l, false, kv_owner, 0, l);
                                }
                                const bool is_last = (bk + 262144u >= mme_end);
                                DirectPlan* arr[7];
                                int na = 0;
                                if (first_pair) arr[na++] = dc.verify_pre_idx_a[ii].get();
                                arr[na++] = dc.idx_mme_t6_64k[0].get();
                                if (has1) arr[na++] = dc.idx_mme_t6_64k[1].get();
                                if (is_last) {
                                    if (rem > 0u) { patch_t6_tail(0, ik_base, ratio, mme_end); arr[na++] = dc.idx_tail_t6[0].get(); }
                                    push_idx_tail(arr, na, ii, l, false);
                                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                                } else {
                                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                                    used_mme_m = 0u; used_tail_m = 0u;
                                }
                                first_pair = false;
                            }
                            used_mme_m |= 3u;
                            if (rem > 0u) used_tail_m |= 1u;
                        }
                    }
                } else {
                    seq = rt_.submit_plan_signal_hcl(*pl_pre(l), /*also_fence63=*/true, /*also_host=*/false);
                }

                uint32_t nm = 0u, nt = 0u;
                if (l + 1 < l1) layer_idx_patch_masks(l + 1, nm, nt);
                const bool next_conflicts = ((used_mme_m & nm) != 0u) || ((used_tail_m & nt) != 0u);
                const bool next_hk_cb3 = need_hk_cb3_host && (cb == 3) && (l + 1 < l1) &&
                                         (index_source_ordinal(l + 1) >= 0);
                const bool is_chunk_end = (drain_chunk && (l + 1 == l1)) || next_conflicts || next_hk_cb3 || hk_short;

                comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                if (use_tp4_dense_) {
                    if (c1_att_ag) {
                        comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kVerifyK) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kVerifyK) * kDim, hcclBfloat16, hcclSum);
                    }
                    const auto ev_att = comm_->record_long_so();
                    DirectPlan* ffn_arr[2] = {dc.verify_post_attn[l].get(), dl.shared.get()};
                    const size_t nf_c1 = (dl.shared && !g1) ? 2u : 1u;
                    uint64_t seq_ffn = 0;
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        std::span<DirectPlan* const>(ffn_arr, nf_c1),
                                                        /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    if (c1_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kVerifyK) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kVerifyK) * kDim, hcclBfloat16, hcclSum);
                    }
                    const auto ev_ffn = comm_->record_long_so();
                    if (DirectPlan* hcp = dc.verify_hc_ffn_for(l)) {
                        if (!dc.verify_hc_ffn[l]) {
                            const auto& la = laddr_[l];
                            hcp->patch_addr(0, la.hc_ffn_fn);
                            hcp->patch_addr(1, la.hc_ffn_scale);
                            hcp->patch_addr(2, la.hc_ffn_base);
                            rt_.flush_patches_fence63(std::span<DirectPlan* const>(&hcp, 1));
                        }
                        rt_.submit_overlap_then_join_hcl(*hcp, uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                         *dc.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                    } else {
                        rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                  *dc.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                    }
                } else {
                    if (c1_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kVerifyK) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kVerifyK) * kDim,
                                          use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16, hcclSum);
                    }
                    const auto ev = comm_->record_long_so();
                    rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev.long_so_index), ev.target_value,
                                                     *dc.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                }
                if (is_chunk_end) {
                    rt_.wait_host_credits(1);
                    host_kv_.mark_fence63_drained();
                    used_mme_m = 0u; used_tail_m = 0u;
                    if (hk_short) ingest_c1_short_rows(kv_src_l, ratio_l, kVerifyK);
                }
            }
        } else {
            for (int l = l0; l < l1; ++l) {
                auto& dl = dc.verify_layers[l];
                const int ii_raw = (!g1 && cb == 3) ? index_source_ordinal(l) : -1;
                const int ii = use_t6_mme ? ii_raw : -1;
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                if (g1) {
                    pl_pre_g1(l)->run();
                } else if (need_hk_cb3_host && cb == 3 && ii_raw >= 0) {
                    run_hk_cb3_stage(l, ii_raw);
                    pl_idx_b(ii_raw)->run();
                    host_kv_.mark_fence63_drained();
                } else if (ii >= 0) {
                    if (fast_4k_mme) {
                        pl_idx_a(ii)->run();
                        pl_idx_4096(ii)->run();
                        run_idx_tail(ii);
                    } else {
                        const int ratio = Dsv41KvCache::compress_ratio(l);
                        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                        const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                        const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                        const int clen = idx_clen(ratio);
                        if (l > 20 && clen > 16384) {
                            pl_idx_a(ii)->run();
                            pl_idx_pruned()->run();
                            run_idx_tail(ii);
                        } else if (clen > kIdxTopK && ((use_pf_stream_idx_ && clen > int(c1_strm_cap)) || kv_.stream_idx_mirror || use_route1c_)) {
                            DirectPlan* arr[10];
                            int na = 0;
                            const bool did_topk = run_t6_stream_idx(pl_idx_a(ii), l, kv_owner, ratio, clen, ik_base, max_cmp_l, arr, na);
                            push_idx_tail(arr, na, ii, l, did_topk);
                            rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                        } else {
                            pl_idx_a(ii)->run();
                            if (clen > kIdxTopK) {
                                uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                                uint32_t rem = uint32_t(clen) - mme_end;
                                if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                                for (uint32_t bk = 0u; bk < mme_end; bk += 131072u) {
                                    patch_t6_128k(0, ik_base, ratio, bk, std::min<uint32_t>(16u, (mme_end - bk) / 8192u), max_cmp_l, false, kv_owner, 0, l);
                                    pl_idx_64k(0)->run();
                                }
                                if (rem > 0u) {
                                    patch_t6_tail(0, ik_base, ratio, mme_end);
                                    pl_idx_tail(0)->run();
                                }
                            }
                            run_idx_tail(ii);
                        }
                    }
                } else {
                    pl_pre(l)->run();
                    if (host_kv_.enabled() && !defer_c1_ingest && cb < 3 && kv_src_l >= 0) {
                        ingest_c1_short_rows(kv_src_l, ratio_l, kVerifyK);
                    }
                }
                if (use_tp4_dense_) {
                    if (cfg_.world_size > 1 && comm_) {
                        if (c1_att_ag) {
                            comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kVerifyK) * kDim, hcclBfloat16);
                        } else {
                            comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kVerifyK) * kDim, hcclBfloat16, hcclSum);
                        }
                        comm_->synchronize();
                    }
                    dc.verify_post_attn[l]->run();
                    if (dl.shared && !g1) dl.shared->run();
                    if (DirectPlan* hcp = dc.verify_hc_ffn_for(l)) {
                        if (!dc.verify_hc_ffn[l]) {
                            const auto& la = laddr_[l];
                            hcp->patch_addr(0, la.hc_ffn_fn);
                            hcp->patch_addr(1, la.hc_ffn_scale);
                            hcp->patch_addr(2, la.hc_ffn_base);
                        }
                        hcp->run();
                    }
                    if (cfg_.world_size > 1 && comm_) {
                        if (c1_ag) {
                            comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kVerifyK) * kDim, hcclBfloat16);
                        } else {
                            comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kVerifyK) * kDim, hcclBfloat16, hcclSum);
                        }
                        comm_->synchronize();
                    }
                } else if (cfg_.world_size > 1 && comm_) {
                    if (c1_ag) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kVerifyK) * kDim, hcclBfloat16);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kVerifyK) * kDim,
                                          use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16, hcclSum);
                    }
                    dl.shared->run();
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                }
                dc.verify_post_moe_for(l)->run();
            }
        }
    }
    }

    if (use_tp4_dense_ && tpc) {
        tp4_sparse_rows_ = 0;
        const bool fast_sparse_ag = gather_sparse_topk && use_two_stage_lmhead_ &&
                                    fp8_head_addr_ != 0 && lmhead_k_part_ > 0 && lmhead_k_part_ <= 63;
        if (fast_sparse_ag) {
            const size_t n_elems = size_t(kVerifyK) * 24u * 64u;
            if (use_t2 && use_t2_tp) {
                const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*dc.verify_head, /*also_fence63=*/true, /*also_host=*/false);
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
            } else {
                dc.verify_head->run();
            }
            tpc->all_gather(sc_.argmax_val, sc_.tp4_ag_val, n_elems, hcclFloat32);
            tpc->all_gather(sc_.argmax_idx, sc_.tp4_ag_idx, n_elems, hcclInt32);
            tpc->synchronize();
            tp4_sparse_rows_ = kVerifyK;
            Dsv41VerifyResult res;
            res.target_tokens.assign(kVerifyK, 0);
            res.verify_ms = now_ms() - t0;
            return res;
        }
        if (use_t2 && use_t2_tp) {
            const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*dc.verify_head, /*also_fence63=*/true, /*also_host=*/false);
            tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(kVerifyK) * 64u, hcclFloat32);
            const auto ev_vh = tpc->record_long_so();
            rt_.submit_plan_after_hcl(uint32_t(ev_vh.long_so_index), ev_vh.target_value,
                                      *dc.verify_argmax_reduce, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
            rt_.wait_host_credits(1);
        } else {
            dc.verify_head->run();
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(kVerifyK) * 64u, hcclFloat32);
            tpc->synchronize();
            dc.verify_argmax_reduce->run();
        }
        Dsv41VerifyResult res;
        res.target_tokens.resize(kVerifyK);
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.target_tokens.data(), uint32_t(kVerifyK * 4));
        resolve_bounded_lmhead_fallbacks(kVerifyK, res.target_tokens);
        if (gather_sparse_topk) gather_tp4_verify_topk(kVerifyK);
        res.verify_ms = now_ms() - t0;
        return res;
    }

    dc.verify_head->run();

    float mv[kVerifyK * 24 * 64];
    int32_t mi[kVerifyK * 24 * 64];
    DirectRuntime::PdmaD2H d2hs[2] = {
        {sc_.argmax_val, mv, sizeof(mv)},
        {sc_.argmax_idx, mi, sizeof(mi)},
    };
    rt_.pdma_d2h_scatter_sync(d2hs);

    Dsv41VerifyResult res;
    res.target_tokens.resize(kVerifyK);
    for (int k = 0; k < kVerifyK; ++k) {
        float best_v = -1.0e30f;
        int32_t best_i = 0;
        const size_t base = size_t(k) * 24 * 64;
        for (int p = 0; p < 24; ++p) {
            const float v = mv[base + size_t(p) * 64];
            const int32_t idx = mi[base + size_t(p) * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        res.target_tokens[size_t(k)] = best_i;
    }
    res.verify_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::dspark_commit_c1(int start_pos, int committed) {
    prepare_dspark_c1();
    if (use_c6_journal_) c6_journal_.commit(committed, kVerifyK);
    if (dfly2_enabled_ && committed > 0) {
        dfly_last_tok_[0] = dfly_verify_toks_[committed - 1];
    }
    const int32_t npos = start_pos + committed;
    if (is_dp2_tp4() && dp_rank_ == 1) {
        if (int(c1_g1_hist_.size()) > npos) c1_g1_hist_.resize(size_t(npos));
        return;
    }
    const int32_t comm = committed;
    int32_t cpos[kVerifyK];
    for (int k = 0; k < kVerifyK; ++k) cpos[k] = (k < committed) ? (start_pos + k) : -1;
    if (int(comp_hist_[0].size()) > npos) comp_hist_[0].resize(size_t(npos));
    if (committed > 0) set_slot_kv_seq_len(0, npos);

    // Phase 4B W1.2 (#2B): Drain any prior async solo D2H credits before issuing new host_sob traffic.
    if (c1_deferred_d2h_credits_ > 0u) {
        rt_.wait_host_credits(c1_deferred_d2h_credits_);
        c1_deferred_d2h_credits_ = 0u;
    }

    // Phase 4A W2 B.5 + Phase 4B W1.2 (#2B): Coalesced async SoloRegion -> Host ingest (s=0..3 in 1 PDMA scatter).
    const bool prof_c1_cm = (cfg_.rank == 0) && (env_int_or("G2M_SRAM_PROFILE", 0) != 0);
    double cm_ing_us = 0.0;
    const bool can_async_c1 = use_c1_chain_commit_ && rt_.chain_enabled();
    if (c1_deferred_ingest_pending_) {
        c1_deferred_ingest_pending_ = false;
        if (host_kv_.enabled() && committed > 0) {
            const double ti0 = prof_c1_cm ? now_ms() : 0.0;
            const uint32_t d2h_c = host_kv_.submit_ingest_solo_async_all4(rt_, syn_st_, kv_, 0, start_pos, committed);
            if (can_async_c1) {
                c1_deferred_d2h_credits_ += d2h_c;
            } else if (d2h_c > 0u) {
                rt_.wait_host_credits(d2h_c);
            }
            if (prof_c1_cm) cm_ing_us = (now_ms() - ti0) * 1000.0;
        }
    } else if (host_kv_.enabled()) {
        // Post-9C L5: Truncate any rejected speculative rows ingested during per-layer verify.
        host_kv_.truncate_slot_valid_len(0, npos);
    }

    if (use_c1_chain_commit_ && rt_.chain_enabled()) {
        // Zero-bounce async commit: PDMA H2D -> commit_plan -> fence63 (0 host waits; overlaps with next draft!)
        const double tp0 = prof_c1_cm ? now_ms() : 0.0;
        DirectRuntime::PdmaH2D h2ds[3] = {
            {&npos, sc_.commit_next_pos_buf, 4u},
            {&comm, sc_.commit_cnt_buf, 4u},
            {cpos, sc_.commit_pos_buf, sizeof(cpos)},
        };
        rt_.submit_pdma_h2d_then_plan_fence63(h2ds, *dspark_c1_.commit_plan);
        c1_commit_pending_ = true;
        if (prof_c1_cm) {
            static int cm_pc = 0;
            if (++cm_pc % 4 == 0) {
                std::printf("  [C1_COMMIT_PROF pos=%d comm=%d] ingest_d2h=%.0f us plan=%.0f us\n",
                            start_pos, committed, cm_ing_us, (now_ms() - tp0) * 1000.0);
            }
        }
        return;
    }

    DirectRuntime::PdmaH2D h2ds[3] = {
        {&npos, sc_.next_pos_buf, 4u},
        {&comm, sc_.committed_buf, 4u},
        {cpos, sc_.pos_buf, sizeof(cpos)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);
    dspark_c1_.commit_plan->run();
}

void Dsv41Engine::dspark_commit_c1_tree(int start_pos, int committed, int branch) {
    if (branch == 0 || committed <= 1) {
        dspark_commit_c1(start_pos, committed);
        return;
    }
    prepare_dspark_c1();
    const int n_b = std::min(committed - 1, 2);
    if (use_c6_journal_) {
        for (int j = 0; j < n_b; ++j) c6_journal_.spec_toks[1 + j] = last_tree_b_toks_[j];
        c6_journal_.commit(committed, kVerifyK);
    }
    if (is_dp2_tp4() && dp_rank_ == 1) {
        engram_->push_tokens(c1_g1_hist_, start_pos + 1, last_tree_b_toks_, n_b);
        const int32_t npos = start_pos + committed;
        if (int(c1_g1_hist_.size()) > npos) c1_g1_hist_.resize(size_t(npos));
        return;
    }
    engram_->push_tokens(comp_hist_[0], start_pos + 1, last_tree_b_toks_, n_b);
    const int32_t npos = start_pos + committed;
    if (int(comp_hist_[0].size()) > npos) comp_hist_[0].resize(size_t(npos));
    if (committed > 0) set_slot_kv_seq_len(0, npos);

    // Branch B won (committed in {2, 3}):
    //   - Physical verify slots [0, 4, (5)] hold logical [p, p+1, (p+2)]!
    //   - c1_tree_fixup_b copies win_kv (40L), L2/8/14 r2 slot (p>>1)+2 -> (p>>1)+(p&1), and L20 r1 p+4.. -> p+1..
    //   - commit_plan runs comp_rollback with comm_rb = (committed==2 ? 5 : 6) -> saves t=4 (rB) or t=5 (b1),
    //     and writes MTP context KV for cpos = [p, -1, -1, -1, p+1, (committed==3 ? p+2 : -1)]!
    const int32_t comm_rb = (committed == 2) ? 5 : 6;
    int32_t cpos_ctrl[48] = {};
    cpos_ctrl[0] = start_pos;
    cpos_ctrl[1] = -1;
    cpos_ctrl[2] = -1;
    cpos_ctrl[3] = -1;
    cpos_ctrl[4] = start_pos + 1;
    cpos_ctrl[5] = (committed >= 3) ? (start_pos + 2) : -1;
    // [16..18]: win_kv & L20 r1 copy {src, dst, n_rows}
    cpos_ctrl[16] = start_pos + 4;
    cpos_ctrl[17] = start_pos + 1;
    cpos_ctrl[18] = n_b;
    // [32..34]: L2/L8/L14 r2 copy {src, dst, n_rows}
    cpos_ctrl[32] = (start_pos >> 1) + 2;
    cpos_ctrl[33] = (start_pos >> 1) + (start_pos & 1);
    cpos_ctrl[34] = (((start_pos & 1) == 0) || (committed >= 3)) ? 1 : 0;

    const bool use_c1_bufs = use_c1_chain_commit_;
    const uint64_t pos_a  = use_c1_bufs ? sc_.commit_pos_buf      : sc_.pos_buf;
    const uint64_t npos_a = use_c1_bufs ? sc_.commit_next_pos_buf : sc_.next_pos_buf;
    const uint64_t comm_a = use_c1_bufs ? sc_.commit_cnt_buf      : sc_.committed_buf;
    if (!use_c1_bufs) {
        patch_plan_pos_buf(dspark_c1_.c1_tree_fixup_b.get(), sc_.pos_buf);
        patch_plan_pos_buf(dspark_c1_.commit_plan.get(), sc_.pos_buf);
    }
    DirectRuntime::PdmaH2D h2ds[3] = {
        {&npos, npos_a, 4u},
        {&comm_rb, comm_a, 4u},
        {cpos_ctrl, pos_a, sizeof(cpos_ctrl)},
    };
    drain_c1_commit();
    rt_.pdma_h2d_scatter_sync(h2ds);
    const bool fixup_hbm_cmp = !host_kv_.enabled() || c1_deferred_ingest_pending_;
    dspark_c1_.c1_tree_fixup_b->set_opt_mask(fixup_hbm_cmp ? ~uint64_t(0) : 0ull);
    DirectPlan* ch[2] = {dspark_c1_.c1_tree_fixup_b.get(), dspark_c1_.commit_plan.get()};
    rt_.run_chain(ch);
    c1_commit_pending_ = false;
    // Phase 4A W2 B.5 + Phase 4B W1.2 (#2B): After c1_tree_fixup_b relocates winning Branch B rows into SoloRegion,
    // coalesce s=0..3 committed ingest into 1 async zero-copy PDMA D2H scatter (waited in next draft/drain).
    if (c1_deferred_ingest_pending_) {
        c1_deferred_ingest_pending_ = false;
        if (host_kv_.enabled() && committed > 0) {
            const uint32_t d2h_c = host_kv_.submit_ingest_solo_async_all4(rt_, syn_st_, kv_, 0, start_pos, committed);
            if (use_c1_chain_commit_ && rt_.chain_enabled()) {
                c1_deferred_d2h_credits_ += d2h_c;
            } else if (d2h_c > 0u) {
                rt_.wait_host_credits(d2h_c);
            }
        }
    } else if (host_kv_.enabled()) {
        int r1_srcs[2], r1_dsts[2];
        for (int j = 0; j < n_b; ++j) {
            r1_srcs[j] = start_pos + 4 + j;
            r1_dsts[j] = start_pos + 1 + j;
        }
        host_kv_.relocate_committed_rows(3, 0, r1_srcs, r1_dsts, n_b, npos);
        const int r2_s = cpos_ctrl[32];
        const int r2_d = cpos_ctrl[33];
        const int r2_n = cpos_ctrl[34];
        for (int s = 0; s < 3; ++s) {
            host_kv_.relocate_committed_rows(s, 0, &r2_s, &r2_d, r2_n, npos >> 1);
        }
    }
}

void Dsv41Engine::dspark_commit_c1_gen_tree(int start_pos, const SpecTreeTopology& tree_in,
                                            const int* path, int committed) {
    prepare_dspark_c1();
    SpecTreeTopology tree = tree_in;
    const int req_k = std::max(tree.n_nodes, tree.target_n);
    const int K = (req_k > 8 && c1_wide_supported(12)) ? 12
                : ((req_k > 6 && c1_wide_supported(8)) ? 8 : kVerifyK);
    if (K > kVerifyK) ensure_dspark_c1_wide(K);
    DsparkC1Plans::C1WideBucket* const wb = (K > kVerifyK) ? &dspark_c1_.c1_wide[(K == 8) ? 0 : 1] : nullptr;
    tree.build_derived(start_pos);
    committed = std::clamp(committed, 1, std::min(tree.n_nodes, 12));
    int32_t comm_toks[12] = {};
    for (int k = 0; k < committed; ++k) comm_toks[k] = tree.tok[path[k]];

    bool need_r1_fix = false;
    bool need_r2_fix = false;
    int32_t cpos_ctrl[48] = {};
    for (int t = 0; t < K; ++t) cpos_ctrl[t] = -1;
    cpos_ctrl[16] = -2;  // pair-list mode for win_kv & r1
    cpos_ctrl[32] = -2;  // pair-list mode for r2
    int n_r1 = 0;
    int n_r2 = 0;
    for (int k = 0; k < committed; ++k) {
        const int slot_k = path[k];
        cpos_ctrl[slot_k] = start_pos + k;
        if (slot_k != k) {
            need_r1_fix = true;
            cpos_ctrl[18 + n_r1 * 2 + 0] = start_pos + slot_k;
            cpos_ctrl[18 + n_r1 * 2 + 1] = start_pos + k;
            ++n_r1;
        }
        if (((start_pos + k) & 1) == 1) {
            const int src_r2 = (start_pos >> 1) + int(tree.r2_off[slot_k]);
            const int dst_r2 = (start_pos + k) >> 1;
            if (src_r2 != dst_r2) {
                need_r2_fix = true;
                cpos_ctrl[34 + n_r2 * 2 + 0] = src_r2;
                cpos_ctrl[34 + n_r2 * 2 + 1] = dst_r2;
                ++n_r2;
            }
        }
    }
    cpos_ctrl[17] = n_r1;
    cpos_ctrl[33] = n_r2;
    if (n_r1 > 6 || n_r2 > 6) {
        throw std::logic_error("dsv41: C1 gen tree commit exceeded kv_row_copy pair-list limit (n_r1=" +
                               std::to_string(n_r1) + ", n_r2=" + std::to_string(n_r2) + ", max=6)");
    }

    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    const int32_t npos = start_pos + committed;

    if (!need_r1_fix && !need_r2_fix && !wb) {
        // Prefix-linear winning path on K=6 (zero KV row copies needed -> zero-sync hardware-chained commit fast path!)
        if (g1) {
            engram_->push_tokens(c1_g1_hist_, start_pos, comm_toks, committed);
        } else {
            engram_->push_tokens(comp_hist_[0], start_pos, comm_toks, committed);
        }
        if (use_c6_journal_) {
            for (int k = 0; k < committed; ++k) c6_journal_.spec_toks[k] = comm_toks[k];
        }
        dspark_commit_c1(start_pos, committed);
        return;
    }

    if (use_c6_journal_) {
        for (int k = 0; k < committed; ++k) c6_journal_.spec_toks[k] = comm_toks[k];
        c6_journal_.commit(committed, K);
    }
    if (g1) {
        engram_->push_tokens(c1_g1_hist_, start_pos, comm_toks, committed);
        if (int(c1_g1_hist_.size()) > npos) c1_g1_hist_.resize(size_t(npos));
        return;
    }
    engram_->push_tokens(comp_hist_[0], start_pos, comm_toks, committed);
    if (int(comp_hist_[0].size()) > npos) comp_hist_[0].resize(size_t(npos));
    if (committed > 0) set_slot_kv_seq_len(0, npos);

    if (c1_deferred_d2h_credits_ > 0u) {
        rt_.wait_host_credits(c1_deferred_d2h_credits_);
        c1_deferred_d2h_credits_ = 0u;
    }
    const int32_t comm_rb = path[committed - 1] + 1;
    const bool use_c1_bufs = use_c1_chain_commit_;
    const uint64_t pos_a  = use_c1_bufs ? sc_.commit_pos_buf      : sc_.pos_buf;
    const uint64_t npos_a = use_c1_bufs ? sc_.commit_next_pos_buf : sc_.next_pos_buf;
    const uint64_t comm_a = use_c1_bufs ? sc_.commit_cnt_buf      : sc_.committed_buf;
    DirectPlan* const commit_pl = wb ? wb->commit_plan.get() : dspark_c1_.commit_plan.get();
    if (!use_c1_bufs) {
        patch_plan_pos_buf(dspark_c1_.c1_tree_fixup_b.get(), sc_.pos_buf);
        patch_plan_pos_buf(commit_pl, sc_.pos_buf);
    }
    if (!need_r1_fix && !need_r2_fix && use_c1_chain_commit_ && rt_.chain_enabled()) {
        DirectRuntime::PdmaH2D h2ds[3] = {
            {&npos, sc_.commit_next_pos_buf, 4u},
            {&comm_rb, sc_.commit_cnt_buf, 4u},
            {cpos_ctrl, sc_.commit_pos_buf, uint32_t(K * 4)},
        };
        rt_.submit_pdma_h2d_then_plan_fence63(h2ds, *commit_pl);
        c1_commit_pending_ = true;
    } else {
        DirectRuntime::PdmaH2D h2ds[3] = {
            {&npos, npos_a, 4u},
            {&comm_rb, comm_a, 4u},
            {cpos_ctrl, pos_a, sizeof(cpos_ctrl)},
        };
        drain_c1_commit();
        rt_.pdma_h2d_scatter_sync(h2ds);
        if (need_r1_fix || need_r2_fix) {
            const bool fixup_hbm_cmp = !host_kv_.enabled() || c1_deferred_ingest_pending_;
            dspark_c1_.c1_tree_fixup_b->set_opt_mask(fixup_hbm_cmp ? ~uint64_t(0) : 0ull);
            DirectPlan* ch[2] = {dspark_c1_.c1_tree_fixup_b.get(), commit_pl};
            rt_.run_chain(ch);
        } else {
            commit_pl->run();
        }
        c1_commit_pending_ = false;
    }
    if (c1_deferred_ingest_pending_) {
        c1_deferred_ingest_pending_ = false;
        if (host_kv_.enabled() && committed > 0) {
            const uint32_t d2h_c = host_kv_.submit_ingest_solo_async_all4(rt_, syn_st_, kv_, 0, start_pos, committed);
            if (use_c1_chain_commit_ && rt_.chain_enabled()) {
                c1_deferred_d2h_credits_ += d2h_c;
            } else if (d2h_c > 0u) {
                rt_.wait_host_credits(d2h_c);
            }
        }
    } else if (host_kv_.enabled()) {
        // Post-9C L5: Relocate winning tree rows in Host RAM (<1 us, 0 PCIe) + invalidate modified/stale HBM cache!
        int r1_srcs[12], r1_dsts[12];
        for (int i = 0; i < n_r1; ++i) {
            r1_srcs[i] = cpos_ctrl[18 + i * 2 + 0];
            r1_dsts[i] = cpos_ctrl[18 + i * 2 + 1];
        }
        host_kv_.relocate_committed_rows(3, 0, r1_srcs, r1_dsts, n_r1, npos);
        int r2_srcs[12], r2_dsts[12];
        for (int i = 0; i < n_r2; ++i) {
            r2_srcs[i] = cpos_ctrl[34 + i * 2 + 0];
            r2_dsts[i] = cpos_ctrl[34 + i * 2 + 1];
        }
        for (int s = 0; s < 3; ++s) {
            host_kv_.relocate_committed_rows(s, 0, r2_srcs, r2_dsts, n_r2, npos >> 1);
        }
    }
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_c1_t12(const int32_t toks12[12], int start_pos, bool gather_sparse_topk) {
    const int32_t sp[2] = {start_pos, start_pos + 6};
    return dspark_verify_batch_impl(toks12, sp, /*B_local=*/2, nullptr, nullptr,
                                    /*single_slot_t12=*/true, gather_sparse_topk);
}

void Dsv41Engine::dspark_commit_c1_t12(int start_pos, int committed) {
    prepare_dspark_c1_t12();
    if (c1_deferred_d2h_credits_ > 0u) {
        rt_.wait_host_credits(c1_deferred_d2h_credits_);
        c1_deferred_d2h_credits_ = 0u;
    }
    if (use_c6_journal_) c6_journal_.commit(committed, 12);
    const int32_t npos = start_pos + committed;
    const int32_t comm = committed;
    int32_t cpos[12];
    for (int k = 0; k < 12; ++k) cpos[k] = (k < committed) ? (start_pos + k) : -1;
    if (int(comp_hist_[0].size()) > npos) comp_hist_[0].resize(size_t(npos));
    if (committed > 0) set_slot_kv_seq_len(0, npos);
    if (host_kv_.enabled()) host_kv_.truncate_slot_valid_len(0, npos);

    if (use_c1_chain_commit_ && rt_.chain_enabled()) {
        DirectRuntime::PdmaH2D h2ds[3] = {
            {&npos, sc_.commit_next_pos_buf, 4u},
            {&comm, sc_.commit_cnt_buf, 4u},
            {cpos, sc_.commit_pos_buf, sizeof(cpos)},
        };
        rt_.submit_pdma_h2d_then_plan_fence63(h2ds, *dspark_c1_.commit_plan_t12);
        c1_commit_pending_ = true;
        return;
    }

    DirectRuntime::PdmaH2D h2ds[3] = {
        {&npos, sc_.next_pos_buf, 4u},
        {&comm, sc_.committed_buf, 4u},
        {cpos, sc_.pos_buf, sizeof(cpos)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);
    dspark_c1_.commit_plan_t12->run();
}

void Dsv41Engine::dump_c1_idx_state(int slot, int32_t out_cc[4], std::vector<int32_t>& out_cb, std::vector<int32_t>& out_ci) {
    out_cb.resize(2048);
    out_ci.resize(kIdxTopK);
    rt_.pdma_d2h_sync(sc_.cand_cnt + uint64_t(slot) * 64ull * 4ull, out_cc, 16u);
    rt_.pdma_d2h_sync(sc_.cand_blocks + uint64_t(slot) * 2048ull * 4ull, out_cb.data(), 2048u * 4u);
    rt_.pdma_d2h_sync(sc_.c_idxs + uint64_t(slot) * uint64_t(kIdxTopK) * 4ull, out_ci.data(), uint32_t(kIdxTopK) * 4u);
}

// =================================================================================================
// Runtime Execution: Multi-Stream DPxEP DSpark Draft / Verify / Commit (C8, C16, C32, C64!)
// =================================================================================================


}  // namespace g2m
