#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

Dsv41DraftResult Dsv41Engine::dspark_draft_batch(const int32_t* anchor_toks, const int32_t* next_positions, int B_local,
                                                 int slot_base, int max_steps_override,
                                                 const Dsv41BatchStochDraftConfig* stoch_cfg) {
    drain_c1_commit();
    if (use_draft_tp_moe_) {
        throw std::logic_error("dsv41: dspark_draft_batch requires EP MTP weights (incompatible with C1-only --draft-tp-moe 1)");
    }
    if (dfly2_enabled_) return dfly2_draft_batch(anchor_toks, next_positions, B_local);
    validate_dspark_draft_batch_bounds(B_local, slot_base, cfg_.max_slots, use_tp4_dense_);
    const bool use_batch_stoch = (stoch_cfg != nullptr && stoch_cfg->any_stochastic(B_local));
    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_t2_dp = (dp_comm_ && dp_comm_->tier() == 2 && dp_comm_->hw_chain_supported());
    const bool use_t2_all = use_t2 && (!is_dp2_tp4() || (use_t2_tp && use_t2_dp));
    constexpr int kDraftMicroBatchMax = 64;
    if (use_tp4_dense_) {
        const double t0 = now_ms();
        int B_plan = 0;
        int* cur_slot_base_ptr = nullptr;
        DirectPlan* p_draft_embed = nullptr;
        DpLayerPlans* p_draft_layers = nullptr;
        std::unique_ptr<DirectPlan>* p_draft_post_attn = nullptr;
        DirectPlan* p_draft_moe_gather = nullptr;
        DirectDynMmeSet* p_dyn_moe_set = nullptr;
        DirectPlan* p_draft_dyn_moe_exec = nullptr;
        DirectPlan* p_draft_dyn_moe_exec_pipe = nullptr;
        DirectPlan* p_draft_moe_gather_ovf = nullptr;
        DirectPlan* p_draft_moe_ovf_exp = nullptr;
        DirectPlan* p_draft_moe_ovf_red = nullptr;
        DirectPlan* p_draft_post_moe = nullptr;
        DirectPlan* p_draft_head_base = nullptr;
        std::unique_ptr<DirectPlan>* p_draft_markov = nullptr;
        std::unique_ptr<DirectPlan>* p_draft_markov_reduce = nullptr;
        bool use_dyn_moe = false;
        uint32_t sh13_credits = 0u;

        auto bind_dp_bucket = [&](DsparkDpBucket& bk_sel) {
            bk_sel.last_used_seq = ++dp_lru_clock_;
            B_plan = bk_sel.B_local;
            cur_slot_base_ptr = &bk_sel.cur_draft_slot_base;
            p_draft_embed = bk_sel.draft_embed.get();
            p_draft_layers = bk_sel.draft_layers;
            p_draft_post_attn = bk_sel.draft_post_attn;
            p_draft_moe_gather = bk_sel.draft_moe_gather.get();
            p_dyn_moe_set = bk_sel.dyn_moe_set.get();
            p_draft_dyn_moe_exec = bk_sel.draft_dyn_moe_exec.get();
            p_draft_dyn_moe_exec_pipe = bk_sel.draft_dyn_moe_exec_pipe.get();
            p_draft_moe_gather_ovf = bk_sel.draft_moe_gather_ovf.get();
            p_draft_moe_ovf_exp = bk_sel.draft_moe_ovf_exp.get();
            p_draft_moe_ovf_red = bk_sel.draft_moe_ovf_red.get();
            p_draft_post_moe = bk_sel.draft_post_moe.get();
            p_draft_head_base = bk_sel.draft_head_base.get();
            if (use_batch_stoch) {
                ensure_dspark_dp_stoch_draft(bk_sel);
                p_draft_markov = bk_sel.draft_markov_stoch;
                p_draft_markov_reduce = bk_sel.draft_markov_stoch_reduce;
            } else {
                p_draft_markov = bk_sel.draft_markov;
                p_draft_markov_reduce = bk_sel.draft_markov_reduce;
            }
            use_dyn_moe = bk_sel.draft_use_dyn_moe;
            sh13_credits = bk_sel.draft_sh13_credits;
        };

        const int eff_max_steps = (max_steps_override > 0)
                                      ? std::clamp(max_steps_override, 1, kBlockSize)
                                      : ((B_local > 16) ? (k_fold_for_batch(B_local) - 1) : kBlockSize);
        bool selected = false;
        if (!use_batch_stoch && !is_dp2_tp4() && B_local == 64 && !cp_hyst_.fb128_degraded_to_f2) {
            prepare_dspark_dp(64);
            auto& bk64 = dspark_dp_[dp_bucket_index(64)];
            if (!cp_hyst_.fb128_degraded_to_f2 && bk64.built && bk64.draft_embed) {
                bind_dp_bucket(bk64);
                selected = true;
            }
        } else if (!use_batch_stoch && !is_dp2_tp4() && B_local > 16 && B_local <= 48 && eff_max_steps <= 2 &&
                   prepare_dspark_draft_b32()) {
            auto& b32 = dspark_draft_b32_;
            b32.last_used_seq = ++dp_lru_clock_;
            B_plan = 32;
            cur_slot_base_ptr = &b32.cur_draft_slot_base;
            p_draft_embed = b32.draft_embed.get();
            p_draft_layers = b32.draft_layers;
            p_draft_post_attn = b32.draft_post_attn;
            p_draft_moe_gather = b32.draft_moe_gather.get();
            p_dyn_moe_set = b32.dyn_moe_set.get();
            p_draft_dyn_moe_exec = b32.draft_dyn_moe_exec.get();
            p_draft_dyn_moe_exec_pipe = b32.draft_dyn_moe_exec_pipe.get();
            p_draft_moe_gather_ovf = nullptr;
            p_draft_moe_ovf_exp = nullptr;
            p_draft_moe_ovf_red = nullptr;
            p_draft_post_moe = b32.draft_post_moe.get();
            p_draft_head_base = b32.draft_head_base.get();
            p_draft_markov = b32.draft_markov;
            p_draft_markov_reduce = b32.draft_markov_reduce;
            use_dyn_moe = b32.draft_use_dyn_moe;
            sh13_credits = b32.draft_sh13_credits;
            selected = true;
        }
        if (!selected) {
            const int B_draft_plan = (B_local > 8) ? 16
                                   : (B_local > 4) ? 8
                                   : (B_local > 2) ? 4
                                                   : B_local;
            prepare_dspark_dp(B_draft_plan);
            bind_dp_bucket(dspark_dp_[dp_bucket_index(B_draft_plan)]);
        }

        const int n_halves = (B_local + B_plan - 1) / B_plan;
        const int max_steps = eff_max_steps;
        const int T_drf = kBlockSize * B_plan;
        const int TG_drf = dp_groups_ * T_drf;
        const uint64_t win_slot_bytes = uint64_t(kWinCap) * kHeadDim * 2ull;
        Dsv41DraftResult res;
        res.draft_tokens.assign(size_t(B_local) * kBlockSize, 0);
        const Dsv41BatchStochScratchSlice stoch_sl =
            use_batch_stoch ? dsv41_batch_stoch_scratch_slice(sc_.dfly_cand_ids, B_plan)
                            : Dsv41BatchStochScratchSlice{};
        std::vector<uint8_t> cand_raw_h;
        if (use_batch_stoch && tp_rank_ == 0) {
            res.batch_q_dists.resize(size_t(B_local) * kBlockSize);
            res.batch_slot_is_stoch.assign(size_t(B_local), 0u);
            cand_raw_h.resize(size_t(stoch_sl.total_cand_bytes));
        }

        int32_t draft_in[kDraftMicroBatchMax * kBlockSize];
        int32_t draft_pos[kDraftMicroBatchMax * kBlockSize];
        int32_t next_pos_h[kDraftMicroBatchMax];
        int32_t anchor_h[kDraftMicroBatchMax];
        float stoch_params_h[kDsv41BatchStochMaxPlanB * 64];

        const int e_loc = kMtpExperts / cfg_.world_size;
        const int e_half = e_loc / 2;
        const uint32_t m_cap = is_dp2_tp4() ? ((TG_drf <= 64) ? 64u : ((TG_drf <= 160) ? 128u : 256u)) : 256u;
        const uint64_t y_draft_part = sc_.y_moe_glob;
        const MmeTemplate* m13_tab[6] = {&mme_moe13_fp8_t8_, &mme_moe13_fp8_t16_, &mme_moe13_fp8_t32_, &mme_moe13_fp8_t64_,
                                         &mme_moe13_fp8_t128_, &mme_moe13_fp8_t256_};
        const MmeTemplate* m2_tab[6]  = {&mme_moe2_fp8_t8_,  &mme_moe2_fp8_t16_,  &mme_moe2_fp8_t32_,  &mme_moe2_fp8_t64_,
                                         &mme_moe2_fp8_t128_, &mme_moe2_fp8_t256_};
        int32_t raw_cnts[64];
        int32_t exp_cnts[64];
        int ovf_layers_cnt = 0;
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        if (use_dyn_moe) {
            j13_a.reserve(size_t(e_half)); j13_b.reserve(size_t(e_loc - e_half));
            j2_a.reserve(size_t(e_half));  j2_b.reserve(size_t(e_loc - e_half));
        }

        for (int half = 0; half < n_halves; ++half) {
            const int local_off = half * B_plan;
            const int kv_slot_base = slot_base + local_off;
            if (kv_slot_base >= cfg_.max_slots) continue;
            if ((B_plan == 16 || B_plan == 32) && *cur_slot_base_ptr != kv_slot_base) {
                const int64_t delta = int64_t(kv_slot_base) * int64_t(win_slot_bytes);
                DirectPlan* p_arr[3] = {
                    p_draft_layers[0].pre_attn[0].get(),
                    p_draft_layers[1].pre_attn[0].get(),
                    p_draft_layers[2].pre_attn[0].get(),
                };
                for (int m = 0; m < 3; ++m) p_arr[m]->patch_addr_delta(0, delta);
                rt_.flush_patches(p_arr);
                *cur_slot_base_ptr = kv_slot_base;
            }
            for (int b = 0; b < B_plan; ++b) {
                const int lb = local_off + b;
                const int kv_b = kv_slot_base + b;
                const bool valid_b = (lb < B_local) && (kv_b < cfg_.max_slots);
                const int32_t np = (valid_b && next_positions[lb] > 0) ? next_positions[lb] : 0;
                const int32_t atok = valid_b ? anchor_toks[lb] : 0;
                anchor_h[b] = atok;
                next_pos_h[b] = np;
                draft_in[b * kBlockSize] = atok;
                for (int k = 1; k < kBlockSize; ++k) draft_in[b * kBlockSize + k] = kNoiseTokenId;
                for (int k = 0; k < kBlockSize; ++k) draft_pos[b * kBlockSize + k] = np + k;
                if (use_batch_stoch) {
                    Dsv41BatchStochSlotParams sp_b{};
                    if (valid_b && stoch_cfg && lb < stoch_cfg->count) sp_b = stoch_cfg->slots[lb];
                    else sp_b.greedy = true;
                    dsv41_pack_batch_stoch_params_row(stoch_params_h + size_t(b) * 64u, sp_b);
                }
            }

            DirectRuntime::PdmaH2D h2ds[5] = {
                {draft_in, sc_.tok_ids, uint32_t(T_drf * 4)},
                {draft_pos, sc_.pos_buf, uint32_t(T_drf * 4)},
                {next_pos_h, sc_.next_pos_buf, uint32_t(B_plan * 4)},
                {anchor_h, sc_.markov_prev, uint32_t(B_plan * 4)},
                {stoch_params_h, stoch_sl.params_addr, uint32_t(B_plan * 64 * 4)},
            };
            rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(h2ds, use_batch_stoch ? 5u : 4u));

            p_draft_embed->run();

            if (is_dp2_tp4() && use_t2_all) {
                const uint64_t x_stride = uint64_t(m_cap) * kDim;
                const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
                const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
                const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
                const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
                const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2ull;
                const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));

                for (int m = 0; m < 3; ++m) {
                    auto& dl = p_draft_layers[m];
                    const bool is_last = (m == 2);
                    const uint64_t seq_att = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                    tpc->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                    if (dp2_tp4_att_ag(T_drf)) {
                        tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16);
                    } else {
                        tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    }
                    const auto ev_att = tpc->record_long_so();

                    uint64_t seq_ag = 0;
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *p_draft_post_attn[m], /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                    HclSyncInfo ev_ag{};
                    if ((T_drf % 4) == 0) {
                        const size_t chunk_elems = size_t(T_drf / 4) * kDim;
                        comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                        comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                          sc_.x_glob, chunk_elems, hcclBfloat16);
                        ev_ag = comm_->record_long_so();
                    } else {
                        dp_comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                        dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
                        ev_ag = dp_comm_->record_long_so();
                    }

                    uint64_t seq_ffn = 0;
                    if (use_dyn_moe) {
                        DirectPlan& ov_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
                        rt_.submit_overlap_then_route_rx_gather(ov_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                                *dl.moe_prep, sc_.moe_route_cnt, 64u * 24u * 4u, *p_draft_moe_gather);
                        rt_.wait_host_credits(1);
                        const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                        for (int e = 0; e < e_loc; ++e) raw_cnts[e] = 0;
                        for (int p = 0; p < 24; ++p) {
                            const int32_t* row = rcnt + p * 64;
                            for (int e = 0; e < e_loc; ++e) raw_cnts[e] += row[e];
                        }
                        bool overflow = false;
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnts[e] > int(m_cap)) {
                                overflow = true;
                                exp_cnts[e] = int(m_cap);
                            } else {
                                exp_cnts[e] = raw_cnts[e];
                            }
                        }

                        DirectPlan* exec_pl = nullptr;
                        DirectDynMmeSet* upload_dset = nullptr;
                        if (overflow && dl.moe_glob) {
                            ++ovf_layers_cnt;
                            exec_pl = dl.moe_glob.get();
                        } else {
                            j13_a.clear(); j13_b.clear();
                            j2_a.clear();  j2_b.clear();
                            for (int tier = 0; tier < 6; ++tier) {
                                for (int e = 0; e < e_loc; ++e) {
                                    const int c = exp_cnts[e];
                                    if (c <= 0) continue;
                                    const int et = (c <= 8) ? 0 : ((c <= 16) ? 1 : ((c <= 32) ? 2 : ((c <= 64) ? 3 : ((c <= 128) ? 4 : 5))));
                                    if (et != tier) continue;
                                    DirectMmeJob jm13{m13_tab[tier], sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                      fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                                                      sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                                    DirectMmeJob jm2{m2_tab[tier], sc_.moe_act_exp + uint64_t(e) * a_stride,
                                                     fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                                                     sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                                    if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
                                    else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
                                }
                            }
                            p_dyn_moe_set->reset();
                            if (p_draft_dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                                const uint32_t c13_a = p_dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                                const uint32_t c13_b = p_dyn_moe_set->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                                const uint32_t c2_a  = p_dyn_moe_set->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                                const uint32_t c2_b  = p_dyn_moe_set->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                                p_draft_dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                                p_draft_dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                                p_draft_dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                                exec_pl = p_draft_dyn_moe_exec_pipe;
                            } else {
                                std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                                std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                                if (j13_all.empty()) {
                                    j13_all.push_back({&mme_moe13_fp8_t8_, sc_.moe_x_exp, fp8_mtp_w13_addr_[m], sc_.moe_y_w13, 0});
                                    j2_all.push_back({&mme_moe2_fp8_t8_, sc_.moe_act_exp, fp8_mtp_w2_addr_[m], sc_.moe_y_w2, 0});
                                }
                                const uint32_t sw_tpcs = std::min<uint32_t>(24u, 3u * uint32_t(e_loc));
                                const uint32_t c13 = p_dyn_moe_set->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                                const uint32_t c2  = p_dyn_moe_set->set_stage(1u, j2_all,  /*has_wait=*/true, sw_tpcs, 3u, rt_.sob_base() + 2u);
                                p_draft_dyn_moe_exec->set_dyn_wait(0, c13);
                                p_draft_dyn_moe_exec->set_dyn_wait(1, c2);
                                exec_pl = p_draft_dyn_moe_exec;
                            }
                            upload_dset = p_dyn_moe_set;
                        }
                        DirectPlan* moe_sh[2] = {exec_pl, dl.shared_dn ? dl.shared_dn.get() : nullptr};
                        const size_t n_ms = moe_sh[1] ? 2u : 1u;
                        seq_ffn = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            upload_dset, nullptr, 0, 0, gather_credits,
                            std::span<DirectPlan* const>(moe_sh, n_ms), /*also_fence63=*/true, /*also_host=*/false);
                    } else if (dl.shared_up && dl.shared_dn) {
                        DirectPlan* ffn_ch[2] = {dl.moe_glob.get(), dl.shared_dn.get()};
                        rt_.submit_overlap_chain_after_hcl(dl.shared_up.get(), uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                            ffn_ch, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                    } else {
                        DirectPlan* ffn_ch[2] = {dl.moe_glob.get(), dl.shared.get()};
                        rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                            ffn_ch, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                    }
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(TG_drf) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_ffn = comm_->record_long_so();
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *p_draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                }
            } else if (use_dyn_moe && use_t2) {
                const uint64_t x_stride = uint64_t(m_cap) * kDim;
                const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
                const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
                const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
                const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
                const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2ull;
                const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
                const uint32_t join_credits = gather_credits + sh13_credits;

                for (int m = 0; m < 3; ++m) {
                    auto& dl = p_draft_layers[m];
                    const bool is_last = (m == 2);
                    const uint64_t seq_att = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                    comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_att = comm_->record_long_so();

                    rt_.submit_wait_hcl_then_route_rx_gather_sh(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                                *p_draft_post_attn[m], sc_.moe_route_cnt, 64u * 24u * 4u,
                                                                *p_draft_moe_gather, *dl.shared_up);
                    rt_.wait_host_credits(1);
                    const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                    for (int e = 0; e < e_loc; ++e) raw_cnts[e] = 0;
                    for (int p = 0; p < 24; ++p) {
                        const int32_t* row = rcnt + p * 64;
                        for (int e = 0; e < e_loc; ++e) raw_cnts[e] += row[e];
                    }
                    bool overflow = false;
                    for (int e = 0; e < e_loc; ++e) {
                        if (raw_cnts[e] > int(m_cap)) {
                            overflow = true;
                            exp_cnts[e] = int(m_cap);
                        } else {
                            exp_cnts[e] = raw_cnts[e];
                        }
                    }

                    j13_a.clear(); j13_b.clear();
                    j2_a.clear();  j2_b.clear();
                    for (int tier = 0; tier < 6; ++tier) {
                        for (int e = 0; e < e_loc; ++e) {
                            const int c = exp_cnts[e];
                            if (c <= 0) continue;
                            const int et = (c <= 8) ? 0 : ((c <= 16) ? 1 : ((c <= 32) ? 2 : ((c <= 64) ? 3 : ((c <= 128) ? 4 : 5))));
                            if (et != tier) continue;
                            DirectMmeJob jm13{m13_tab[tier], sc_.moe_x_exp + uint64_t(e) * x_stride,
                                              fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                                              sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                            DirectMmeJob jm2{m2_tab[tier], sc_.moe_act_exp + uint64_t(e) * a_stride,
                                             fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                                             sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                            if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
                            else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
                        }
                    }
                    DirectPlan* exec_pl = nullptr;
                    p_dyn_moe_set->reset();
                    if (p_draft_dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                        const uint32_t c13_a = p_dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c13_b = p_dyn_moe_set->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                        const uint32_t c2_a  = p_dyn_moe_set->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                        const uint32_t c2_b  = p_dyn_moe_set->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                        p_draft_dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                        p_draft_dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                        p_draft_dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                        exec_pl = p_draft_dyn_moe_exec_pipe;
                    } else {
                        std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                        std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                        if (j13_all.empty()) {
                            j13_all.push_back({&mme_moe13_fp8_t8_, sc_.moe_x_exp, fp8_mtp_w13_addr_[m], sc_.moe_y_w13, 0});
                            j2_all.push_back({&mme_moe2_fp8_t8_, sc_.moe_act_exp, fp8_mtp_w2_addr_[m], sc_.moe_y_w2, 0});
                        }
                        const uint32_t sw_tpcs = std::min<uint32_t>(24u, 3u * uint32_t(e_loc));
                        const uint32_t c13 = p_dyn_moe_set->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c2  = p_dyn_moe_set->set_stage(1u, j2_all,  /*has_wait=*/true, sw_tpcs, 3u, rt_.sob_base() + 2u);
                        p_draft_dyn_moe_exec->set_dyn_wait(0, c13);
                        p_draft_dyn_moe_exec->set_dyn_wait(1, c2);
                        exec_pl = p_draft_dyn_moe_exec;
                    }

                    uint64_t seq_ffn = 0;
                    if (!overflow) {
                        DirectPlan* moe_sh[2] = {exec_pl, dl.shared_dn.get()};
                        seq_ffn = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            p_dyn_moe_set, nullptr, 0, 0, join_credits, moe_sh, /*also_fence63=*/true, /*also_host=*/false);
                    } else {
                        // Deterministic pre-built 2-pass lossless overflow (0 in-flight prepare(), 0 runtime code_pool alloc!).
                        if (!p_draft_moe_gather_ovf || !p_draft_moe_ovf_exp || !p_draft_moe_ovf_red) {
                            throw std::runtime_error("dsv41: MTP draft overflow without pre-built overflow plans");
                        }
                        ++ovf_layers_cnt;
                        rt_.submit_dyn_upload_join_gather_chain_sync(
                            p_dyn_moe_set, nullptr, 0, 0, join_credits, std::span<DirectPlan* const>(&exec_pl, 1));
                        p_draft_moe_gather_ovf->run();
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnts[e] <= int(m_cap)) continue;
                            p_draft_moe_ovf_exp->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride);
                            p_draft_moe_ovf_exp->patch_addr(1, fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride);
                            p_draft_moe_ovf_exp->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                            p_draft_moe_ovf_exp->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                            p_draft_moe_ovf_exp->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * a_stride);
                            p_draft_moe_ovf_exp->patch_addr(5, fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride);
                            p_draft_moe_ovf_exp->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * y2_stride);
                            p_draft_moe_ovf_exp->run();
                        }
                        DirectPlan* ovf_sh[2] = {p_draft_moe_ovf_red, dl.shared_dn.get()};
                        seq_ffn = rt_.submit_chain_signal_hcl(ovf_sh, /*also_fence63=*/true, /*also_host=*/false);
                    }
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    comm_->all_reduce(y_draft_part, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_ffn = comm_->record_long_so();
                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *p_draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                }
            } else {
                for (int m = 0; m < 3; ++m) {
                    auto& dl = p_draft_layers[m];
                    const bool is_last = (m == 2);
                    if (use_t2) {
                        const uint64_t seq_att = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                        comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                        if (tp4_use_ag(T_drf)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16);
                        else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                        const auto ev_att = comm_->record_long_so();

                        DirectPlan* ffn_chain[3] = {p_draft_post_attn[m].get(), dl.moe_glob.get(), dl.shared.get()};
                        uint64_t seq_ffn = 0;
                        rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                            ffn_chain, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                        comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                        if (tp4_use_ag(T_drf)) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T_drf) * kDim, hcclBfloat16);
                        else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                        const auto ev_ffn = comm_->record_long_so();
                        rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                                  *p_draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                    } else {
                        dl.pre_attn[0]->run();
                        if (is_dp2_tp4()) {
                            if (dp2_tp4_att_ag(T_drf)) {
                                tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16);
                            } else {
                                tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                            }
                            tpc->synchronize();
                            p_draft_post_attn[m]->run();
                            if ((T_drf % 4) == 0) {
                                const size_t chunk_elems = size_t(T_drf / 4) * kDim;
                                comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                                  sc_.x_glob, chunk_elems, hcclBfloat16);
                                comm_->synchronize();
                            } else {
                                dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
                                dp_comm_->synchronize();
                            }
                            dl.moe_glob->run();
                            if (dl.shared) dl.shared->run();
                            else { dl.shared_up->run(); dl.shared_dn->run(); }
                            comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(TG_drf) * kDim, hcclBfloat16, hcclSum);
                            comm_->synchronize();
                            p_draft_post_moe->run();
                        } else {
                            if (comm_) {
                                if (tp4_use_ag(T_drf)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16);
                                else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                                comm_->synchronize();
                            }
                            p_draft_post_attn[m]->run();
                            dl.moe_glob->run();
                            dl.shared->run();
                            if (comm_) {
                                if (tp4_use_ag(T_drf)) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T_drf) * kDim, hcclBfloat16);
                                else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                                comm_->synchronize();
                            }
                            p_draft_post_moe->run();
                        }
                    }
                }
            }
            const size_t mk_ag_elems = use_batch_stoch ? (size_t(3 * B_plan) * 64u) : (size_t(B_plan) * 64u);
            if (use_t2_all && use_t2_tp) {
                rt_.wait_host_credits(1);
                DirectPlan* mk0[2] = {p_draft_head_base, p_draft_markov[0].get()};
                uint64_t seq_mk = rt_.submit_chain_signal_hcl(mk0, /*also_fence63=*/true, /*also_host=*/false);
                for (int step = 0; step < max_steps; ++step) {
                    tpc->wait_long_so(rt_.hcl_out_long_so(), seq_mk);
                    tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, mk_ag_elems, hcclFloat32);
                    const auto ev_mk = tpc->record_long_so();
                    if (step + 1 < max_steps) {
                        DirectPlan* next_mk[2] = {p_draft_markov_reduce[step].get(), p_draft_markov[step + 1].get()};
                        rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_mk.long_so_index), ev_mk.target_value,
                                                            next_mk, /*signal_host=*/false, &seq_mk, /*also_fence63=*/true);
                    } else {
                        rt_.submit_plan_after_hcl(uint32_t(ev_mk.long_so_index), ev_mk.target_value,
                                                  *p_draft_markov_reduce[step], /*signal_host=*/true, nullptr, /*also_fence63=*/true);
                    }
                }
                rt_.wait_host_credits(1);
            } else {
                if (use_t2_all) rt_.wait_host_credits(1);
                p_draft_head_base->run();
                for (int step = 0; step < max_steps; ++step) {
                    p_draft_markov[step]->run();
                    if (tpc) {
                        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, mk_ag_elems, hcclFloat32);
                        tpc->synchronize();
                    }
                    p_draft_markov_reduce[step]->run();
                }
            }

            const int copy_b = std::min(B_plan, std::max(0, B_local - local_off));
            if (copy_b > 0) {
                rt_.pdma_d2h_sync(sc_.dfly_out_toks,
                                  res.draft_tokens.data() + size_t(local_off) * kBlockSize,
                                  uint32_t(size_t(copy_b) * kBlockSize * 4));
                if (use_batch_stoch && tp_rank_ == 0) {
                    rt_.pdma_d2h_sync(stoch_sl.cand_prob_addr, cand_raw_h.data(), uint32_t(stoch_sl.total_cand_bytes));
                    const size_t half_bytes = size_t(B_plan) * size_t(kDsv41BatchStochSlotBytes);
                    const uint8_t* prob_bytes = cand_raw_h.data();
                    const uint8_t* id_bytes = cand_raw_h.data() + half_bytes;
                    for (int b = 0; b < copy_b; ++b) {
                        const int lb = local_off + b;
                        if (!stoch_cfg->slot_is_stochastic(lb)) continue;
                        res.batch_slot_is_stoch[size_t(lb)] = 1u;
                        for (int step = 0; step < max_steps; ++step) {
                            const size_t byte_off = (size_t(b) * size_t(kBlockSize) + size_t(step)) *
                                                    size_t(kDsv41BatchStochTopK) * sizeof(float);
                            dsv41_unpack_markov_top192_q_dist_bytes(
                                prob_bytes + byte_off, id_bytes + byte_off,
                                res.batch_q_dists[size_t(lb) * size_t(kBlockSize) + size_t(step)]);
                        }
                    }
                }
            }
        }

        if (B_local <= 16) {
            finish_draft_conf(rt_, sc_.mtp_conf, ((use_mtp_varlen_ || smart_dyn_k_conf_) && B_local >= (use_tp4_dense_ ? 2 : 4)),
                              (mtp2_conf_proj_addr_ != 0 && k_.conf_head != 0),
                              mtp_conf_debug_, cfg_.rank, B_local, res.conf_probs);
        }
        res.draft_ms = now_ms() - t0;
        if (cfg_.rank == 0 && env_int_or("G2M_PF_PROFILE", 0) >= 2) {
            std::printf("[dsv41][DRAFT_PROF] B=%d B_plan=%d n_halves=%d max_steps=%d dyn=%d ovf=%d draft_ms=%.2f\n",
                        B_local, B_plan, n_halves, max_steps, use_dyn_moe ? 1 : 0, ovf_layers_cnt, res.draft_ms);
        }
        return res;
    }

    // Wave 3A Target 5 (P0-7): Chunked 2x16 DSpark draft for DP4xEP4 / DP8xEP8 (B_local <= 32 -> true C128/C256!).
    const int B_plan = (B_local > 16) ? 16 : B_local;
    prepare_dspark_dp(B_plan);
    auto& bk = dspark_dp_[dp_bucket_index(B_plan)];
    bk.last_used_seq = ++dp_lru_clock_;
    if (use_batch_stoch) ensure_dspark_dp_stoch_draft(bk);
    const double t0 = now_ms();

    const int n_halves = (B_local + B_plan - 1) / B_plan;
    const int max_steps = (max_steps_override > 0)
                              ? std::clamp(max_steps_override, 1, kBlockSize)
                              : ((B_local > 16) ? (k_fold_for_batch(B_local) - 1) : kBlockSize);
    const int T_drf = kBlockSize * B_plan;
    const int TG_drf = cfg_.world_size * T_drf;
    const uint64_t win_slot_bytes = uint64_t(kWinCap) * kHeadDim * 2ull;
    int32_t draft_in[kDraftMicroBatchMax * kBlockSize];
    int32_t draft_pos[kDraftMicroBatchMax * kBlockSize];
    int32_t next_pos_h[kDraftMicroBatchMax];
    int32_t anchor_h[kDraftMicroBatchMax];
    float stoch_params_h[kDsv41BatchStochMaxPlanB * 64];

    Dsv41DraftResult res;
    res.draft_tokens.assign(size_t(B_local) * kBlockSize, 0);
    const Dsv41BatchStochScratchSlice stoch_sl =
        use_batch_stoch ? dsv41_batch_stoch_scratch_slice(sc_.dfly_cand_ids, B_plan)
                        : Dsv41BatchStochScratchSlice{};
    std::vector<uint8_t> cand_raw_h;
    if (use_batch_stoch) {
        res.batch_q_dists.resize(size_t(B_local) * kBlockSize);
        res.batch_slot_is_stoch.assign(size_t(B_local), 0u);
        cand_raw_h.resize(size_t(stoch_sl.total_cand_bytes));
    }

    for (int half = 0; half < n_halves; ++half) {
        const int local_off = half * B_plan;
        const int kv_slot_base = slot_base + local_off;
        if (kv_slot_base >= cfg_.max_slots) continue;
        if (B_plan == 16 && bk.cur_draft_slot_base != kv_slot_base) {
            const int64_t delta = int64_t(kv_slot_base) * int64_t(win_slot_bytes);
            DirectPlan* p_arr[3] = {
                bk.draft_layers[0].pre_attn[0].get(),
                bk.draft_layers[1].pre_attn[0].get(),
                bk.draft_layers[2].pre_attn[0].get(),
            };
            for (int m = 0; m < 3; ++m) p_arr[m]->patch_addr_delta(0, delta);
            rt_.flush_patches(p_arr);
            bk.cur_draft_slot_base = kv_slot_base;
        }
        for (int b = 0; b < B_plan; ++b) {
            const int lb = local_off + b;
            const int kv_b = kv_slot_base + b;
            const bool valid_b = (lb < B_local) && (kv_b < cfg_.max_slots);
            const int32_t np = (valid_b && next_positions[lb] > 0) ? next_positions[lb] : 0;
            const int32_t atok = valid_b ? anchor_toks[lb] : 0;
            anchor_h[b] = atok;
            next_pos_h[b] = np;
            draft_in[b * kBlockSize] = atok;
            for (int k = 1; k < kBlockSize; ++k) draft_in[b * kBlockSize + k] = kNoiseTokenId;
            for (int k = 0; k < kBlockSize; ++k) draft_pos[b * kBlockSize + k] = np + k;
            if (use_batch_stoch) {
                Dsv41BatchStochSlotParams sp_b{};
                if (valid_b && stoch_cfg && lb < stoch_cfg->count) sp_b = stoch_cfg->slots[lb];
                else sp_b.greedy = true;
                dsv41_pack_batch_stoch_params_row(stoch_params_h + size_t(b) * 64u, sp_b);
            }
        }

        DirectRuntime::PdmaH2D h2ds[5] = {
            {draft_in, sc_.tok_ids, uint32_t(T_drf * 4)},
            {draft_pos, sc_.pos_buf, uint32_t(T_drf * 4)},
            {next_pos_h, sc_.next_pos_buf, uint32_t(B_plan * 4)},
            {anchor_h, sc_.markov_prev, uint32_t(B_plan * 4)},
            {stoch_params_h, stoch_sl.params_addr, uint32_t(B_plan * 64 * 4)},
        };
        rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(h2ds, use_batch_stoch ? 5u : 4u));

        bk.draft_embed->run();

        if (bk.draft_use_dyn_moe && use_t2) {
            const int e_loc = kMtpExperts / cfg_.world_size;
            const int e_half = e_loc / 2;
            const uint32_t m_cap = (TG_drf <= 64) ? 64u : ((TG_drf <= 160) ? 128u : 256u);
            const uint64_t x_stride = uint64_t(m_cap) * kDim;
            const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
            const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
            const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
            const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
            const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2ull;
            const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
            DirectDynMmeSet* dset = bk.dyn_moe_set.get();
            const MmeTemplate* m13_tab[6] = {&mme_moe13_fp8_t8_, &mme_moe13_fp8_t16_, &mme_moe13_fp8_t32_, &mme_moe13_fp8_t64_,
                                             &mme_moe13_fp8_t128_, &mme_moe13_fp8_t256_};
            const MmeTemplate* m2_tab[6]  = {&mme_moe2_fp8_t8_,  &mme_moe2_fp8_t16_,  &mme_moe2_fp8_t32_,  &mme_moe2_fp8_t64_,
                                             &mme_moe2_fp8_t128_, &mme_moe2_fp8_t256_};
            int32_t exp_cnts[64];
            std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
            j13_a.reserve(size_t(e_half)); j13_b.reserve(size_t(e_loc - e_half));
            j2_a.reserve(size_t(e_half));  j2_b.reserve(size_t(e_loc - e_half));

            for (int m = 0; m < 3; ++m) {
                auto& dl = bk.draft_layers[m];
                const bool is_last = (m == 2);
                const uint64_t seq_ag = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16, ag_desc);
                }
                const auto ev_ag = comm_->record_long_so();

                DirectPlan& ov_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
                rt_.submit_overlap_then_route_rx_gather(ov_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                        *dl.moe_prep, sc_.moe_route_cnt, 64u * 24u * 4u, *bk.draft_moe_gather);
                rt_.wait_host_credits(1);
                const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                for (int e = 0; e < e_loc; ++e) exp_cnts[e] = 0;
                for (int p = 0; p < 24; ++p) {
                    const int32_t* row = rcnt + p * 64;
                    for (int e = 0; e < e_loc; ++e) exp_cnts[e] += row[e];
                }
                int max_raw_cnt = 0;
                int raw_cnts_d[64];
                for (int e = 0; e < e_loc; ++e) {
                    raw_cnts_d[e] = exp_cnts[e];
                    if (raw_cnts_d[e] > max_raw_cnt) max_raw_cnt = raw_cnts_d[e];
                    if (exp_cnts[e] > int(m_cap)) exp_cnts[e] = int(m_cap);
                }
                const bool overflow = (max_raw_cnt > int(m_cap));
                const bool use_ovf_mp = overflow && bk.draft_moe_gather_ovf && bk.draft_moe_ovf_exp && bk.draft_moe_ovf_red;

                DirectPlan* exec_pl = nullptr;
                DirectDynMmeSet* upload_dset = nullptr;
                if (overflow && !use_ovf_mp && dl.moe_glob) {
                    exec_pl = dl.moe_glob.get();
                } else {
                    j13_a.clear(); j13_b.clear();
                    j2_a.clear();  j2_b.clear();
                    for (int tier = 0; tier < 6; ++tier) {
                        for (int e = 0; e < e_loc; ++e) {
                            const int c = exp_cnts[e];
                            if (c <= 0) continue;
                            const int et = (c <= 8) ? 0 : ((c <= 16) ? 1 : ((c <= 32) ? 2 : ((c <= 64) ? 3 : ((c <= 128) ? 4 : 5))));
                            if (et != tier) continue;
                            DirectMmeJob jm13{m13_tab[tier], sc_.moe_x_exp + uint64_t(e) * x_stride,
                                              fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                                              sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                            DirectMmeJob jm2{m2_tab[tier], sc_.moe_act_exp + uint64_t(e) * a_stride,
                                             fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                                             sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                            if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
                            else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
                        }
                    }
                    dset->reset();
                    if (bk.draft_dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                        const uint32_t c13_a = dset->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c13_b = dset->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                        const uint32_t c2_a  = dset->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                        const uint32_t c2_b  = dset->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                        bk.draft_dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                        bk.draft_dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                        bk.draft_dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                        exec_pl = bk.draft_dyn_moe_exec_pipe.get();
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
                        bk.draft_dyn_moe_exec->set_dyn_wait(0, c13);
                        bk.draft_dyn_moe_exec->set_dyn_wait(1, c2);
                        exec_pl = bk.draft_dyn_moe_exec.get();
                    }
                    upload_dset = dset;
                }

                const bool has_sh_dn = (dl.shared_dn != nullptr);
                uint64_t seq_rs = 0;
                if (use_ovf_mp) {
                    rt_.submit_dyn_upload_join_gather_chain_sync(
                        upload_dset, nullptr, 0ull, 0u, gather_credits,
                        std::span<DirectPlan* const>(&exec_pl, 1));
                    for (uint32_t m_start = m_cap; m_start < uint32_t(max_raw_cnt); m_start += m_cap) {
                        const bool is_last_pass = (m_start + m_cap >= uint32_t(max_raw_cnt));
                        bk.draft_moe_gather_ovf->patch_srf(0, m_cap | ((m_start >> 4) << 24));
                        bk.draft_moe_gather_ovf->run();
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnts_d[e] <= int(m_start)) continue;
                            bk.draft_moe_ovf_exp->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride);
                            bk.draft_moe_ovf_exp->patch_addr(1, fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride);
                            bk.draft_moe_ovf_exp->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                            bk.draft_moe_ovf_exp->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                            bk.draft_moe_ovf_exp->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * a_stride);
                            bk.draft_moe_ovf_exp->patch_addr(5, fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride);
                            bk.draft_moe_ovf_exp->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * y2_stride);
                            bk.draft_moe_ovf_exp->run();
                        }
                        if (is_last_pass) {
                            seq_rs = rt_.submit_plan_signal_hcl(*bk.draft_moe_ovf_red, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
                        } else {
                            bk.draft_moe_ovf_red->run();
                        }
                    }
                } else {
                    seq_rs = rt_.submit_dyn_upload_join_gather_signal_hcl(
                        upload_dset, gather_credits, *exec_pl, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                const auto ev_rs = comm_->record_long_so();

                if (has_sh_dn) {
                    rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                     *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                } else {
                    rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                              *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                }
                if (is_last) rt_.wait_host_credits(1);
            }
        } else if (use_t2) {
            for (int m = 0; m < 3; ++m) {
                auto& dl = bk.draft_layers[m];
                const bool is_last = (m == 2);
                const uint64_t seq_ag = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16, ag_desc);
                }
                const auto ev_ag = comm_->record_long_so();

                uint64_t seq_rs = 0;
                if (dl.shared_up && dl.shared_dn) {
                    rt_.submit_overlap_then_join_hcl(*dl.shared_up, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                     *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/true);

                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_rs = comm_->record_long_so();

                    rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                     *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                } else {
                    rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                     *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/false);

                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_rs = comm_->record_long_so();

                    rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                              *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
                }
            }
            rt_.wait_host_credits(1);
        } else {
            for (int m = 0; m < 3; ++m) {
                auto& dl = bk.draft_layers[m];
                dl.pre_attn[0]->run();
                if (cfg_.world_size > 1 && comm_) {
                    comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
                    dl.shared->run();
                    comm_->synchronize();
                    dl.moe_glob->run();
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                    dl.moe_glob->run();
                }
                bk.draft_post_moe->run();
            }
        }

        // Hardware-chained base LM head + max_steps sequential batched Markov steps (ZERO host syncs + minimal PDMA D2H!)
        auto* mk_arr = use_batch_stoch ? bk.draft_markov_stoch : bk.draft_markov;
        DirectPlan* mk_chain[6] = {
            bk.draft_head_base.get(),
            mk_arr[0].get(), mk_arr[1].get(), mk_arr[2].get(),
            mk_arr[3].get(), mk_arr[4].get(),
        };
        rt_.run_chain(std::span<DirectPlan* const>(mk_chain, size_t(1 + max_steps)));

        const int take_b = std::min(B_plan, B_local - local_off);
        if (take_b > 0) {
            rt_.pdma_d2h_sync(sc_.dfly_out_toks,
                              res.draft_tokens.data() + size_t(local_off) * kBlockSize,
                              uint32_t(size_t(take_b) * kBlockSize * 4u));
            if (use_batch_stoch) {
                rt_.pdma_d2h_sync(stoch_sl.cand_prob_addr, cand_raw_h.data(), uint32_t(stoch_sl.total_cand_bytes));
                const size_t half_bytes = size_t(B_plan) * size_t(kDsv41BatchStochSlotBytes);
                const uint8_t* prob_bytes = cand_raw_h.data();
                const uint8_t* id_bytes = cand_raw_h.data() + half_bytes;
                for (int b = 0; b < take_b; ++b) {
                    const int lb = local_off + b;
                    if (!stoch_cfg->slot_is_stochastic(lb)) continue;
                    res.batch_slot_is_stoch[size_t(lb)] = 1u;
                    for (int step = 0; step < max_steps; ++step) {
                        const size_t byte_off = (size_t(b) * size_t(kBlockSize) + size_t(step)) *
                                                size_t(kDsv41BatchStochTopK) * sizeof(float);
                        dsv41_unpack_markov_top192_q_dist_bytes(
                            prob_bytes + byte_off, id_bytes + byte_off,
                            res.batch_q_dists[size_t(lb) * size_t(kBlockSize) + size_t(step)]);
                    }
                }
            }
        }
    }
    if (B_local <= 16) {
        finish_draft_conf(rt_, sc_.mtp_conf, ((use_mtp_varlen_ || smart_dyn_k_conf_) && B_local >= (use_tp4_dense_ ? 2 : 4)),
                          (mtp2_conf_proj_addr_ != 0 && k_.conf_head != 0),
                          mtp_conf_debug_, cfg_.rank, B_local, res.conf_probs);
    }
    res.draft_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::dspark_draft_batch_tree(const int32_t* anchor_toks, const int32_t* next_positions, int B_local,
                                          const uint8_t* is_stoch_mask, const float* temperatures,
                                          const int32_t* top_ks, const float* top_ps,
                                          const float* u64_batch,
                                          SpecTreeTopology* out_trees,
                                          DraftSparseDist (*out_q)[SpecTreeTopology::kMaxNodes],
                                          const uint8_t* allow_tree_mask,
                                          int force_mode) {
    drain_c1_commit();
    if (!batch_tree_supported(B_local)) {
        throw std::runtime_error("dsv41: dspark_draft_batch_tree requires 8c Track B (B_local in {4, 8})");
    }
    prepare_dspark_dp(B_local);
    auto& bk = dspark_dp_[dp_bucket_index(B_local)];
    if (!bk.draft_tree_fused) {
        throw std::runtime_error("dsv41: bk.draft_tree_fused not built for B_local=" + std::to_string(B_local));
    }
    bk.last_used_seq = ++dp_lru_clock_;
    const int T_drf = kBlockSize * B_local;
    const int TG_drf = cfg_.world_size * T_drf;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());

    int32_t draft_in[8 * kBlockSize];
    int32_t draft_pos[8 * kBlockSize];
    uint32_t cfg_u[8][128] = {};
    bool any_stoch = false;
    bool stream_allow_tree[8] = {};
    const int kv_lim = kv_max_pos();
    for (int s = 0; s < B_local; ++s) {
        const int np = next_positions[s];
        draft_in[s * kBlockSize] = anchor_toks[s];
        for (int k = 1; k < kBlockSize; ++k) draft_in[s * kBlockSize + k] = kNoiseTokenId;
        for (int k = 0; k < kBlockSize; ++k) draft_pos[s * kBlockSize + k] = np + k;
        const bool stoch_s = (is_stoch_mask && is_stoch_mask[s] != 0);
        if (stoch_s) any_stoch = true;
        const bool hw_ok = (np >= 0 && np + kVerifyK + 4 <= kv_lim);
        const bool allow_s = (force_mode >= 0) && hw_ok && (!allow_tree_mask || allow_tree_mask[s] != 0);
        stream_allow_tree[s] = allow_s;
        const uint32_t mflags = uint32_t((stoch_s ? 1 : 0) | ((force_mode < 0) ? 2 : 0) | (allow_s ? 4 : 0));
        const float temp_s = (temperatures && temperatures[s] > 1e-6f) ? temperatures[s] : 1.0f;
        const int tk_s = top_ks ? top_ks[s] : 0;
        const float tp_s = top_ps ? top_ps[s] : 1.0f;
        cfg_u[s][0] = uint32_t(kVerifyK);
        cfg_u[s][1] = mflags;
        cfg_u[s][2] = f32_bits(stoch_s ? (1.0f / temp_s) : 1.0f);
        cfg_u[s][3] = uint32_t(tk_s);
        cfg_u[s][4] = f32_bits(tp_s);
        cfg_u[s][5] = f32_bits(18.0f);
        cfg_u[s][6] = uint32_t(anchor_toks[s]);
        if (stoch_s) {
            for (int i = 0; i < 64; ++i) {
                const float uv = u64_batch ? u64_batch[s * 64 + i] : 0.5f;
                cfg_u[s][64 + i] = f32_bits(uv);
            }
        }
    }

    DirectRuntime::PdmaH2D h2ds[12];
    int nh2d = 0;
    h2ds[nh2d++] = {draft_in, sc_.tok_ids, uint32_t(T_drf * 4)};
    h2ds[nh2d++] = {draft_pos, sc_.pos_buf, uint32_t(T_drf * 4)};
    h2ds[nh2d++] = {next_positions, sc_.next_pos_buf, uint32_t(B_local * 4)};
    h2ds[nh2d++] = {anchor_toks, sc_.markov_prev, uint32_t(B_local * 4)};
    for (int s = 0; s < B_local; ++s) {
        const bool stoch_s = (is_stoch_mask && is_stoch_mask[s] != 0);
        h2ds[nh2d++] = {cfg_u[s], sc_.dfly_cand_ids + uint64_t(s) * 8192ull, stoch_s ? 512u : 256u};
    }
    rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(h2ds, size_t(nh2d)));

    bk.draft_embed->run();

    if (bk.draft_use_dyn_moe && use_t2) {
        const int e_loc = kMtpExperts / cfg_.world_size;
        const int e_half = e_loc / 2;
        const uint32_t m_cap = (TG_drf <= 64) ? 64u : ((TG_drf <= 160) ? 128u : 256u);
        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
        const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2ull;
        const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
        DirectDynMmeSet* dset = bk.dyn_moe_set.get();
        const MmeTemplate* m13_tab[6] = {&mme_moe13_fp8_t8_, &mme_moe13_fp8_t16_, &mme_moe13_fp8_t32_, &mme_moe13_fp8_t64_,
                                         &mme_moe13_fp8_t128_, &mme_moe13_fp8_t256_};
        const MmeTemplate* m2_tab[6]  = {&mme_moe2_fp8_t8_,  &mme_moe2_fp8_t16_,  &mme_moe2_fp8_t32_,  &mme_moe2_fp8_t64_,
                                         &mme_moe2_fp8_t128_, &mme_moe2_fp8_t256_};
        int32_t exp_cnts[64];
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        j13_a.reserve(size_t(e_half)); j13_b.reserve(size_t(e_loc - e_half));
        j2_a.reserve(size_t(e_half));  j2_b.reserve(size_t(e_loc - e_half));

        for (int m = 0; m < 3; ++m) {
            auto& dl = bk.draft_layers[m];
            const bool is_last = (m == 2);
            const uint64_t seq_ag = rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
            {
                CommStreamDesc ag_desc{};
                ag_desc.allow_rtr_elision = true;
                (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16, ag_desc);
            }
            const auto ev_ag = comm_->record_long_so();

            DirectPlan& ov_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
            rt_.submit_overlap_then_route_rx_gather(ov_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                    *dl.moe_prep, sc_.moe_route_cnt, 64u * 24u * 4u, *bk.draft_moe_gather);
            rt_.wait_host_credits(1);
            const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
            for (int e = 0; e < e_loc; ++e) exp_cnts[e] = 0;
            for (int p = 0; p < 24; ++p) {
                const int32_t* row = rcnt + p * 64;
                for (int e = 0; e < e_loc; ++e) exp_cnts[e] += row[e];
            }
            int max_raw_cnt = 0;
            int raw_cnts_d[64];
            for (int e = 0; e < e_loc; ++e) {
                raw_cnts_d[e] = exp_cnts[e];
                if (raw_cnts_d[e] > max_raw_cnt) max_raw_cnt = raw_cnts_d[e];
                if (exp_cnts[e] > int(m_cap)) exp_cnts[e] = int(m_cap);
            }
            const bool overflow = (max_raw_cnt > int(m_cap));
            const bool use_ovf_mp = overflow && bk.draft_moe_gather_ovf && bk.draft_moe_ovf_exp && bk.draft_moe_ovf_red;

            DirectPlan* exec_pl = nullptr;
            DirectDynMmeSet* upload_dset = nullptr;
            if (overflow && !use_ovf_mp && dl.moe_glob) {
                exec_pl = dl.moe_glob.get();
            } else {
                j13_a.clear(); j13_b.clear();
                j2_a.clear();  j2_b.clear();
                for (int tier = 0; tier < 6; ++tier) {
                    for (int e = 0; e < e_loc; ++e) {
                        const int c = exp_cnts[e];
                        if (c <= 0) continue;
                        const int et = (c <= 8) ? 0 : ((c <= 16) ? 1 : ((c <= 32) ? 2 : ((c <= 64) ? 3 : ((c <= 128) ? 4 : 5))));
                        if (et != tier) continue;
                        DirectMmeJob jm13{m13_tab[tier], sc_.moe_x_exp + uint64_t(e) * x_stride,
                                          fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                                          sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                        DirectMmeJob jm2{m2_tab[tier], sc_.moe_act_exp + uint64_t(e) * a_stride,
                                         fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                                         sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                        if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
                        else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
                    }
                }
                dset->reset();
                if (bk.draft_dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                    const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                    const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.sob_base() + 4u);
                    const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.sob_base() + 4u);
                    bk.draft_dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                    bk.draft_dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                    bk.draft_dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                    exec_pl = bk.draft_dyn_moe_exec_pipe.get();
                } else {
                    std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                    std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                    if (j13_all.empty()) {
                        j13_all.push_back({&mme_moe13_fp8_t8_, sc_.moe_x_exp, fp8_mtp_w13_addr_[m], sc_.moe_y_w13, 0});
                        j2_all.push_back({&mme_moe2_fp8_t8_, sc_.moe_act_exp, fp8_mtp_w2_addr_[m], sc_.moe_y_w2, 0});
                    }
                    const uint32_t sw_tpcs = std::min<uint32_t>(24u, 3u * uint32_t(e_loc));
                    const uint32_t c13 = dset->set_stage(0u, j13_all, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = dset->set_stage(1u, j2_all,  true, sw_tpcs, 3u, rt_.sob_base() + 2u);
                    bk.draft_dyn_moe_exec->set_dyn_wait(0, c13);
                    bk.draft_dyn_moe_exec->set_dyn_wait(1, c2);
                    exec_pl = bk.draft_dyn_moe_exec.get();
                }
                upload_dset = dset;
            }

            const bool has_sh_dn = (dl.shared_dn != nullptr);
            uint64_t seq_rs = 0;
            if (use_ovf_mp) {
                rt_.submit_dyn_upload_join_gather_chain_sync(
                    upload_dset, nullptr, 0ull, 0u, gather_credits,
                    std::span<DirectPlan* const>(&exec_pl, 1));
                for (uint32_t m_start = m_cap; m_start < uint32_t(max_raw_cnt); m_start += m_cap) {
                    const bool is_last_pass = (m_start + m_cap >= uint32_t(max_raw_cnt));
                    bk.draft_moe_gather_ovf->patch_srf(0, m_cap | ((m_start >> 4) << 24));
                    bk.draft_moe_gather_ovf->run();
                    for (int e = 0; e < e_loc; ++e) {
                        if (raw_cnts_d[e] <= int(m_start)) continue;
                        bk.draft_moe_ovf_exp->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride);
                        bk.draft_moe_ovf_exp->patch_addr(1, fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride);
                        bk.draft_moe_ovf_exp->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                        bk.draft_moe_ovf_exp->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                        bk.draft_moe_ovf_exp->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * a_stride);
                        bk.draft_moe_ovf_exp->patch_addr(5, fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride);
                        bk.draft_moe_ovf_exp->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * y2_stride);
                        bk.draft_moe_ovf_exp->run();
                    }
                    if (is_last_pass) {
                        seq_rs = rt_.submit_plan_signal_hcl(*bk.draft_moe_ovf_red, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
                    } else {
                        bk.draft_moe_ovf_red->run();
                    }
                }
            } else {
                seq_rs = rt_.submit_dyn_upload_join_gather_signal_hcl(
                    upload_dset, gather_credits, *exec_pl, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
            comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
            const auto ev_rs = comm_->record_long_so();

            if (has_sh_dn) {
                rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            } else {
                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.draft_post_moe, /*signal_host=*/is_last, nullptr, /*also_fence63=*/true);
            }
            if (is_last) rt_.wait_host_credits(1);
        }
    } else {
        for (int m = 0; m < 3; ++m) {
            auto& dl = bk.draft_layers[m];
            dl.pre_attn[0]->run();
            if (cfg_.world_size > 1 && comm_) {
                comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_drf) * kDim, hcclBfloat16);
                dl.shared->run();
                comm_->synchronize();
                dl.moe_glob->run();
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_drf) * kDim, hcclBfloat16, hcclSum);
                comm_->synchronize();
            } else {
                dl.shared->run();
                dl.moe_glob->run();
            }
            bk.draft_post_moe->run();
        }
    }

    // Single fused 5-round parallel multi-stream tree builder + 1 single PDMA D2H!
    bk.draft_tree_fused->run();
    uint32_t raw_out[88 * 64] = {};
    const uint32_t rx_rows = any_stoch ? uint32_t(8 + B_local * 10) : uint32_t(B_local);
    rt_.pdma_d2h_sync(sc_.draft_stoch_out, raw_out, rx_rows * 256u);

    for (int s = 0; s < B_local; ++s) {
        int32_t hdr[64];
        std::memcpy(hdr, raw_out + size_t(s) * 64u, 256u);
        auto& tr = out_trees[s];
        tr = SpecTreeTopology{};
        const bool built_tree = (hdr[49] != 0) && stream_allow_tree[s];
        const int actual_n = std::clamp(int(hdr[48]), 1, kVerifyK);
        tr.n_nodes = actual_n;
        tr.target_n = kVerifyK;
        for (int i = 0; i < actual_n; ++i) {
            tr.tok[i] = hdr[i];
            tr.par[i] = int8_t(hdr[16 + i]);
            tr.dep[i] = uint8_t(hdr[32 + i]);
        }
        tr.is_gen_tree = built_tree && (!tr.is_linear_chain() || actual_n < kVerifyK || force_mode > 0);
        tr.build_derived(next_positions[s]);
        if (out_q) {
            for (int u = 0; u < SpecTreeTopology::kMaxNodes; ++u) out_q[s][u].entries.clear();
            if (is_stoch_mask && is_stoch_mask[s] != 0) {
                const int n_qslots = std::clamp(int(hdr[62]), 0, 5);
                const int q_base_row = 8 + s * 10;
                for (int u = 0; u < actual_n && u < 6; ++u) {
                    const int qs = int(hdr[50 + u]);
                    if (qs < 0 || qs >= n_qslots) continue;
                    float qp[64];
                    int32_t qi[64];
                    std::memcpy(qp, raw_out + size_t(q_base_row + qs * 2) * 64u, 256u);
                    std::memcpy(qi, raw_out + size_t(q_base_row + qs * 2 + 1) * 64u, 256u);
                    auto& ent = out_q[s][u].entries;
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
    }
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_batch_gen_tree(const SpecTreeTopology* trees,
                                                            const int32_t* start_positions, int B_local,
                                                            const uint8_t* active_mask,
                                                            const int32_t* verify_lens,
                                                            bool gather_sparse_topk) {
    if (!batch_tree_supported(B_local)) {
        throw std::runtime_error("dsv41: dspark_verify_batch_gen_tree requires 8c Track B (B_local in {4, 8})");
    }
    int32_t toks_flat[8 * kVerifyK] = {};
    SpecTreeTopology derived[8];
    bool any_tree = false;
    for (int b = 0; b < B_local; ++b) {
        derived[b] = trees[b];
        if (!active_mask || active_mask[b]) {
            const int n_valid = std::clamp(derived[b].n_nodes, 1, kVerifyK);
            for (int t = n_valid; t < kVerifyK; ++t) derived[b].tok[t] = derived[b].tok[0];
            if (derived[b].is_gen_tree) {
                derived[b].target_n = kVerifyK;
                derived[b].build_derived(start_positions[b]);
                any_tree = true;
            }
            for (int k = 0; k < kVerifyK; ++k) {
                toks_flat[b * kVerifyK + k] = derived[b].tok[k];
            }
        }
    }
    return dspark_verify_batch_impl(toks_flat, start_positions, B_local, active_mask, verify_lens,
                                    /*single_slot_t12=*/false, gather_sparse_topk, /*slot_base=*/0,
                                    any_tree ? derived : nullptr);
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_batch(const int32_t* toks6_batch, const int32_t* start_positions, int B_local,
                                                  const uint8_t* active_mask, const int32_t* verify_lens,
                                                  int slot_base, bool gather_sparse_topk, int k_ver_override) {
    return dspark_verify_batch_impl(toks6_batch, start_positions, B_local, active_mask, verify_lens,
                                    /*single_slot_t12=*/false, gather_sparse_topk, slot_base, nullptr,
                                    k_ver_override, /*start_layer=*/0);
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_batch_from_layer(int start_layer,
                                                              const int32_t* toks6_batch, const int32_t* start_positions,
                                                              int B_local,
                                                              const uint8_t* active_mask, const int32_t* verify_lens,
                                                              int slot_base, bool gather_sparse_topk, int k_ver_override) {
    return dspark_verify_batch_impl(toks6_batch, start_positions, B_local, active_mask, verify_lens,
                                    /*single_slot_t12=*/false, gather_sparse_topk, slot_base, nullptr,
                                    k_ver_override, start_layer);
}

Dsv41VerifyResult Dsv41Engine::dspark_verify_batch_impl(const int32_t* toks6_batch, const int32_t* start_positions, int B_local,
                                                       const uint8_t* active_mask, const int32_t* verify_lens,
                                                       bool single_slot_t12, bool gather_sparse_topk, int slot_base,
                                                       const SpecTreeTopology* trees, int k_ver_override,
                                                       int start_layer) {
    drain_c1_engram_prelaunch();
    drain_c1_commit();
    drain_pf_lookahead();
    c1_deferred_ingest_pending_ = false;
    if (slot_base < 0 || (slot_base > 0 && (single_slot_t12 || B_local != 32))) {
        throw std::invalid_argument("dspark_verify_batch_impl: invalid slot_base=" + std::to_string(slot_base));
    }
    const int k_ver = (k_ver_override > 0) ? k_ver_override : (single_slot_t12 ? 12 : k_fold_for_batch(B_local));
    const int B_plan = single_slot_t12 ? 1 : select_verify_plan_batch(B_local, k_ver);
    const int T_act = single_slot_t12 ? 12 : (k_ver * B_local);
    const int T_ver = single_slot_t12 ? 12 : (k_fold_for_batch(B_plan) * B_plan);
    const bool folded_call = !single_slot_t12 && ((B_local != B_plan) || (k_ver != k_fold_for_batch(B_plan)));
    if (B_local <= 0 || B_local > kMaxVerifyBatch || T_ver > kMaxVerifyTokens || T_act > T_ver) {
        throw std::runtime_error("dspark_verify_batch_impl: B_local/T_ver exceeds kMaxVerifyTokens");
    }
    if (!single_slot_t12 && B_local == 6) cov_verify_b6_steps_.fetch_add(1, std::memory_order_relaxed);
    else if (!single_slot_t12 && B_local == 12) cov_verify_b12_steps_.fetch_add(1, std::memory_order_relaxed);
    if (T_ver == 6) cov_verify_t6_steps_.fetch_add(1, std::memory_order_relaxed);
    else if (T_ver == 12) cov_verify_t12_steps_.fetch_add(1, std::memory_order_relaxed);
    else if (T_ver >= 24) cov_verify_t24p_steps_.fetch_add(1, std::memory_order_relaxed);
    if ((B_local > 16 || folded_call) && (!kv_.compact_cmp || !kv_.compact_idx)) {
        throw std::runtime_error("dsv41: folded/FB verify requires compact_cmp and compact_idx (KV-ABI v2)");
    }
    if (!single_slot_t12) {
        for (int b = 0; b < B_local; ++b) {
            const int kv_b = slot_base + b;
            if ((!active_mask || active_mask[b]) && kv_b >= cfg_.max_slots) {
                throw std::out_of_range("dspark_verify_batch_impl: active slot b=" + std::to_string(kv_b) +
                                        " exceeds cfg_.max_slots=" + std::to_string(cfg_.max_slots));
            }
        }
    }
    // Phase 4A W5b CL-5 -> F2 fail-closed guard: when FB128 (B=64) is degraded to F2 (2x FB96),
    // callers MUST run per-slice verify+commit at (B=32, slot_base=0) then (B=32, slot_base=32)
    // (as g2m_server_rpc.cpp does after cross-rank lockstep prepare_fb128_or_degrade()).
    // Running two sequential verifies inside one B=64 call would overwrite half-0's sc_.main_hidden &
    // sc_.comp_ckv_save before dspark_commit_batch runs.
    if (!single_slot_t12 && B_local == 64) {
        if (!prepare_fb128_or_degrade()) {
            throw std::logic_error(
                "dsv41: dspark_verify_batch(B=64) called while FB128 is degraded to F2 (2x FB96); "
                "callers must check prepare_fb128_or_degrade() and execute per-slice verify+commit at B=32 slot_base=0/32");
        }
    }
    if (host_kv_.enabled()) {
        if (single_slot_t12 && kv_.has_solo_region()) {
            // Single-slot T=12 PromptLookup can need up to 12*512=6144 unique sparse rows (> R_dec=4096/2048);
            // keep slot 0 in SoloRegion (16384 rows) to prevent single-batch overflow & C1 K6<->K12 thrashing!
            const bool solo_ok =
                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, 0, KvHbmRegion::Solo, 0, /*active_slots=*/1) &&
                kv_.solo_region_active();
            if (!solo_ok) {
                throw std::runtime_error("dsv41: SoloRegion unavailable for single_slot_t12 verify");
            }
        } else {
            // Release any lingering SoloRegion lease cleanly before multi-slot/Decode verify!
            if (host_kv_.solo_owner_slot() >= 0) {
                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.solo_owner_slot(), KvHbmRegion::Decode);
            }
            const int n_slots = single_slot_t12 ? 1 : B_local;
            for (int b = 0; b < n_slots; ++b) {
                if (!single_slot_t12 && active_mask && !active_mask[b]) continue;
                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, slot_base + b, KvHbmRegion::Decode);
            }
        }
    }
    if (kv_.paged_idx) {
        if (single_slot_t12) {
            if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, 0, start_positions[0], start_positions[0] + 12)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in single_slot_t12 verify");
            }
            if (!ensure_idx_mapped(0, start_positions[0] + 12)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted in single_slot_t12 verify");
            }
        } else {
            for (int b = 0; b < B_local; ++b) {
                if (active_mask && !active_mask[b]) continue;
                const int kv_b = slot_base + b;
                const int map_end = (trees && trees[b].is_gen_tree)
                                        ? std::max(start_positions[b] + k_ver,
                                                   ((start_positions[b] >> 1) + trees[b].n_r2) * 2 + 2)
                                        : (start_positions[b] + k_ver);
                if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_b, start_positions[b], map_end)) {
                    throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in dspark_verify_batch (slot=" +
                                             std::to_string(kv_b) + ", pos=" + std::to_string(start_positions[b]) + ")");
                }
                if (!ensure_idx_mapped(kv_b, map_end)) {
                    throw std::runtime_error("dsv41: paged idx_k pool exhausted in dspark_verify_batch (slot=" +
                                             std::to_string(kv_b) + ", pos=" + std::to_string(start_positions[b]) + ")");
                }
            }
        }
    }
    if (single_slot_t12) {
        prepare_dspark_c1_t12();
    } else {
        prepare_dspark_dp(B_plan);
    }
    int max_p = 0;
    if (single_slot_t12) {
        max_p = int(start_positions[0]);
    } else {
        for (int b = 0; b < B_local; ++b) {
            if (!active_mask || active_mask[b]) {
                max_p = std::max(max_p, int(start_positions[b]));
            }
        }
    }
    // W7.0 FG3b: Unify DP/t12 verify onto canonical cb=3 bounded joint plan (0 redundant cb0..cb2 builds).
    int cb = 3;
    auto& bk = dspark_dp_[dp_bucket_index(B_plan)];
    bk.last_used_seq = ++dp_lru_clock_;
    if (single_slot_t12) {
        ensure_dspark_c1_t12_ctx(cb);
    } else {
        ensure_dspark_dp_ctx(B_plan, cb, k_ver);
        // Phase 6 W2.1 (Topic 2A): Build shared-page Indexer plans BEFORE launching any layer work
        // (when device is idle and no layer plan pointers are live, avoiding mid-layer code_pool mutations).
        if (B_plan >= 2 && cb == 3 && kv_.paged_idx && dp_shared_idx_supported() &&
            kv_.idx_pool.allocator().shared_page_refs() > 0 &&
            (!idx_mme_dp_sh_multi_ || !idx_mme_dp_sh_reuse_)) {
            ensure_dp_shared_idx_plans(dp_bucket_index(B_plan));
        }
        const uint32_t want_sf0 = pack_slot_fold(k_ver, slot_base, 0);
        if (bk.B_local >= 2 && cb == 3 && bk.cur_verify_fold_sf0 != want_sf0) {
            const uint32_t ut_plan = uint32_t(T_ver);
            const uint32_t w_plan = attn_pingpong_wave_w(ut_plan, uint32_t(tp4_heads()));
            const uint32_t nw_plan = ut_plan / w_plan;
            std::vector<DirectPlan*> dirty;
            dirty.reserve(56);
            auto patch_v = [&](DirectPlan* pl) {
                if (!pl) return;
                for (uint32_t wi = 0; wi < nw_plan; ++wi) {
                    pl->patch_srf(int(wi), pack_slot_fold(k_ver, slot_base, int(wi * w_plan)));
                }
                dirty.push_back(pl);
            };
            for (int l = 0; l < 40; ++l) patch_v(bk.verify_pre[l][3].get());
            for (int db = 0; db < 2; ++db) {
                patch_v(bk.verify_pre_r2_db[3][db].get());
                patch_v(bk.verify_pre_r1_db[3][db].get());
                patch_v(bk.verify_pre_idx_a_r1_db[db].get());
                patch_v(bk.verify_pre_idx_b_r2_db[db].get());
                patch_v(bk.verify_pre_idx_b_r1_db[db].get());
            }
            for (int ii = 0; ii < 8; ++ii) {
                patch_v(bk.verify_pre_idx_a[ii].get());
                patch_v(bk.verify_pre_idx_topk[ii].get());
                patch_v(bk.verify_pre_idx_b[ii].get());
            }
            if (!dirty.empty()) rt_.flush_patches(dirty);
            bk.cur_verify_fold_sf0 = want_sf0;
        }
    }
    const double t0 = now_ms();

    const int TG_ver = dp_groups_ * T_ver;
    int32_t toks_pad[kMaxVerifyTokens];
    if (T_act < T_ver) {
        std::memcpy(toks_pad, toks6_batch, sizeof(int32_t) * size_t(T_act));
        std::memset(toks_pad + T_act, 0, sizeof(int32_t) * size_t(T_ver - T_act));
    }
    const int32_t* const toks_upload = (T_act < T_ver) ? toks_pad : toks6_batch;
    if (dfly2_enabled_) std::memcpy(dfly_verify_toks_, toks_upload, sizeof(int32_t) * size_t(T_ver));

    // 1. Compute hashes (~20 us) and launch L1 Engram ASYNC overlapping with verify_embed + L0!
    //    L14 Engram launches right before L1 and overlaps 100% behind L1..L13 (~20 ms >> 1.3 ms)!
    //    When start_layer > 0 (W7-Hybrid YOCO shrink at L21 or L40), L0..start_layer-1 + Engram already ran!
    int64_t h_l1[kMaxVerifyTokens * 24], h_l14[kMaxVerifyTokens * 24];
    int32_t pos_flat[kMaxVerifyTokens];
    int32_t ta_flat[kMaxVerifyTokens];
    if (start_layer > 0) {
        for (int b = 0; b < B_local; ++b) {
            const int32_t act = (!active_mask || active_mask[b]) ? 1 : 0;
            const int32_t vlen = verify_lens ? std::clamp(int(verify_lens[b]), 1, k_ver) : k_ver;
            for (int k = 0; k < k_ver; ++k) {
                pos_flat[b * k_ver + k] = act ? (start_positions[b] + k) : -6;
                ta_flat[b * k_ver + k] = (act && k < vlen) ? 1 : 0;
            }
        }
        for (int t = T_act; t < T_ver; ++t) {
            pos_flat[t] = -6;
            ta_flat[t] = 0;
        }
    } else if (single_slot_t12) {
        if (use_c6_journal_) c6_journal_.begin(0, start_positions[0], comp_hist_[0].size(), toks6_batch, 12);
        auto& hist = comp_hist_[0];
        engram_->push_tokens(hist, start_positions[0], toks6_batch, 12);
        engram_->compute_hashes(0, hist, start_positions[0], 12, h_l1);
        engram_->compute_hashes(1, hist, start_positions[0], 12, h_l14);
        for (int k = 0; k < 12; ++k) {
            pos_flat[k] = start_positions[0] + k;
            ta_flat[k] = 1;
        }
    } else {
        std::memset(h_l1, 0, size_t(T_ver) * 24u * sizeof(int64_t));
        std::memset(h_l14, 0, size_t(T_ver) * 24u * sizeof(int64_t));
        const auto& emeta = engram_->meta();
        std::vector<int32_t> mini;
        if (trees) mini.reserve(4);
        for (int b = 0; b < B_local; ++b) {
            const int32_t* tb = toks6_batch + b * k_ver;
            const int32_t act = (!active_mask || active_mask[b]) ? 1 : 0;
            const bool b_tree = act && trees && trees[b].is_gen_tree;
            const int32_t vlen = verify_lens ? std::clamp(int(verify_lens[b]), 1, k_ver) : k_ver;
            if (b_tree) {
                const int kv_b = slot_base + b;
                if (kv_b >= int(comp_hist_.size())) {
                    throw std::out_of_range("dspark_verify_batch_impl: active slot b exceeds comp_hist_");
                }
                const auto& hist = comp_hist_[size_t(kv_b)];
                const auto& tr = trees[b];
                const int sp = start_positions[b];
                for (int k = 0; k < k_ver; ++k) {
                    const int tk = b * k_ver + k;
                    if (k >= tr.n_nodes) {
                        std::memcpy(h_l1 + size_t(tk) * 24, h_l1 + size_t(b * k_ver) * 24, 24 * sizeof(int64_t));
                        std::memcpy(h_l14 + size_t(tk) * 24, h_l14 + size_t(b * k_ver) * 24, 24 * sizeof(int64_t));
                        pos_flat[tk] = sp + int(tr.dep[k]);
                        ta_flat[tk] = 0;
                        continue;
                    }
                    const int pos_t = sp + int(tr.dep[k]);
                    const int win_len = std::min(4, pos_t + 1);
                    mini.resize(size_t(win_len));
                    int cur = k;
                    int steps_above_root = 0;
                    for (int shift = 0; shift < win_len; ++shift) {
                        int32_t cid = int32_t(emeta.pad_id);
                        if (cur >= 0) {
                            cid = engram_->compress_token(tr.tok[cur]);
                            cur = int(tr.par[cur]);
                        } else {
                            ++steps_above_root;
                            const int src_p = sp - steps_above_root;
                            cid = (src_p >= 0 && src_p < int(hist.size())) ? hist[size_t(src_p)] : -1;
                        }
                        mini[size_t(win_len - 1 - shift)] = cid;
                    }
                    engram_->compute_hashes(0, mini, win_len - 1, 1, h_l1 + size_t(tk) * 24);
                    engram_->compute_hashes(1, mini, win_len - 1, 1, h_l14 + size_t(tk) * 24);
                    pos_flat[tk] = pos_t;
                    ta_flat[tk] = 1;
                }
            } else {
                if (act) {
                    const int kv_b = slot_base + b;
                    if (kv_b >= int(comp_hist_.size())) {
                        throw std::out_of_range("dspark_verify_batch_impl: active slot b exceeds comp_hist_");
                    }
                    auto& hist = comp_hist_[size_t(kv_b)];
                    engram_->push_tokens(hist, start_positions[b], tb, vlen);
                    engram_->compute_hashes(0, hist, start_positions[b], vlen, h_l1 + size_t(b * k_ver) * 24);
                    engram_->compute_hashes(1, hist, start_positions[b], vlen, h_l14 + size_t(b * k_ver) * 24);
                }
                for (int k = 0; k < k_ver; ++k) {
                    pos_flat[b * k_ver + k] = act ? (start_positions[b] + k) : -6;
                    ta_flat[b * k_ver + k] = (act && k < vlen) ? 1 : 0;
                }
            }
        }
        for (int t = T_act; t < T_ver; ++t) {
            pos_flat[t] = -6;
            ta_flat[t] = 0;
        }
    }
    std::future<void> fut_l1;
    if (start_layer == 0) {
        fut_l1 = std::async(std::launch::async, [&]() {
            engram_->prefetch_bf16(0, h_l1, T_ver);
            engram_->gather_bf16(0, h_l1, T_ver, h_engram_l1_->as<uint16_t>());
        });
    }

    int32_t pos_mtree_pad[256] = {};
    const bool use_pos_mtree = (trees != nullptr) && !single_slot_t12;
    const void* pos_src = pos_flat;
    uint32_t pos_bytes = uint32_t(T_ver * 4);
    if (use_pos_mtree) {
        for (int k = 0; k < T_ver; ++k) pos_mtree_pad[k] = pos_flat[k];
        pos_mtree_pad[64] = SpecTreeTopology::kMultiTreePosMagic;
        pos_mtree_pad[65] = (B_local & 0xff) | (6 << 8);
        for (int b = 0; b < B_local; ++b) {
            const bool act = (!active_mask || active_mask[b]);
            if (act && trees[b].is_gen_tree) {
                trees[b].pack_mtree_stream_desc(start_positions[b], pos_mtree_pad + 68 + b * 16);
            }
        }
        pos_src = pos_mtree_pad;
        pos_bytes = uint32_t(sizeof(pos_mtree_pad));
    }
    const uint64_t active_pos_buf = use_pos_mtree ? sc_.tree_pos_buf : sc_.pos_buf;
    if (start_layer == 0) {
        DirectRuntime::PdmaH2D h2ds[3] = {
            {toks_upload, sc_.tok_ids, uint32_t(T_ver * 4)},
            {pos_src, active_pos_buf, pos_bytes},
            {ta_flat, sc_.tok_active, uint32_t(T_ver * 4)},
        };
        rt_.pdma_h2d_scatter_sync(h2ds);
        bk.verify_embed->run();
    } else if (start_layer < 40) {
        DirectRuntime::PdmaH2D h2ds[2] = {
            {pos_src, active_pos_buf, pos_bytes},
            {ta_flat, sc_.tok_active, uint32_t(T_ver * 4)},
        };
        rt_.pdma_h2d_scatter_sync(h2ds);
        if (start_layer == 21 && bk.verify_post_moe_db[0] != nullptr) {
            ensure_dspark_dp_l21_seam(bk, T_ver);
            bk.l21_seam->run();
        }
    }
    // P0-1: Patch kTagPosBuf (and wave-offset tags) onto every plan executable in this verify call.
    // Idempotent no-op in steady state (zero ECB dirty, zero flush, +0 B code_pool).
    {
        for (int l = 0; l < 40; ++l) {
            if (single_slot_t12) {
                patch_plan_pos_buf(dspark_c1_.verify_pre_t12[l][cb].get(), active_pos_buf);
            } else {
                patch_plan_pos_buf(bk.verify_pre[l][cb].get(), active_pos_buf);
            }
        }
        for (int p = 0; p < 2; ++p) {
            if (single_slot_t12) {
                patch_plan_pos_buf(dspark_c1_.verify_pre_t12_r2_db[cb][p].get(), active_pos_buf);
                patch_plan_pos_buf(dspark_c1_.verify_pre_t12_r1_db[cb][p].get(), active_pos_buf);
            } else {
                patch_plan_pos_buf(bk.verify_pre_r2_db[cb][p].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_r1_db[cb][p].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_idx_a_r1_db[p].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_idx_b_r2_db[p].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_idx_b_r1_db[p].get(), active_pos_buf);
            }
        }
        for (int ii = 0; ii < 8; ++ii) {
            if (single_slot_t12) {
                patch_plan_pos_buf(dspark_c1_.verify_pre_t12_idx_topk[ii].get(), active_pos_buf);
                patch_plan_pos_buf(dspark_c1_.verify_pre_t12_idx_b[ii].get(), active_pos_buf);
            } else {
                patch_plan_pos_buf(bk.verify_pre_idx_a[ii].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_idx_topk[ii].get(), active_pos_buf);
                patch_plan_pos_buf(bk.verify_pre_idx_b[ii].get(), active_pos_buf);
            }
            patch_plan_pos_buf(dspark_c1_.idx_mme_t6_4096[ii].get(), active_pos_buf);
        }
        patch_plan_pos_buf(dspark_c1_.idx_mme_t6_pruned.get(), active_pos_buf);
        for (int bi = 0; bi < 2; ++bi) {
            patch_plan_pos_buf(dspark_c1_.idx_mme_t6_64k[bi].get(), active_pos_buf);
            patch_plan_pos_buf(dspark_c1_.idx_tail_t6[bi].get(), active_pos_buf);
            patch_plan_pos_buf(dspark_c1_.idx_topk_stream_t6[bi].get(), active_pos_buf);
            patch_plan_pos_buf(dp_idx_cand_mme_t8_[bi].get(), active_pos_buf);
        }
        patch_plan_pos_buf(dp_idx_cand_mme_t4_.get(), active_pos_buf);
        patch_plan_pos_buf(idx_mme_dp_sh_multi_.get(), active_pos_buf);
        patch_plan_pos_buf(idx_mme_dp_sh_reuse_.get(), active_pos_buf);
        for (int ki = 0; ki < kNumDpIdxK; ++ki) {
            for (int bi = 0; bi < 3; ++bi) {
                patch_plan_pos_buf(idx_mme_dp_seg_[ki][bi].get(), active_pos_buf);
            }
        }
    }

    std::future<void> fut_l14;
    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_t2_dp = (dp_comm_ && dp_comm_->tier() == 2 && dp_comm_->hw_chain_supported());
    const bool use_t2_all = use_t2 && (!is_dp2_tp4() || (use_t2_tp && use_t2_dp));
    const bool use_t6_mme = !single_slot_t12 && (B_plan == 1) && (cb == 3) && (bk.verify_pre_idx_a[0] != nullptr);
    const int dp_k_idx = dp_mme_idx_k_index(k_ver);
    const bool use_dp_mme = !single_slot_t12 && (B_plan >= 2) && (cb == 3) && (bk.verify_pre_idx_a[0] != nullptr) &&
                            (dp_k_idx >= 0) && (idx_mme_dp_seg_[dp_k_idx][0] != nullptr) &&
                            (dp_idx_cand_mme_t8_[0] != nullptr);
    const int start_pos0 = start_positions[0];
    if (use_t6_mme && kv_.index_mirror) {
        ensure_idx_mirror(0, start_pos0);
    } else if (!single_slot_t12 && B_local > 1 && kv_.index_mirror) {
        idx_mirror_slot_ = -1;
    }
    const uint32_t c1_isc_st = dsv41_c1_idx_scores_stride(use_route3b_, sc_.idx_scores_stride, sc_.idx_scores_stride_dp);
    const bool c1_has_r3b = dsv41_c1_has_r3b_tail(use_route3b_, sc_.idx_scores_stride_dp);
    const uint32_t c1_strm_cap = dsv41_c1_stream_idx_seg_cap(kv_.stream_idx_mirror, c1_isc_st, c1_has_r3b);
    const bool fast_4k_mme = use_t6_mme && !kv_.stream_idx_mirror && !use_route1c_ && (start_pos0 + kVerifyK <= 4096);
    bool pre_patched_t6_scorer[4] = {false, false, false, false};
    bool all_t6_prepatched = fast_4k_mme;
    auto patch_t6_128k = [&](int slot, uint64_t ik_base, int ratio, uint32_t base_k, uint32_t n_tiles, uint32_t max_cmp_l,
                             bool local_mir = false, int kv_owner = 3, int kv_slot = 0, int layer_l = 20,
                             bool do_stream = false) {
        auto& pl = *dspark_c1_.idx_mme_t6_64k[slot];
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
        auto& pl = *dspark_c1_.idx_tail_t6[slot];
        pl.patch_addr(0, ik_base);
        pl.patch_srf(0, uint32_t(ratio));
        pl.patch_srf(2, j_start << 2);
    };
    auto patch_dp_r1c_4096 = [&](int ii, int kv_owner, int phys, int l) {
        DirectPlan* p4k = dspark_c1_.idx_mme_t6_4096[ii].get();
        p4k->patch_addr(0, r1c_f8_addr(phys));
        p4k->patch_addr(1, r1c_ksc_addr(phys));
        if (kv_.paged_idx) p4k->patch_addr(2, kv_.idx_pool.pt_dev_addr(kv_owner));
        p4k->patch_srf(66, dsv41_c1_idx_reduce_flags(
                               use_route3b_, /*use_route1c=*/true, cfg_.route3b_l20_only,
                               sc_.idx_scores_stride_dp, l, /*do_stream=*/false));
    };
    int dp_r1c_l20_1p_phys = -1, dp_r1c_l20_1p_clen = -1;
    // Phase 7 W2.1-A: Mirror dspark_verify_c1's pre-patched 4x4 MiB stream_idx_mirror slices into B_local=1 verify!
    if (use_t6_mme && !host_kv_.enabled() && !use_route1c_) {
        DirectPlan* pre_flush[10];
        int n_pf = 0;
        uint32_t pre_mme_m = 0u, pre_tail_m = 0u;
        bool all_ok = true;
        static constexpr int kIdxSrcLayers[4] = {2, 8, 14, 20};
        for (int k = 0; k < 4; ++k) {
            const int sl = kIdxSrcLayers[k];
            const int ii_s = index_source_ordinal(sl);
            const int ratio = Dsv41KvCache::compress_ratio(sl);
            const int kv_owner = Dsv41KvCache::kv_owner_slot(sl);
            const int clen = (ratio == 2) ? ((start_pos0 + kVerifyK) >> 1) : (start_pos0 + kVerifyK);
            if (clen <= kIdxTopK) continue;
            const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
            const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
            if (need_mir_stream) { all_ok = false; continue; }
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
                    pre_flush[n_pf++] = dspark_c1_.idx_tail_t6[slot].get();
                    pre_tail_m |= (1u << slot);
                    pre_patched_t6_scorer[kv_owner] = true;
                } else {
                    all_ok = false;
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
                    patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, /*local_mir=*/use_mir_slice,
                                  kv_owner, 0, sl, /*do_stream=*/false);
                    pre_flush[n_pf++] = dspark_c1_.idx_mme_t6_64k[slot].get();
                    pre_mme_m |= (1u << slot);
                    if (rem > 0u) {
                        patch_t6_tail(slot, ik_base, ratio, mme_end);
                        pre_flush[n_pf++] = dspark_c1_.idx_tail_t6[slot].get();
                        pre_tail_m |= (1u << slot);
                    }
                    pre_patched_t6_scorer[kv_owner] = true;
                } else {
                    all_ok = false;
                }
            }
        }
        if (n_pf > 0) {
            rt_.flush_patches(std::span<DirectPlan* const>(pre_flush, size_t(n_pf)));
        }
        all_t6_prepatched = all_ok;
    }
    const bool big_mme = use_t6_mme && !all_t6_prepatched;
    auto run_dp_t6_stream_idx = [&](DirectPlan* pl_a, int l, int kv_owner, int ratio, int clen,
                                    uint64_t ik_base, uint32_t max_cmp_l) -> bool {
        const bool do_stream = use_pf_stream_idx_ && (clen > int(c1_strm_cap));
        const uint32_t seg_sz = do_stream ? 65536u : c1_strm_cap;
        const uint32_t n_segs = do_stream ? ((uint32_t(clen) + 65535u) >> 16) : 1u;
        for (uint32_t seg = 0u; seg < n_segs; ++seg) {
            const uint32_t k_seg = seg << 16;
            const uint32_t seg_len = std::min<uint32_t>(seg_sz, uint32_t(clen) - k_seg);
            uint32_t mme_end_loc = (seg_len / 8192u) * 8192u;
            uint32_t rem_loc = seg_len - mme_end_loc;
            if (do_stream || kv_.stream_idx_mirror || rem_loc > 512u || mme_end_loc == 0u) {
                mme_end_loc = ((seg_len + 8191u) / 8192u) * 8192u;
                rem_loc = 0u;
            }
            if (use_route1c_) {
                const int ii_r1c = index_source_ordinal(l);
                const bool use_4k = (seg == 0u) && (n_segs == 1u) && (ii_r1c >= 0) &&
                                    dsv41_c1_route1c_use_4k_fast_path(use_route1c_, clen,
                                                                      dspark_c1_.idx_mme_t6_4096[ii_r1c] != nullptr);
                if (use_4k || (seg == 0u && n_segs == 1u && clen <= 8192)) {
                    DirectPlan* iq_p = r1c_ensure_iq_plan(kVerifyK);
                    DirectPlan* unp_p = nullptr;
                    const int phys = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
                    const bool need_unpack = (l <= 20) || (phys < 0) || (phys != dp_r1c_l20_1p_phys) || (clen != dp_r1c_l20_1p_clen);
                    if (need_unpack) {
                        unp_p = r1c_prepare_unpack_c1_plan(kv_owner, 0, 0u, clen, phys, ratio, active_pos_buf);
                        if (unp_p != nullptr) {
                            r1c_cache_.mark_invalid(phys);
                            ++r1c_tail_unpacks_;
                            ++r1c_c1_calls_;
                            if (l == 20 && phys >= 0) {
                                dp_r1c_l20_1p_phys = phys;
                                dp_r1c_l20_1p_clen = clen;
                            }
                        }
                    }
                    DirectPlan* dirty[2];
                    size_t nd = 0;
                    if (unp_p) dirty[nd++] = unp_p;
                    if (use_4k) {
                        patch_dp_r1c_4096(ii_r1c, kv_owner, phys, l);
                        dirty[nd++] = dspark_c1_.idx_mme_t6_4096[ii_r1c].get();
                    } else {
                        patch_t6_128k(0, ik_base, ratio, 0u, 1u, max_cmp_l, true, kv_owner, 0, l, /*do_stream=*/false);
                        dirty[nd++] = dspark_c1_.idx_mme_t6_64k[0].get();
                    }
                    if (nd > 0) rt_.flush_patches(std::span<DirectPlan* const>(dirty, nd));
                    DirectPlan* arr[5];
                    int na = 0;
                    if (pl_a) arr[na++] = pl_a;
                    if (iq_p) arr[na++] = iq_p;
                    if (unp_p) arr[na++] = unp_p;
                    arr[na++] = use_4k ? dspark_c1_.idx_mme_t6_4096[ii_r1c].get() : dspark_c1_.idx_mme_t6_64k[0].get();
                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                    continue;
                }
                const uint32_t n_tiles = (seg_len + 8191u) / 8192u;
                if (seg == 0u && pl_a) pl_a->run();
                r1c_run_c1_prepare(kv_owner, 0, k_seg, n_tiles, clen, ratio, /*run_iq=*/(seg == 0u));
                patch_t6_128k(0, ik_base, ratio, k_seg, n_tiles, max_cmp_l, true, kv_owner, 0, l, do_stream);
                DirectPlan* arr[4];
                int na = 0;
                arr[na++] = dspark_c1_.idx_mme_t6_64k[0].get();
                if (do_stream) {
                    const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                    dspark_c1_.idx_topk_stream_t6[0]->patch_srf(0, uint32_t(ratio));
                    dspark_c1_.idx_topk_stream_t6[0]->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                    arr[na++] = dspark_c1_.idx_topk_stream_t6[0].get();
                }
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                continue;
            }
            patch_t6_128k(0, ik_base, ratio, k_seg, mme_end_loc / 8192u, max_cmp_l, kv_.stream_idx_mirror,
                          kv_owner, 0, l, do_stream);
            DirectPlan* arr[6];
            int na = 0;
            if (seg == 0u) arr[na++] = pl_a;
            if (kv_.stream_idx_mirror) {
                patch_idx_unpack_seg(kv_owner, 0, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                arr[na++] = idx_unpack_seg_[0].get();
            }
            arr[na++] = dspark_c1_.idx_mme_t6_64k[0].get();
            if (rem_loc > 0u) {
                patch_t6_tail(0, ik_base, ratio, k_seg + mme_end_loc);
                arr[na++] = dspark_c1_.idx_tail_t6[0].get();
            }
            if (do_stream) {
                const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                dspark_c1_.idx_topk_stream_t6[0]->patch_srf(0, uint32_t(ratio));
                dspark_c1_.idx_topk_stream_t6[0]->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                arr[na++] = dspark_c1_.idx_topk_stream_t6[0].get();
            }
            rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
        }
        return do_stream;
    };
    auto ingest_dp_positions_async = [&](int l) -> uint32_t {
        if (!host_kv_.enabled()) return 0u;
        const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
        if (kv_src_l < 0) return 0u;
        const int ratio = Dsv41KvCache::compress_ratio(l);
        if (single_slot_t12) {
            return host_kv_.ingest_positions_batch_async(rt_, kv_, kv_src_l, 0, nullptr, pos_flat, 1, 12, ratio);
        }
        return host_kv_.ingest_positions_batch_async(rt_, kv_, kv_src_l, slot_base, active_mask, pos_flat, B_local,
                                                     k_ver, ratio);
    };
    auto ingest_dp_positions = [&](int l) {
        const uint32_t c = ingest_dp_positions_async(l);
        if (c > 0u) rt_.wait_host_credits(c);
    };
    struct DpSharedPageGrp {
        int phys_pg = -1;
        int rep_slot = -1;
        uint32_t k_base = 0u;
        int slot_cnt = 0;
        DpIdxPageJob first_job{};
        int n_toks = 0;
        int toks[128]{};
    };
    std::vector<DpIdxPageJob> dp_dense_jobs;
    std::vector<DpIdxPageJob> dp_solo_jobs;
    std::vector<DpSharedPageGrp> dp_sh_grps;
    std::vector<int> dp_sh_multi_idx;
    std::vector<int> dp_sh_reuse_idx;
    std::vector<int> dp_phys_to_grp;
    std::vector<int> dp_touched_phys;
    dp_dense_jobs.reserve(512);
    dp_solo_jobs.reserve(512);
    dp_sh_grps.reserve(64);
    dp_sh_multi_idx.reserve(64);
    dp_sh_reuse_idx.reserve(64);
    dp_touched_phys.reserve(64);
    if (kv_.paged_idx && kv_.idx_pool.active()) {
        dp_phys_to_grp.assign(size_t(kv_.idx_pool.total_frames()), -1);
    }

    auto make_flex_opt_mask = [](int n_tiles, int max_tiles = 8) -> uint64_t {
        uint64_t mask = (1ull << n_tiles) - 1ull;
        const int lim = std::min(n_tiles, max_tiles - 2);
        for (int ti = 0; ti < lim; ++ti) {
            if (ti + 2 < n_tiles) mask |= (1ull << (max_tiles + ti));
            else                  mask |= (1ull << (2 * max_tiles + ti));
        }
        return mask;
    };
    auto pack_tmap16 = [](const int* toks, int n, uint32_t out[4]) {
        out[0] = out[1] = out[2] = out[3] = 0xffffffffu;
        const int lim = std::min(n, 16);
        for (int i = 0; i < lim; ++i) {
            const uint32_t v = uint32_t(toks[i]) & 0xffu;
            const int g = i >> 2;
            const int sh = (i & 3) << 3;
            out[g] = (out[g] & ~(0xffu << sh)) | (v << sh);
        }
    };
    auto patch_dp_mme_seg = [&](int bi, int kv_owner, int ratio, const DpIdxPageJob* jobs, int n_tiles, int layer_l = -1) {
        patch_dp_mme_seg_plan(dp_k_idx, bi, k_ver, kv_owner, ratio, active_pos_buf, jobs, n_tiles, layer_l);
    };
    auto patch_dp_sh_multi = [&](int kv_owner, int ratio, const int* grp_ids, int n_tiles, int layer_l = -1) {
        auto& pl = *idx_mme_dp_sh_multi_;
        patch_plan_pos_buf(&pl, active_pos_buf);
        pl.set_opt_mask(make_flex_opt_mask(n_tiles));
        pl.patch_addr(8, kv_.idx_pool.pt_dev_addr(kv_owner));
        pl.patch_srf(16, uint32_t(ratio));  // k_cnt = 0 (unconditional 8192-row unpack)
        pl.patch_srf(17, 0u);
        for (int ti = 0; ti < n_tiles; ++ti) {
            const auto& g = dp_sh_grps[size_t(grp_ids[ti])];
            pl.patch_srf(ti, g.k_base);
            pl.patch_srf(8 + ti, uint32_t(g.rep_slot & 0xffff) << 16);
            pl.patch_srf(20 + ti, (uint32_t(g.rep_slot & 0xffff) << 8) | uint32_t(ratio & 0xff));
            uint32_t tm[4];
            pack_tmap16(g.toks, g.n_toks, tm);
            for (int w = 0; w < 4; ++w) pl.patch_srf(32 + 4 * ti + w, tm[w]);
        }
        if (rt_.device_tick_enabled() && layer_l >= 0) {
            pl.rebind_tick_slots("dp_idx_sh_L" + std::to_string(layer_l));
        }
    };
    auto patch_dp_sh_reuse = [&](int kv_owner, int ratio, const DpSharedPageGrp& g, int tok_off, int n_tok, int layer_l = -1) {
        auto& pl = *idx_mme_dp_sh_reuse_;
        patch_plan_pos_buf(&pl, active_pos_buf);
        const int n_rounds = (n_tok + 15) / 16;
        pl.set_opt_mask(make_flex_opt_mask(n_rounds));
        pl.patch_addr(8, kv_.idx_pool.pt_dev_addr(kv_owner));
        pl.patch_srf(0, g.k_base);
        pl.patch_srf(1, uint32_t(g.rep_slot & 0xffff) << 16);
        pl.patch_srf(2, uint32_t(ratio));
        pl.patch_srf(3, (uint32_t(g.rep_slot & 0xffff) << 8) | uint32_t(ratio & 0xff));
        pl.patch_srf(4, 0u);
        for (int ri = 0; ri < n_rounds; ++ri) {
            const int cnt = std::min(16, n_tok - ri * 16);
            uint32_t tm[4];
            pack_tmap16(g.toks + tok_off + ri * 16, cnt, tm);
            for (int w = 0; w < 4; ++w) pl.patch_srf(32 + 4 * ri + w, tm[w]);
        }
        if (rt_.device_tick_enabled() && layer_l >= 0) {
            pl.rebind_tick_slots("dp_idx_sh_L" + std::to_string(layer_l));
        }
    };
    auto patch_dp_cand_mme = [&](DirectPlan& pl, int t_off, int n_tok, int layer_l = -1) {
        patch_dp_cand_mme_plan(pl, k_ver, slot_base, active_pos_buf, t_off, n_tok, layer_l);
    };
    struct DpIdxProf {
        double pre_a_ms = 0.0;
        double mme_ms = 0.0;
        double topk_ms = 0.0;
        int dense_pages = 0;
        int pruned_toks = 0;
    };
    auto run_dp_mme_idx_stage = [&](int l, DirectPlan* pl_a, DirectPlan* tail_pl, bool signal_hcl,
                                    DpIdxProf* prof_out = nullptr,
                                    std::span<DirectPlan* const> extra_flush = {},
                                    uint32_t* out_pending_chain = nullptr) -> uint64_t {
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        dp_dense_jobs.clear();
        uint32_t pruned_t8_mask = 0u;
        bool has_p4_tail = false;
        int pruned_tok_cnt = 0;
        for (int b = 0; b < B_local; ++b) {
            if (active_mask && !active_mask[b]) continue;
            const int p_lo = start_positions[b];
            const int p_hi = p_lo + k_ver - 1;
            const int clen_lo = (ratio == 2) ? ((p_lo + 1) >> 1) : (p_lo + 1);
            const int clen_hi = (trees && trees[b].is_gen_tree)
                                    ? ((ratio == 2) ? ((p_lo >> 1) + trees[b].n_r2) : (p_lo + trees[b].n_nodes))
                                    : ((ratio == 2) ? ((p_hi + 1) >> 1) : (p_hi + 1));
            if (clen_hi <= kIdxTopK) continue;
            if (l <= 20) {
                for (uint32_t kb = 0u; kb < uint32_t(clen_hi); kb += 8192u) {
                    dp_dense_jobs.push_back({slot_base + b, b * k_ver, kb});
                }
            } else {
                if (clen_lo <= 16384) {
                    const uint32_t lim = std::min<uint32_t>(uint32_t(clen_hi), 16384u);
                    for (uint32_t kb = 0u; kb < lim; kb += 8192u) {
                        dp_dense_jobs.push_back({slot_base + b, b * k_ver, kb});
                    }
                }
                if (clen_hi > 16384) {
                    for (int k = 0; k < k_ver; ++k) {
                        if (p_lo + k + 1 > 16384) {
                            const int tk = b * k_ver + k;
                            if (T_ver == 12 && tk >= 8) has_p4_tail = true;
                            else pruned_t8_mask |= (1u << (tk >> 3));
                            ++pruned_tok_cnt;
                        }
                    }
                }
            }
        }
        int pruned_t8_offs[16];
        int n_p8 = 0;
        for (int ci = 0; ci < 16; ++ci) {
            if ((pruned_t8_mask >> ci) & 1u) pruned_t8_offs[n_p8++] = ci * 8;
        }
        tail_pl->set_opt_mask(~uint64_t(0));

        // Phase 6 W2.1 (Topic 2A): O(N) grouping of dp_dense_jobs by shared physical page (phys_pg).
        // Zero overhead fast path when shared_page_refs() == 0 (disjoint prompts stay 100% on G==1 path).
        dp_solo_jobs.clear();
        dp_sh_grps.clear();
        dp_sh_multi_idx.clear();
        dp_sh_reuse_idx.clear();
        const bool try_shared = kv_.paged_idx && dp_shared_idx_supported() &&
                                (T_ver <= 128) && (dp_dense_jobs.size() >= 2u) &&
                                (kv_.idx_pool.allocator().shared_page_refs() > 0) &&
                                !dp_phys_to_grp.empty() && !use_route3b_ && !use_route1c_;
        if (try_shared) {
            const auto& alloc = kv_.idx_pool.allocator();
            dp_touched_phys.clear();
            for (const auto& jb : dp_dense_jobs) {
                const int pg_idx = int(jb.k_base >> 13);
                const int phys = kv_.idx_pool.phys_frame(kv_owner, jb.slot_b, pg_idx);
                if (phys < 0 || phys >= int(dp_phys_to_grp.size()) || alloc.refcnt_of(phys) <= 1u) {
                    dp_solo_jobs.push_back(jb);
                    continue;
                }
                int gi = dp_phys_to_grp[size_t(phys)];
                if (gi < 0) {
                    gi = int(dp_sh_grps.size());
                    dp_phys_to_grp[size_t(phys)] = gi;
                    dp_touched_phys.push_back(phys);
                    DpSharedPageGrp g{};
                    g.phys_pg = phys;
                    g.rep_slot = jb.slot_b;
                    g.k_base = jb.k_base;
                    g.first_job = jb;
                    dp_sh_grps.push_back(g);
                }
                auto& g = dp_sh_grps[size_t(gi)];
                ++g.slot_cnt;
                const int b_loc = jb.slot_b - slot_base;
                const int p0 = start_positions[b_loc];
                for (int k = 0; k < k_ver; ++k) {
                    const int clen_k = (trees && trees[b_loc].is_gen_tree)
                                           ? ((ratio == 2) ? ((p0 >> 1) + int(trees[b_loc].r2_clen_delta[k])) : (p0 + k + 1))
                                           : ((ratio == 2) ? ((p0 + k + 1) >> 1) : (p0 + k + 1));
                    if (uint32_t(clen_k) > jb.k_base && g.n_toks < 128) {
                        g.toks[g.n_toks++] = jb.t_base + k;
                    }
                }
            }
            for (int phys : dp_touched_phys) dp_phys_to_grp[size_t(phys)] = -1;
            for (int gi = 0; gi < int(dp_sh_grps.size()); ++gi) {
                const auto& g = dp_sh_grps[size_t(gi)];
                if (g.slot_cnt < 2 || g.n_toks < 2) {
                    dp_solo_jobs.push_back(g.first_job);
                } else if (g.n_toks <= 16) {
                    dp_sh_multi_idx.push_back(gi);
                } else {
                    dp_sh_reuse_idx.push_back(gi);
                }
            }
            if (!dp_sh_multi_idx.empty() || !dp_sh_reuse_idx.empty()) {
                if (!idx_mme_dp_sh_multi_ || !idx_mme_dp_sh_reuse_) {
                    // Fail-closed fallback if plans unavailable (built pre-step above, never mid-layer!)
                    dp_sh_multi_idx.clear();
                    dp_sh_reuse_idx.clear();
                    dp_solo_jobs = dp_dense_jobs;
                } else {
                    for (int gi : dp_sh_multi_idx) {
                        ++shared_idx_stats_.batched_pages;
                        shared_idx_stats_.batched_slot_pages += uint64_t(dp_sh_grps[size_t(gi)].slot_cnt);
                        shared_idx_stats_.batched_tokens += uint64_t(dp_sh_grps[size_t(gi)].n_toks);
                    }
                    for (int gi : dp_sh_reuse_idx) {
                        ++shared_idx_stats_.batched_pages;
                        shared_idx_stats_.batched_slot_pages += uint64_t(dp_sh_grps[size_t(gi)].slot_cnt);
                        shared_idx_stats_.batched_tokens += uint64_t(dp_sh_grps[size_t(gi)].n_toks);
                    }
                    shared_idx_stats_.single_pages += uint64_t(dp_solo_jobs.size());
                }
            } else {
                shared_idx_stats_.single_pages += uint64_t(dp_solo_jobs.size());
            }
        } else {
            dp_solo_jobs = dp_dense_jobs;
            shared_idx_stats_.single_pages += uint64_t(dp_solo_jobs.size());
        }

        bool extra_flushed = extra_flush.empty();
        auto flush_with_extra = [&](DirectPlan* const* arr, int na) {
            if (extra_flushed) return;
            extra_flushed = true;
            DirectPlan* fl[10];
            size_t nf = 0;
            for (int i = 0; i < na && nf < 10; ++i) {
                if (arr[i]) fl[nf++] = arr[i];
            }
            for (DirectPlan* ep : extra_flush) {
                if (ep && nf < 10) fl[nf++] = ep;
            }
            rt_.flush_patches_fence63(std::span<DirectPlan* const>(fl, nf));
        };

        auto run_shared_groups_prof = [&]() {
            for (size_t ri = 0; ri < dp_sh_reuse_idx.size(); ++ri) {
                const auto& g0 = dp_sh_grps[size_t(dp_sh_reuse_idx[ri])];
                patch_dp_sh_reuse(kv_owner, ratio, g0, 0, g0.n_toks);
                DirectPlan* p0 = idx_mme_dp_sh_reuse_.get();
                ++shared_idx_stats_.reuse_plan_runs;
                rt_.run_chain(std::span<DirectPlan* const>(&p0, 1u));
            }
            size_t mi = 0;
            while (mi < dp_sh_multi_idx.size()) {
                const int take = int(std::min<size_t>(8u, dp_sh_multi_idx.size() - mi));
                patch_dp_sh_multi(kv_owner, ratio, dp_sh_multi_idx.data() + mi, take);
                DirectPlan* p0 = idx_mme_dp_sh_multi_.get();
                ++shared_idx_stats_.multi_plan_runs;
                rt_.run_chain(std::span<DirectPlan* const>(&p0, 1u));
                mi += size_t(take);
            }
        };

        std::vector<int> r1c_tail_idx;
        std::vector<int> r1c_clens;
        if (use_route1c_ && !dp_solo_jobs.empty()) {
            const size_t nj = dp_solo_jobs.size();
            std::vector<int> r1c_slots(nj);
            std::vector<uint32_t> r1c_kb(nj);
            std::vector<int> r1c_plo(nj);
            r1c_clens.resize(nj);
            for (size_t i = 0; i < nj; ++i) {
                const auto& jb = dp_solo_jobs[i];
                const int b_loc = jb.slot_b - slot_base;
                const int p0 = start_positions[b_loc];
                const int p_hi = p0 + k_ver - 1;
                r1c_slots[i] = jb.slot_b;
                r1c_kb[i] = jb.k_base;
                r1c_plo[i] = (ratio == 2) ? (p0 >> 1) : p0;
                r1c_clens[i] = (trees && trees[b_loc].is_gen_tree)
                                   ? ((ratio == 2) ? ((p0 >> 1) + trees[b_loc].n_r2) : (p0 + trees[b_loc].n_nodes))
                                   : ((ratio == 2) ? ((p_hi + 1) >> 1) : (p_hi + 1));
            }
            r1c_ensure_pages(kv_owner, r1c_slots.data(), r1c_kb.data(), r1c_plo.data(), r1c_clens.data(),
                             int(nj), r1c_tail_idx);
        }
        auto run_r1c_post_a = [&]() {
            if (!use_route1c_) return;
            if (DirectPlan* iq_p = r1c_ensure_iq_plan(T_ver)) iq_p->run();
            for (int ti : r1c_tail_idx) {
                const auto& jb = dp_solo_jobs[size_t(ti)];
                const int phys = kv_.idx_pool.phys_frame(kv_owner, jb.slot_b, int(jb.k_base >> 13));
                const int n_rows = std::min(8192, std::max(0, r1c_clens[size_t(ti)] - int(jb.k_base)));
                if (n_rows > 0 && phys >= 0) {
                    r1c_run_unpack_job(kv_owner, jb.slot_b, jb.k_base, n_rows, phys, ratio);
                    ++r1c_tail_unpacks_;
                }
            }
            ++r1c_dp_calls_;
        };

        if (prof_out) {
            prof_out->dense_pages = int(dp_dense_jobs.size());
            prof_out->pruned_toks = pruned_tok_cnt;
            const double ta0 = now_ms();
            flush_with_extra(&pl_a, 1);
            pl_a->run();
            run_r1c_post_a();
            const double tm0 = now_ms();
            prof_out->pre_a_ms = tm0 - ta0;
            run_shared_groups_prof();
            size_t di = 0;
            const int f_full = dp_idx_seg_full_tiles_[dp_k_idx];
            const int f_flex = dp_idx_seg_flex_tiles_[dp_k_idx];
            const bool has_full_b = (idx_mme_dp_seg_[dp_k_idx][2] != nullptr);
            while (di < dp_solo_jobs.size()) {
                const size_t rem = dp_solo_jobs.size() - di;
                DirectPlan* arr[2];
                int na = 0;
                if (has_full_b && rem >= size_t(2 * f_full)) {
                    patch_dp_mme_seg(1, kv_owner, ratio, dp_solo_jobs.data() + di, f_full);
                    patch_dp_mme_seg(2, kv_owner, ratio, dp_solo_jobs.data() + di + size_t(f_full), f_full);
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][1].get();
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][2].get();
                    di += size_t(2 * f_full);
                } else if (rem > size_t(f_full)) {
                    const int n0 = int(std::min<size_t>(size_t(f_flex), rem - size_t(f_full)));
                    patch_dp_mme_seg(1, kv_owner, ratio, dp_solo_jobs.data() + di, f_full);
                    patch_dp_mme_seg(0, kv_owner, ratio, dp_solo_jobs.data() + di + size_t(f_full), n0);
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][1].get();
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][0].get();
                    di += size_t(f_full + n0);
                } else if (rem == size_t(f_full)) {
                    patch_dp_mme_seg(1, kv_owner, ratio, dp_solo_jobs.data() + di, f_full);
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][1].get();
                    di += size_t(f_full);
                } else {
                    const int n0 = int(std::min<size_t>(size_t(f_flex), rem));
                    patch_dp_mme_seg(0, kv_owner, ratio, dp_solo_jobs.data() + di, n0);
                    arr[na++] = idx_mme_dp_seg_[dp_k_idx][0].get();
                    di += size_t(n0);
                }
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            }
            int pi = 0;
            while (pi < n_p8) {
                DirectPlan* arr[3];
                int na = 0;
                patch_dp_cand_mme(*dp_idx_cand_mme_t8_[0], pruned_t8_offs[pi++], 8);
                arr[na++] = dp_idx_cand_mme_t8_[0].get();
                if (pi < n_p8) {
                    patch_dp_cand_mme(*dp_idx_cand_mme_t8_[1], pruned_t8_offs[pi++], 8);
                    arr[na++] = dp_idx_cand_mme_t8_[1].get();
                }
                if (pi >= n_p8 && has_p4_tail) {
                    patch_dp_cand_mme(*dp_idx_cand_mme_t4_, 8, 4);
                    arr[na++] = dp_idx_cand_mme_t4_.get();
                    has_p4_tail = false;
                }
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            }
            if (has_p4_tail) {
                patch_dp_cand_mme(*dp_idx_cand_mme_t4_, 8, 4);
                dp_idx_cand_mme_t4_->run();
            }
            const double tk0 = now_ms();
            prof_out->mme_ms = tk0 - tm0;
            uint64_t seq = 0ull;
            if (signal_hcl) {
                seq = rt_.submit_plan_signal_hcl(*tail_pl, /*also_fence63=*/true, /*also_host=*/false);
            } else {
                tail_pl->run();
            }
            prof_out->topk_ms = now_ms() - tk0;
            return seq;
        }

        auto exec_chain = [&](DirectPlan** arr, int na, bool is_final_all) -> uint64_t {
            if (!extra_flushed) flush_with_extra(arr, na);
            else rt_.flush_patches_fence63(std::span<DirectPlan* const>(arr, size_t(na)));
            if (is_final_all && signal_hcl) {
                return rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)),
                                                   /*also_fence63=*/true, /*also_host=*/false);
            }
            rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            return 0ull;
        };
        const bool has_pruned = (n_p8 > 0 || has_p4_tail);
        const bool has_any_dense = !dp_sh_reuse_idx.empty() || !dp_sh_multi_idx.empty() || !dp_solo_jobs.empty();
        if (!has_any_dense && !has_pruned) {
            DirectPlan* arr[2] = {pl_a, tail_pl};
            return exec_chain(arr, 2, true);
        }
        bool need_a = true;
        if (use_route1c_) {
            flush_with_extra(&pl_a, 1);
            pl_a->run();
            run_r1c_post_a();
            need_a = false;
        }
        uint64_t seq = 0ull;
        size_t ri = 0;
        while (ri < dp_sh_reuse_idx.size()) {
            DirectPlan* arr[4];
            int na = 0;
            if (need_a) { arr[na++] = pl_a; need_a = false; }
            const auto& g0 = dp_sh_grps[size_t(dp_sh_reuse_idx[ri++])];
            patch_dp_sh_reuse(kv_owner, ratio, g0, 0, g0.n_toks, l);
            arr[na++] = idx_mme_dp_sh_reuse_.get();
            ++shared_idx_stats_.reuse_plan_runs;
            const bool is_last_all = (ri >= dp_sh_reuse_idx.size()) && dp_sh_multi_idx.empty() &&
                                     dp_solo_jobs.empty() && !has_pruned;
            if (is_last_all) arr[na++] = tail_pl;
            seq = exec_chain(arr, na, is_last_all);
        }
        size_t mi = 0;
        while (mi < dp_sh_multi_idx.size()) {
            DirectPlan* arr[4];
            int na = 0;
            if (need_a) { arr[na++] = pl_a; need_a = false; }
            const int take = int(std::min<size_t>(8u, dp_sh_multi_idx.size() - mi));
            patch_dp_sh_multi(kv_owner, ratio, dp_sh_multi_idx.data() + mi, take, l);
            arr[na++] = idx_mme_dp_sh_multi_.get();
            ++shared_idx_stats_.multi_plan_runs;
            mi += size_t(take);
            const bool is_last_all = (mi >= dp_sh_multi_idx.size()) && dp_solo_jobs.empty() && !has_pruned;
            if (is_last_all) arr[na++] = tail_pl;
            seq = exec_chain(arr, na, is_last_all);
        }
        // P1.3-1: Pre-plan solo MME segments + cand MME steps and pipeline PDMA_TX patches of
        // step k+1 concurrently behind step k's compute (and step 0 behind pl_a!) via submit_chain(next_flush).
        struct DpSegStep { size_t di; int take; int bi; };
        std::vector<DpSegStep> segs;
        if (!dp_solo_jobs.empty()) {
            segs.reserve((dp_solo_jobs.size() / 8u) + 4u);
            size_t di = 0;
            const int f_full = dp_idx_seg_full_tiles_[dp_k_idx];
            const int f_flex = dp_idx_seg_flex_tiles_[dp_k_idx];
            const bool has_full_b = (idx_mme_dp_seg_[dp_k_idx][2] != nullptr);
            int seg_bi = 1;
            while (di < dp_solo_jobs.size()) {
                const size_t rem = dp_solo_jobs.size() - di;
                int take = 0;
                int bi = 0;
                if (rem >= size_t(f_full)) {
                    take = f_full;
                    bi = seg_bi;
                    seg_bi = has_full_b ? ((seg_bi == 1) ? 2 : 1) : (seg_bi ^ 1);
                } else {
                    take = int(std::min<size_t>(size_t(f_flex), rem));
                    bi = 0;
                }
                segs.push_back({di, take, bi});
                di += size_t(take);
            }
        }
        struct DpCandStep { int t_off; int n_tok; DirectPlan* pl; };
        DpCandStep cand_steps[17];
        int n_cand = 0;
        for (int pi = 0; pi < n_p8; ++pi) {
            cand_steps[n_cand++] = {pruned_t8_offs[pi], 8, dp_idx_cand_mme_t8_[pi & 1].get()};
        }
        if (has_p4_tail) {
            cand_steps[n_cand++] = {8, 4, dp_idx_cand_mme_t4_.get()};
            has_p4_tail = false;
        }

        uint32_t seg_in_flight = 0u;
        bool prepatched_seg0 = false;
        bool prepatched_cand0 = false;
        if (need_a && (!segs.empty() || n_cand > 0)) {
            DirectPlan* nf0[10];
            size_t n_nf0 = 0;
            if (!segs.empty()) {
                patch_dp_mme_seg(segs[0].bi, kv_owner, ratio, dp_solo_jobs.data() + segs[0].di, segs[0].take, l);
                nf0[n_nf0++] = idx_mme_dp_seg_[dp_k_idx][segs[0].bi].get();
                prepatched_seg0 = true;
            } else {
                patch_dp_cand_mme(*cand_steps[0].pl, cand_steps[0].t_off, cand_steps[0].n_tok, l);
                nf0[n_nf0++] = cand_steps[0].pl;
                prepatched_cand0 = true;
            }
            if (!extra_flushed) {
                for (DirectPlan* ep : extra_flush) {
                    if (ep && n_nf0 < 10) nf0[n_nf0++] = ep;
                }
                extra_flushed = true;
            }
            seg_in_flight += rt_.submit_chain(std::span<DirectPlan* const>(&pl_a, 1u), /*also_fence63=*/true,
                                              std::span<DirectPlan* const>(nf0, n_nf0));
            need_a = false;
        }

        bool prepatched_cur = prepatched_seg0;
        for (size_t si = 0; si < segs.size(); ++si) {
            if (!prepatched_cur) {
                patch_dp_mme_seg(segs[si].bi, kv_owner, ratio, dp_solo_jobs.data() + segs[si].di, segs[si].take, l);
            }
            DirectPlan* cur_p = idx_mme_dp_seg_[dp_k_idx][segs[si].bi].get();
            bool prepatched_next = false;
            DirectPlan* nf[10];
            size_t n_nf = 0;
            if (si + 1 < segs.size()) {
                if (segs[si + 1].bi != segs[si].bi) {
                    patch_dp_mme_seg(segs[si + 1].bi, kv_owner, ratio,
                                     dp_solo_jobs.data() + segs[si + 1].di, segs[si + 1].take, l);
                    nf[n_nf++] = idx_mme_dp_seg_[dp_k_idx][segs[si + 1].bi].get();
                    prepatched_next = true;
                }
            } else if (n_cand > 0) {
                patch_dp_cand_mme(*cand_steps[0].pl, cand_steps[0].t_off, cand_steps[0].n_tok, l);
                nf[n_nf++] = cand_steps[0].pl;
                prepatched_cand0 = true;
            }
            const bool is_last_all = (si + 1 == segs.size()) && (n_cand == 0);
            if (is_last_all) {
                DirectPlan* arr[2] = {cur_p, tail_pl};
                if (!extra_flushed) flush_with_extra(arr, 2);
                else rt_.flush_patches_fence63(std::span<DirectPlan* const>(arr, 2u));
                if (signal_hcl) {
                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, 2u),
                                                      /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seg_in_flight += rt_.submit_chain(std::span<DirectPlan* const>(arr, 2u), /*also_fence63=*/true);
                }
            } else {
                if (!extra_flushed) {
                    for (DirectPlan* ep : extra_flush) {
                        if (ep && n_nf < 10) nf[n_nf++] = ep;
                    }
                    extra_flushed = true;
                }
                seg_in_flight += rt_.submit_chain(std::span<DirectPlan* const>(&cur_p, 1u), /*also_fence63=*/true,
                                                  std::span<DirectPlan* const>(nf, n_nf));
                if (seg_in_flight >= 2u) {
                    rt_.wait_chain(1u);
                    --seg_in_flight;
                }
            }
            prepatched_cur = prepatched_next;
        }

        for (int ci = 0; ci < n_cand; ++ci) {
            if (ci == 0 && !prepatched_cand0) {
                patch_dp_cand_mme(*cand_steps[0].pl, cand_steps[0].t_off, cand_steps[0].n_tok, l);
            }
            DirectPlan* cur_p = cand_steps[ci].pl;
            DirectPlan* nf[10];
            size_t n_nf = 0;
            if (ci + 1 < n_cand) {
                patch_dp_cand_mme(*cand_steps[ci + 1].pl, cand_steps[ci + 1].t_off, cand_steps[ci + 1].n_tok, l);
                nf[n_nf++] = cand_steps[ci + 1].pl;
            }
            const bool is_last_all = (ci + 1 == n_cand);
            if (is_last_all) {
                DirectPlan* arr[2] = {cur_p, tail_pl};
                if (!extra_flushed) flush_with_extra(arr, 2);
                else rt_.flush_patches_fence63(std::span<DirectPlan* const>(arr, 2u));
                if (signal_hcl) {
                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, 2u),
                                                      /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    seg_in_flight += rt_.submit_chain(std::span<DirectPlan* const>(arr, 2u), /*also_fence63=*/true);
                }
            } else {
                if (!extra_flushed) {
                    for (DirectPlan* ep : extra_flush) {
                        if (ep && n_nf < 10) nf[n_nf++] = ep;
                    }
                    extra_flushed = true;
                }
                seg_in_flight += rt_.submit_chain(std::span<DirectPlan* const>(&cur_p, 1u), /*also_fence63=*/true,
                                                  std::span<DirectPlan* const>(nf, n_nf));
                if (seg_in_flight >= 2u) {
                    rt_.wait_chain(1u);
                    --seg_in_flight;
                }
            }
        }
        if (seg_in_flight > 0u) {
            if (signal_hcl && out_pending_chain != nullptr) {
                *out_pending_chain = seg_in_flight;
            } else {
                rt_.wait_chain(seg_in_flight);
                seg_in_flight = 0u;
            }
        }
        return seq;
    };
    const uint32_t trace_step = kv_trace_.enabled() ? kv_trace_.next_step_id() : 0u;
    const int prof_sram_lvl = (cfg_.rank == 0) ? env_int_or("G2M_SRAM_PROFILE", 0) : 0;
    double t_hk_topk = 0.0, t_hk_ing = 0.0, t_hk_remap = 0.0;
    static int s_idx_split_key = -1;
    const int idx_split_key = (prof_sram_lvl >= 2 && !use_t6_mme && !single_slot_t12 && kv_.compact_idx && cb == 3)
                                  ? ((B_local << 20) | (k_ver << 16) | (max_p >> 12))
                                  : -1;
    const bool do_idx_split = (idx_split_key >= 0) && (idx_split_key != s_idx_split_key);
    auto resolve_and_patch_idx_a = [&](int l, int ii) -> DirectPlan* {
        if (bk.verify_pre_idx_a[ii]) return bk.verify_pre_idx_a[ii].get();
        DirectPlan* p = bk.verify_pre_idx_a_r1_db[ii & 1].get();
        if (p) {
            const auto& la = laddr_[l];
            const bool use_mme_hcmix_l = use_hbm_bf16_dense_ && (use_tp4_dense_ ? (T_ver >= 48) : (T_ver >= 24));
            if (!bk.verify_post_moe_db[0]) p->patch_addr(0, la.attn_norm);
            p->patch_addr(1, bf16_wqa_addr_[l]);
            p->patch_addr(2, bf16_wkv_addr_[l]);
            p->patch_addr(3, use_mme_hcmix_l ? bf16_hc_attn_fn_[l] : la.hc_attn_fn);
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
            p->patch_addr(32, bf16_idxqb_addr_[l]);
            p->patch_addr(33, f8_idxqb_scale_addr_[l]);
            p->patch_addr(34, la.idx_wproj);
            if (rt_.device_tick_enabled()) p->rebind_tick_slots("dp_pre_idx_a_L" + std::to_string(l));
        }
        return p;
    };
    auto resolve_and_patch_idx_b = [&](int l, int ii) -> DirectPlan* {
        if (single_slot_t12) return dspark_c1_.verify_pre_t12_idx_b[ii].get();
        if (bk.verify_pre_idx_b[ii]) return bk.verify_pre_idx_b[ii].get();
        DirectPlan* p = (ii < 3) ? bk.verify_pre_idx_b_r2_db[ii & 1].get() : bk.verify_pre_idx_b_r1_db[ii & 1].get();
        if (p) {
            const auto& la = laddr_[l];
            const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
            const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
            const bool use_mme_hcmix_ffn_l = use_hbm_bf16_dense_ && (T_ver > (use_tp4_dense_ ? 128 : 24));
            const bool defer_hc_l = !use_tp4_dense_ && (bk.verify_hc_ffn_db[0] != nullptr);
            p->patch_addr(9, kv_.win_kv_addr[l]);
            if (kv_.compact_win) p->patch_addr(10, kv_.win_kv_sc_addr[l]);
            p->patch_addr(14, kv_.cmp_kv_addr[kv_owner]);
            p->patch_addr(15, kv_.cmp_kv_sc_addr[kv_owner]);
            p->patch_addr(16, la.attn_sink);
            p->patch_addr(17, bf16_woa_addr_[l]);
            p->patch_addr(18, bf16_woa_addr_[l] + kWoaGrpW);
            p->patch_addr(19, f8_woa_scale_addr_[l]);
            p->patch_addr(20, bf16_wob_addr_[l]);
            p->patch_addr(21, f8_wob_scale_addr_[l]);
            if (!use_tp4_dense_) {
                for (int gr = 2; gr < tp4_woa_grps(); ++gr) {
                    p->patch_addr(20 + gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW);
                }
                if (!defer_hc_l) {
                    p->patch_addr(28, use_mme_hcmix_ffn_l ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
                    p->patch_addr(29, la.hc_ffn_scale);
                    p->patch_addr(30, la.hc_ffn_base);
                }
                p->patch_addr(31, la.ffn_norm);
            }
            if (rt_.device_tick_enabled()) p->rebind_tick_slots("dp_pre_idx_b_L" + std::to_string(l));
        }
        return p;
    };
    auto run_dp_hk_cb3_stage = [&](int l, int ii_raw, std::span<DirectPlan* const> extra_flush = {}) {
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const double thk0 = (prof_sram_lvl > 0) ? now_ms() : 0.0;
        DpIdxProf dp_prof{};
        bool have_dp_prof = false;
        if (use_t6_mme) {
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const int clen = (ratio == 2) ? ((start_pos0 + kVerifyK) >> 1) : (start_pos0 + kVerifyK);
            const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
            const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
            const uint64_t ik_base = kv_.index_mirror
                                         ? (use_mir_slice ? kv_.idx_mirror_slice(kv_owner) : kv_.idx_mirror(kv_owner))
                                         : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
            if (clen <= kIdxTopK) {
                bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[2] = {resolve_and_patch_idx_a(l, ii_raw), bk.verify_pre_idx_topk[ii_raw].get()};
                rt_.run_chain(arr);
            } else if (l > 20 && clen > 16384) {
                bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[3] = {resolve_and_patch_idx_a(l, ii_raw), dspark_c1_.idx_mme_t6_pruned.get(),
                                      bk.verify_pre_idx_topk[ii_raw].get()};
                rt_.run_chain(arr);
            } else if (need_mir_stream) {
                const bool did_topk = run_dp_t6_stream_idx(resolve_and_patch_idx_a(l, ii_raw), l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                const bool need_dfly = dfly2_enabled_ && (l == 28 || l == 32 || l == 36);
                if (!did_topk) {
                    bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                    bk.verify_pre_idx_topk[ii_raw]->run();
                } else if (need_dfly) {
                    bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(0ull);
                    bk.verify_pre_idx_topk[ii_raw]->run();
                }
            } else if (clen <= 4096) {
                bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[4];
                int na = 0;
                arr[na++] = resolve_and_patch_idx_a(l, ii_raw);
                if (use_mir_slice && l <= 20) {
                    patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                    arr[na++] = idx_unpack_seg_[kv_owner].get();
                }
                arr[na++] = dspark_c1_.idx_mme_t6_4096[ii_raw].get();
                arr[na++] = bk.verify_pre_idx_topk[ii_raw].get();
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            } else if (clen <= tail4k_max) {
                bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                patch_t6_tail(0, ik_base, ratio, 4096u);
                DirectPlan* arr[5];
                int na = 0;
                arr[na++] = resolve_and_patch_idx_a(l, ii_raw);
                if (use_mir_slice && l <= 20) {
                    patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                    arr[na++] = idx_unpack_seg_[kv_owner].get();
                }
                arr[na++] = dspark_c1_.idx_mme_t6_4096[ii_raw].get();
                arr[na++] = dspark_c1_.idx_tail_t6[0].get();
                arr[na++] = bk.verify_pre_idx_topk[ii_raw].get();
                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
            } else {
                bk.verify_pre_idx_topk[ii_raw]->set_opt_mask(~uint64_t(0));
                uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                uint32_t rem = uint32_t(clen) - mme_end;
                if (rem > 512u || mme_end == 0u) {
                    mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u;
                    rem = 0u;
                }
                bool first_pair = true;
                for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 262144u) {
                    const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u);
                    patch_t6_128k(0, ik_base, ratio, bk_off, nt0, max_cmp_l, /*local_mir=*/use_mir_slice,
                                  kv_owner, 0, l, /*do_stream=*/false);
                    const bool has1 = (bk_off + 131072u < mme_end);
                    if (has1) {
                        const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk_off + 131072u)) / 8192u);
                        patch_t6_128k(1, ik_base, ratio, bk_off + 131072u, nt1, max_cmp_l, /*local_mir=*/use_mir_slice,
                                      kv_owner, 0, l, /*do_stream=*/false);
                    }
                    const bool is_last = (bk_off + 262144u >= mme_end);
                    DirectPlan* p_arr[6];
                    int pna = 0;
                    if (first_pair) {
                        p_arr[pna++] = resolve_and_patch_idx_a(l, ii_raw);
                        if (use_mir_slice && l <= 20) {
                            patch_idx_unpack_seg(kv_owner, 0, 0, clen, ratio, /*zero_base_dst=*/true, /*buf=*/kv_owner, ik_base);
                            p_arr[pna++] = idx_unpack_seg_[kv_owner].get();
                        }
                    }
                    p_arr[pna++] = dspark_c1_.idx_mme_t6_64k[0].get();
                    if (has1) p_arr[pna++] = dspark_c1_.idx_mme_t6_64k[1].get();
                    if (is_last) {
                        if (rem > 0u) {
                            patch_t6_tail(0, ik_base, ratio, mme_end);
                            p_arr[pna++] = dspark_c1_.idx_tail_t6[0].get();
                        }
                        p_arr[pna++] = bk.verify_pre_idx_topk[ii_raw].get();
                    }
                    rt_.run_chain(std::span<DirectPlan* const>(p_arr, size_t(pna)));
                    first_pair = false;
                }
            }
        } else if (use_dp_mme) {
            have_dp_prof = do_idx_split;
            DirectPlan* topk_p = bk.verify_pre_idx_topk[ii_raw]
                                     ? bk.verify_pre_idx_topk[ii_raw].get()
                                     : bk.verify_pre_idx_topk[(ii_raw < 3) ? 0 : 4].get();
            DirectPlan* idx_a_p = resolve_and_patch_idx_a(l, ii_raw);
            DirectPlan* fl_with_a[8];
            size_t n_fa = 0;
            if (!bk.verify_pre_idx_a[ii_raw] && idx_a_p) fl_with_a[n_fa++] = idx_a_p;
            for (DirectPlan* ep : extra_flush) {
                if (ep && n_fa < 8) fl_with_a[n_fa++] = ep;
            }
            (void)run_dp_mme_idx_stage(l, idx_a_p, topk_p,
                                       /*signal_hcl=*/false, have_dp_prof ? &dp_prof : nullptr,
                                       std::span<DirectPlan* const>(fl_with_a, n_fa));
        } else {
            DirectPlan* topk_p = single_slot_t12 ? dspark_c1_.verify_pre_t12_idx_topk[ii_raw].get()
                                                 : bk.verify_pre_idx_topk[ii_raw].get();
            topk_p->run();
        }
        const double thk1 = (prof_sram_lvl > 0) ? now_ms() : 0.0;
        double split_sc_ms = 0.0, split_tk_ms = 0.0;
        if (do_idx_split && !use_dp_mme) {
            const uint32_t UT = uint32_t(T_ver);
            const bool fold_b = (bk.B_local >= 2);
            const uint32_t kv_sl = fold_b ? uint32_t(kv_.max_slots) : uint32_t(B_local);
            const uint32_t idx_sf = fold_b ? pack_slot_fold(k_ver, slot_base, 0)
                                           : (kv_.paged_idx ? 6u : kSlotFoldLegacy);
            const uint32_t cand_m = (l == 20) ? 1u : ((l > 20) ? 2u : 0u);
            const uint32_t s_isc_v2[4] = {uint32_t(ratio), 0u, cand_m, idx_sf};
            DirectPlan pl_sc(rt_);
            {
                SobTracker sbs;
                DirectTpcTensor t_isc[9] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t_idx_data_quad(kv_, kv_owner, 0, kv_sl),
                    t_idx_sc_quad(kv_, kv_owner, 0, kv_sl),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(active_pos_buf, DType::I32, UT),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, UT),
                    t_idx_pt(kv_, kv_owner, active_pos_buf),
                };
                sbs.add_tpc(pl_sc, k_.indexer_score_f4, t_isc, s_isc_v2, 24u * UT, /*is_final=*/true);
                pl_sc.prepare();
            }
            DirectPlan pl_tk(rt_);
            {
                SobTracker sbt;
                DirectTpcTensor t_p1[8] = {
                    t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride_dp, UT),
                    t1(active_pos_buf, DType::I32, UT),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride_dp, UT),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
                };
                const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, cand_m, uint32_t(kIdxTopK), 2048u, 0u};
                const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, cand_m, uint32_t(kIdxTopK), 2048u, 1u};
                // Note: do_idx_split && !use_dp_mme just ran indexer_score_f4 (no bmax128 tail), so never run Route 3B filter here.
                sbt.add_tpc(pl_tk, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UT);
                sbt.add_tpc(pl_tk, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UT);
                DirectTpcTensor t_p2[10] = {
                    t1(active_pos_buf, DType::I32, UT),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride_dp, UT),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UT),
                    t2(sc_.stream_cand_val, DType::F32, 2048u, UT),
                };
                sbt.add_tpc(pl_tk, k_.indexer_topk, t_p2, s_p1_0, UT);
                sbt.add_tpc(pl_tk, k_.indexer_topk, t_p2, s_p1_1, UT, /*is_final=*/true);
                pl_tk.prepare();
            }
            const double tsc0 = now_ms();
            for (int ri = 0; ri < 3; ++ri) pl_sc.run();
            split_sc_ms = (now_ms() - tsc0) / 3.0;
            const double ttk0 = now_ms();
            for (int ri = 0; ri < 3; ++ri) pl_tk.run();
            split_tk_ms = (now_ms() - ttk0) / 3.0;
        }
        const double thk2 = (prof_sram_lvl > 0) ? now_ms() : 0.0;
        const uint32_t ing_c = ingest_dp_positions_async(l);
        const double thk3 = (prof_sram_lvl > 0) ? now_ms() : 0.0;
        int slot_ver[kMaxVerifyTokens];
        if (single_slot_t12) {
            for (int k = 0; k < 12; ++k) slot_ver[k] = 0;
        } else {
            for (int b = 0; b < B_local; ++b) {
                const int sl = (active_mask && !active_mask[b]) ? -1 : (slot_base + b);
                for (int k = 0; k < k_ver; ++k) {
                    slot_ver[b * k_ver + k] = sl;
                }
            }
            for (int t = T_act; t < T_ver; ++t) slot_ver[t] = -1;
        }
        host_kv_.sync_and_remap_c_idxs_fence63(rt_, syn_st_, kv_, kv_owner, slot_ver, T_ver, sc_.c_idxs, l, ing_c);
        if (prof_sram_lvl > 0) {
            const double thk4 = now_ms();
            t_hk_topk += (thk1 - thk0);
            t_hk_ing += (thk3 - thk2);
            t_hk_remap += (thk4 - thk3);
            if (do_idx_split) {
                if (have_dp_prof) {
                    std::printf("  [DP_IDX_SPLIT B=%d K=%d T=%d max_p=%d L=%2d r=%d] total=%.3f ms | pre_a=%.3f ms | mme_idx=%.3f ms (pg=%d ptok=%d) | topk_p1p2=%.3f ms | ing=%.3f ms | remap=%.3f ms\n",
                                B_local, k_ver, T_ver, max_p, l, ratio,
                                (thk1 - thk0), dp_prof.pre_a_ms, dp_prof.mme_ms,
                                dp_prof.dense_pages, dp_prof.pruned_toks,
                                dp_prof.topk_ms, (thk3 - thk2), (thk4 - thk3));
                } else {
                    std::printf("  [IDX_SPLIT B=%d K=%d T=%d max_p=%d L=%2d r=%d] topk_plan=%.3f ms | score_f4=%.3f ms | topk_p1p2=%.3f ms | ing=%.3f ms | remap=%.3f ms\n",
                                B_local, k_ver, T_ver, max_p, l, ratio,
                                (thk1 - thk0), split_sc_ms, split_tk_ms, (thk3 - thk2), (thk4 - thk3));
                }
                if (l == 36) s_idx_split_key = idx_split_key;
            }
        }
        if (kv_trace_.kv_file_open()) {
            const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
            int32_t comm_s[kMaxVerifyTokens], comm_r[kMaxVerifyTokens];
            int n_comm = 0;
            if (kv_src_l >= 0) {
                for (int ti = 0; ti < T_ver; ++ti) {
                    const int sl = slot_ver[ti];
                    if (sl < 0 || (!single_slot_t12 && active_mask && !active_mask[sl - slot_base])) continue;
                    const int p = pos_flat[ti];
                    if (p < 0) continue;
                    if (ratio == 2) {
                        if (p & 1) { comm_s[n_comm] = sl; comm_r[n_comm] = p >> 1; ++n_comm; }
                    } else {
                        comm_s[n_comm] = sl; comm_r[n_comm] = p; ++n_comm;
                    }
                }
            }
            uint8_t tok_act[kMaxVerifyTokens];
            bool any_gt16k = false;
            for (int ti = 0; ti < T_ver; ++ti) {
                const int sl = slot_ver[ti];
                const bool act = (sl >= 0) && (single_slot_t12 || !active_mask || active_mask[sl - slot_base]);
                tok_act[ti] = act ? 1u : 0u;
                if (act && pos_flat[ti] > 16384) any_gt16k = true;
            }
            trace_emit_c_idxs(trace_step, kKvTracePhaseVerify, l, kv_owner, ratio,
                              slot_ver, pos_flat, T_ver, /*from_host_kv_cache=*/true,
                              /*capture_cand_blocks=*/(l == 20 && any_gt16k),
                              comm_s, comm_r, n_comm, tok_act);
        }
    };
    auto resolve_and_patch_verify_pre = [&](int l) -> DirectPlan* {
        DirectPlan* pre_p = single_slot_t12 ? dspark_c1_.verify_pre_t12[l][cb].get()
                                            : bk.verify_pre[l][cb].get();
        if (!pre_p) {
            const int ratio_l = Dsv41KvCache::compress_ratio(l);
            if (single_slot_t12) {
                pre_p = (ratio_l == 2) ? dspark_c1_.verify_pre_t12_r2_db[cb][l & 1].get()
                      : ((ratio_l == 1) ? dspark_c1_.verify_pre_t12_r1_db[cb][l & 1].get() : nullptr);
            } else {
                pre_p = (ratio_l == 2) ? bk.verify_pre_r2_db[cb][l & 1].get()
                      : ((ratio_l == 1) ? bk.verify_pre_r1_db[cb][l & 1].get() : nullptr);
            }
            if (pre_p) {
                const auto& la = laddr_[l];
                const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
                const bool use_solo_t12 = single_slot_t12 && kv_.has_solo_region();
                const bool use_mme_hcmix_l = use_hbm_bf16_dense_ && (use_tp4_dense_ ? (T_ver >= 48) : (T_ver >= 24));
                const bool use_mme_hcmix_ffn_l = use_hbm_bf16_dense_ && (T_ver > (use_tp4_dense_ ? 128 : 24));
                const bool defer_hc_l = !use_tp4_dense_ && (bk.verify_hc_ffn_db[0] != nullptr);
                if (!bk.verify_post_moe_db[0]) pre_p->patch_addr(0, la.attn_norm);
                pre_p->patch_addr(1, bf16_wqa_addr_[l]);
                pre_p->patch_addr(2, bf16_wkv_addr_[l]);
                pre_p->patch_addr(3, use_mme_hcmix_l ? bf16_hc_attn_fn_[l] : la.hc_attn_fn);
                pre_p->patch_addr(4, f8_wqa_scale_addr_[l]);
                pre_p->patch_addr(5, la.q_norm);
                pre_p->patch_addr(6, bf16_wqb_addr_[l]);
                pre_p->patch_addr(7, f8_wkv_scale_addr_[l]);
                pre_p->patch_addr(8, la.kv_norm);
                pre_p->patch_addr(9, kv_.win_kv_addr[l]);
                if (kv_.compact_win) pre_p->patch_addr(10, kv_.win_kv_sc_addr[l]);
                pre_p->patch_addr(11, la.hc_attn_scale);
                pre_p->patch_addr(12, la.hc_attn_base);
                pre_p->patch_addr(13, f8_wqb_scale_addr_[l]);
                pre_p->patch_addr(14, use_solo_t12 ? kv_.solo_cmp_addr(kv_owner) : kv_.cmp_kv_addr[kv_owner]);
                pre_p->patch_addr(15, use_solo_t12 ? kv_.solo_cmp_sc_addr(kv_owner) : kv_.cmp_kv_sc_addr[kv_owner]);
                pre_p->patch_addr(16, la.attn_sink);
                pre_p->patch_addr(17, bf16_woa_addr_[l]);
                pre_p->patch_addr(18, bf16_woa_addr_[l] + kWoaGrpW);
                pre_p->patch_addr(19, f8_woa_scale_addr_[l]);
                pre_p->patch_addr(20, bf16_wob_addr_[l]);
                pre_p->patch_addr(21, f8_wob_scale_addr_[l]);
                if (!use_tp4_dense_) {
                    for (int gr = 2; gr < tp4_woa_grps(); ++gr) {
                        pre_p->patch_addr(20 + gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW);
                    }
                    if (!defer_hc_l) {
                        pre_p->patch_addr(28, use_mme_hcmix_ffn_l ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
                        pre_p->patch_addr(29, la.hc_ffn_scale);
                        pre_p->patch_addr(30, la.hc_ffn_base);
                    }
                    pre_p->patch_addr(31, la.ffn_norm);
                }
                if (rt_.device_tick_enabled()) pre_p->rebind_tick_slots("dp_pre_L" + std::to_string(l));
            }
        }
        return pre_p;
    };
    auto submit_dp_verify_pre = [&](int l, std::span<DirectPlan* const> extra_flush = {},
                                    DirectPlan* pre_already_patched = nullptr,
                                    uint32_t* out_pending_chain = nullptr) -> uint64_t {
        const int ii_raw = (cb == 3) ? index_source_ordinal(l) : -1;
        if (ii_raw >= 0 && host_kv_.enabled()) {
            run_dp_hk_cb3_stage(l, ii_raw, extra_flush);
            DirectPlan* hk_b = resolve_and_patch_idx_b(l, ii_raw);
            const bool hk_b_db = !single_slot_t12 && !bk.verify_pre_idx_b[ii_raw];
            if (!extra_flush.empty() || hk_b_db) {
                DirectPlan* fl[6];
                size_t nf = 0;
                if (hk_b) fl[nf++] = hk_b;
                for (DirectPlan* ep : extra_flush) {
                    if (ep && nf < 6) fl[nf++] = ep;
                }
                rt_.flush_patches_fence63(std::span<DirectPlan* const>(fl, nf));
            }
            return rt_.submit_plan_signal_hcl(*hk_b, /*also_fence63=*/true, /*also_host=*/false);
        }
        if (ii_raw >= 0 && use_dp_mme) {
            DirectPlan* idx_a_p = resolve_and_patch_idx_a(l, ii_raw);
            DirectPlan* idx_b_p = resolve_and_patch_idx_b(l, ii_raw);
            DirectPlan* fl_ab[8];
            size_t n_fab = 0;
            if (!bk.verify_pre_idx_a[ii_raw] && idx_a_p) fl_ab[n_fab++] = idx_a_p;
            if (!bk.verify_pre_idx_b[ii_raw] && idx_b_p) fl_ab[n_fab++] = idx_b_p;
            for (DirectPlan* ep : extra_flush) {
                if (ep && n_fab < 8) fl_ab[n_fab++] = ep;
            }
            return run_dp_mme_idx_stage(l, idx_a_p, idx_b_p,
                                        /*signal_hcl=*/true, nullptr,
                                        std::span<DirectPlan* const>(fl_ab, n_fab), out_pending_chain);
        }
        const int ii = use_t6_mme ? ii_raw : -1;
        if (ii >= 0) {
            if (!extra_flush.empty()) rt_.flush_patches(extra_flush);
            const int ratio = Dsv41KvCache::compress_ratio(l);
            const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const int clen = (ratio == 2) ? ((start_pos0 + kVerifyK) >> 1) : (start_pos0 + kVerifyK);
            const bool use_mir_slice = !use_route1c_ && kv_.stream_idx_mirror && (clen <= Dsv41KvCache::kStreamMirSliceRows);
            const bool need_mir_stream = use_route1c_ || (use_pf_stream_idx_ && clen > int(c1_strm_cap)) || (kv_.stream_idx_mirror && !use_mir_slice);
            const uint64_t ik_base = kv_.index_mirror
                                         ? (use_mir_slice ? kv_.idx_mirror_slice(kv_owner) : kv_.idx_mirror(kv_owner))
                                         : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            const int slot = (l > 20) ? 1 : (ii & 1);
            const int tail4k_max = use_mir_slice ? (4096 + 64) : (4096 + 512);
            if (clen <= kIdxTopK) {
                bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[2] = {bk.verify_pre_idx_a[ii].get(), bk.verify_pre_idx_b[ii].get()};
                return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
            }
            if (l > 20 && clen > 16384) {
                bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[3] = {bk.verify_pre_idx_a[ii].get(), dspark_c1_.idx_mme_t6_pruned.get(), bk.verify_pre_idx_b[ii].get()};
                return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
            }
            if (use_route1c_ && clen <= 8192) {
                const bool use_4k = dsv41_c1_route1c_use_4k_fast_path(use_route1c_, clen, dspark_c1_.idx_mme_t6_4096[ii] != nullptr);
                const bool use_f63 = dsv41_c1_route1c_single_page_chain_eligible(use_route1c_, rt_.chain_enabled(), clen);
                DirectPlan* iq_p = r1c_ensure_iq_plan(kVerifyK);
                DirectPlan* unp_p = nullptr;
                const int phys = kv_.idx_pool.phys_frame(kv_owner, 0, 0);
                const bool need_unpack = (l <= 20) || (phys < 0) || (phys != dp_r1c_l20_1p_phys) || (clen != dp_r1c_l20_1p_clen);
                if (need_unpack) {
                    unp_p = r1c_prepare_unpack_c1_plan(kv_owner, 0, 0u, clen, phys, ratio, active_pos_buf);
                    if (unp_p != nullptr) {
                        r1c_cache_.mark_invalid(phys);
                        ++r1c_tail_unpacks_;
                        ++r1c_c1_calls_;
                        if (l == 20 && phys >= 0) {
                            dp_r1c_l20_1p_phys = phys;
                            dp_r1c_l20_1p_clen = clen;
                        }
                    }
                }
                DirectPlan* dirty[2];
                size_t nd = 0;
                if (unp_p) dirty[nd++] = unp_p;
                if (use_4k) {
                    patch_dp_r1c_4096(ii, kv_owner, phys, l);
                    dirty[nd++] = dspark_c1_.idx_mme_t6_4096[ii].get();
                } else {
                    patch_t6_128k(slot, ik_base, ratio, 0u, 1u, max_cmp_l, true, kv_owner, 0, l, /*do_stream=*/false);
                    dirty[nd++] = dspark_c1_.idx_mme_t6_64k[slot].get();
                }
                if (nd > 0) {
                    if (use_f63) rt_.flush_patches_fence63(std::span<DirectPlan* const>(dirty, nd));
                    else         rt_.flush_patches(std::span<DirectPlan* const>(dirty, nd));
                }
                bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[6];
                int na = 0;
                arr[na++] = bk.verify_pre_idx_a[ii].get();
                if (iq_p) arr[na++] = iq_p;
                if (unp_p) arr[na++] = unp_p;
                arr[na++] = use_4k ? dspark_c1_.idx_mme_t6_4096[ii].get() : dspark_c1_.idx_mme_t6_64k[slot].get();
                arr[na++] = bk.verify_pre_idx_b[ii].get();
                return rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
            }
            if (need_mir_stream) {
                const bool did_topk = run_dp_t6_stream_idx(bk.verify_pre_idx_a[ii].get(), l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                bk.verify_pre_idx_b[ii]->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                return rt_.submit_plan_signal_hcl(*bk.verify_pre_idx_b[ii], /*also_fence63=*/true, /*also_host=*/false);
            }
            bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
            if (clen <= 4096) {
                DirectPlan* arr[4];
                int na = 0;
                arr[na++] = bk.verify_pre_idx_a[ii].get();
                if (use_mir_slice && l <= 20) arr[na++] = idx_unpack_seg_[kv_owner].get();
                arr[na++] = dspark_c1_.idx_mme_t6_4096[ii].get();
                arr[na++] = bk.verify_pre_idx_b[ii].get();
                return rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
            }
            if (clen <= tail4k_max) {
                if (l <= 20 && !pre_patched_t6_scorer[kv_owner]) patch_t6_tail(slot, ik_base, ratio, 4096u);
                DirectPlan* arr[5];
                int na = 0;
                arr[na++] = bk.verify_pre_idx_a[ii].get();
                if (use_mir_slice && l <= 20) arr[na++] = idx_unpack_seg_[kv_owner].get();
                arr[na++] = dspark_c1_.idx_mme_t6_4096[ii].get();
                arr[na++] = dspark_c1_.idx_tail_t6[slot].get();
                arr[na++] = bk.verify_pre_idx_b[ii].get();
                return rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
            }
            uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
            uint32_t rem = uint32_t(clen) - mme_end;
            if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
            if (mme_end <= 131072u) {
                if (l <= 20 && !pre_patched_t6_scorer[kv_owner]) {
                    patch_t6_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l, /*local_mir=*/use_mir_slice,
                                  kv_owner, 0, l, /*do_stream=*/false);
                    if (rem > 0u) patch_t6_tail(slot, ik_base, ratio, mme_end);
                }
                DirectPlan* arr[5];
                int na = 0;
                arr[na++] = bk.verify_pre_idx_a[ii].get();
                if (use_mir_slice && l <= 20) arr[na++] = idx_unpack_seg_[kv_owner].get();
                arr[na++] = dspark_c1_.idx_mme_t6_64k[slot].get();
                if (rem > 0u) arr[na++] = dspark_c1_.idx_tail_t6[slot].get();
                arr[na++] = bk.verify_pre_idx_b[ii].get();
                return rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
            }
            uint64_t seq = 0;
            bool first_pair = true;
            for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 262144u) {
                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u);
                patch_t6_128k(0, ik_base, ratio, bk_off, nt0, max_cmp_l, false, kv_owner, 0, l, /*do_stream=*/false);
                const bool has1 = (bk_off + 131072u < mme_end);
                if (has1) {
                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk_off + 131072u)) / 8192u);
                    patch_t6_128k(1, ik_base, ratio, bk_off + 131072u, nt1, max_cmp_l, false, kv_owner, 0, l, /*do_stream=*/false);
                }
                const bool is_last = (bk_off + 262144u >= mme_end);
                DirectPlan* arr[5];
                int na = 0;
                if (first_pair) arr[na++] = bk.verify_pre_idx_a[ii].get();
                arr[na++] = dspark_c1_.idx_mme_t6_64k[0].get();
                if (has1) arr[na++] = dspark_c1_.idx_mme_t6_64k[1].get();
                if (is_last) {
                    if (rem > 0u) { patch_t6_tail(0, ik_base, ratio, mme_end); arr[na++] = dspark_c1_.idx_tail_t6[0].get(); }
                    arr[na++] = bk.verify_pre_idx_b[ii].get();
                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                }
                first_pair = false;
            }
            return seq;
        }
        DirectPlan* pre_p = pre_already_patched ? pre_already_patched : resolve_and_patch_verify_pre(l);
        const bool pre_is_db = !pre_already_patched &&
                               !(single_slot_t12 ? dspark_c1_.verify_pre_t12[l][cb] : bk.verify_pre[l][cb]);
        if (!extra_flush.empty() || pre_is_db) {
            DirectPlan* fl[8];
            size_t nf = 0;
            if (!pre_already_patched) fl[nf++] = pre_p;
            for (DirectPlan* ep : extra_flush) {
                if (ep && nf < 8) fl[nf++] = ep;
            }
            if (nf > 0) rt_.flush_patches_fence63(std::span<DirectPlan* const>(fl, nf));
        }
        return rt_.submit_plan_signal_hcl(*pre_p, /*also_fence63=*/true, /*also_host=*/false);
    };
    auto patch_post_attn_and_shg = [&](int l) {
        DirectPlan* pa = bk.verify_post_attn_for(l, hbm_fp8_layers_);
        if (!bk.verify_post_attn[l] && pa) {
            const bool use_mme_hcmix_pa = use_hbm_bf16_dense_ && (T_ver == 48 || T_ver == 96 || T_ver == 128);
            if (bk.fused_post_prep) {
                const std::string lp = "l" + std::to_string(l);
                const uint32_t e_start = uint32_t(ep_e_start_default());
                pa->patch_addr(0, shared_w_->addr(lp + ".ffn_norm"));
                pa->patch_addr(1, shared_w_->addr(lp + ".gate.w"));
                pa->patch_addr(2, bf16_sh13_addr_[l]);
                pa->patch_addr(3, use_mme_hcmix_pa ? bf16_hc_ffn_fn_[l] : shared_w_->addr(lp + ".hc_ffn.fn"));
                pa->patch_addr(4, shared_w_->addr(lp + ".gate.bias"));
                if (ep4_eplb_active_) pa->patch_addr(5, eplb_lut_addr(l));
                pa->patch_addr(6, shared_w_->addr(lp + ".hc_ffn.scale"));
                pa->patch_addr(7, shared_w_->addr(lp + ".hc_ffn.base"));
                pa->patch_srf(0, eplb_route_e_start(l, T_ver, e_start));
            } else {
                pa->patch_addr(0, use_mme_hcmix_pa ? bf16_hc_ffn_fn_[l] : laddr_[l].hc_ffn_fn);
                pa->patch_addr(1, laddr_[l].hc_ffn_scale);
                pa->patch_addr(2, laddr_[l].hc_ffn_base);
                pa->patch_addr(3, laddr_[l].ffn_norm);
            }
        }
        if (!bk.verify_layers[l].shared_up_g && bk.shared_up_g_db[l & 1]) {
            DirectPlan* sg = bk.shared_up_g_db[l & 1].get();
            if (bk.fused_post_prep) {
                sg->patch_addr(0, bf16_sh2_addr_[l]);
                sg->patch_addr(1, bf16_sh13_addr_[l]);
            } else {
                sg->patch_addr(0, bf16_sh13_addr_[l]);
            }
        }
    };
    auto patch_post_moe = [&](int l) {
        if (!bk.verify_post_moe_l[l] && bk.verify_post_moe_db[0] &&
            (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
            bk.verify_post_moe_db[l & 1]->patch_addr(
                0, shared_w_->addr("l" + std::to_string(l + 1) + ".attn_norm"));
            if (rt_.device_tick_enabled()) {
                bk.verify_post_moe_db[l & 1]->rebind_tick_slots("dp_post_moe_L" + std::to_string(l));
            }
        } else if (rt_.device_tick_enabled() && !bk.verify_post_moe_l[l] && bk.verify_post_moe) {
            bk.verify_post_moe->rebind_tick_slots("dp_post_moe_L" + std::to_string(l));
        }
    };

    if (bk.use_dyn_moe && use_t2_all) {
        // Active-Only 4-Stage MME||TPC Pipelined DirectDynMmeSet + Zero-Bubble Async Gather/PDMA + Split Shared!
        const int e_loc = ep_local_experts();
        const int e_half = e_loc / 2;
        const uint64_t F_loc = uint64_t(moe_inter_dim());
        const uint32_t rcnt_stride = use_tp_moe() ? 384u : 64u;
        const uint32_t m_cap = bk.dyn_m_cap;
        const uint32_t m_cap_w13 = bk.use_w13_hilo ? (2u * m_cap) : m_cap;
        const uint64_t x_stride = uint64_t(m_cap_w13) * kDim;
        const uint64_t w13_stride = (2ull * F_loc) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap_w13) * (2ull * F_loc) * 2ull;
        const uint64_t w2_stride = uint64_t(kDim) * F_loc;
        const bool async_gather = (bk.moe_gather != nullptr);
        const bool decouple_sh13 = async_gather;
        const DenseF8Mmes& g_s13_v = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
        const MmeTemplate& t_s13_bf16_v = use_tp4_dense_
            ? pick_verify_mme_checked(T_ver, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_)
            : pick_verify_mme_checked(T_ver, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_);
        const MmeTemplate& t_s2_v = pick_verify_mme_checked(T_ver, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_);
        auto sh13_credits_for = [&](int l) -> uint32_t {
            if (bk.direct_shared || is_dp2_tp4()) return t_s2_v.signal_count;
            if (use_fp8_shared_expert_) {
                return pick_ver_f8_sh(g_s13_v, T_ver, layer_sh_hilo(l, T_ver)).signal_count;
            }
            return t_s13_bf16_v.signal_count;
        };
        const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
        int32_t cnt_raw[384 * 64];
        int32_t raw_cnts[384];
        int32_t exp_cnts[384];
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        j13_a.reserve(size_t(e_half));
        j13_b.reserve(size_t(e_loc - e_half));
        j2_a.reserve(size_t(e_half));
        j2_b.reserve(size_t(e_loc - e_half));
        static uint32_t s_dp_deep_mask = 0u;
        const bool prof_dp_deep = is_dp2_tp4() && (env_int_or("G2M_SRAM_PROFILE", 0) >= 2) &&
                                  (B_local <= 16) && (start_pos0 >= 3500) &&
                                  !(s_dp_deep_mask & (1u << std::min(B_local, 30)));
        if (prof_dp_deep) s_dp_deep_mask |= (1u << std::min(B_local, 30));
        double p_dp_pre_idx = 0.0, p_dp_pre_oth = 0.0, p_dp_rx = 0.0, p_dp_cpu = 0.0, p_dp_exec = 0.0, p_dp_ep8 = 0.0;
        int p_dp_nact_sum = 0, p_dp_nact_max = 0, p_dp_empty_half = 0;

        const bool ep8_hc_sh13 = !is_dp2_tp4() && (bk.verify_hc_ffn_db[0] != nullptr);
        auto prep_layer_db = [&](int ll, DirectPlan* fl_out[6], size_t& n_fl) {
            n_fl = 0;
            auto& dl_x = bk.verify_layers[ll];
            DirectPlan* pa_x = is_dp2_tp4() ? bk.verify_post_attn_for(ll) : nullptr;
            DirectPlan* hc_x = (is_dp2_tp4() || ep8_hc_sh13) ? bk.verify_hc_ffn_for(ll) : nullptr;
            DirectPlan* mp_x = bk.moe_prep_for(ll);
            DirectPlan* sg_x = bk.shared_up_g_for(ll);
            DirectPlan* sd_x = bk.shared_dn_for(ll);
            if (is_dp2_tp4() && !bk.verify_post_attn[ll] && bk.verify_post_attn_db[ll & 1]) {
                pa_x->patch_addr(0, laddr_[ll].ffn_norm);
                if (rt_.device_tick_enabled()) pa_x->rebind_tick_slots("dp_post_attn_L" + std::to_string(ll));
                fl_out[n_fl++] = pa_x;
            }
            if ((is_dp2_tp4() || ep8_hc_sh13) && hc_x) {
                const bool use_mme_hcmix_sh13 = ep8_hc_sh13 && use_hbm_bf16_dense_ && w55_mme_hcmix_sh13_t_allowed(T_ver);
                hc_x->patch_addr(0, use_mme_hcmix_sh13 ? bf16_hc_ffn_fn_[ll] : laddr_[ll].hc_ffn_fn);
                hc_x->patch_addr(1, laddr_[ll].hc_ffn_scale);
                hc_x->patch_addr(2, laddr_[ll].hc_ffn_base);
                if (ep8_hc_sh13) hc_x->patch_addr(3, bf16_sh13_addr_[ll]);
                if (rt_.device_tick_enabled()) hc_x->rebind_tick_slots(ep8_hc_sh13 ? ("dp_hc_sh13_L" + std::to_string(ll)) : ("dp_hc_ffn_L" + std::to_string(ll)));
                fl_out[n_fl++] = hc_x;
            }
            if (!dl_x.moe_prep && mp_x && sg_x && (is_dp2_tp4() || sd_x)) {
                mp_x->patch_addr(0, laddr_[ll].gate_w);
                mp_x->patch_addr(1, laddr_[ll].gate_bias);
                if (ep4_eplb_active_) {
                    mp_x->patch_addr(2, eplb_lut_addr(ll));
                    mp_x->patch_srf(0, eplb_route_e_start(ll, TG_ver, uint32_t(ep_e_start_default()),
                                                          /*allow_dyn_rep=*/(B_plan >= 2 && TG_ver > 48)));
                }
                if (!ep8_hc_sh13) {
                    sg_x->patch_addr(0, bf16_sh13_addr_[ll]);
                    if (is_dp2_tp4()) sg_x->patch_addr(1, bf16_sh2_addr_[ll]);
                    if (rt_.device_tick_enabled()) sg_x->rebind_tick_slots("dp_shared_L" + std::to_string(ll));
                    fl_out[n_fl++] = sg_x;
                }
                if (rt_.device_tick_enabled()) mp_x->rebind_tick_slots("dp_moe_prep_L" + std::to_string(ll));
                fl_out[n_fl++] = mp_x;
                if (sd_x) {
                    if (use_fp8_shared_expert_) sd_x->patch_addr(0, f8_sh13_scale_addr_[ll]);
                    sd_x->patch_addr(1, bf16_sh2_addr_[ll]);
                    if (rt_.device_tick_enabled()) sd_x->rebind_tick_slots("dp_shared_dn_L" + std::to_string(ll));
                    fl_out[n_fl++] = sd_x;
                }
            }
        };
        int pre_flushed_l = -1;
        DirectPlan* pre_flushed_pre = nullptr;

        for (int l = start_layer; l < 40; ++l) {
            if (l == 1) {
                fut_l1.get();
                rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(T_ver * 6144 * 2));
                fut_l14 = std::async(std::launch::async, [&]() {
                    engram_->prefetch_bf16(1, h_l14, T_ver);
                    engram_->gather_bf16(1, h_l14, T_ver, h_engram_l14_->as<uint16_t>());
                });
            } else if (l == 14) {
                fut_l14.get();
                rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(T_ver * 6144 * 2));
            }
            auto& dl = bk.verify_layers[l];
            DirectPlan* pa_l = is_dp2_tp4() ? bk.verify_post_attn_for(l) : nullptr;
            DirectPlan* hc_l = (is_dp2_tp4() || ep8_hc_sh13) ? bk.verify_hc_ffn_for(l) : nullptr;
            DirectPlan* mp_l = bk.moe_prep_for(l);
            DirectPlan* sg_l = bk.shared_up_g_for(l);
            DirectPlan* sd_l = bk.shared_dn_for(l);
            DirectPlan* db_fl[6] = {};
            size_t n_db_fl = 0;
            if (pre_flushed_l != l) {
                prep_layer_db(l, db_fl, n_db_fl);
            }
            HclSyncInfo ev_ag{};
            const double t_pre0 = prof_dp_deep ? now_ms() : 0.0;
            if (is_dp2_tp4()) {
                const uint64_t seq_att = submit_dp_verify_pre(l, std::span<DirectPlan* const>(db_fl, n_db_fl));
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (dp2_tp4_att_ag(T_ver)) {
                    tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16);
                } else {
                    tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                }
                const auto ev_att = tpc->record_long_so();
                if (prof_dp_deep) {
                    tpc->synchronize();
                    const double dt = (now_ms() - t_pre0) * 1000.0;
                    if (index_source_ordinal(l) >= 0) p_dp_pre_idx += dt; else p_dp_pre_oth += dt;
                }

                uint64_t seq_ag = 0;
                rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                          *pa_l, /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                if ((T_ver % 4) == 0) {
                    const size_t chunk_elems = size_t(T_ver / 4) * kDim;
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                    {
                        // Pre-union sc_.x_glob (never aliased by u_a1/u_a2/u_b); separated every
                        // layer by an intervening MoE all-to-all collective on comm_.
                        CommStreamDesc ag_desc{};
                        ag_desc.allow_rtr_elision = true;
                        (void)comm_->all_gather_async(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                                      sc_.x_glob, chunk_elems, hcclBfloat16, ag_desc);
                    }
                    ev_ag = comm_->record_long_so();
                } else {
                    dp_comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                    dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16);
                    ev_ag = dp_comm_->record_long_so();
                }
            } else {
                DirectPlan* pre_cached = (pre_flushed_l == l) ? pre_flushed_pre : nullptr;
                uint32_t pending_idx_chain = 0u;
                const uint64_t seq_ag = submit_dp_verify_pre(l, std::span<DirectPlan* const>(db_fl, n_db_fl),
                                                             pre_cached, &pending_idx_chain);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                {
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16, ag_desc);
                }
                ev_ag = comm_->record_long_so();
                if (pending_idx_chain > 0u) rt_.wait_chain(pending_idx_chain);
            }

            const double t_rx0 = prof_dp_deep ? now_ms() : 0.0;
            const bool dp2_split_sh = is_dp2_tp4() && (hc_l != nullptr) && (sg_l != nullptr);
            DirectPlan* sh_ag = (dp2_split_sh || ep8_hc_sh13) ? hc_l : (dl.shared_up ? dl.shared_up.get() : dl.shared.get());
            const bool use_sh_g = !ep8_hc_sh13 && (dp2_split_sh || decouple_sh13) && (sg_l != nullptr);
            if (async_gather) {
                if (rt_.device_tick_enabled()) bk.moe_gather->rebind_tick_slots("dp_moe_gather_L" + std::to_string(l));
                const uint32_t rx_b = rcnt_stride * 24u * 4u;
                if (dp2_split_sh) {
                    rt_.submit_overlap_then_route_rx_gather_sh(*hc_l, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                               *mp_l, sc_.moe_route_cnt, rx_b,
                                                               *bk.moe_gather, *sg_l);
                } else if (ep8_hc_sh13) {
                    rt_.submit_overlap_then_route_rx_gather(*hc_l, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                            *mp_l, sc_.moe_route_cnt, rx_b, *bk.moe_gather);
                } else if (use_sh_g) {
                    rt_.submit_wait_hcl_then_route_rx_gather_sh(uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                                *mp_l, sc_.moe_route_cnt, rx_b,
                                                                *bk.moe_gather, *sg_l);
                } else {
                    rt_.submit_overlap_then_route_rx_gather(*sh_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                            *mp_l, sc_.moe_route_cnt, rx_b, *bk.moe_gather);
                }
                rt_.wait_host_credits(1);
                if (prof_dp_deep) p_dp_rx += (now_ms() - t_rx0) * 1000.0;
                const double t_cpu0 = prof_dp_deep ? now_ms() : 0.0;
                const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
                for (int e = 0; e < e_loc; ++e) raw_cnts[e] = 0;
                for (int p = 0; p < 24; ++p) {
                    const int32_t* row = rcnt + p * int(rcnt_stride);
                    for (int e = 0; e < e_loc; ++e) raw_cnts[e] += row[e];
                }
                if (kv_trace_.enabled()) {
                    kv_trace_.record_moe_counts(l, raw_cnts, e_loc, T_ver, /*is_decode=*/true);
                }
                if (ep8_dyn_rep_active_ && !eplb_trickle_active_ && B_plan >= 2 && TG_ver > 48) {
                    for (int e = 0; e < e_loc; ++e) ep8_dyn_win_cnt_[size_t(l)][size_t(e)] += uint32_t(raw_cnts[e]);
                }
                for (int e = 0; e < e_loc; ++e)
                    exp_cnts[e] = std::min(raw_cnts[e], int(m_cap));
                if (prof_dp_deep) p_dp_cpu += (now_ms() - t_cpu0) * 1000.0;
            } else {
                rt_.submit_overlap_then_join_hcl(*sh_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                 *mp_l, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                rt_.wait_host_credits(1);
                rt_.pdma_d2h_sync(sc_.moe_exp_cnt, cnt_raw, size_t(e_loc) * 64 * 4);
                for (int e = 0; e < e_loc; ++e) {
                    raw_cnts[e] = cnt_raw[e * 64];
                    exp_cnts[e] = std::min(raw_cnts[e], int(m_cap));
                }
            }
            int max_raw_cnt = 0;
            for (int e = 0; e < e_loc; ++e) {
                if (raw_cnts[e] > max_raw_cnt) max_raw_cnt = raw_cnts[e];
            }
            if (cb < 3 && host_kv_.enabled()) ingest_dp_positions(l);

            const double t_cpu2 = prof_dp_deep ? now_ms() : 0.0;
            j13_a.clear(); j13_b.clear();
            j2_a.clear();  j2_b.clear();
            // Group active experts by template tier (t8..t256 / t512) within each half so mme_diff reuses 100% of regs!
            const MmeTemplate* tm13_tab[6] = {
                use_moe_fp8_143_ ? &mme_moe13_f8_t8_   : &mme_moe13_fp8_t8_,
                use_moe_fp8_143_ ? &mme_moe13_f8_t16_  : &mme_moe13_fp8_t16_,
                use_moe_fp8_143_ ? &mme_moe13_f8_t32_  : &mme_moe13_fp8_t32_,
                use_moe_fp8_143_ ? &mme_moe13_f8_t64_  : &mme_moe13_fp8_t64_,
                use_moe_fp8_143_ ? &mme_moe13_f8_t128_ : &mme_moe13_fp8_t128_,
                use_moe_fp8_143_ ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_,
            };
            const MmeTemplate* tm2_tab[7]  = {
                use_moe_fp8_143_ ? &mme_moe2_f8_t8_    : &mme_moe2_fp8_t8_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t16_   : &mme_moe2_fp8_t16_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t32_   : &mme_moe2_fp8_t32_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t64_   : &mme_moe2_fp8_t64_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t128_  : &mme_moe2_fp8_t128_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t256_  : &mme_moe2_fp8_t256_,
                use_moe_fp8_143_ ? &mme_moe2_f8_t512_  : &mme_moe2_fp8_t256_,
            };
            const bool layer_wht64 = layer_uses_wht64(l);
            const bool layer_w2_hilo = !layer_wht64 && bk.use_w2_hilo;
            const uint32_t m_cap_w2_l = layer_w2_hilo ? (2u * m_cap) : m_cap;
            const uint64_t a_stride = uint64_t(m_cap_w2_l) * F_loc;
            const uint64_t y2_stride = uint64_t(m_cap_w2_l) * kDim * 2ull;
            DirectPlan* dyn_pipe_l = (layer_wht64 && bk.dyn_moe_exec_pipe_wht64) ? bk.dyn_moe_exec_pipe_wht64.get() : bk.dyn_moe_exec_pipe.get();
            DirectPlan* dyn_exec_l = (layer_wht64 && bk.dyn_moe_exec_wht64) ? bk.dyn_moe_exec_wht64.get() : bk.dyn_moe_exec.get();
            DirectPlan* dyn_ovf_l  = (layer_wht64 && bk.dyn_moe_ovf_exec_wht64) ? bk.dyn_moe_ovf_exec_wht64.get() : bk.dyn_moe_ovf_exec.get();
            DirectPlan* ovf_exp_l  = (layer_wht64 && bk.hbm_ovf_exp_wht64) ? bk.hbm_ovf_exp_wht64.get() : bk.hbm_ovf_exp.get();
            DirectPlan* ovf_red_l  = (layer_wht64 && bk.hbm_ovf_red_wht64) ? bk.hbm_ovf_red_wht64.get() : bk.hbm_ovf_red.get();
            DirectPlan* ovf_init_l = (layer_wht64 && bk.hbm_ovf_red_init_wht64) ? bk.hbm_ovf_red_init_wht64.get() : bk.hbm_ovf_red_init.get();

            int32_t meta_lpt[257];
            bool use_lpt_this_layer = false;
            std::vector<int> lpt_a, lpt_b;
            if (bk.use_lpt_pipe && dyn_pipe_l) {
                dsv41_lpt_assign_halves(exp_cnts, e_loc, e_half, lpt_a, lpt_b);
                use_lpt_this_layer = (!lpt_a.empty() && !lpt_b.empty());
            }
            if (use_lpt_this_layer) {
                for (int i = 0; i < 192; ++i) meta_lpt[i] = -1;
                for (int i = 192; i < 256; ++i) meta_lpt[i] = 0;
                meta_lpt[256] = l * e_loc;
                auto fill_lpt_half = [&](const std::vector<int>& half, int slot_base,
                                         std::vector<DirectMmeJob>& j13_out,
                                         std::vector<DirectMmeJob>& j2_out) {
                    int b13[6][96]; int n13[6] = {0, 0, 0, 0, 0, 0};
                    int b2[7][96];  int n2[7]  = {0, 0, 0, 0, 0, 0, 0};
                    for (int e : half) {
                        const int cnt = exp_cnts[e];
                        const int cnt_w13 = bk.use_w13_hilo ? (2 * cnt) : cnt;
                        const int et13 = (cnt_w13 <= 8) ? 0 : ((cnt_w13 <= 16) ? 1 : ((cnt_w13 <= 32) ? 2 : ((cnt_w13 <= 64) ? 3 : ((cnt_w13 <= 128) ? 4 : 5))));
                        b13[et13][n13[et13]++] = e;
                        const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
                        const int et2 = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : ((cnt_w2 <= 256) ? 5 : 6)))));
                        b2[et2][n2[et2]++] = e;
                    }
                    int slot_k = 0;
                    for (int tier = 0; tier < 6; ++tier) {
                        const MmeTemplate* tm13 = tm13_tab[tier];
                        for (int i = 0; i < n13[tier]; ++i) {
                            const int e = b13[tier][i];
                            const int mk = slot_base + slot_k;
                            meta_lpt[mk] = l * e_loc + e;
                            meta_lpt[96 + mk] = e;
                            j13_out.push_back({tm13,
                                               sc_.moe_x_exp + uint64_t(e) * x_stride,
                                               fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                               sc_.moe_y_w13 + uint64_t(mk) * y13_stride, 0});
                            ++slot_k;
                        }
                    }
                    for (int tier = 0; tier < 7; ++tier) {
                        const MmeTemplate* tm2 = tm2_tab[tier];
                        for (int i = 0; i < n2[tier]; ++i) {
                            const int e = b2[tier][i];
                            j2_out.push_back({tm2,
                                              sc_.moe_act_exp + uint64_t(e) * a_stride,
                                              fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                              sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0});
                        }
                    }
                };
                fill_lpt_half(lpt_a, 0, j13_a, j2_a);
                fill_lpt_half(lpt_b, e_half, j13_b, j2_b);
            } else {
                // Single-pass tier bucket sort (avoids 12x scan over 384 experts under Full TP8/TP4-MoE).
                int t13_e[6][384]; int t13_n[6] = {0, 0, 0, 0, 0, 0};
                int t2_e[7][384];  int t2_n[7]  = {0, 0, 0, 0, 0, 0, 0};
                for (int e = 0; e < e_loc; ++e) {
                    const int cnt = exp_cnts[e];
                    if (cnt <= 0) continue;
                    const int cnt_w13 = bk.use_w13_hilo ? (2 * cnt) : cnt;
                    const int et13 = (cnt_w13 <= 8) ? 0 : ((cnt_w13 <= 16) ? 1 : ((cnt_w13 <= 32) ? 2 : ((cnt_w13 <= 64) ? 3 : ((cnt_w13 <= 128) ? 4 : 5))));
                    t13_e[et13][t13_n[et13]++] = e;
                    const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
                    const int et2 = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : ((cnt_w2 <= 256) ? 5 : 6)))));
                    t2_e[et2][t2_n[et2]++] = e;
                }
                for (int tier = 0; tier < 6; ++tier) {
                    const MmeTemplate* tm13 = tm13_tab[tier];
                    for (int i = 0; i < t13_n[tier]; ++i) {
                        const int e = t13_e[tier][i];
                        DirectMmeJob jm13{tm13, sc_.moe_x_exp + uint64_t(e) * x_stride, fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                          sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                        if (e < e_half) j13_a.push_back(jm13);
                        else            j13_b.push_back(jm13);
                    }
                }
                for (int tier = 0; tier < 7; ++tier) {
                    const MmeTemplate* tm2 = tm2_tab[tier];
                    for (int i = 0; i < t2_n[tier]; ++i) {
                        const int e = t2_e[tier][i];
                        DirectMmeJob jm2{tm2, sc_.moe_act_exp + uint64_t(e) * a_stride, fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                         sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                        if (e < e_half) j2_a.push_back(jm2);
                        else            j2_b.push_back(jm2);
                    }
                }
            }

            DirectPlan* exec_pl = nullptr;
            bk.dyn_moe_set->reset();
            if (rt_.device_tick_enabled()) bk.dyn_moe_set->set_prof_tag("dp_dyn_mme_L" + std::to_string(l));
            if (dyn_pipe_l && !j13_a.empty() && !j13_b.empty() &&
                (!bk.use_lpt_pipe || use_lpt_this_layer)) {
                const uint32_t c13_a = bk.dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c13_b = bk.dyn_moe_set->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                const uint32_t c2_a  = bk.dyn_moe_set->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                const uint32_t c2_b  = bk.dyn_moe_set->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                if (!async_gather) bk.dyn_moe_set->upload();
                dyn_pipe_l->set_dyn_wait(0, c13_a);
                dyn_pipe_l->set_dyn_wait(1, c13_b);
                dyn_pipe_l->set_dyn_wait(2, c2_a + c2_b);
                exec_pl = dyn_pipe_l;
            } else {
                std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                if (j13_all.empty()) {
                    j13_all.push_back({tm13_tab[0], sc_.moe_x_exp, fp8_w13_addr_[l], sc_.moe_y_w13, 0});
                    j2_all.push_back({tm2_tab[0], sc_.moe_act_exp, fp8_w2_addr_[l], sc_.moe_y_w2, 0});
                }
                const uint32_t c13 = bk.dyn_moe_set->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c2  = bk.dyn_moe_set->set_stage(1u, j2_all,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                if (!async_gather) bk.dyn_moe_set->upload();
                dyn_exec_l->set_dyn_wait(0, c13);
                dyn_exec_l->set_dyn_wait(1, c2);
                exec_pl = dyn_exec_l;
            }
            if (rt_.device_tick_enabled() && exec_pl) {
                exec_pl->rebind_tick_slots("dp_dyn_moe_L" + std::to_string(l));
            }

            if (prof_dp_deep) {
                p_dp_cpu += (now_ms() - t_cpu2) * 1000.0;
                const int na = int(j13_a.size() + j13_b.size());
                p_dp_nact_sum += na;
                if (na > p_dp_nact_max) p_dp_nact_max = na;
                if (j13_a.empty() || j13_b.empty()) ++p_dp_empty_half;
            }
            const int32_t eb = l * e_loc;
            const void* eb_ptr = use_moe_fp8_143_
                                     ? (use_lpt_this_layer ? static_cast<const void*>(meta_lpt)
                                                           : static_cast<const void*>(&eb))
                                     : nullptr;
            const uint64_t eb_addr = use_moe_fp8_143_
                                         ? (use_lpt_this_layer ? sc_.moe_meta
                                                               : (sc_.moe_meta + 256ull * 4ull))
                                         : 0ull;
            const uint32_t eb_bytes = use_moe_fp8_143_ ? (use_lpt_this_layer ? (257u * 4u) : 4u) : 0u;
            if (!async_gather && use_moe_fp8_143_) {
                rt_.pdma_h2d_sync(eb_ptr, eb_addr, eb_bytes);
            }
            const bool has_sh_dn = (sd_l != nullptr);
            const uint32_t join_credits = gather_credits + (use_sh_g ? sh13_credits_for(l) : 0u);
            uint64_t seq_rs = 0;
            const double t_ex0 = prof_dp_deep ? now_ms() : 0.0;
            if (async_gather && max_raw_cnt > int(m_cap) && bk.moe_gather_ovf &&
                ((cfg_.dyn_ovf_batch && dyn_ovf_l) || (ovf_exp_l && ovf_red_l))) {
                // Phase 6 W1.3 + Phase 7 W1.3 + Wave 1.5 R1-3: Lossless multi-pass overflow (0 dropped tokens!).
                rt_.submit_dyn_upload_join_gather_chain_sync(
                    bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes, join_credits,
                    std::span<DirectPlan* const>(&exec_pl, 1));
                const bool ovf_f32_stage = (ovf_init_l != nullptr && bk.hbm_ovf_fin != nullptr);
                if (ovf_f32_stage) {
                    ovf_init_l->patch_srf(0, uint32_t(eb));
                    DirectPlan* ifl[1] = {ovf_init_l};
                    rt_.flush_patches(ifl);
                    ovf_init_l->run();
                }
                for (uint32_t m_start = m_cap; m_start < uint32_t(max_raw_cnt); m_start += m_cap) {
                    const bool is_last_pass = (m_start + m_cap >= uint32_t(max_raw_cnt));
                    bk.moe_gather_ovf->patch_srf(0, m_cap | ((m_start >> 4) << 24));
                    if (rt_.device_tick_enabled()) bk.moe_gather_ovf->rebind_tick_slots("dp_ovf_gather_L" + std::to_string(l));
                    bk.moe_gather_ovf->run();
                    if (cfg_.dyn_ovf_batch && dyn_ovf_l) {
                        // Wave 1.5 R1-3: Batched dyn_mme_set overflow (0 serial per-expert host loops!).
                        int o13_e[6][384]; int o13_n[6] = {0, 0, 0, 0, 0, 0};
                        int o2_e[7][384];  int o2_n[7]  = {0, 0, 0, 0, 0, 0, 0};
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnts[e] <= int(m_start)) continue;
                            const int ocnt = std::min(raw_cnts[e] - int(m_start), int(m_cap));
                            const int oc13 = bk.use_w13_hilo ? (2 * ocnt) : ocnt;
                            const int et13 = (oc13 <= 8) ? 0 : ((oc13 <= 16) ? 1 : ((oc13 <= 32) ? 2 : ((oc13 <= 64) ? 3 : ((oc13 <= 128) ? 4 : 5))));
                            o13_e[et13][o13_n[et13]++] = e;
                            const int oc2 = layer_w2_hilo ? (2 * ocnt) : ocnt;
                            const int et2 = (oc2 <= 8) ? 0 : ((oc2 <= 16) ? 1 : ((oc2 <= 32) ? 2 : ((oc2 <= 64) ? 3 : ((oc2 <= 128) ? 4 : ((oc2 <= 256) ? 5 : 6)))));
                            o2_e[et2][o2_n[et2]++] = e;
                        }
                        j13_a.clear(); j2_a.clear();
                        for (int tier = 0; tier < 6; ++tier) {
                            const MmeTemplate* tm13 = tm13_tab[tier];
                            for (int i = 0; i < o13_n[tier]; ++i) {
                                const int e = o13_e[tier][i];
                                j13_a.push_back({tm13, sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                 fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                                 sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0});
                            }
                        }
                        for (int tier = 0; tier < 7; ++tier) {
                            const MmeTemplate* tm2 = tm2_tab[tier];
                            for (int i = 0; i < o2_n[tier]; ++i) {
                                const int e = o2_e[tier][i];
                                j2_a.push_back({tm2, sc_.moe_act_exp + uint64_t(e) * a_stride,
                                                fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                                sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0});
                            }
                        }
                        bk.dyn_moe_set->reset();
                        const uint32_t c13_ovf = bk.dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                        const uint32_t c2_ovf  = bk.dyn_moe_set->set_stage(1u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                        bk.dyn_moe_set->upload();
                        dyn_ovf_l->set_dyn_wait(0, c13_ovf);
                        dyn_ovf_l->set_dyn_wait(1, c2_ovf);
                        if (rt_.device_tick_enabled()) dyn_ovf_l->rebind_tick_slots("dp_dyn_ovf_L" + std::to_string(l));
                        if (is_last_pass) {
                            if (ovf_f32_stage) {
                                DirectPlan* ov_fin[3];
                                size_t nov = 0;
                                ov_fin[nov++] = dyn_ovf_l;
                                ov_fin[nov++] = bk.hbm_ovf_fin.get();
                                if (is_dp2_tp4() && has_sh_dn) ov_fin[nov++] = sd_l;
                                seq_rs = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(ov_fin, nov),
                                                                     /*also_fence63=*/true, /*also_host=*/false);
                            } else if (is_dp2_tp4() && has_sh_dn) {
                                DirectPlan* ov_sh[2] = {dyn_ovf_l, sd_l};
                                seq_rs = rt_.submit_chain_signal_hcl(ov_sh, /*also_fence63=*/true, /*also_host=*/false);
                            } else {
                                seq_rs = rt_.submit_plan_signal_hcl(*dyn_ovf_l, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
                            }
                        } else {
                            dyn_ovf_l->run();
                        }
                    } else {
                        if (rt_.device_tick_enabled()) ovf_exp_l->rebind_tick_slots("dp_ovf_exp_L" + std::to_string(l));
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnts[e] <= int(m_start)) continue;
                            ovf_exp_l->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride);
                            ovf_exp_l->patch_addr(1, fp8_w13_addr_[l] + uint64_t(e) * w13_stride);
                            ovf_exp_l->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                            ovf_exp_l->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                            if (use_moe_fp8_143_) {
                                ovf_exp_l->patch_addr(4, sc_.moe_exp_sx + uint64_t(e) * 256ull * 4ull);
                                ovf_exp_l->patch_addr(5, sc_.moe_act_exp + uint64_t(e) * a_stride);
                                ovf_exp_l->patch_addr(6, sc_.moe_exp_as + uint64_t(e) * 64ull * 256ull * 4ull);
                                ovf_exp_l->patch_addr(7, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                                ovf_exp_l->patch_addr(8, sc_.moe_y_w2 + uint64_t(e) * y2_stride);
                                ovf_exp_l->patch_srf(0, uint32_t(e));
                            } else {
                                ovf_exp_l->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * a_stride);
                                ovf_exp_l->patch_addr(5, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                                ovf_exp_l->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * y2_stride);
                            }
                            ovf_exp_l->run();
                        }
                        if (use_moe_fp8_143_) {
                            ovf_red_l->patch_srf(0, uint32_t(eb));
                            DirectPlan* rfl[1] = {ovf_red_l};
                            rt_.flush_patches(rfl);
                        }
                        if (rt_.device_tick_enabled()) ovf_red_l->rebind_tick_slots("dp_ovf_red_L" + std::to_string(l));
                        if (is_last_pass) {
                            if (ovf_f32_stage) {
                                DirectPlan* ov_fin[3];
                                size_t nov = 0;
                                ov_fin[nov++] = ovf_red_l;
                                ov_fin[nov++] = bk.hbm_ovf_fin.get();
                                if (is_dp2_tp4() && has_sh_dn) ov_fin[nov++] = sd_l;
                                seq_rs = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(ov_fin, nov),
                                                                     /*also_fence63=*/true, /*also_host=*/false);
                            } else if (is_dp2_tp4() && has_sh_dn) {
                                DirectPlan* ov_sh[2] = {ovf_red_l, sd_l};
                                seq_rs = rt_.submit_chain_signal_hcl(ov_sh, /*also_fence63=*/true, /*also_host=*/false);
                            } else {
                                seq_rs = rt_.submit_plan_signal_hcl(*ovf_red_l, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
                            }
                        } else {
                            ovf_red_l->run();
                        }
                    }
                }
            } else if (is_dp2_tp4() && has_sh_dn) {
                DirectPlan* moe_sh[2] = {exec_pl, sd_l};
                seq_rs = async_gather
                             ? rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                                   bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes, join_credits, moe_sh,
                                   /*also_fence63=*/!prof_dp_deep, /*also_host=*/prof_dp_deep)
                             : rt_.submit_chain_signal_hcl(moe_sh, /*also_fence63=*/!prof_dp_deep, /*also_host=*/prof_dp_deep);
            } else {
                seq_rs = async_gather
                             ? (use_moe_fp8_143_
                                    ? rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                                          bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes, join_credits,
                                          std::span<DirectPlan* const>(&exec_pl, 1),
                                          /*also_fence63=*/has_sh_dn && !prof_dp_deep, /*also_host=*/prof_dp_deep)
                                    : rt_.submit_dyn_upload_join_gather_signal_hcl(
                                          bk.dyn_moe_set.get(), join_credits, *exec_pl,
                                          /*also_fence63=*/has_sh_dn && !prof_dp_deep, /*also_host=*/prof_dp_deep))
                             : rt_.submit_plan_signal_hcl(*exec_pl, /*also_fence63=*/has_sh_dn && !prof_dp_deep, /*also_host=*/prof_dp_deep);
            }
            if (prof_dp_deep) {
                rt_.wait_host_credits(1);
                p_dp_exec += (now_ms() - t_ex0) * 1000.0;
            }
            const double t_ep0 = prof_dp_deep ? now_ms() : 0.0;
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
            if (is_dp2_tp4()) {
                if (bk.dp2_packed_ag) {
                    // Pre-union sc_.y_moe_ag; DirectAgEpochTracker elides RTR when T_ver%4==0
                    // (intervening comm_->all_gather on x_glob) and keeps RTR when T_ver%4!=0.
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    (void)comm_->all_gather_async(sc_.y_moe_glob, sc_.y_moe_ag, size_t(3 * T_ver) * kDim, hcclBfloat16, ag_desc);
                } else {
                    comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(TG_ver) * kDim,
                                      dp2_moe_f32() ? hcclFloat32 : hcclBfloat16, hcclSum);
                }
            } else {
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_ver) * kDim,
                                      (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
            }
            const auto ev_rs = comm_->record_long_so();

            const bool next_is_mme_idx =
                big_mme && (l + 1 < 40) && (index_source_ordinal(l + 1) >= 0);
            const bool need_host = prof_dp_deep || (l == 39) || next_is_mme_idx;
            patch_post_moe(l);
            if (!is_dp2_tp4() && has_sh_dn) {
                // Phase 9C-2: Pre-patch & overlap layer l+1's disjoint [((l+1)&1)] DB plans' PDMA_TX behind HCL RS + sd_l!
                DirectPlan* nf_arr[8] = {};
                size_t n_nf = 0;
                pre_flushed_l = -1;
                pre_flushed_pre = nullptr;
                if (l + 1 < 40) {
                    // Disjoint verify_pre DB plan (only when l+1 uses DB pool, not static per-layer or cb=3 idx_src).
                    if (!single_slot_t12 && !bk.verify_pre[l + 1][cb] && (l + 1 != 1) && (l + 1 != 14) &&
                        !(cb == 3 && index_source_ordinal(l + 1) >= 0)) {
                        DirectPlan* npre = resolve_and_patch_verify_pre(l + 1);
                        if (npre) {
                            nf_arr[n_nf++] = npre;
                            pre_flushed_pre = npre;
                        }
                    }
                    DirectPlan* ndb[6] = {};
                    size_t n_ndb = 0;
                    prep_layer_db(l + 1, ndb, n_ndb);
                    for (size_t k = 0; k < n_ndb && n_nf < 8; ++k) nf_arr[n_nf++] = ndb[k];
                    pre_flushed_l = l + 1;
                }
                rt_.submit_overlap_then_join_hcl(*sd_l, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.verify_post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true,
                                                 std::span<DirectPlan* const>(nf_arr, n_nf));
            } else {
                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.verify_post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true);
            }
            if (need_host) rt_.wait_host_credits(1);
            if (prof_dp_deep) p_dp_ep8 += (now_ms() - t_ep0) * 1000.0;
        }
        if (prof_dp_deep) {
            std::printf("  [DP_DEEP_PROF r=%d B=%d TG=%d pos=%d smir=%d] pre_idx8=%.0f pre_oth32=%.0f dp_rx=%.0f cpu_set=%.0f tx_exec=%.0f ep8_post=%.0f sum=%.0f us | n_act_avg=%.1f max=%d empty_h=%d\n",
                        cfg_.rank, B_local, TG_ver, start_pos0, kv_.stream_idx_mirror ? 1 : 0,
                        p_dp_pre_idx, p_dp_pre_oth, p_dp_rx, p_dp_cpu, p_dp_exec, p_dp_ep8,
                        p_dp_pre_idx + p_dp_pre_oth + p_dp_rx + p_dp_cpu + p_dp_exec + p_dp_ep8,
                        double(p_dp_nact_sum) / 40.0, p_dp_nact_max, p_dp_empty_half);
            std::fflush(stdout);
        }
    } else if (bk.use_sram_moe && use_t2) {
        // 4-Card DP4xEP4 Hybrid (Promoted HBM FP8_152 layers 0..hbm_fp8_layers_-1 + Active-Only 32e/2e SRAM Ping-Pong)!
        const int e_loc = ep_local_experts();
        const int e_half = e_loc / 2;
        const uint64_t F_loc = uint64_t(moe_inter_dim());
        const uint32_t m_cap = bk.sram_m_cap;
        const uint32_t m_cap_hbm = (bk.hbm_m_cap > 0u) ? bk.hbm_m_cap : m_cap;
        const uint32_t m_cap_w13_hbm = bk.use_hbm_w13_hilo ? (2u * m_cap_hbm) : m_cap_hbm;
        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t w13_stride = uint64_t(2u * F_loc) * uint64_t(kDim);
        const uint64_t w2_stride  = uint64_t(kDim) * uint64_t(F_loc);
        const uint64_t s_w13[2]      = {sb, sb + (use_tp4_moe_ ? 4ull : 1ull) * w13_stride};
        const uint64_t s_w2_pair[2]  = {sb, sb + (use_tp4_moe_ ? 8ull : 2ull) * w2_stride};
        const uint64_t x_stride       = uint64_t(m_cap) * uint64_t(kDim);
        const uint64_t y13_stride     = uint64_t(m_cap) * uint64_t(2u * F_loc) * 2ull;
        const uint64_t x_stride_hbm   = uint64_t(m_cap_w13_hbm) * uint64_t(kDim);
        const uint64_t y13_stride_hbm = uint64_t(m_cap_w13_hbm) * uint64_t(2u * F_loc) * 2ull;
        const bool async_prep = true;
        const bool decouple_sh13 = !(bk.B_local >= 8);
        const DenseF8Mmes& g_s13_v = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
        const MmeTemplate& t_s13_bf16_v = use_tp4_dense_
            ? pick_verify_mme_checked(T_ver, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_)
            : pick_verify_mme_checked(T_ver, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_);
        const MmeTemplate& t_s2_v = pick_verify_mme_checked(T_ver, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_);
        auto sh13_credits_for = [&](int l) -> uint32_t {
            if (bk.direct_shared || is_dp2_tp4()) return t_s2_v.signal_count;
            if (use_fp8_shared_expert_) {
                return pick_ver_f8_sh(g_s13_v, T_ver, layer_sh_hilo(l, T_ver)).signal_count;
            }
            return t_s13_bf16_v.signal_count;
        };
        const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
        const MmeTemplate* m13_tab[6] = {
            use_moe_fp8_143_ ? &mme_moe13_f8_t8_   : &mme_moe13_fp8_t8_,
            use_moe_fp8_143_ ? &mme_moe13_f8_t16_  : &mme_moe13_fp8_t16_,
            use_moe_fp8_143_ ? &mme_moe13_f8_t32_  : &mme_moe13_fp8_t32_,
            use_moe_fp8_143_ ? &mme_moe13_f8_t64_  : &mme_moe13_fp8_t64_,
            use_moe_fp8_143_ ? &mme_moe13_f8_t128_ : &mme_moe13_fp8_t128_,
            use_moe_fp8_143_ ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_,
        };
        const MmeTemplate* m2_tab[6]  = {
            use_moe_fp8_143_ ? &mme_moe2_f8_t8_    : &mme_moe2_fp8_t8_,
            use_moe_fp8_143_ ? &mme_moe2_f8_t16_   : &mme_moe2_fp8_t16_,
            use_moe_fp8_143_ ? &mme_moe2_f8_t32_   : &mme_moe2_fp8_t32_,
            use_moe_fp8_143_ ? &mme_moe2_f8_t64_   : &mme_moe2_fp8_t64_,
            use_moe_fp8_143_ ? &mme_moe2_f8_t128_  : &mme_moe2_fp8_t128_,
            use_moe_fp8_143_ ? &mme_moe2_f8_t256_  : &mme_moe2_fp8_t256_,
        };
        const bool prof_sram = (cfg_.rank == 0) && (env_int_or("G2M_SRAM_PROFILE", 0) != 0);
        double t_pre_ag = 0, t_wait_rx = 0, t_build = 0, t_moe_sub = 0, t_ovf = 0, t_rs_post = 0;
        int ovf_layers = 0, ovf_experts = 0, zero_experts = 0, max_cnt_seen = 0;
        int32_t raw_cnt[384];
        int32_t active_e[384];
        int32_t meta_host[1152] = {};  // EP4: [0..127]=g_e, [128..255]=e, [256]=eb; TP4: [256]=eb, [384..767]=g_e, [768..1151]=e
        DirectDynMmeSet* dset = dp_shared_sram_dyn_set_.get();
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        j13_a.reserve(size_t(e_half));
        j13_b.reserve(size_t(e_loc - e_half));
        j2_a.reserve(size_t(e_half));
        j2_b.reserve(size_t(e_loc - e_half));

        int pre_flushed_l = -1;
        DirectPlan* pre_flushed_pre = nullptr;

        for (int l = start_layer; l < 40; ++l) {
            if (l == 1) {
                fut_l1.get();
                rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(T_ver * 6144 * 2));
                fut_l14 = std::async(std::launch::async, [&]() {
                    engram_->prefetch_bf16(1, h_l14, T_ver);
                    engram_->gather_bf16(1, h_l14, T_ver, h_engram_l14_->as<uint16_t>());
                });
            } else if (l == 14) {
                fut_l14.get();
                rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(T_ver * 6144 * 2));
            }
            const double tl0 = prof_sram ? now_ms() : 0.0;
            auto& dl = bk.verify_layers[l];
            const uint32_t rcnt_stride_u = use_tp_moe() ? 384u : 128u;
            DirectPlan* pre_cached = (pre_flushed_l == l) ? pre_flushed_pre : nullptr;
            uint32_t pending_idx_chain = 0u;
            if (use_tp4_dense_) {
                const uint64_t seq_att = submit_dp_verify_pre(l, {}, pre_cached, &pending_idx_chain);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (tp4_use_ag(T_ver)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16);
                else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                const auto ev_att = comm_->record_long_so();
                if (pending_idx_chain > 0u) rt_.wait_chain(pending_idx_chain);
                if (bk.fused_post_prep) {
                    if (pre_flushed_l != l) patch_post_attn_and_shg(l);
                    DirectPlan& g_pl = (bk.use_hbm_w13_hilo && (l < hbm_fp8_layers_) && bk.moe_gather_hilo)
                                           ? *bk.moe_gather_hilo
                                           : *bk.moe_gather;
                    rt_.submit_wait_hcl_then_route_rx_gather_sh(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                                *bk.verify_post_attn_for(l, hbm_fp8_layers_), sc_.moe_route_cnt, rcnt_stride_u * 24u * 4u,
                                                                g_pl, *bk.shared_up_g_for(l));
                } else {
                    if (pre_flushed_l != l) patch_post_attn_and_shg(l);
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *bk.verify_post_attn_for(l, hbm_fp8_layers_), /*signal_host=*/false, nullptr, /*also_fence63=*/true);
                    DirectPlan* prep_p = dl.moe_prep.get();
                    rt_.submit_chain_route_rx_gather_sh(std::span<DirectPlan* const>(&prep_p, 1),
                                                       sc_.moe_route_cnt, rcnt_stride_u * 24u * 4u,
                                                       *bk.moe_gather, *bk.shared_up_g_for(l));
                }
            } else {
                const uint64_t seq_ag = submit_dp_verify_pre(l, {}, pre_cached, &pending_idx_chain);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                {
                    // Pre-union sc_.x_glob; separated every layer by MoE reduce_scatter on comm_.
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    if (bk.use_fp8_ag) {
                        (void)comm_->all_gather_async(sc_.act_f8, sc_.x_glob, size_t(T_ver) * 2688u, hcclBfloat16, ag_desc);
                    } else {
                        (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16, ag_desc);
                    }
                }
                const auto ev_ag = comm_->record_long_so();
                if (pending_idx_chain > 0u) rt_.wait_chain(pending_idx_chain);

                if (bk.use_fp8_ag && ep4_eplb_active_) {
                    bk.moe_prep_pkt->patch_addr(0, eplb_lut_addr(l));
                    bk.moe_prep_pkt->patch_srf(0, eplb_route_e_start(l, TG_ver, uint32_t(ep_e_start_default())));
                    DirectPlan* fl[1] = {bk.moe_prep_pkt.get()};
                    rt_.flush_patches(fl);
                }
                DirectPlan& prep_pl = bk.use_fp8_ag ? *bk.moe_prep_pkt : *dl.moe_prep;
                const bool use_sh_g = decouple_sh13 && (dl.shared_up_g != nullptr);
                if (use_sh_g) {
                    rt_.submit_wait_hcl_then_route_rx_gather_sh(uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                                prep_pl, sc_.moe_route_cnt, rcnt_stride_u * 24u * 4u,
                                                                *bk.moe_gather, *dl.shared_up_g);
                } else {
                    DirectPlan& sh_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
                    rt_.submit_overlap_then_route_rx_gather(sh_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                            prep_pl, sc_.moe_route_cnt, rcnt_stride_u * 24u * 4u, *bk.moe_gather);
                }
            }
            const bool use_sh_g = use_tp4_dense_ || (decouple_sh13 && (dl.shared_up_g != nullptr));
            const double tl1 = prof_sram ? now_ms() : 0.0;
            if (prof_sram) t_pre_ag += (tl1 - tl0);

            rt_.wait_host_credits(1);
            host_kv_.mark_fence63_drained();
            if (cb < 3 && host_kv_.enabled()) ingest_dp_positions(l);
            const double tl2 = prof_sram ? now_ms() : 0.0;
            if (prof_sram) t_wait_rx += (tl2 - tl1);

            const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
            int max_raw_cnt = 0;
            for (int e = 0; e < e_loc; ++e) raw_cnt[e] = 0;
            for (int p = 0; p < 24; ++p) {
                const int32_t* row = rcnt + p * int(rcnt_stride_u);
                for (int e = 0; e < e_loc; ++e) raw_cnt[e] += row[e];
            }
            if (kv_trace_.enabled()) {
                kv_trace_.record_moe_counts(l, raw_cnt, e_loc, T_ver, /*is_decode=*/true);
            }

            const bool has_sh_dn = (dl.shared_dn != nullptr);
            const uint32_t join_credits = gather_credits + (use_sh_g ? sh13_credits_for(l) : 0u);
            uint64_t seq_rs = 0;

            const bool layer_wht64 = layer_uses_wht64(l);
            const bool layer_hbm_w2_hilo = !layer_wht64 && bk.use_w2_hilo;
            const bool layer_sram_w2_hilo = !layer_wht64 && bk.use_sram_w2_hilo;
            const uint32_t m_cap_w2_hbm_l  = layer_hbm_w2_hilo  ? (2u * m_cap_hbm) : m_cap_hbm;
            const uint32_t m_cap_w2_sram_l = layer_sram_w2_hilo ? (2u * m_cap) : m_cap;
            const uint64_t a_stride_hbm    = uint64_t(m_cap_w2_hbm_l)  * uint64_t(F_loc);
            const uint64_t a_stride_sram   = uint64_t(m_cap_w2_sram_l) * uint64_t(F_loc);
            const uint64_t y2_stride_hbm   = uint64_t(m_cap_w2_hbm_l)  * uint64_t(kDim) * 2ull;
            const uint64_t y2_stride_sram  = uint64_t(m_cap_w2_sram_l) * uint64_t(kDim) * 2ull;

            if (fp8_w13_addr_[l] != 0) {
                // Promoted HBM FP8 layer: direct MME without SRAM MXFP4 dequant!
                DirectPlan* dyn_pipe_l = (layer_wht64 && bk.dyn_moe_exec_pipe_wht64) ? bk.dyn_moe_exec_pipe_wht64.get() : bk.dyn_moe_exec_pipe.get();
                DirectPlan* dyn_exec_l = (layer_wht64 && bk.dyn_moe_exec_wht64) ? bk.dyn_moe_exec_wht64.get() : bk.dyn_moe_exec.get();
                DirectPlan* dyn_ovf_l  = (layer_wht64 && bk.dyn_moe_ovf_exec_wht64) ? bk.dyn_moe_ovf_exec_wht64.get() : bk.dyn_moe_ovf_exec.get();
                DirectPlan* ovf_exp_l  = (layer_wht64 && bk.hbm_ovf_exp_wht64) ? bk.hbm_ovf_exp_wht64.get() : bk.hbm_ovf_exp.get();
                DirectPlan* ovf_red_l  = (layer_wht64 && bk.hbm_ovf_red_wht64) ? bk.hbm_ovf_red_wht64.get()
                                                                                : (bk.hbm_ovf_red ? bk.hbm_ovf_red.get() : bk.sram_ovf_red.get());
                DirectPlan* ovf_init_l = (layer_wht64 && bk.hbm_ovf_red_init_wht64) ? bk.hbm_ovf_red_init_wht64.get() : bk.hbm_ovf_red_init.get();
                j13_a.clear(); j13_b.clear();
                j2_a.clear();  j2_b.clear();
                for (int tier = 0; tier < 6; ++tier) {
                    const MmeTemplate* tm13 = m13_tab[tier];
                    for (int e = 0; e < e_loc; ++e) {
                        const int rc = raw_cnt[e];
                        if (rc <= 0) continue;
                        const int cnt = std::min(rc, int(m_cap_hbm));
                        const int cnt_w13 = bk.use_hbm_w13_hilo ? (2 * cnt) : cnt;
                        const int et = (cnt_w13 <= 8) ? 0 : ((cnt_w13 <= 16) ? 1 : ((cnt_w13 <= 32) ? 2 : ((cnt_w13 <= 64) ? 3 : ((cnt_w13 <= 128) ? 4 : 5))));
                        if (et != tier) continue;
                        DirectMmeJob jm13{tm13, sc_.moe_x_exp + uint64_t(e) * x_stride_hbm,
                                          fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                          sc_.moe_y_w13 + uint64_t(e) * y13_stride_hbm, 0};
                        if (e < e_half) j13_a.push_back(jm13);
                        else            j13_b.push_back(jm13);
                    }
                }
                for (int tier = 0; tier < 6; ++tier) {
                    const MmeTemplate* tm2 = m2_tab[tier];
                    for (int e = 0; e < e_loc; ++e) {
                        const int rc = raw_cnt[e];
                        if (rc <= 0) continue;
                        const int cnt = std::min(rc, int(m_cap_hbm));
                        const int cnt_w2 = layer_hbm_w2_hilo ? (2 * cnt) : cnt;
                        const int et = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : 5))));
                        if (et != tier) continue;
                        DirectMmeJob jm2{tm2, sc_.moe_act_exp + uint64_t(e) * a_stride_hbm,
                                         fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                         sc_.moe_y_w2 + uint64_t(e) * y2_stride_hbm, 0};
                        if (e < e_half) j2_a.push_back(jm2);
                        else            j2_b.push_back(jm2);
                    }
                }
                for (int e = 0; e < e_loc; ++e) {
                    if (raw_cnt[e] > max_raw_cnt) max_raw_cnt = raw_cnt[e];
                    else if (prof_sram && raw_cnt[e] == 0) ++zero_experts;
                }
                if (prof_sram && max_raw_cnt > max_cnt_seen) max_cnt_seen = max_raw_cnt;

                DirectPlan* exec_pl = nullptr;
                bk.dyn_moe_set->reset();
                if (dyn_pipe_l && !j13_a.empty() && !j13_b.empty()) {
                    const uint32_t c13_a = bk.dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u, async_prep);
                    const uint32_t c13_b = bk.dyn_moe_set->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u, async_prep);
                    bk.dyn_moe_set->reset_diff_state();
                    const uint32_t c2_a  = bk.dyn_moe_set->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u, async_prep);
                    const uint32_t c2_b  = bk.dyn_moe_set->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u, async_prep);
                    dyn_pipe_l->set_dyn_wait(0, c13_a);
                    dyn_pipe_l->set_dyn_wait(1, c13_b);
                    dyn_pipe_l->set_dyn_wait(2, c2_a + c2_b);
                    exec_pl = dyn_pipe_l;
                } else {
                    std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                    std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                    if (j13_all.empty()) {
                        j13_all.push_back({m13_tab[0], sc_.moe_x_exp, fp8_w13_addr_[l], sc_.moe_y_w13, 0});
                        j2_all.push_back({m2_tab[0], sc_.moe_act_exp, fp8_w2_addr_[l], sc_.moe_y_w2, 0});
                    }
                    const uint32_t c13 = bk.dyn_moe_set->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = bk.dyn_moe_set->set_stage(1u, j2_all,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                    dyn_exec_l->set_dyn_wait(0, c13);
                    dyn_exec_l->set_dyn_wait(1, c2);
                    exec_pl = dyn_exec_l;
                }
                const double tl3 = prof_sram ? now_ms() : 0.0;
                if (prof_sram) t_build += (tl3 - tl2);

                const int32_t eb = l * e_loc;
                const void* eb_ptr = use_moe_fp8_143_ ? static_cast<const void*>(&eb) : nullptr;
                const uint64_t eb_addr = use_moe_fp8_143_ ? (sc_.moe_meta + 256ull * 4ull) : 0ull;
                const uint32_t eb_bytes = use_moe_fp8_143_ ? 4u : 0u;

                if (max_raw_cnt <= int(m_cap_hbm)) {
                    DirectPlan* exec_arr[2] = {exec_pl, dl.shared_dn.get()};
                    const int exec_n = (use_tp4_dense_ && dl.shared_dn) ? 2 : 1;
                    if (use_moe_fp8_143_ || use_tp4_dense_) {
                        seq_rs = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                            bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes,
                            join_credits, std::span<DirectPlan* const>(exec_arr, size_t(exec_n)),
                            /*also_fence63=*/true, /*also_host=*/false);
                    } else {
                        seq_rs = rt_.submit_dyn_upload_join_gather_signal_hcl(
                            bk.dyn_moe_set.get(), join_credits, *exec_pl,
                            /*also_fence63=*/true, /*also_host=*/false);
                    }
                    if (prof_sram) t_moe_sub += (now_ms() - tl3);
                } else {
                    if (prof_sram) ++ovf_layers;
                    const bool ovf_stage = (ovf_init_l != nullptr && bk.hbm_ovf_fin != nullptr);
                    if (ovf_stage && bk.sram_ovf_save_sh) {
                        DirectPlan* init_ch[2] = {bk.sram_ovf_save_sh.get(), exec_pl};
                        rt_.submit_dyn_upload_join_gather_chain_sync(
                            bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes,
                            join_credits, std::span<DirectPlan* const>(init_ch, 2));
                    } else {
                        rt_.submit_dyn_upload_join_gather_chain_sync(
                            bk.dyn_moe_set.get(), eb_ptr, eb_addr, eb_bytes,
                            join_credits, std::span<DirectPlan* const>(&exec_pl, 1));
                    }
                    if (ovf_stage) {
                        ovf_init_l->patch_srf(0, uint32_t(eb));
                        DirectPlan* ifl[1] = {ovf_init_l};
                        rt_.flush_patches(ifl);
                        ovf_init_l->run();
                    }
                    DirectPlan* g_ovf_hbm = (bk.use_hbm_w13_hilo && bk.hbm_moe_gather_ovf_hilo)
                                                ? bk.hbm_moe_gather_ovf_hilo.get()
                                                : bk.moe_gather_ovf.get();
                    for (uint32_t m_start = m_cap_hbm; m_start < uint32_t(max_raw_cnt); m_start += m_cap_hbm) {
                        const bool is_last_pass = (m_start + m_cap_hbm >= uint32_t(max_raw_cnt));
                        g_ovf_hbm->patch_srf(0, m_cap_hbm | ((m_start >> 4) << 24));
                        g_ovf_hbm->run();
                        if (cfg_.dyn_ovf_batch && dyn_ovf_l && use_moe_fp8_143_) {
                            int o13_e[6][384]; int o13_n[6] = {0, 0, 0, 0, 0, 0};
                            int o2_e[6][384];  int o2_n[6]  = {0, 0, 0, 0, 0, 0};
                            for (int e = 0; e < e_loc; ++e) {
                                if (raw_cnt[e] <= int(m_start)) continue;
                                if (prof_sram) ++ovf_experts;
                                const int ocnt = std::min(raw_cnt[e] - int(m_start), int(m_cap_hbm));
                                const int oc13 = bk.use_hbm_w13_hilo ? (2 * ocnt) : ocnt;
                                const int et13 = (oc13 <= 8) ? 0 : ((oc13 <= 16) ? 1 : ((oc13 <= 32) ? 2 : ((oc13 <= 64) ? 3 : ((oc13 <= 128) ? 4 : 5))));
                                o13_e[et13][o13_n[et13]++] = e;
                                const int oc2 = layer_hbm_w2_hilo ? (2 * ocnt) : ocnt;
                                const int et2 = (oc2 <= 8) ? 0 : ((oc2 <= 16) ? 1 : ((oc2 <= 32) ? 2 : ((oc2 <= 64) ? 3 : ((oc2 <= 128) ? 4 : 5))));
                                o2_e[et2][o2_n[et2]++] = e;
                            }
                            j13_a.clear(); j2_a.clear();
                            for (int tier = 0; tier < 6; ++tier) {
                                const MmeTemplate* tm13 = m13_tab[tier];
                                for (int i = 0; i < o13_n[tier]; ++i) {
                                    const int e = o13_e[tier][i];
                                    j13_a.push_back({tm13, sc_.moe_x_exp + uint64_t(e) * x_stride_hbm,
                                                     fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                                     sc_.moe_y_w13 + uint64_t(e) * y13_stride_hbm, 0});
                                }
                            }
                            for (int tier = 0; tier < 6; ++tier) {
                                const MmeTemplate* tm2 = m2_tab[tier];
                                for (int i = 0; i < o2_n[tier]; ++i) {
                                    const int e = o2_e[tier][i];
                                    j2_a.push_back({tm2, sc_.moe_act_exp + uint64_t(e) * a_stride_hbm,
                                                    fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                                    sc_.moe_y_w2 + uint64_t(e) * y2_stride_hbm, 0});
                                }
                            }
                            bk.dyn_moe_set->reset();
                            const uint32_t c13_ovf = bk.dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                            const uint32_t c2_ovf  = bk.dyn_moe_set->set_stage(1u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                            bk.dyn_moe_set->upload();
                            dyn_ovf_l->set_dyn_wait(0, c13_ovf);
                            dyn_ovf_l->set_dyn_wait(1, c2_ovf);
                            if (is_last_pass) {
                                if (ovf_stage) {
                                    DirectPlan* ov_ch[4];
                                    size_t nov = 0;
                                    ov_ch[nov++] = dyn_ovf_l;
                                    if (bk.sram_ovf_rest_sh) ov_ch[nov++] = bk.sram_ovf_rest_sh.get();
                                    ov_ch[nov++] = bk.hbm_ovf_fin.get();
                                    if (use_tp4_dense_ && dl.shared_dn) ov_ch[nov++] = dl.shared_dn.get();
                                    seq_rs = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(ov_ch, nov),
                                                                         /*also_fence63=*/true, /*also_host=*/false);
                                } else if (use_tp4_dense_ && dl.shared_dn) {
                                    DirectPlan* ov_ch[2] = {dyn_ovf_l, dl.shared_dn.get()};
                                    seq_rs = rt_.submit_chain_signal_hcl(ov_ch, /*also_fence63=*/true, /*also_host=*/false);
                                } else {
                                    seq_rs = rt_.submit_plan_signal_hcl(*dyn_ovf_l,
                                                                        /*also_fence63=*/true, /*also_host=*/false);
                                }
                            } else {
                                dyn_ovf_l->run();
                            }
                        } else {
                            for (int e = 0; e < e_loc; ++e) {
                                if (raw_cnt[e] <= int(m_start)) continue;
                                if (prof_sram) ++ovf_experts;
                                ovf_exp_l->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride_hbm);
                                ovf_exp_l->patch_addr(1, fp8_w13_addr_[l] + uint64_t(e) * w13_stride);
                                ovf_exp_l->patch_addr(2, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                                ovf_exp_l->patch_addr(3, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                                if (use_moe_fp8_143_) {
                                    ovf_exp_l->patch_addr(4, sc_.moe_exp_sx + uint64_t(e) * 256ull * 4ull);
                                    ovf_exp_l->patch_addr(5, sc_.moe_act_exp + uint64_t(e) * a_stride_hbm);
                                    ovf_exp_l->patch_addr(6, sc_.moe_exp_as + uint64_t(e) * 64ull * 256ull * 4ull);
                                    ovf_exp_l->patch_addr(7, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                                    ovf_exp_l->patch_addr(8, sc_.moe_y_w2 + uint64_t(e) * y2_stride_hbm);
                                    ovf_exp_l->patch_srf(0, uint32_t(e));
                                } else {
                                    ovf_exp_l->patch_addr(4, sc_.moe_act_exp + uint64_t(e) * a_stride_hbm);
                                    ovf_exp_l->patch_addr(5, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                                    ovf_exp_l->patch_addr(6, sc_.moe_y_w2 + uint64_t(e) * y2_stride_hbm);
                                }
                                ovf_exp_l->run();
                            }
                            if (use_moe_fp8_143_) {
                                ovf_red_l->patch_srf(0, uint32_t(eb));
                                if (ovf_stage) { DirectPlan* rfl[1] = {ovf_red_l}; rt_.flush_patches(rfl); }
                            }
                            if (is_last_pass) {
                                if (ovf_stage) {
                                    DirectPlan* ov_ch[4];
                                    size_t nov = 0;
                                    ov_ch[nov++] = ovf_red_l;
                                    if (bk.sram_ovf_rest_sh) ov_ch[nov++] = bk.sram_ovf_rest_sh.get();
                                    ov_ch[nov++] = bk.hbm_ovf_fin.get();
                                    if (use_tp4_dense_ && dl.shared_dn) ov_ch[nov++] = dl.shared_dn.get();
                                    seq_rs = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(ov_ch, nov),
                                                                         /*also_fence63=*/true, /*also_host=*/false);
                                } else if (use_tp4_dense_ && dl.shared_dn) {
                                    DirectPlan* ov_ch[2] = {ovf_red_l, dl.shared_dn.get()};
                                    seq_rs = rt_.submit_chain_signal_hcl(ov_ch, /*also_fence63=*/true, /*also_host=*/false);
                                } else {
                                    seq_rs = rt_.submit_plan_signal_hcl(*ovf_red_l,
                                                                        /*also_fence63=*/true, /*also_host=*/false);
                                }
                            } else {
                                ovf_red_l->run();
                            }
                        }
                    }
                    if (prof_sram) t_ovf += (now_ms() - tl3);
                }
            } else {
                const bool use_wht_sram_l = layer_wht64 && (bk.sram_reduce_wht64 != nullptr);
                const uint32_t w2_deq_wait_sram = use_wht_sram_l ? (use_tp4_moe_ ? 192u : 48u) : 24u;
                DirectPlan* sram_red_l  = use_wht_sram_l ? bk.sram_reduce_wht64.get() : bk.sram_reduce.get();
                DirectPlan* sram_ovf_ex = (use_wht_sram_l && bk.sram_ovf_exp_wht64) ? bk.sram_ovf_exp_wht64.get() : bk.sram_ovf_exp.get();
                DirectPlan* sram_ovf_rd = (use_wht_sram_l && bk.sram_ovf_red_wht64) ? bk.sram_ovf_red_wht64.get() : bk.sram_ovf_red.get();
                DirectPlan* sram_ovf_in = (use_wht_sram_l && bk.hbm_ovf_red_init_wht64) ? bk.hbm_ovf_red_init_wht64.get() : bk.hbm_ovf_red_init.get();
                int n_act = 0;
                int tier_cnt[6] = {0, 0, 0, 0, 0, 0};
                int32_t tier_buf[6][384];
                for (int e = 0; e < e_loc; ++e) {
                    const int c = raw_cnt[e];
                    if (c > max_raw_cnt) max_raw_cnt = c;
                    if (c > 0) {
                        const int cnt = std::min(c, int(m_cap));
                        const int t = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                        tier_buf[t][tier_cnt[t]++] = e;
                    } else if (prof_sram) {
                        ++zero_experts;
                    }
                }
                for (int t = 0; t < 6; ++t) {
                    for (int i = 0; i < tier_cnt[t]; ++i) active_e[n_act++] = tier_buf[t][i];
                }
                if (!use_tp4_moe_ && n_act > 2) {
                    int32_t folded[384];
                    int lo = 0, hi = n_act - 1, out_i = 0;
                    while (lo < hi) {
                        folded[out_i++] = active_e[lo++];
                        folded[out_i++] = active_e[hi--];
                    }
                    if (lo == hi) folded[out_i++] = active_e[lo];
                    for (int i = 0; i < n_act; ++i) active_e[i] = folded[i];
                }
                if (prof_sram && max_raw_cnt > max_cnt_seen) max_cnt_seen = max_raw_cnt;

                const int l_off = (l - hbm_fp8_layers_) * e_loc;
                if (use_tp4_moe_) {
                    for (int i = 0; i < n_act; ++i) {
                        meta_host[384 + i] = l_off + active_e[i];
                        meta_host[768 + i] = active_e[i];
                    }
                    for (int i = n_act; i < 384; ++i) {
                        meta_host[384 + i] = -1;
                        meta_host[768 + i] = -1;
                    }
                    meta_host[256] = l * e_loc;
                } else {
                    for (int i = 0; i < n_act; ++i) {
                        meta_host[i] = l_off + active_e[i];
                        meta_host[128 + i] = active_e[i];
                    }
                    for (int i = n_act; i < 128; ++i) {
                        meta_host[i] = -1;
                        meta_host[128 + i] = -1;
                    }
                    meta_host[256] = l * e_loc;
                }

                dset->reset();
                const int k_chunk_i = use_tp4_moe_ ? 96 : 48;
                const int n_chunks = (n_act + k_chunk_i - 1) / k_chunk_i;
                DirectPlan* chain[16];
                int n_plans = 0;
                for (int c = 0; c < n_chunks; ++c) {
                    const uint32_t base = uint32_t(c * k_chunk_i);
                    const uint32_t n_c = uint32_t(std::min(k_chunk_i, n_act - c * k_chunk_i));
                    auto& p13 = *dp_shared_sram_w13_core_[c];
                    auto& p2  = *(use_wht_sram_l ? dp_shared_sram_w2_wht64_[c] : dp_shared_sram_w2_[c]);

                    if (use_tp4_moe_) {
                        const uint32_t n_b13 = (n_c + 3u) / 4u;
                        const uint64_t opt_m13 = (1ull << n_b13) - 1ull;
                        p13.set_opt_mask(opt_m13);
                        dset->reset_diff_state();
                        uint32_t tail13_sigs = 0;
                        for (uint32_t b = 0; b < n_b13; ++b) {
                            const uint32_t buf = b & 1u;
                            const uint64_t sb13 = s_w13[buf];
                            DirectMmeJob jobs13[4];
                            size_t nj13 = 0;
                            for (uint32_t s = 0; s < 4u; ++s) {
                                const uint32_t k = b * 4u + s;
                                if (k >= n_c) break;
                                const uint32_t e = uint32_t(active_e[base + k]);
                                const int cnt = std::min(raw_cnt[e], int(m_cap));
                                const int tier = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                                jobs13[nj13++] = {m13_tab[tier],
                                                  sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                  sb13 + uint64_t(s) * w13_stride,
                                                  sc_.moe_y_w13 + uint64_t(k) * y13_stride, 0};
                            }
                            const bool is_tail = (b + 2u >= n_b13);
                            const uint32_t sob13 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 24u + b);
                            const uint32_t sig13 = dset->set_stage(uint32_t(c) * 24u + b,
                                                                   std::span<const DirectMmeJob>(jobs13, nj13),
                                                                   /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13, async_prep);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(b), sig13);
                        }
                        p13.set_dyn_host_credits(tail13_sigs);

                        const uint32_t n_b2 = (n_c + 7u) / 8u;
                        const uint64_t opt_m2 = (1ull << n_b2) - 1ull;
                        p2.set_opt_mask(opt_m2);
                        dset->reset_diff_state();
                        uint32_t tail2_sigs = 0;
                        for (uint32_t p = 0; p < n_b2; ++p) {
                            const uint32_t buf = p & 1u;
                            const uint64_t sb2 = s_w2_pair[buf];
                            DirectMmeJob jobs2[8];
                            size_t nj2 = 0;
                            for (uint32_t s = 0; s < 8u; ++s) {
                                const uint32_t k = p * 8u + s;
                                if (k >= n_c) break;
                                const uint32_t e = uint32_t(active_e[base + k]);
                                const int cnt = std::min(raw_cnt[e], int(m_cap));
                                const int cnt_w2 = layer_sram_w2_hilo ? (2 * cnt) : cnt;
                                const int tier = (cnt_w2 <= 8) ? 0 : ((cnt_w2 <= 16) ? 1 : ((cnt_w2 <= 32) ? 2 : ((cnt_w2 <= 64) ? 3 : ((cnt_w2 <= 128) ? 4 : 5))));
                                jobs2[nj2++] = {m2_tab[tier],
                                                sc_.moe_act_exp + uint64_t(e) * a_stride_sram,
                                                sb2 + uint64_t(s) * w2_stride,
                                                sc_.moe_y_w2 + uint64_t(e) * y2_stride_sram, 0};
                            }
                            const bool is_tail = (p + 2u >= n_b2);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 12u + p);
                            const uint32_t sig2 = dset->set_stage(96u + uint32_t(c) * 12u + p,
                                                                  std::span<const DirectMmeJob>(jobs2, nj2),
                                                                  /*has_wait=*/true, w2_deq_wait_sram, buf ? 2u : 3u, sob2, async_prep);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    } else {
                        const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                        p13.set_opt_mask(opt_m13);

                        dset->reset_diff_state();
                        uint32_t tail13_sigs = 0;
                        for (uint32_t k = 0; k < n_c; ++k) {
                            const uint32_t e = uint32_t(active_e[base + k]);
                            const int cnt = std::min(raw_cnt[e], int(m_cap));
                            const int tier = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
                            const uint32_t buf = k & 1u;
                            const bool is_tail = (k + 2u >= n_c);

                            const DirectMmeJob jm13{m13_tab[tier],
                                                    sc_.moe_x_exp + uint64_t(e) * x_stride,
                                                    s_w13[buf],
                                                    sc_.moe_y_w13 + uint64_t(k) * y13_stride, 0};
                            const uint32_t sob13 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 48u + k);
                            const uint32_t sig13 = dset->set_stage(base + k, std::span<const DirectMmeJob>(&jm13, 1),
                                                                   /*has_wait=*/true, 24u, buf ? 2u : 3u, sob13, async_prep);
                            if (is_tail) tail13_sigs += sig13;
                            else         p13.set_dyn_wait(int(k), sig13);
                        }
                        p13.set_dyn_host_credits(tail13_sigs);

                        const uint32_t n_pairs = (n_c + 1u) / 2u;
                        const uint64_t opt_m2 = (1ull << n_pairs) - 1ull;
                        p2.set_opt_mask(opt_m2);
                        dset->reset_diff_state();
                        uint32_t tail2_sigs = 0;
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const uint32_t k0 = p * 2u;
                            const uint32_t e0 = uint32_t(active_e[base + k0]);
                            const int cnt0 = std::min(raw_cnt[e0], int(m_cap));
                            const int cnt0_w2 = layer_sram_w2_hilo ? (2 * cnt0) : cnt0;
                            const int t0 = (cnt0_w2 <= 8) ? 0 : ((cnt0_w2 <= 16) ? 1 : ((cnt0_w2 <= 32) ? 2 : ((cnt0_w2 <= 64) ? 3 : ((cnt0_w2 <= 128) ? 4 : 5))));
                            const uint32_t buf = p & 1u;
                            const uint64_t sb_pair = s_w2_pair[buf];
                            DirectMmeJob jobs2[2];
                            size_t nj = 1;
                            jobs2[0] = {m2_tab[t0], sc_.moe_act_exp + uint64_t(e0) * a_stride_sram,
                                        sb_pair, sc_.moe_y_w2 + uint64_t(e0) * y2_stride_sram, 0};
                            if (k0 + 1u < n_c) {
                                const uint32_t e1 = uint32_t(active_e[base + k0 + 1u]);
                                const int cnt1 = std::min(raw_cnt[e1], int(m_cap));
                                const int cnt1_w2 = layer_sram_w2_hilo ? (2 * cnt1) : cnt1;
                                const int t1 = (cnt1_w2 <= 8) ? 0 : ((cnt1_w2 <= 16) ? 1 : ((cnt1_w2 <= 32) ? 2 : ((cnt1_w2 <= 64) ? 3 : ((cnt1_w2 <= 128) ? 4 : 5))));
                                jobs2[1] = {m2_tab[t1], sc_.moe_act_exp + uint64_t(e1) * a_stride_sram,
                                            sb_pair + w2_stride, sc_.moe_y_w2 + uint64_t(e1) * y2_stride_sram, 0};
                                nj = 2;
                            }
                            const bool is_tail = (p + 2u >= n_pairs);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 24u + p);
                            const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * 24u + p,
                                                                  std::span<const DirectMmeJob>(jobs2, nj),
                                                                  /*has_wait=*/true, w2_deq_wait_sram, buf ? 2u : 3u, sob2, async_prep);
                            if (is_tail) tail2_sigs += sig2;
                            else         p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    }
                    chain[n_plans++] = &p13;
                    DirectPlan* sw_c = (use_wht_sram_l && bk.sram_swiglu_wht64[c]) ? bk.sram_swiglu_wht64[c].get() : bk.sram_swiglu[c].get();
                    if (sw_c) chain[n_plans++] = sw_c;
                    chain[n_plans++] = &p2;
                }
                chain[n_plans++] = sram_red_l;
                const double tl3 = prof_sram ? now_ms() : 0.0;
                if (prof_sram) t_build += (tl3 - tl2);

                const void* meta_ptr = (n_act > 0) ? static_cast<const void*>(meta_host) : nullptr;
                const uint32_t meta_nb = (n_act > 0) ? uint32_t((use_tp4_moe_ ? 1152u : 260u) * 4u) : 0u;
                if (max_raw_cnt <= int(m_cap)) {
                    if (use_tp4_dense_ && dl.shared_dn) chain[n_plans++] = dl.shared_dn.get();
                    seq_rs = rt_.submit_dyn_upload_join_gather_chain_signal_hcl(
                        (n_act > 0) ? dset : nullptr, meta_ptr, sc_.moe_meta, meta_nb,
                        join_credits, std::span<DirectPlan* const>(chain, size_t(n_plans)),
                        /*also_fence63=*/true, /*also_host=*/false);
                    if (prof_sram) t_moe_sub += (now_ms() - tl3);
                } else {
                    // Rare lossless overflow pass (only if >m_cap tokens hit a single expert!): high-SRAM s_cnt/s_hits stay intact!
                    if (prof_sram) ++ovf_layers;
                    const bool ovf_stage = (sram_ovf_in != nullptr && bk.hbm_ovf_fin != nullptr);
                    if (ovf_stage) {
                        sram_ovf_in->patch_srf(0, uint32_t(l * e_loc));
                        DirectPlan* ifl[1] = {sram_ovf_in};
                        rt_.flush_patches(ifl);
                        chain[n_plans - 1] = sram_ovf_in;
                    }
                    rt_.submit_dyn_upload_join_gather_chain_sync(
                        (n_act > 0) ? dset : nullptr, meta_ptr, sc_.moe_meta, meta_nb,
                        join_credits, std::span<DirectPlan* const>(chain, size_t(n_plans)));
                    if (!use_moe_fp8_143_) {
                        sram_ovf_ex->patch_addr(0, mxfp4_w13_w_addr_[l]);
                        sram_ovf_ex->patch_addr(1, mxfp4_w13_s_addr_[l]);
                        sram_ovf_ex->patch_addr(2, mxfp4_w2_w_addr_[l]);
                        sram_ovf_ex->patch_addr(3, mxfp4_w2_s_addr_[l]);
                    }
                    for (uint32_t m_start = m_cap; m_start < uint32_t(max_raw_cnt); m_start += m_cap) {
                        const bool is_last_pass = (m_start + m_cap >= uint32_t(max_raw_cnt));
                        bk.moe_gather_ovf->patch_srf(0, m_cap | ((m_start >> 4) << 24));
                        bk.moe_gather_ovf->run();
                        for (int e = 0; e < e_loc; ++e) {
                            if (raw_cnt[e] <= int(m_start)) continue;
                            if (prof_sram) ++ovf_experts;
                            if (use_moe_fp8_143_) {
                                const int ge = l_off + e;
                                sram_ovf_ex->patch_addr(0, sc_.moe_x_exp + uint64_t(e) * x_stride);
                                sram_ovf_ex->patch_addr(1, sc_.moe_act_exp + uint64_t(e) * a_stride_sram);
                                sram_ovf_ex->patch_addr(2, sc_.moe_y_w2 + uint64_t(e) * y2_stride_sram);
                                sram_ovf_ex->patch_srf(0, uint32_t(-(ge + 1)));
                                sram_ovf_ex->patch_srf(1, uint32_t(ge));
                                sram_ovf_ex->patch_srf(2, uint32_t(-(e + 1)));
                            } else {
                                sram_ovf_ex->patch_addr(4, sc_.moe_x_exp + uint64_t(e) * x_stride);
                                sram_ovf_ex->patch_addr(5, sc_.moe_exp_cnt + uint64_t(e) * 64ull * 4ull);
                                sram_ovf_ex->patch_addr(6, sc_.moe_exp_tw + uint64_t(e) * 256ull * 4ull);
                                sram_ovf_ex->patch_addr(7, sc_.moe_act_exp + uint64_t(e) * a_stride_sram);
                                sram_ovf_ex->patch_addr(8, sc_.moe_y_w2 + uint64_t(e) * y2_stride_sram);
                                sram_ovf_ex->patch_srf(0, uint32_t(-int32_t(e + 1)));
                            }
                            sram_ovf_ex->run();
                        }
                        if (use_moe_fp8_143_) {
                            sram_ovf_rd->patch_srf(0, uint32_t(l * e_loc));
                            if (ovf_stage) { DirectPlan* rfl[1] = {sram_ovf_rd}; rt_.flush_patches(rfl); }
                        }
                        if (is_last_pass) {
                            if (ovf_stage) {
                                DirectPlan* ov_ch[3];
                                size_t nov = 0;
                                ov_ch[nov++] = sram_ovf_rd;
                                ov_ch[nov++] = bk.hbm_ovf_fin.get();
                                if (use_tp4_dense_ && dl.shared_dn) ov_ch[nov++] = dl.shared_dn.get();
                                seq_rs = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(ov_ch, nov),
                                                                     /*also_fence63=*/true, /*also_host=*/false);
                            } else if (use_tp4_dense_ && dl.shared_dn) {
                                DirectPlan* ov_ch[2] = {sram_ovf_rd, dl.shared_dn.get()};
                                seq_rs = rt_.submit_chain_signal_hcl(ov_ch, /*also_fence63=*/true, /*also_host=*/false);
                            } else {
                                seq_rs = rt_.submit_plan_signal_hcl(*sram_ovf_rd,
                                                                    /*also_fence63=*/true, /*also_host=*/false);
                            }
                        } else {
                            sram_ovf_rd->run();
                        }
                    }
                    if (prof_sram) t_ovf += (now_ms() - tl3);
                }
            }
            const double tl4 = prof_sram ? now_ms() : 0.0;
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
            if (use_tp4_dense_) {
                if (tp4_use_ag(T_ver)) {
                    // Pre-union sc_.y_moe_ag; separated every layer by attn_out AG/AR on comm_.
                    CommStreamDesc ag_desc{};
                    ag_desc.allow_rtr_elision = true;
                    (void)comm_->all_gather_async(sc_.y_moe_part, sc_.y_moe_ag, size_t(T_ver) * kDim, hcclBfloat16, ag_desc);
                } else {
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                }
            } else {
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_ver) * kDim,
                                      use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16, hcclSum);
            }
            const auto ev_rs = comm_->record_long_so();

            const bool next_is_mme_idx =
                big_mme && (l + 1 < 40) && (index_source_ordinal(l + 1) >= 0);
            const bool need_host = (l == 39) || next_is_mme_idx;
            patch_post_moe(l);
            // W3 Item 1b (port of W1-P1.3): Pre-patch & overlap layer l+1's disjoint [(l+1)&1] DB plans' PDMA_TX
            // behind HCL MoE AG/AR (ev_rs), eliminating synchronous flush_patches stalls across all 40 layers!
            DirectPlan* nf_arr[4] = {};
            size_t n_nf = 0;
            pre_flushed_l = -1;
            pre_flushed_pre = nullptr;
            if (l + 1 < 40) {
                if (!single_slot_t12 && !bk.verify_pre[l + 1][cb] && (l + 1 != 1) && (l + 1 != 14) &&
                    !(cb == 3 && index_source_ordinal(l + 1) >= 0)) {
                    DirectPlan* npre = resolve_and_patch_verify_pre(l + 1);
                    if (npre) {
                        nf_arr[n_nf++] = npre;
                        pre_flushed_pre = npre;
                    }
                }
                if (use_tp4_dense_) {
                    patch_post_attn_and_shg(l + 1);
                    DirectPlan* pa_next = bk.verify_post_attn_for(l + 1, hbm_fp8_layers_);
                    if (!bk.verify_post_attn[l + 1] && pa_next) {
                        nf_arr[n_nf++] = pa_next;
                    }
                    if (!bk.verify_layers[l + 1].shared_up_g && bk.shared_up_g_db[(l + 1) & 1]) {
                        nf_arr[n_nf++] = bk.shared_up_g_db[(l + 1) & 1].get();
                    }
                }
                pre_flushed_l = l + 1;
            }
            if (!use_tp4_dense_ && has_sh_dn) {
                rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.verify_post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true,
                                                 std::span<DirectPlan* const>(nf_arr, n_nf));
            } else {
                DirectPlan* self_nf[1] = {bk.verify_post_moe_for(l)};
                const std::span<DirectPlan* const> nf_span =
                    (n_nf > 0) ? std::span<DirectPlan* const>(nf_arr, n_nf)
                               : std::span<DirectPlan* const>(self_nf, 1);
                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.verify_post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true,
                                          nf_span);
            }
            if (need_host) {
                rt_.wait_host_credits(1);
                host_kv_.mark_fence63_drained();
            }
            if (prof_sram) t_rs_post += (now_ms() - tl4);
        }
        if (prof_sram) {
            static int pcnt = 0;
            if (++pcnt % 4 == 0) {
                const int tot_e = 40 * e_loc;
                std::printf("  [SRAM_PROF B=%d K=%d cb=%d max_p=%d m_cap=%u] pre_ag=%.1f (hk_topk=%.1f hk_ing=%.1f hk_remap=%.1f) wait_rx=%.1f build=%.1f moe_sub=%.1f ovf=%.1f rs_post=%.1f ms | ovf_L=%d/40 ovf_e=%d max_cnt=%d act=%d/%d (%.1f/L)\n",
                            B_local, k_ver, cb, max_p, m_cap, t_pre_ag, t_hk_topk, t_hk_ing, t_hk_remap,
                            t_wait_rx, t_build, t_moe_sub, t_ovf, t_rs_post,
                            ovf_layers, ovf_experts, max_cnt_seen, tot_e - zero_experts, tot_e,
                            double(tot_e - zero_experts) / 40.0);
            }
        }
    } else if (start_layer < 40) {
        const int chunks[4][2] = {{0, 1}, {1, 14}, {14, 27}, {27, 40}};
        for (int ci = 0; ci < 4; ++ci) {
            const int l0 = std::max(chunks[ci][0], start_layer), l1 = chunks[ci][1];
            if (l0 >= l1) continue;
            if (l0 == 1) {
                fut_l1.get();
                rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(T_ver * 6144 * 2));
                fut_l14 = std::async(std::launch::async, [&]() {
                    engram_->prefetch_bf16(1, h_l14, T_ver);
                    engram_->gather_bf16(1, h_l14, T_ver, h_engram_l14_->as<uint16_t>());
                });
            } else if (l0 == 14) {
                fut_l14.get();
                rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(T_ver * 6144 * 2));
            }

            if (use_t2) {
                const bool drain_chunk = (ci > 0);
                for (int l = l0; l < l1; ++l) {
                    auto& dl = bk.verify_layers[l];
                    const bool next_is_big_idx = (big_mme || use_dp_mme) && (l + 1 < l1) && (index_source_ordinal(l + 1) >= 0);
                    const bool hk_short_dp = (cb < 3) && host_kv_.enabled() && (Dsv41KvCache::kv_src_slot(l) >= 0);
                    const bool is_chunk_end = (drain_chunk && (l + 1 == l1)) || next_is_big_idx || hk_short_dp;

                    const uint64_t seq_ag = submit_dp_verify_pre(l);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                    if (use_tp4_dense_) {
                        if (tp4_use_ag(T_ver)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16);
                        else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                        const auto ev_att = comm_->record_long_so();
                        patch_post_attn_and_shg(l);
                        DirectPlan* ffn_ch[3] = {bk.verify_post_attn_for(l), dl.moe_glob.get(), dl.shared.get()};
                        uint64_t seq_ffn = 0;
                        rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                            ffn_ch, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/true);
                        comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                        if (tp4_use_ag(T_ver)) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T_ver) * kDim, hcclBfloat16);
                        else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                        const auto ev_rs = comm_->record_long_so();
                        patch_post_moe(l);
                        rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                  *bk.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                    } else {
                        comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16);
                        const auto ev_ag = comm_->record_long_so();

                        uint64_t seq_rs = 0;
                        if (dl.shared_up && dl.shared_dn) {
                            rt_.submit_overlap_then_join_hcl(*dl.shared_up, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                             *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/true);

                            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                            comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_ver) * kDim,
                                                  (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                            const auto ev_rs = comm_->record_long_so();

                            rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                             *bk.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                        } else {
                            rt_.submit_overlap_then_join_hcl(*dl.shared, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                             *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/false);

                            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                            comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_ver) * kDim,
                                                  (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                            const auto ev_rs = comm_->record_long_so();

                            rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                      *bk.verify_post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                        }
                    }
                    if (is_chunk_end) {
                        rt_.wait_host_credits(1);
                        host_kv_.mark_fence63_drained();
                    }
                    if (hk_short_dp) ingest_dp_positions(l);
                }
            } else {
                for (int l = l0; l < l1; ++l) {
                    auto& dl = bk.verify_layers[l];
                    const int ii_raw = (cb == 3) ? index_source_ordinal(l) : -1;
                    const int ii = use_t6_mme ? ii_raw : -1;
                    if (cb == 3 && host_kv_.enabled() && ii_raw >= 0) {
                        run_dp_hk_cb3_stage(l, ii_raw);
                        DirectPlan* hk_b = resolve_and_patch_idx_b(l, ii_raw);
                        hk_b->run();
                        host_kv_.mark_fence63_drained();
                    } else if (ii_raw >= 0 && use_dp_mme) {
                        (void)run_dp_mme_idx_stage(l, resolve_and_patch_idx_a(l, ii_raw),
                                                   resolve_and_patch_idx_b(l, ii_raw), /*signal_hcl=*/false);
                    } else if (ii >= 0) {
                        if (fast_4k_mme) {
                            bk.verify_pre_idx_a[ii]->run();
                            dspark_c1_.idx_mme_t6_4096[ii]->run();
                            bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                            bk.verify_pre_idx_b[ii]->run();
                        } else {
                            const int ratio = Dsv41KvCache::compress_ratio(l);
                            const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                            const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                            const int clen = (ratio == 2) ? ((start_pos0 + kVerifyK) >> 1) : (start_pos0 + kVerifyK);
                            if (l > 20 && clen > 16384) {
                                bk.verify_pre_idx_a[ii]->run();
                                dspark_c1_.idx_mme_t6_pruned->run();
                                bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                                bk.verify_pre_idx_b[ii]->run();
                            } else if (clen > kIdxTopK && ((use_pf_stream_idx_ && clen > int(c1_strm_cap)) || kv_.stream_idx_mirror || use_route1c_)) {
                                const bool did_topk = run_dp_t6_stream_idx(bk.verify_pre_idx_a[ii].get(), l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                                bk.verify_pre_idx_b[ii]->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                                bk.verify_pre_idx_b[ii]->run();
                            } else {
                                bk.verify_pre_idx_a[ii]->run();
                                if (clen > kIdxTopK) {
                                    uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                                    uint32_t rem = uint32_t(clen) - mme_end;
                                    if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                                    for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 131072u) {
                                        patch_t6_128k(0, ik_base, ratio, bk_off, std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u),
                                                      max_cmp_l, false, kv_owner, 0, l, /*do_stream=*/false);
                                        dspark_c1_.idx_mme_t6_64k[0]->run();
                                    }
                                    if (rem > 0u) {
                                        patch_t6_tail(0, ik_base, ratio, mme_end);
                                        dspark_c1_.idx_tail_t6[0]->run();
                                    }
                                }
                                bk.verify_pre_idx_b[ii]->set_opt_mask(~uint64_t(0));
                                bk.verify_pre_idx_b[ii]->run();
                            }
                        }
                    } else {
                        DirectPlan* pre_p = resolve_and_patch_verify_pre(l);
                        pre_p->run();
                        if (cb < 3 && host_kv_.enabled()) ingest_dp_positions(l);
                    }
                    if (use_tp4_dense_) {
                        if (is_dp2_tp4()) {
                            if (dp2_tp4_att_ag(T_ver)) {
                                tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16);
                            } else {
                                tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                            }
                            tpc->synchronize();
                            patch_post_attn_and_shg(l);
                            bk.verify_post_attn_for(l)->run();
                            if ((T_ver % 4) == 0) {
                                const size_t chunk_elems = size_t(T_ver / 4) * kDim;
                                comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                                  sc_.x_glob, chunk_elems, hcclBfloat16);
                                comm_->synchronize();
                            } else {
                                dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16);
                                dp_comm_->synchronize();
                            }
                            dl.moe_glob->run();
                            if (dl.shared) dl.shared->run();
                            else { dl.shared_up->run(); bk.shared_dn_for(l)->run(); }
                            comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(TG_ver) * kDim,
                                              dp2_moe_f32() ? hcclFloat32 : hcclBfloat16, hcclSum);
                            comm_->synchronize();
                        } else {
                            if (cfg_.world_size > 1 && comm_) {
                                if (tp4_use_ag(T_ver)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16);
                                else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                                comm_->synchronize();
                            }
                            patch_post_attn_and_shg(l);
                            bk.verify_post_attn_for(l)->run();
                            dl.moe_glob->run();
                            if (dl.shared) dl.shared->run();
                            else { dl.shared_up->run(); dl.shared_dn->run(); }
                            if (cfg_.world_size > 1 && comm_) {
                                if (tp4_use_ag(T_ver)) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T_ver) * kDim, hcclBfloat16);
                                else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T_ver) * kDim, hcclBfloat16, hcclSum);
                                comm_->synchronize();
                            }
                        }
                    } else if (cfg_.world_size > 1 && comm_) {
                        comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T_ver) * kDim, hcclBfloat16);
                        if (dl.shared) dl.shared->run();
                        else { dl.shared_up->run(); dl.shared_dn->run(); }
                        comm_->synchronize();
                        dl.moe_glob->run();
                        comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_ver) * kDim,
                                              (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                        comm_->synchronize();
                    } else {
                        if (dl.shared) dl.shared->run();
                        else { dl.shared_up->run(); dl.shared_dn->run(); }
                        dl.moe_glob->run();
                    }
                    patch_post_moe(l);
                    bk.verify_post_moe_for(l)->run();
                }
            }
        }
    }

    if (bk.verify_head_has_sparse) cov_two_stage_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
    else cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);

    if (use_tp4_dense_ && tpc) {
        tp4_sparse_rows_ = 0;
        const bool fast_sparse_ag = gather_sparse_topk && bk.verify_head_has_sparse &&
                                    use_two_stage_lmhead_ && fp8_head_addr_ != 0 &&
                                    lmhead_k_part_ > 0 && lmhead_k_part_ <= 63 &&
                                    T_ver <= sc_.argmax_max_slots;
        if (fast_sparse_ag) {
            const size_t n_elems = size_t(T_ver) * 24u * 64u;
            if (use_t2 && use_t2_tp) {
                const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*bk.verify_head, /*also_fence63=*/true, /*also_host=*/false);
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
            } else {
                bk.verify_head->run();
            }
            tpc->all_gather(sc_.argmax_val, sc_.tp4_ag_val, n_elems, hcclFloat32);
            tpc->all_gather(sc_.argmax_idx, sc_.tp4_ag_idx, n_elems, hcclInt32);
            tpc->synchronize();
            tp4_sparse_rows_ = T_ver;
            Dsv41VerifyResult res;
            res.target_tokens.assign(size_t(T_ver), 0);
            res.verify_ms = now_ms() - t0;
            return res;
        }
        if (use_t2 && use_t2_tp) {
            const uint64_t seq_vh = rt_.submit_plan_signal_hcl(*bk.verify_head, /*also_fence63=*/true, /*also_host=*/false);
            tpc->wait_long_so(rt_.hcl_out_long_so(), seq_vh);
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(T_ver) * 64u, hcclFloat32);
            const auto ev_vh = tpc->record_long_so();
            rt_.submit_plan_after_hcl(uint32_t(ev_vh.long_so_index), ev_vh.target_value,
                                      *bk.verify_argmax_reduce, /*signal_host=*/true, nullptr, /*also_fence63=*/true);
            rt_.wait_host_credits(1);
        } else {
            bk.verify_head->run();
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(T_ver) * 64u, hcclFloat32);
            tpc->synchronize();
            bk.verify_argmax_reduce->run();
        }
        Dsv41VerifyResult res;
        res.target_tokens.resize(size_t(T_ver));
        rt_.pdma_d2h_sync(sc_.dfly_out_toks, res.target_tokens.data(), uint32_t(size_t(T_ver) * 4u));
        resolve_bounded_lmhead_fallbacks(T_ver, res.target_tokens);
        if (gather_sparse_topk) gather_tp4_verify_topk(T_ver);
        res.verify_ms = now_ms() - t0;
        return res;
    }

    bk.verify_head->run();
    bool ran_sparse_topk = bk.verify_head_has_sparse;
    if (gather_sparse_topk && !ran_sparse_topk && lmhead_k_part_ > 0 && lmhead_k_part_ <= 63) {
        if (!bk.verify_sparse_topk) {
            bk.verify_sparse_topk = std::make_unique<DirectPlan>(rt_);
            const uint32_t V_loc = uint32_t(tp4_vocab());
            const uint32_t v_off = uint32_t(tp4_vocab_off());
            DirectTpcTensor t_am[3] = {
                t2(sc_.logits, DType::F32, V_loc, uint32_t(T_ver)),
                t3(sc_.argmax_val, DType::F32, 64, 24, uint32_t(T_ver)),
                t3(sc_.argmax_idx, DType::I32, 64, 24, uint32_t(T_ver)),
            };
            const uint32_t s_am[2] = {V_loc | (uint32_t(lmhead_k_part_) << 24), v_off};
            bk.verify_sparse_topk->add_tpc_grid(k_.argmax, t_am, s_am, {24u * uint32_t(T_ver), 1, 1, 1, 1},
                                                0, 24, -1, 0, -1);
            bk.verify_sparse_topk->prepare();
        }
        bk.verify_sparse_topk->run();
        ran_sparse_topk = true;
    }
    last_verify_has_sparse_ = ran_sparse_topk;

    std::vector<float> mv(size_t(T_ver) * 24 * 64);
    std::vector<int32_t> mi(size_t(T_ver) * 24 * 64);
    DirectRuntime::PdmaD2H d2hs[2] = {
        {sc_.argmax_val, mv.data(), uint32_t(mv.size() * 4)},
        {sc_.argmax_idx, mi.data(), uint32_t(mi.size() * 4)},
    };
    rt_.pdma_d2h_scatter_sync(d2hs);

    Dsv41VerifyResult res;
    res.target_tokens.resize(size_t(T_ver));
    for (int t = 0; t < T_ver; ++t) {
        float best_v = -1.0e30f;
        int32_t best_i = 0;
        const size_t base = size_t(t) * 24 * 64;
        for (int p = 0; p < 24; ++p) {
            const float v = mv[base + size_t(p) * 64];
            const int32_t idx = mi[base + size_t(p) * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        res.target_tokens[size_t(t)] = best_i;
    }
    if (ep8_dyn_rep_active_ && bk.use_dyn_moe && use_t2_all && B_plan >= 2 && TG_ver > 48) {
        maybe_rebalance_ep8_dyn_replicas(B_plan, TG_ver);
    }
    res.verify_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::dspark_commit_batch(const int32_t* start_positions, const int32_t* committed, int B_local,
                                      int slot_base, int k_ver_override) {
    drain_c1_commit();
    if (slot_base < 0 || (slot_base > 0 && B_local != 32)) {
        throw std::invalid_argument("dspark_commit_batch: invalid slot_base=" + std::to_string(slot_base));
    }
    if (B_local == 64 && cp_hyst_.fb128_degraded_to_f2) {
        throw std::logic_error(
            "dsv41: dspark_commit_batch(B=64) called while FB128 is degraded to F2 (2x FB96); "
            "callers must commit each B=32 slice immediately after its verify at slot_base=0/32");
    }
    const int k_ver = (k_ver_override > 0) ? k_ver_override : k_fold_for_batch(B_local);
    const int B_plan = select_verify_plan_batch(B_local, k_ver);
    const int T_act = k_ver * B_local;
    const int T_ver = k_fold_for_batch(B_plan) * B_plan;
    if (B_local <= 0 || B_local > kMaxVerifyBatch || T_ver > kMaxVerifyTokens || T_act > T_ver) {
        throw std::runtime_error("dspark_commit_batch: B_local/T_ver exceeds kMaxVerifyTokens");
    }
    prepare_dspark_dp(B_plan);
    if (B_local == 64 && cp_hyst_.fb128_degraded_to_f2) {
        throw std::logic_error(
            "dsv41: dspark_commit_batch(B=64) tripped CL-5 F2 degradation during prepare_dspark_dp");
    }
    auto& bk = dspark_dp_[dp_bucket_index(B_plan)];
    bk.last_used_seq = ++dp_lru_clock_;
    if (bk.B_local >= 2 && !dfly2_enabled_) {
        const uint32_t want_sf = pack_slot_fold(k_ver, slot_base, 0);
        if (bk.cur_commit_fold_sf0 != want_sf) {
            bk.commit_plan->patch_srf(0, want_sf);
            bk.cur_commit_fold_sf0 = want_sf;
        }
    }
    if (dfly2_enabled_) {
        for (int b = 0; b < B_local; ++b) {
            if (committed[b] > 0) dfly_last_tok_[size_t(b)] = dfly_verify_toks_[b * k_ver + committed[b] - 1];
        }
    }

    int32_t npos[kMaxVerifyTokens]{};
    int32_t comm_pad[kMaxVerifyTokens]{};
    int32_t cpos[kMaxVerifyTokens]{};
    for (int t = 0; t < T_ver; ++t) cpos[t] = -1;
    const int B_act_plan = std::min(64, std::max(B_local, T_ver / k_ver));
    for (int b = 0; b < B_local; ++b) {
        comm_pad[b] = committed[b];
        npos[b] = (committed[b] > 0) ? (start_positions[b] + committed[b]) : 0;
        for (int k = 0; k < k_ver; ++k) {
            cpos[b * k_ver + k] = (k < committed[b]) ? (start_positions[b] + k) : -1;
        }
        const int kv_b = slot_base + b;
        if (committed[b] > 0) {
            if (host_kv_.enabled()) {
                host_kv_.truncate_slot_valid_len(kv_b, npos[b]);
            }
            if (kv_b < int(comp_hist_.size()) && int(comp_hist_[size_t(kv_b)].size()) > npos[b]) {
                comp_hist_[size_t(kv_b)].resize(size_t(npos[b]));
            }
            set_slot_kv_seq_len(kv_b, npos[b]);
        }
    }

    DirectRuntime::PdmaH2D h2ds[3] = {
        {npos, sc_.next_pos_buf, uint32_t(B_act_plan * 4)},
        {comm_pad, sc_.committed_buf, uint32_t(B_act_plan * 4)},
        {cpos, sc_.pos_buf, uint32_t(T_ver * 4)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);
    bk.commit_plan->run();
}

void Dsv41Engine::dspark_commit_batch_gen_tree(const int32_t* start_positions,
                                               const SpecTreeTopology* trees,
                                               const int (*paths)[SpecTreeTopology::kMaxNodes],
                                               const int32_t* committed, int B_local) {
    drain_c1_commit();
    if (!batch_tree_supported(B_local)) {
        throw std::runtime_error("dsv41: dspark_commit_batch_gen_tree requires 8c Track B (B_local in {4, 8})");
    }
    prepare_dspark_dp(B_local);
    auto& bk = dspark_dp_[dp_bucket_index(B_local)];
    bk.last_used_seq = ++dp_lru_clock_;
    const int k_ver = kVerifyK;
    const int T_ver = k_ver * B_local;
    if (bk.B_local >= 2 && !dfly2_enabled_) {
        const uint32_t want_sf = pack_slot_fold(k_ver, 0, 0);
        if (bk.cur_commit_fold_sf0 != want_sf) {
            bk.commit_plan->patch_srf(0, want_sf);
            bk.cur_commit_fold_sf0 = want_sf;
        }
    }

    int32_t npos[8] = {};
    int32_t comm_rb[8] = {};
    int32_t cpos[48] = {};
    int32_t ctrl[8 * 64] = {};
    for (int t = 0; t < T_ver; ++t) cpos[t] = -1;
    bool any_fix = false;

    for (int b = 0; b < B_local; ++b) {
        const int comm = committed[b];
        if (comm <= 0) {
            npos[b] = 0;
            comm_rb[b] = 0;
            continue;
        }
        const int sp = start_positions[b];
        npos[b] = sp + comm;
        if (!trees || !trees[b].is_gen_tree) {
            comm_rb[b] = comm;
            for (int k = 0; k < comm && k < k_ver; ++k) cpos[b * k_ver + k] = sp + k;
            if (host_kv_.enabled()) {
                host_kv_.truncate_slot_valid_len(b, npos[b]);
            }
            if (b < int(comp_hist_.size()) && int(comp_hist_[size_t(b)].size()) > npos[b]) {
                comp_hist_[size_t(b)].resize(size_t(npos[b]));
            }
            set_slot_kv_seq_len(b, npos[b]);
            continue;
        }

        SpecTreeTopology tr = trees[b];
        tr.target_n = k_ver;
        tr.build_derived(sp);
        const int comm_clamped = std::clamp(comm, 1, std::min(tr.n_nodes, k_ver));
        int32_t comm_toks[6] = {};
        for (int k = 0; k < comm_clamped; ++k) comm_toks[k] = tr.tok[paths[b][k]];
        if (host_kv_.enabled()) {
            host_kv_.truncate_slot_valid_len(b, npos[b]);
        }
        if (b < int(comp_hist_.size())) {
            engram_->push_tokens(comp_hist_[size_t(b)], sp, comm_toks, comm_clamped);
            if (int(comp_hist_[size_t(b)].size()) > npos[b]) {
                comp_hist_[size_t(b)].resize(size_t(npos[b]));
            }
        }
        set_slot_kv_seq_len(b, npos[b]);
        comm_rb[b] = paths[b][comm_clamped - 1] + 1;

        int32_t* cb = ctrl + b * 64;
        cb[16] = -2;
        cb[32] = -2;
        int n_r1 = 0, n_r2 = 0;
        for (int k = 0; k < comm_clamped; ++k) {
            const int slot_k = paths[b][k];
            cpos[b * k_ver + slot_k] = sp + k;
            if (slot_k != k) {
                any_fix = true;
                cb[18 + n_r1 * 2 + 0] = sp + slot_k;
                cb[18 + n_r1 * 2 + 1] = sp + k;
                ++n_r1;
            }
            if (((sp + k) & 1) == 1) {
                const int src_r2 = (sp >> 1) + int(tr.r2_off[slot_k]);
                const int dst_r2 = (sp + k) >> 1;
                if (src_r2 != dst_r2) {
                    any_fix = true;
                    cb[34 + n_r2 * 2 + 0] = src_r2;
                    cb[34 + n_r2 * 2 + 1] = dst_r2;
                    ++n_r2;
                }
            }
        }
        cb[17] = n_r1;
        cb[33] = n_r2;
    }

    if (any_fix && bk.tree_fixup) {
        DirectRuntime::PdmaH2D h2ds[4] = {
            {npos, sc_.next_pos_buf, uint32_t(B_local * 4)},
            {comm_rb, sc_.committed_buf, uint32_t(B_local * 4)},
            {cpos, sc_.pos_buf, uint32_t(T_ver * 4)},
            {ctrl, sc_.dfly_cand_ids, uint32_t(B_local * 64 * 4)},
        };
        rt_.pdma_h2d_scatter_sync(h2ds);
        DirectPlan* ch[2] = {bk.tree_fixup.get(), bk.commit_plan.get()};
        rt_.run_chain(ch);
    } else {
        DirectRuntime::PdmaH2D h2ds[3] = {
            {npos, sc_.next_pos_buf, uint32_t(B_local * 4)},
            {comm_rb, sc_.committed_buf, uint32_t(B_local * 4)},
            {cpos, sc_.pos_buf, uint32_t(T_ver * 4)},
        };
        rt_.pdma_h2d_scatter_sync(h2ds);
        bk.commit_plan->run();
    }
}

void Dsv41Engine::profile_dspark_breakdown() {
    drain_c1_commit();
    if (!dspark_enabled_ && !dfly2_enabled_) return;
    if (dfly2_enabled_) {
        profile_dfly2_breakdown();
        return;
    }

    if (cfg_.rank == 0) {
        auto bench_pl = [&](DirectPlan& pl, int iters = 10) -> double {
            pl.run();
            const double t0 = now_ms();
            for (int i = 0; i < iters; ++i) pl.run();
            return (now_ms() - t0) * 1000.0 / double(iters);
        };

        std::printf("\n=== DSpark Per-Phase Microsecond Breakdown (rank 0, device-only, zero Engram/HCL) ===\n");

        // C1 verify & draft
        prepare_dspark_c1();
        {
            const int base_pos = 128;
            const int cb = 1;
            ensure_dspark_c1_ctx(cb);
            int32_t pos6[6];
            for (int k = 0; k < 6; ++k) pos6[k] = base_pos + k;
            int32_t npos = base_pos;
            rt_.pdma_h2d_sync(pos6, sc_.pos_buf, sizeof(pos6));
            rt_.pdma_h2d_sync(&npos, sc_.next_pos_buf, 4);
            auto& dc = dspark_c1_;
            const double t_c1_sh = dc.use_zero_bounce
                                       ? (dc.verify_shared_dn[3] ? bench_pl(*dc.verify_shared_dn[3]) : 0.0)
                                       : (dc.use_sram_moe
                                              ? (bench_pl(*dc.verify_shared_up_g[3]) + bench_pl(*dc.verify_shared_dn[3]))
                                              : bench_pl(*dc.verify_layers[3].shared));
            const double t_c1_post = dc.verify_post_moe_for(3) ? bench_pl(*dc.verify_post_moe_for(3)) : 0.0;
            auto c1_pre_prof = [&](int l) -> DirectPlan* {
                if (dc.verify_pre[l][cb]) return dc.verify_pre[l][cb].get();
                const int r = Dsv41KvCache::compress_ratio(l);
                return (r == 2) ? dc.verify_pre_r2_db[l & 1].get() : dc.verify_pre_r1_db[l & 1].get();
            };
            std::printf("  [C1 Verify T=6 pos=%d]  emb=%5.0f | L0=%5.0f L1(eng)=%5.0f L2(r2)=%5.0f L3=%5.0f L20(r1)=%5.0f | sh=%4.0f post=%4.0f | head=%5.0f | commit=%4.0f us\n",
                        base_pos, bench_pl(*dc.verify_embed), bench_pl(*c1_pre_prof(0)),
                        bench_pl(*c1_pre_prof(1)), bench_pl(*c1_pre_prof(2)),
                        bench_pl(*c1_pre_prof(3)), bench_pl(*c1_pre_prof(20)),
                        t_c1_sh, t_c1_post,
                        bench_pl(*dc.verify_head), bench_pl(*dc.commit_plan));
            if (dc.use_zero_bounce && dc.c1_zb_w13) {
                c1_pre_prof(std::min(39, c1_zb_sram_start()))->run();
                if (dc.c1_zb_w2 && dc.c1_zb_reduce_ovf) {
                    std::printf("  [C1 ZB SRAM kcap=%d]    w13=%5.0f w2=%5.0f red_ovf=%4.0f us (total_sram_moe=%5.0f us/L)\n",
                                c1_sram_kcap_, bench_pl(*dc.c1_zb_w13), bench_pl(*dc.c1_zb_w2),
                                bench_pl(*dc.c1_zb_reduce_ovf),
                                bench_pl(*dc.c1_zb_w13) + bench_pl(*dc.c1_zb_w2) + bench_pl(*dc.c1_zb_reduce_ovf));
                } else {
                    std::printf("  [C1 ZB SRAM kcap=%d]    fused_moe=%5.0f us/L (W13+SwiGLU+W2||OVF+Red single plan)\n",
                                c1_sram_kcap_, bench_pl(*dc.c1_zb_w13));
                }
            }
            if (use_tp4_dense_) {
                std::printf("  [C1 Draft  T=5 pos=%d]  emb=%5.0f | M0_pre=%5.0f M0_post=%5.0f sh=%4.0f post=%4.0f | head0=%5.0f mk1=%4.0f us\n",
                            base_pos, bench_pl(*dc.draft_embed), bench_pl(*dc.draft_layers[0].pre_moe[0]),
                            bench_pl(*dc.draft_post_attn[0]),
                            dc.draft_layers[0].shared ? bench_pl(*dc.draft_layers[0].shared) : 0.0,
                            bench_pl(*dc.draft_post_moe), bench_pl(*dc.draft_head_step0),
                            bench_pl(*dc.draft_markov_tp4[0]));
            } else {
                std::printf("  [C1 Draft  T=5 pos=%d]  emb=%5.0f | M0=%5.0f sh=%4.0f post=%4.0f | head_base=%5.0f | markov0=%4.0f us\n",
                            base_pos, bench_pl(*dc.draft_embed), bench_pl(*dc.draft_layers[0].pre_moe[0]),
                            bench_pl(*dc.draft_layers[0].shared), bench_pl(*dc.draft_post_moe),
                            bench_pl(*dc.draft_head_base), bench_pl(*dc.draft_markov[0]));
            }
            std::vector<DirectPlan*> chain;
            chain.push_back(dc.verify_embed.get());
            for (int l = 0; l < 40; ++l) {
                chain.push_back(c1_pre_prof(l));
                if (use_tp4_dense_) {
                    if (DirectPlan* pap = dc.verify_post_attn_for(l, hbm_fp8_layers_, c1_zb_sram_start())) {
                        chain.push_back(pap);
                    }
                }
                if (l < hbm_fp8_layers_ && dc.c1_zb_mme_exec) chain.push_back(dc.c1_zb_mme_exec.get());
                if (DirectPlan* hcp = dc.verify_hc_ffn_for(l)) chain.push_back(hcp);
                if (dc.use_zero_bounce) {
                    if (l >= c1_zb_sram_start() && dc.c1_zb_w13) {
                        chain.push_back(dc.c1_zb_w13.get());
                        if (dc.c1_zb_w2) chain.push_back(dc.c1_zb_w2.get());
                        if (dc.c1_zb_reduce_ovf) chain.push_back(dc.c1_zb_reduce_ovf.get());
                    }
                    if (dc.verify_shared_dn[l]) chain.push_back(dc.verify_shared_dn[l].get());
                } else if (dc.use_sram_moe) {
                    chain.push_back(dc.verify_shared_up_g[l].get());
                    if (dc.verify_shared_dn[l]) chain.push_back(dc.verify_shared_dn[l].get());
                } else {
                    chain.push_back(dc.verify_layers[l].shared.get());
                }
                if (DirectPlan* pmp = dc.verify_post_moe_for(l)) chain.push_back(pmp);
            }
            chain.push_back(dc.verify_head.get());
            rt_.run_chain(chain);
            double loc_ms = 0;
            for (int i = 0; i < 5; ++i) loc_ms += rt_.run_chain(chain) * 1e-3;
            std::printf("  [C1 Verify 40L local run_chain ONLY pos=%d (zero Engram/HCL)]: %.2f ms\n", base_pos, loc_ms / 5.0);
        }

        // DP buckets B = 1, 2, 4, 8, 16 (capped by cfg_.max_slots)
        for (int B : {1, 2, 4, 8, 16}) {
            if (B > cfg_.max_slots) continue;
            prepare_dspark_dp(B);
            const int base_pos = 128;
            const int cb = 1;
            ensure_dspark_dp_ctx(B, cb);
            auto& bk = dspark_dp_[dp_bucket_index(B)];
            const int TV = 6 * B;
            const int TG = dp_groups_ * TV;
            std::vector<int32_t> posv(size_t(TV), 0);
            for (int b = 0; b < B; ++b)
                for (int k = 0; k < 6; ++k) posv[size_t(b * 6 + k)] = base_pos + k;
            std::vector<int32_t> nposv(size_t(B), base_pos);
            rt_.pdma_h2d_sync(posv.data(), sc_.pos_buf, uint32_t(TV * 4));
            rt_.pdma_h2d_sync(nposv.data(), sc_.next_pos_buf, uint32_t(B * 4));

            // Seed realistic diverse idx_local so moe_glob reflects real routing
            const int e_loc = ep_local_experts();
            std::vector<int32_t> il(size_t(TG) * kTopK, -1);
            std::vector<float> tw(size_t(TG) * kTopK, 0.2f);
            int rng = 12345;
            for (int t = 0; t < TG; ++t)
                for (int j = 0; j < kTopK; ++j) {
                    rng = (rng * 1103515245 + 12345) & 0x7fffffff;
                    int ge = rng % kNumExperts;
                    if (ge < e_loc) il[size_t(t) * kTopK + size_t(j)] = ge;
                }
            rt_.pdma_h2d_sync(il.data(), sc_.idx_local, uint32_t(il.size() * 4));
            rt_.pdma_h2d_sync(tw.data(), sc_.top_w, uint32_t(tw.size() * 4));
            std::vector<int32_t> ta_ones(size_t(TV), 1);
            rt_.pdma_h2d_sync(ta_ones.data(), sc_.tok_active, uint32_t(TV * 4));

            std::vector<DirectPlan*> vchain;
            vchain.push_back(bk.verify_embed.get());
            for (int l = 0; l < 40; ++l) {
                DirectPlan* vp_l = bk.verify_pre[l][cb]
                                       ? bk.verify_pre[l][cb].get()
                                       : ((Dsv41KvCache::compress_ratio(l) == 2)
                                              ? bk.verify_pre_r2_db[cb][l & 1].get()
                                              : bk.verify_pre_r1_db[cb][l & 1].get());
                vchain.push_back(vp_l);
                if (use_tp4_dense_ && bk.verify_post_attn_for(l)) vchain.push_back(bk.verify_post_attn_for(l));
                if (bk.verify_layers[l].shared) vchain.push_back(bk.verify_layers[l].shared.get());
                else {
                    if (is_dp2_tp4() && bk.verify_hc_ffn_for(l)) vchain.push_back(bk.verify_hc_ffn_for(l));
                    else if (bk.verify_layers[l].shared_up) vchain.push_back(bk.verify_layers[l].shared_up.get());
                    if (bk.shared_dn_for(l)) vchain.push_back(bk.shared_dn_for(l));
                }
                if (bk.verify_layers[l].moe_glob) vchain.push_back(bk.verify_layers[l].moe_glob.get());
                else if (bk.moe_prep_for(l)) vchain.push_back(bk.moe_prep_for(l));
                else if (bk.moe_prep_pkt) vchain.push_back(bk.moe_prep_pkt.get());
                vchain.push_back(bk.verify_post_moe_for(l));
            }
            vchain.push_back(bk.verify_head.get());
            rt_.run_chain(vchain);
            double loc_ms = 0;
            for (int i = 0; i < 4; ++i) loc_ms += rt_.run_chain(vchain) * 1e-3;
            loc_ms /= 4.0;

            DirectPlan* sh3_u = is_dp2_tp4() ? bk.verify_hc_ffn_for(3)
                                             : (bk.verify_layers[3].shared_up ? bk.verify_layers[3].shared_up.get() : nullptr);
            DirectPlan* sh3_d = bk.shared_dn_for(3);
            const double t_sh_l3 = bk.verify_layers[3].shared
                                       ? bench_pl(*bk.verify_layers[3].shared, 6)
                                       : ((sh3_u ? bench_pl(*sh3_u, 6) : 0.0) +
                                          (sh3_d ? bench_pl(*sh3_d, 6) : 0.0));
            DirectPlan* p_m3 = bk.verify_layers[3].moe_glob ? bk.verify_layers[3].moe_glob.get()
                               : (bk.moe_prep_for(3) ? bk.moe_prep_for(3) : bk.moe_prep_pkt.get());
            const double t_moe_l3 = p_m3 ? bench_pl(*p_m3, 6) : 0.0;
            DirectPlan* vp_l3 = bk.verify_pre[3][cb] ? bk.verify_pre[3][cb].get() : bk.verify_pre_r2_db[cb][1].get();
            std::printf("  [C%-2d B=%d TV=%2d TG=%3d pos=%d] 40L local=%.2f ms | L0=%4.0f L1=%4.0f L2=%4.0f L3=%4.0f L20=%4.0f | sh=%4.0f %s=%4.0f post=%3.0f head=%4.0f commit=%4.0f us\n",
                        dp_groups_ * B, B, TV, TG, base_pos, loc_ms,
                        bench_pl(*bk.verify_pre[0][cb], 6),
                        bench_pl(*bk.verify_pre[1][cb], 6),
                        bench_pl(*bk.verify_pre[2][cb], 6),
                        bench_pl(*vp_l3, 6),
                        bench_pl(*bk.verify_pre[20][cb], 6),
                        t_sh_l3,
                        bk.verify_layers[3].moe_glob ? "moe" : "prep",
                        t_moe_l3,
                        bench_pl(*bk.verify_post_moe_for(3), 6),
                        bench_pl(*bk.verify_head, 6),
                        bench_pl(*bk.commit_plan, 6));
            if (bk.use_sram_moe && dp_shared_sram_dyn_set_ && dp_shared_sram_w13_core_[0] && dp_shared_sram_w2_[0] && hbm_fp8_layers_ < 40) {
                // Time 48-expert w13_core[0]+swiglu[0] + 24x2-expert paired w2[0] + sram_reduce directly on hardware!
                const uint32_t m_cap = bk.sram_m_cap;
                const uint32_t m_cap_w2_sram = bk.use_sram_w2_hilo ? (2u * m_cap) : m_cap;
                const uint32_t m_cap_w2_hbm  = bk.use_w2_hilo      ? (2u * m_cap) : m_cap;
                const uint64_t sb = align4k_u(rt_.sram_base());
                constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
                constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);
                const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
                const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
                const uint64_t x_stride = uint64_t(m_cap) * uint64_t(kDim);
                const uint64_t y13_stride = uint64_t(m_cap) * uint64_t(2 * kInterDim) * 2ull;
                const uint64_t a_stride_sram = uint64_t(m_cap_w2_sram) * uint64_t(kInterDim);
                const uint64_t y2_stride_sram = uint64_t(m_cap_w2_sram) * uint64_t(kDim) * 2ull;
                const uint64_t a_stride_hbm = uint64_t(m_cap_w2_hbm) * uint64_t(kInterDim);
                const uint64_t y2_stride_hbm = uint64_t(m_cap_w2_hbm) * uint64_t(kDim) * 2ull;
                int32_t meta[260] = {};
                for (int i = 0; i < 96; ++i) { meta[i] = i; meta[128 + i] = i; }
                meta[256] = 0;
                rt_.pdma_h2d_sync(meta, sc_.moe_meta, sizeof(meta));
                auto* ds = dp_shared_sram_dyn_set_.get();
                ds->reset();
                dp_shared_sram_w13_core_[0]->set_opt_mask((1ull << 48) - 1ull);
                dp_shared_sram_w2_[0]->set_opt_mask((1ull << 24) - 1ull);
                const MmeTemplate* tm13_p = use_moe_fp8_143_ ? &mme_moe13_f8_t16_ : &mme_moe13_fp8_t16_;
                const MmeTemplate* tm2_sram = use_moe_fp8_143_ ? (bk.use_sram_w2_hilo ? &mme_moe2_f8_t32_ : &mme_moe2_f8_t16_) : &mme_moe2_fp8_t16_;
                const MmeTemplate* tm2_hbm  = use_moe_fp8_143_ ? (bk.use_w2_hilo ? &mme_moe2_f8_t32_ : &mme_moe2_f8_t16_) : &mme_moe2_fp8_t16_;
                uint32_t t13 = 0, t2s = 0;
                for (uint32_t k = 0; k < 48u; ++k) {
                    const bool is_tail = (k + 2u >= 48u);
                    const DirectMmeJob j13{tm13_p, sc_.moe_x_exp + uint64_t(k) * x_stride,
                                           s_w13[k & 1u], sc_.moe_y_w13 + uint64_t(k) * y13_stride, 0};
                    const uint32_t sig13 = ds->set_stage(k, std::span<const DirectMmeJob>(&j13, 1), true, 24u, (k & 1u) ? 2u : 3u,
                                                         is_tail ? rt_.chain_sob() : (rt_.sob_base() + 48u + k));
                    if (is_tail) t13 += sig13; else dp_shared_sram_w13_core_[0]->set_dyn_wait(int(k), sig13);
                }
                for (uint32_t p = 0; p < 24u; ++p) {
                    const bool is_tail = (p + 2u >= 24u);
                    const uint64_t sp = s_w2_pair[p & 1u];
                    const DirectMmeJob j2[2] = {
                        {tm2_sram, sc_.moe_act_exp + uint64_t(2u * p) * a_stride_sram,
                         sp, sc_.moe_y_w2 + uint64_t(2u * p) * y2_stride_sram, 0},
                        {tm2_sram, sc_.moe_act_exp + uint64_t(2u * p + 1u) * a_stride_sram,
                         sp + kW2Bytes, sc_.moe_y_w2 + uint64_t(2u * p + 1u) * y2_stride_sram, 0},
                    };
                    const uint32_t sig2 = ds->set_stage(uint32_t(e_loc) + p, std::span<const DirectMmeJob>(j2, 2), true, 24u, (p & 1u) ? 2u : 3u,
                                                        is_tail ? rt_.chain_sob() : (rt_.sob_base() + 24u + p));
                    if (is_tail) t2s += sig2; else dp_shared_sram_w2_[0]->set_dyn_wait(int(p), sig2);
                }
                dp_shared_sram_w13_core_[0]->set_dyn_host_credits(t13);
                dp_shared_sram_w2_[0]->set_dyn_host_credits(t2s);
                ds->upload();
                const double tw13 = bench_pl(*dp_shared_sram_w13_core_[0], 6) +
                                    (bk.sram_swiglu[0] ? bench_pl(*bk.sram_swiglu[0], 6) : 0.0);
                const double tw2  = bench_pl(*dp_shared_sram_w2_[0], 6);
                const double tred = bench_pl(*bk.sram_reduce, 6);
                DirectPlan* sram_ch[4];
                int n_sch = 0;
                sram_ch[n_sch++] = dp_shared_sram_w13_core_[0].get();
                if (bk.sram_swiglu[0]) sram_ch[n_sch++] = bk.sram_swiglu[0].get();
                sram_ch[n_sch++] = dp_shared_sram_w2_[0].get();
                sram_ch[n_sch++] = bk.sram_reduce.get();
                rt_.run_chain(std::span<DirectPlan* const>(sram_ch, size_t(n_sch)));
                double tsram_chain = 0.0;
                for (int r = 0; r < 6; ++r) tsram_chain += rt_.run_chain(std::span<DirectPlan* const>(sram_ch, size_t(n_sch)));
                tsram_chain /= 6.0;
                DirectPlan* sh3_ub = bk.verify_layers[3].shared_up ? bk.verify_layers[3].shared_up.get() : nullptr;
                const double tsh_u = sh3_ub ? bench_pl(*sh3_ub, 6) : 0.0;
                const double tsh_d = bk.verify_layers[3].shared_dn ? bench_pl(*bk.verify_layers[3].shared_dn, 6) : 0.0;
                std::printf("       [SRAM B=%d hbmL=%d] w13+sw(48e)=%4.0f (%.1f/e) | w2(24x2e)=%4.0f (%.1f/e) | red=%3.0f | chain=%4.0f | sh_up=%3.0f sh_dn=%3.0f us\n",
                            B, hbm_fp8_layers_, tw13, tw13 / 48.0, tw2, tw2 / 48.0, tred, tsram_chain, tsh_u, tsh_d);
                if (hbm_fp8_layers_ > 0 && fp8_w13_addr_[0] != 0 && bk.dyn_moe_set && bk.dyn_moe_exec_pipe && e_loc >= 48) {
                    const uint32_t e_half = uint32_t(e_loc / 2);
                    const uint64_t w13_st = uint64_t(2 * kInterDim) * uint64_t(kDim);
                    const uint64_t w2_st  = uint64_t(kDim) * uint64_t(kInterDim);
                    std::vector<DirectMmeJob> hj13_a, hj13_b, hj2_a, hj2_b;
                    for (uint32_t i = 0; i < 24u; ++i) {
                        const uint32_t ea = i, eb = e_half + i;
                        hj13_a.push_back({tm13_p, sc_.moe_x_exp + uint64_t(ea) * x_stride, fp8_w13_addr_[0] + uint64_t(ea) * w13_st, sc_.moe_y_w13 + uint64_t(ea) * y13_stride, 0});
                        hj13_b.push_back({tm13_p, sc_.moe_x_exp + uint64_t(eb) * x_stride, fp8_w13_addr_[0] + uint64_t(eb) * w13_st, sc_.moe_y_w13 + uint64_t(eb) * y13_stride, 0});
                        hj2_a.push_back({tm2_hbm, sc_.moe_act_exp + uint64_t(ea) * a_stride_hbm, fp8_w2_addr_[0] + uint64_t(ea) * w2_st, sc_.moe_y_w2 + uint64_t(ea) * y2_stride_hbm, 0});
                        hj2_b.push_back({tm2_hbm, sc_.moe_act_exp + uint64_t(eb) * a_stride_hbm, fp8_w2_addr_[0] + uint64_t(eb) * w2_st, sc_.moe_y_w2 + uint64_t(eb) * y2_stride_hbm, 0});
                    }
                    bk.dyn_moe_set->reset();
                    const uint32_t c13a = bk.dyn_moe_set->set_stage(0u, hj13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c13b = bk.dyn_moe_set->set_stage(1u, hj13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                    const uint32_t c2a  = bk.dyn_moe_set->set_stage(2u, hj2_a,  true, 24u, 3u, rt_.sob_base() + 4u);
                    const uint32_t c2b  = bk.dyn_moe_set->set_stage(3u, hj2_b,  true, 24u, 2u, rt_.sob_base() + 4u);
                    bk.dyn_moe_set->upload();
                    bk.dyn_moe_exec_pipe->set_dyn_wait(0, c13a);
                    bk.dyn_moe_exec_pipe->set_dyn_wait(1, c13b);
                    bk.dyn_moe_exec_pipe->set_dyn_wait(2, c2a + c2b);
                    const double thbm = bench_pl(*bk.dyn_moe_exec_pipe, 6);
                    std::printf("       [HBM  B=%d hbmL=%d] dyn_moe_exec_pipe(48e)=%4.0f (%.1f/e) vs SRAM_chain(48e)=%4.0f (delta=%+.0f us/L)\n",
                                B, hbm_fp8_layers_, thbm, thbm / 48.0, tsram_chain, thbm - tsram_chain);
                }
            }
        }
    }
}


}  // namespace g2m
