#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::ensure_flat_moe_plans() {
    if (flat_moe_built_) return;
    const uint32_t e_loc = uint32_t(ep_local_experts());  // 96 on EP4
    const int l_sram = hbm_fp8_layers_;
    const bool pf_flat_w2_hilo = any_w2_hilo_any(/*is_prefill=*/true);
    const uint32_t max_rows = sc_.moe_flat_max_rows;
    const uint32_t max_rows_1p = sc_.moe_flat_max_rows_1p;
    const uint32_t y13_rows = sc_.moe_flat_y13_rows;
    const uint32_t act_rows = pf_flat_w2_hilo ? (2u * max_rows) : max_rows;
    const uint32_t sw_hilo_bit = pf_flat_w2_hilo ? 0x100u : 0u;
    const bool build_sram_wht64 = any_wht64_sram() && use_moe_fp8_143_;
    const bool build_hbm_wht64  = any_wht64_hbm() && use_moe_fp8_143_;

    if (l_sram < 40) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t dyn_max_jobs = use_tp4_moe_ ? 1024u : ((pf_macro_T_ >= 2048) ? 768u : 512u);
        const uint32_t dyn_buf_bytes = use_tp4_moe_ ? (1536u << 10) : ((pf_macro_T_ >= 2048) ? (1024u << 10) : (768u << 10));
        const uint32_t flat_dyn_stages = std::max<uint32_t>(160u, e_loc + 3u * 24u);
        flat_sram_dyn_set_ = std::make_unique<DirectDynMmeSet>(rt_, flat_dyn_stages, dyn_max_jobs, dyn_buf_bytes);
        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
        const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
        const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
        const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];
        const uint32_t e_all = uint32_t(40 - l_sram) * e_loc;

        if (use_tp4_moe_) {
            const uint64_t kW13SlotB = uint64_t(2u * F_loc) * uint64_t(kDim);   // 5.625 MiB (x4 = 22.50 MiB)
            const uint64_t kW2SlotB  = uint64_t(kDim) * uint64_t(F_loc);        // 2.8125 MiB (x8 = 22.50 MiB)
            const uint64_t s_w13[2]      = {sb, sb + 4ull * kW13SlotB};
            const uint64_t s_w2_pair[2]  = {sb, sb + 8ull * kW2SlotB};
            const uint64_t exp_list_addr = sc_.moe_meta + 384ull * 4ull;
            constexpr uint32_t kChunk = 96u;
            flat_sram_kchunk_ = kChunk;
            constexpr uint32_t kTailSob13  = 46u;  // 2 * 24 - 2
            constexpr uint32_t kTailWait13 = 22u;  // 24 - 2

            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t e_beg = c * kChunk;
                const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(kChunk, e_loc - e_beg) : 0u;
                if (e_cnt == 0) {
                    flat_sram_w13_[c].reset();
                    flat_sram_w2_[c].reset();
                    continue;
                }
                flat_sram_w13_[c] = std::make_unique<DirectPlan>(rt_);
                {
                    auto& pl = *flat_sram_w13_[c];
                    const uint32_t n_b13 = (e_cnt + 3u) / 4u;  // 24
                    for (uint32_t b = 0; b < n_b13; ++b) {
                        const uint32_t buf = b & 1u;
                        const int f_buf = (buf == 0u) ? 3 : 2;
                        const int s_deq = int(b);
                        const int s_mme = (b + 2u < n_b13) ? int(24u + b) : int(kTailSob13);
                        const int w_deq = (b < 2u) ? -1 : int(24u + (b - 2u));
                        pl.set_opt_id(int(b));
                        if (b >= 2u) pl.set_next_dyn_wait(int(b - 2u));
                        DirectTpcTensor td[5] = {
                            t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                            t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                            t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                            t1(exp_list_addr, DType::I32, e_loc),
                            t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                        };
                        const uint32_t sd[3] = {e_beg + b * 4u, 4u, 4u};
                        pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1}, 0, 24,
                                        w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                        pl.add_dyn_mme(flat_sram_dyn_set_.get(), c * 24u + b, s_deq, s_mme, f_buf);
                    }
                    pl.set_opt_id(-1);
                    pl.set_next_dyn_wait(int(kTailWait13));
                    DirectTpcTensor t_sw[7] = {
                        t2(sc_.moe_y_w13, DType::BF16, 2u * F_loc, y13_rows),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                        t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows),
                        t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows),
                        t1(sc_.moe_meta, DType::I32, 2688u),
                        t2(sc_.moe_act_exp, DType::U8, F_loc, act_rows),
                        t2(sc_.moe_exp_as, DType::F32, 64u, max_rows),
                    };
                    const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt, 0x200u | sw_hilo_bit};
                    pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw, s_f8, {24u, 1, 1, 1, 1},
                                    0, 24, int(kTailSob13), 2u, -1);
                    pl.prepare();
                }

                flat_sram_w2_[c] = std::make_unique<DirectPlan>(rt_);
                {
                    auto& pl = *flat_sram_w2_[c];
                    const uint32_t n_b2 = (e_cnt + 7u) / 8u;  // 12
                    for (uint32_t p = 0; p < n_b2; ++p) {
                        const uint32_t buf = p & 1u;
                        const int f_buf = (buf == 0u) ? 3 : 2;
                        const int s_deq = int(p);
                        const int s_mme = (p + 2u < n_b2) ? int(12u + p) : 22;
                        const int w_deq = (p < 2u) ? -1 : int(12u + (p - 2u));
                        pl.set_opt_id(int(p));
                        if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                        DirectTpcTensor td[5] = {
                            t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                            t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                            t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                            t1(exp_list_addr, DType::I32, e_loc),
                            t3(s_w2_pair[buf], DType::U8, kDim, F_loc, 8u),
                        };
                        const uint32_t sd[3] = {e_beg + p * 8u, 8u, 2u};
                        pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1}, 0, 24,
                                        w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                        pl.add_dyn_mme(flat_sram_dyn_set_.get(), 96u + c * 12u + p, s_deq, s_mme, f_buf);
                    }
                    pl.set_opt_id(-1);
                    pl.prepare();
                }

                if (build_sram_wht64) {
                    flat_sram_w13_wht64_[c] = std::make_unique<DirectPlan>(rt_);
                    {
                        auto& pl = *flat_sram_w13_wht64_[c];
                        const uint32_t n_b13 = (e_cnt + 3u) / 4u;
                        for (uint32_t b = 0; b < n_b13; ++b) {
                            const uint32_t buf = b & 1u;
                            const int f_buf = (buf == 0u) ? 3 : 2;
                            const int s_deq = int(b);
                            const int s_mme = (b + 2u < n_b13) ? int(24u + b) : int(kTailSob13);
                            const int w_deq = (b < 2u) ? -1 : int(24u + (b - 2u));
                            pl.set_opt_id(int(b));
                            if (b >= 2u) pl.set_next_dyn_wait(int(b - 2u));
                            DirectTpcTensor td[5] = {
                                t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                                t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                                t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                                t1(exp_list_addr, DType::I32, e_loc),
                                t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                            };
                            const uint32_t sd[3] = {e_beg + b * 4u, 4u, 4u};
                            pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1}, 0, 24,
                                            w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                            pl.add_dyn_mme(flat_sram_dyn_set_.get(), c * 24u + b, s_deq, s_mme, f_buf);
                        }
                        pl.set_opt_id(-1);
                        pl.set_next_dyn_wait(int(kTailWait13));
                        DirectTpcTensor t_sw[7] = {
                            t2(sc_.moe_y_w13, DType::BF16, 2u * F_loc, y13_rows),
                            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                            t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows_1p),
                            t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows_1p),
                            t1(sc_.moe_meta, DType::I32, 2688u),
                            t2(sc_.moe_act_exp, DType::U8, F_loc, max_rows_1p),
                            t2(sc_.moe_exp_as, DType::F32, 64u, max_rows_1p),
                        };
                        const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt,
                                                  0x200u | dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_)};
                        pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw, s_f8, {24u, 1, 1, 1, 1},
                                        0, 24, int(kTailSob13), 2u, -1);
                        pl.prepare();
                    }
                    flat_sram_w2_wht64_[c] = std::make_unique<DirectPlan>(rt_);
                    {
                        auto& pl = *flat_sram_w2_wht64_[c];
                        const uint32_t n_b2 = (e_cnt + 7u) / 8u;
                        for (uint32_t p = 0; p < n_b2; ++p) {
                            const uint32_t buf = p & 1u;
                            const int f_buf = (buf == 0u) ? 3 : 2;
                            const int s_deq = int(p);
                            const int s_mme = (p + 2u < n_b2) ? int(12u + p) : 22;
                            const int w_deq = (p < 2u) ? -1 : int(12u + (p - 2u));
                            pl.set_opt_id(int(p));
                            if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const int32_t slot_j = int32_t(e_beg + p * 8u + j);
                                const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, false, slot_j);
                                DirectTpcTensor td[5] = {
                                    t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                                    t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                                    t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                                    t1(exp_list_addr, DType::I32, e_loc),
                                    t2(s_w2_pair[buf] + uint64_t(j) * kW2SlotB, DType::U8, kDim, F_loc),
                                };
                                const uint32_t sd[3] = {0u, uint32_t(slot_j), ks2};
                                pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24,
                                                (j == 0u) ? w_deq : -1, (j == 0u) ? 2u : 0u, s_deq,
                                                0xa, {}, 0, {}, (j == 0u) ? f_buf : -1);
                            }
                            pl.add_dyn_mme(flat_sram_dyn_set_.get(), 96u + c * 12u + p, s_deq, s_mme, f_buf);
                        }
                        pl.set_opt_id(-1);
                        pl.prepare();
                    }
                } else {
                    flat_sram_w13_wht64_[c].reset();
                    flat_sram_w2_wht64_[c].reset();
                }
            }
        } else {
        constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);   // 22.50 MiB
        constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);       // 11.25 MiB
        const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
        const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
        const uint32_t half_eloc = (e_loc + 1u) / 2u;
        const uint32_t kChunk = (e_loc > 96u && half_eloc <= 56u && rt_.sob_count() >= 2u * half_eloc + 4u &&
                                 rt_.monitor_count() >= 112u + 24u * half_eloc + 16u) ? half_eloc : 48u;
        flat_sram_kchunk_ = kChunk;
        const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
        const uint32_t kTailSob13 = 2u * kChunk - 2u;
        const uint32_t kTailWait13 = kChunk - 2u;

        for (uint32_t c = 0; c < 3u; ++c) {
            const uint32_t e_beg = c * kChunk;
            const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(kChunk, e_loc - e_beg) : 0u;
            if (e_cnt == 0) {
                flat_sram_w13_[c].reset();
                flat_sram_w2_[c].reset();
                continue;
            }
            flat_sram_w13_[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *flat_sram_w13_[c];
                for (uint32_t k = 0; k < e_cnt; ++k) {
                    const uint32_t buf = k & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(k);
                    const int s_mme = (k + 2u < e_cnt) ? int(kChunk + k) : int(kTailSob13);
                    const int w_deq = (k < 2u) ? -1 : int(kChunk + (k - 2u));
                    pl.set_opt_id(int(k));
                    if (k >= 2u) pl.set_next_dyn_wait(int(k - 2u));
                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                    };
                    const uint32_t sd[3] = {0u, e_beg + k, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(flat_sram_dyn_set_.get(), e_beg + k, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.set_next_dyn_wait(int(kTailWait13));
                DirectTpcTensor t_sw[7] = {
                    t2(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, y13_rows),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                    t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows),
                    t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows),
                    t1(sc_.moe_meta, DType::I32, 1024u),
                    t2(sc_.moe_act_exp, DType::U8, kInterDim, act_rows),
                    t2(sc_.moe_exp_as, DType::F32, 64u, max_rows),
                };
                const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt, 0x200u | sw_hilo_bit};
                pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw, s_f8, {24u, 1, 1, 1, 1},
                                0, 24, int(kTailSob13), 2u, -1);
                pl.prepare();
            }

            flat_sram_w2_[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *flat_sram_w2_[c];
                const uint32_t n_pairs = (e_cnt + 1u) / 2u;
                for (uint32_t p = 0; p < n_pairs; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(p);
                    const int s_mme = (p + 2u < n_pairs) ? int(kPairsChunk + p) : int(2u * kPairsChunk - 3u);
                    const int w_deq = (p < 2u) ? -1 : int(kPairsChunk + (p - 2u));
                    pl.set_opt_id(int(p));
                    if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                    };
                    const uint32_t sd[2] = {e_beg + p * 2u, 3u};
                    pl.add_tpc_grid(k_.mxfp4_deq2_f8_143, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(flat_sram_dyn_set_.get(), e_loc + c * kPairsChunk + p, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.prepare();
            }

            if (build_sram_wht64) {
                flat_sram_w13_wht64_[c] = std::make_unique<DirectPlan>(rt_);
                {
                    auto& pl = *flat_sram_w13_wht64_[c];
                    for (uint32_t k = 0; k < e_cnt; ++k) {
                        const uint32_t buf = k & 1u;
                        const int f_buf = (buf == 0u) ? 3 : 2;
                        const int s_deq = int(k);
                        const int s_mme = (k + 2u < e_cnt) ? int(kChunk + k) : int(kTailSob13);
                        const int w_deq = (k < 2u) ? -1 : int(kChunk + (k - 2u));
                        pl.set_opt_id(int(k));
                        if (k >= 2u) pl.set_next_dyn_wait(int(k - 2u));
                        DirectTpcTensor td[5] = {
                            t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                            t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                            t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                            t1(sc_.moe_meta, DType::I32, e_loc),
                            t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                        };
                        const uint32_t sd[3] = {0u, e_beg + k, 4u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                        0xa, {}, 0, {}, f_buf);
                        pl.add_dyn_mme(flat_sram_dyn_set_.get(), e_beg + k, s_deq, s_mme, f_buf);
                    }
                    pl.set_opt_id(-1);
                    pl.set_next_dyn_wait(int(kTailWait13));
                    DirectTpcTensor t_sw[7] = {
                        t2(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, y13_rows),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                        t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows_1p),
                        t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows_1p),
                        t1(sc_.moe_meta, DType::I32, 1024u),
                        t2(sc_.moe_act_exp, DType::U8, kInterDim, max_rows_1p),
                        t2(sc_.moe_exp_as, DType::F32, 64u, max_rows_1p),
                    };
                    const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt,
                                              0x200u | dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_)};
                    pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw, s_f8, {24u, 1, 1, 1, 1},
                                    0, 24, int(kTailSob13), 2u, -1);
                    pl.prepare();
                }

                flat_sram_w2_wht64_[c] = std::make_unique<DirectPlan>(rt_);
                {
                    auto& pl = *flat_sram_w2_wht64_[c];
                    const uint32_t n_pairs = (e_cnt + 1u) / 2u;
                    for (uint32_t p = 0; p < n_pairs; ++p) {
                        const uint32_t buf = p & 1u;
                        const int f_buf = (buf == 0u) ? 3 : 2;
                        const int s_deq = int(p);
                        const int s_mme = (p + 2u < n_pairs) ? int(kPairsChunk + p) : int(2u * kPairsChunk - 3u);
                        const int w_deq = (p < 2u) ? -1 : int(kPairsChunk + (p - 2u));
                        pl.set_opt_id(int(p));
                        if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                        for (uint32_t j = 0; j < 2u; ++j) {
                            const int32_t slot_j = int32_t(e_beg + p * 2u + j);
                            const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, false, slot_j);
                            DirectTpcTensor td[5] = {
                                t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                                t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                                t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                                t1(sc_.moe_meta, DType::I32, 128u),
                                t2(s_w2_pair[buf] + uint64_t(j) * kW2Bytes, DType::U8, kDim, kInterDim),
                            };
                            const uint32_t sd[3] = {0u, uint32_t(slot_j), ks2};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24,
                                            (j == 0u) ? w_deq : -1, (j == 0u) ? 2u : 0u, s_deq,
                                            0xa, {}, 0, {}, (j == 0u) ? f_buf : -1);
                        }
                        pl.add_dyn_mme(flat_sram_dyn_set_.get(), e_loc + c * kPairsChunk + p, s_deq, s_mme, f_buf);
                    }
                    pl.set_opt_id(-1);
                    pl.prepare();
                }
            } else {
                flat_sram_w13_wht64_[c].reset();
                flat_sram_w2_wht64_[c].reset();
            }
        }
        }
    }

    if (hbm_fp8_layers_ > 0) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t meta_sz = use_tp_moe() ? 2688u : 1024u;
        const uint32_t hbm_max_jobs = (use_tp8_moe_ || (use_tp4_moe_ && tp4_flat_min_rows_ > 18432ull))
                                          ? 2048u
                                          : (use_tp_moe() ? 1024u : ((pf_macro_T_ >= 1024) ? 768u : 512u));
        const uint32_t hbm_buf_bytes = (use_tp8_moe_ || (use_tp4_moe_ && tp4_flat_min_rows_ > 18432ull))
                                           ? (1024u << 10)
                                           : (512u << 10);
        flat_hbm_dyn_set_ = std::make_unique<DirectDynMmeSet>(rt_, 4u, hbm_max_jobs, hbm_buf_bytes);
        const uint32_t kHalf = (e_loc + 1u) / 2u;
        const uint32_t kRem  = e_loc - kHalf;
        const bool f8_143_hbm = use_moe_fp8_143_;
        DirectTpcTensor t_sw_f8[7] = {
            use_tp_w13_tb() ? t2(sc_.moe_y_w13, DType::BF16, F_loc, 2u * y13_rows)
                            : t2(sc_.moe_y_w13, DType::BF16, 2u * F_loc, y13_rows),
            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc),
            t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows),
            t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows),
            t1(sc_.moe_meta, DType::I32, meta_sz),
            t2(sc_.moe_act_exp, DType::U8, F_loc, act_rows),
            t2(sc_.moe_exp_as, DType::F32, 64u, max_rows),
        };
        DirectTpcTensor t_sw_h8[4] = {
            t2(sc_.moe_y_w13, DType::BF16, 2u * F_loc, y13_rows),
            t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows),
            t1(sc_.moe_meta, DType::I32, meta_sz),
            t2(sc_.moe_act_exp, DType::U8, F_loc, max_rows),
        };
        auto emit_hbm_sw = [&](DirectPlan& pl, uint32_t k_off, uint32_t k_cnt,
                               int wait_sob, int sig_sob, int override_fence) {
            if (f8_143_hbm) {
                const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), k_off, k_cnt, 0x200u | sw_hilo_bit};
                pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw_f8, s_f8, {24u, 1, 1, 1, 1}, 0, 24,
                                wait_sob, 1, sig_sob, 0xa, {}, 0, {}, override_fence);
            } else {
                const uint32_t s_h8[4] = {f32_bits(kSwigluLimit), k_off, k_cnt, 0x200u};
                pl.add_tpc_grid(k_.moe_swiglu_flat_h8, t_sw_h8, s_h8, {24u, 1, 1, 1, 1}, 0, 24,
                                wait_sob, 1, sig_sob, 0xa, {}, 0, {}, override_fence);
            }
        };
        flat_hbm_exec_2s_ = std::make_unique<DirectPlan>(rt_);
        {
            auto& pe = *flat_hbm_exec_2s_;
            pe.add_dyn_mme(flat_hbm_dyn_set_.get(), 0u, -1, 0);
            pe.set_next_dyn_wait(0);
            emit_hbm_sw(pe, 0u, kHalf, 0, 1, -1);
            pe.add_dyn_mme(flat_hbm_dyn_set_.get(), 1u, 1, 2);
            pe.prepare();
        }
        flat_hbm_exec_4s_ = std::make_unique<DirectPlan>(rt_);
        {
            auto& pp = *flat_hbm_exec_4s_;
            pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 0u, -1, 0, 3);
            pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 1u, -1, 1, 2);
            pp.set_next_dyn_wait(0);
            emit_hbm_sw(pp, 0u, kHalf, 0, 2, 3);
            pp.set_next_dyn_wait(1);
            emit_hbm_sw(pp, kHalf, kRem, 1, 3, 2);
            pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 2u, 2, 4, 3);
            pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 3u, 3, 4, 2);
            pp.prepare();
        }
        if (build_hbm_wht64) {
            DirectTpcTensor t_sw_wht[7] = {
                use_tp_w13_tb() ? t2(sc_.moe_y_w13, DType::BF16, F_loc, 2u * y13_rows)
                                : t2(sc_.moe_y_w13, DType::BF16, 2u * F_loc, y13_rows),
                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 64u, max_rows_1p),
                t2(sc_.moe_exp_sx, DType::F32, 64u, max_rows_1p),
                t1(sc_.moe_meta, DType::I32, meta_sz),
                t2(sc_.moe_act_exp, DType::U8, F_loc, max_rows_1p),
                t2(sc_.moe_exp_as, DType::F32, 64u, max_rows_1p),
            };
            auto emit_hbm_sw_wht = [&](DirectPlan& pl, uint32_t k_off, uint32_t k_cnt,
                                       int wait_sob, int sig_sob, int override_fence) {
                const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), k_off, k_cnt,
                                          0x200u | dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_)};
                pl.add_tpc_grid(k_.moe_swiglu_flat_f8, t_sw_wht, s_f8, {24u, 1, 1, 1, 1}, 0, 24,
                                wait_sob, 1, sig_sob, 0xa, {}, 0, {}, override_fence);
            };
            flat_hbm_exec_2s_wht64_ = std::make_unique<DirectPlan>(rt_);
            {
                auto& pe = *flat_hbm_exec_2s_wht64_;
                pe.add_dyn_mme(flat_hbm_dyn_set_.get(), 0u, -1, 0);
                pe.set_next_dyn_wait(0);
                emit_hbm_sw_wht(pe, 0u, kHalf, 0, 1, -1);
                pe.add_dyn_mme(flat_hbm_dyn_set_.get(), 1u, 1, 2);
                pe.prepare();
            }
            flat_hbm_exec_4s_wht64_ = std::make_unique<DirectPlan>(rt_);
            {
                auto& pp = *flat_hbm_exec_4s_wht64_;
                pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 0u, -1, 0, 3);
                pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 1u, -1, 1, 2);
                pp.set_next_dyn_wait(0);
                emit_hbm_sw_wht(pp, 0u, kHalf, 0, 2, 3);
                pp.set_next_dyn_wait(1);
                emit_hbm_sw_wht(pp, kHalf, kRem, 1, 3, 2);
                pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 2u, 2, 4, 3);
                pp.add_dyn_mme(flat_hbm_dyn_set_.get(), 3u, 3, 4, 2);
                pp.prepare();
            }
        } else {
            flat_hbm_exec_2s_wht64_.reset();
            flat_hbm_exec_4s_wht64_.reset();
        }
    }
    flat_moe_built_ = true;
}

void Dsv41Engine::prepare_prefill_chunk(Prefill128Plans& pf, int chunk_T, bool need_dp, bool force_hilo) {
    const bool is2048 = (chunk_T == 2048);
    const bool is1024 = (chunk_T == 1024);
    const bool tbo_tag = pf_tbo_enabled_ && is1024;
    auto ttag = [&](int t) -> int { return tbo_tag ? t : -1; };
    const bool is512  = (chunk_T == 512);
    const bool is_big = is512 || is1024 || is2048;
    const bool is256  = (chunk_T == kWinCap);
    const bool is128  = (chunk_T == kWinSize);
    const bool sp4_only   = is_big;
    const bool linear_win = is_big;
    const uint32_t UT = uint32_t(chunk_T);       // 128, 256, 512, 1024, or 2048
    const uint32_t tb4 = UT / 4u;                // 32, 64, 128, 256, or 512
    const uint32_t r2_lat = UT / 2u;             // 64, 128, 256, 512, or 1024
    const int n_halves = is256 ? 2 : 1;
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_rp1[3] = {0u, 1u, 0u};
    const uint32_t s_rp2[3] = {0u, 2u, 0u};
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const bool use_mme_hcmix = use_hbm_bf16_dense_ && (chunk_T > 24);
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };

    const bool hilo = use_hbm_fp8_dense_hilo_;
    const bool use_sym_pf = !force_hilo && use_pf_dense_1pass_ && use_sym_dense_hilo_;
    const bool per_layer_dense_active = use_sym_pf;
    const uint8_t pf_var_bits = per_layer_dense_active ? dense_hilo_var_bits_ : 0u;
    const int hm_eff = use_sym_pf
                           ? int(layer_hilo_mask_[0] & 63u)
                           : ((!force_hilo && (is256 || is_big) && use_pf_dense_1pass_) ? (pf_hilo_mask_ & 63) : 63);
    const bool pf_eng_hilo  = hilo && ((hm_eff & 1) != 0);
    const bool pf_wqkv_hilo = hilo && ((hm_eff & 2) != 0);
    const bool pf_wqb_hilo  = hilo && ((hm_eff & 4) != 0);
    const bool pf_woa_hilo  = hilo && ((hm_eff & 8) != 0);
    const bool pf_wob_hilo  = hilo && ((hm_eff & 16) != 0);
    const bool pf_sh_hilo   = use_fp8_sh_hilo_ && ((hm_eff & 32) != 0);
    const bool use_v41f_wqkv = use_v41f_wqkv_ && use_fp8_wqa_ && use_fp8_wkv_ &&
                               (f8_wqkv_addr_[0] != 0) &&
                               (is2048 ? (f8_wqkv_.p2048.signal_count > 0)
                                       : (is1024 ? (f8_wqkv_.p1024.signal_count > 0)
                                                 : (is_big ? (f8_wqkv_.p512.signal_count > 0)
                                                           : (is256 ? (f8_wqkv_.p256.signal_count > 0)
                                                                    : (f8_wqkv_.p128.signal_count > 0)))));
    struct F8TiledPick {
        const MmeTemplate* tmpl;
        uint32_t slices;
        uint32_t slice_rows;
    };
    auto pick_f8_tiled = [](const DenseF8Mmes& g, uint32_t total_rows) -> F8TiledPick {
        if (total_rows >= 2048u && (total_rows % 2048u) == 0u && g.p2048.signal_count > 0)
            return {&g.p2048, total_rows / 2048u, 2048u};
        if (total_rows >= 1024u && (total_rows % 1024u) == 0u && g.p1024.signal_count > 0)
            return {&g.p1024, total_rows / 1024u, 1024u};
        if (total_rows >= 512u && (total_rows % 512u) == 0u && g.p512.signal_count > 0)
            return {&g.p512, total_rows / 512u, 512u};
        if (total_rows == 256u && g.p256.signal_count > 0)
            return {&g.p256, 1u, 256u};
        return {&g.p128, total_rows / 128u, 128u};
    };
    const uint32_t big_m_slices    = is_big ? (UT / 512u) : 1u;
    const bool use_p2048_hcmix     = is2048 && (mme_p_hcmix_2048_.signal_count > 0);
    const bool use_p2048_comp      = is2048 && (mme_p_comp_2048_.signal_count > 0);
    const bool use_p2048_comp_bf   = is2048 && (mme_p_comp_bf16_2048_.signal_count > 0);
    const bool use_p2048_idxwk     = is2048 && (mme_p_idxwk_2048_.signal_count > 0);
    const bool use_p2048_sh2_bf    = is2048 && (mme_p_sh_w2_2048_.signal_count > 0);
    const bool use_p1024_hcmix     = is1024 && (mme_p_hcmix_1024_.signal_count > 0);
    const bool use_p1024_comp      = is1024 && (mme_p_comp_1024_.signal_count > 0);
    const bool use_p1024_comp_bf   = is1024 && (mme_p_comp_bf16_1024_.signal_count > 0);
    const bool use_p1024_idxwk     = is1024 && (mme_p_idxwk_1024_.signal_count > 0);
    const bool use_p1024_sh2_bf    = is1024 && (mme_p_sh_w2_1024_.signal_count > 0);
    const uint32_t hcmix_slices    = (use_p2048_hcmix   || use_p1024_hcmix)   ? 1u : big_m_slices;
    const uint32_t comp_slices     = (use_p2048_comp    || use_p1024_comp)    ? 1u : big_m_slices;
    const uint32_t comp_bf_slices  = (use_p2048_comp_bf || use_p1024_comp_bf) ? 1u : big_m_slices;
    const uint32_t idxwk_r1_slices = (use_p2048_idxwk   || use_p1024_idxwk)   ? 1u : big_m_slices;
    const uint32_t sh2_bf_slices   = (use_p2048_sh2_bf  || use_p1024_sh2_bf)  ? 1u : big_m_slices;
    const bool use_s64 = use_sinkhorn_64lane_ && ((UT % 64u) == 0u);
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
    const bool tp4_fsdp_sp4 = use_tp4_dense_ && sp4_only && !use_hbm_fp8_dense_;
    const bool plan_tp4_attn = use_tp4_dense_ && !tp4_fsdp_sp4;
    const uint32_t H_loc = uint32_t(plan_tp4_attn ? 16 : 64);
    const uint32_t G_loc = uint32_t(plan_tp4_attn ? 2 : 8);
    const uint32_t Wob_K = uint32_t(plan_tp4_attn ? 2048 : 8192);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const DenseF8Mmes& g_wqb  = plan_tp4_attn  ? f8_wqb_tp4_  : f8_wqb_;
    const DenseF8Mmes& g_wob  = plan_tp4_attn  ? f8_wob_tp4_  : f8_wob_;
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    const DenseF8Mmes& g_sh2  = use_tp4_dense_ ? f8_sh2_tp4_  : f8_sh2_;
    const MmeTemplate& tm_wqa      = use_bf16_wqkv_
        ? (is_big ? mme_p_wqa_s1792_512_ : (is256 ? mme_p_wqa_s1792_256_ : mme_p_wqa_s1792_128_))
        : (is_big ? mme_p_wqa_512_       : (is256 ? mme_p_wqa_256_       : mme_p_wqa_128_));
    const MmeTemplate& tm_wkv      = use_bf16_wqkv_
        ? (is_big ? mme_p_wkv_s1792_512_ : (is256 ? mme_p_wkv_s1792_256_ : mme_p_wkv_s1792_128_))
        : (is_big ? mme_p_wkv_512_       : (is256 ? mme_p_wkv_256_       : mme_p_wkv_128_));
    const MmeTemplate& tm_wqb      = plan_tp4_attn
        ? (is_big ? mme_p_wqb_tp4_512_  : (is256 ? mme_p_wqb_tp4_256_  : mme_p_wqb_tp4_128_))
        : (is_big ? mme_p_wqb_512_      : (is256 ? mme_p_wqb_256_      : mme_p_wqb_128_));
    const MmeTemplate& tm_woa      = is_big ? mme_woa_s8_p512_        : (is256 ? mme_woa_s8_p256_     : mme_woa_s8_p128_);
    const MmeTemplate& tm_wob      = plan_tp4_attn
        ? (is_big ? mme_p_wob_tp4_512_  : (is256 ? mme_p_wob_tp4_256_  : mme_p_wob_tp4_128_))
        : (is_big ? mme_p_wob_512_      : (is256 ? mme_p_wob_256_      : mme_p_wob_128_));
    const MmeTemplate& tm_sh13     = use_tp4_dense_
        ? (is_big ? mme_p_sh13_tp4_512_ : (is256 ? mme_p_sh13_tp4_256_ : mme_p_sh13_tp4_128_))
        : (is_big ? mme_p_sh13_512_     : (is256 ? mme_p_sh13_256_     : mme_p_sh13_128_));
    const MmeTemplate& tm_sh2      = use_tp4_dense_
        ? (is_big ? mme_p_sh2_tp4_512_ : (is256 ? mme_p_sh2_tp4_256_ : mme_p_sh2_tp4_128_))
        : (use_p2048_sh2_bf ? mme_p_sh_w2_2048_
                            : (use_p1024_sh2_bf ? mme_p_sh_w2_1024_
                                                : (is_big ? mme_p_sh2_512_ : (is256 ? mme_p_sh2_256_ : mme_p_sh2_128_))));
    const MmeTemplate& tm_engwkv   = is_big ? mme_p_engwkv_512_       : (is256 ? mme_p_engwkv_256_    : mme_p_engwkv_128_);
    const MmeTemplate& tm_idxqb    = is_big ? mme_p_idxqb_512_        : (is256 ? mme_p_idxqb_256_     : mme_p_idxqb_128_);
    const MmeTemplate& tm_hcmix    = use_p2048_hcmix ? mme_p_hcmix_2048_
                                                     : (use_p1024_hcmix ? mme_p_hcmix_1024_
                                                                        : (is_big ? mme_p_hcmix_512_ : (is256 ? mme_p_hcmix_256_ : mme_p_hcmix_128_)));
    const MmeTemplate& tm_gate     = (is2048 && mme_p_gate_2048_.signal_count > 0) ? mme_p_gate_2048_
                                                                                   : ((is1024 && mme_p_gate_1024_.signal_count > 0) ? mme_p_gate_1024_
                                                                                                                                    : (is_big ? mme_p_gate_512_ : (is256 ? mme_p_gate_256_ : mme_p_gate_128_)));
    const MmeTemplate& tm_comp     = use_p2048_comp ? mme_p_comp_2048_
                                                    : (use_p1024_comp ? mme_p_comp_1024_
                                                                      : (is_big ? mme_p_comp_512_ : (is256 ? mme_p_comp_256_ : mme_p_comp_128_)));
    const MmeTemplate& tm_comp_bf  = use_p2048_comp_bf ? mme_p_comp_bf16_2048_
                                                       : (use_p1024_comp_bf ? mme_p_comp_bf16_1024_
                                                                            : (is_big ? mme_p_comp_bf16_512_ : (is256 ? mme_p_comp_bf16_256_ : mme_p_comp_bf16_128_)));
    const MmeTemplate& tm_idxwk_r2 = is2048 ? mme_p_idxwk_1024_       : (is1024 ? mme_p_idxwk_512_   : (is512 ? mme_p_idxwk_256_ : (is256 ? mme_p_idxwk_128_ : mme_p_idxwk_64_)));
    const MmeTemplate& tm_idxwk_r1 = use_p2048_idxwk ? mme_p_idxwk_2048_
                                                     : (use_p1024_idxwk ? mme_p_idxwk_1024_
                                                                        : (is_big ? mme_p_idxwk_512_ : (is256 ? mme_p_idxwk_256_ : mme_p_idxwk_128_)));
    const MmeTemplate& tm_idxdot1k = is_big ? mme_p_idx_dot_t32_1024_ : (is256 ? mme_p_idx_dot_t16_1024_ : mme_p_idx_dot_t8_1024_);
    const MmeTemplate& tm_idxdot2k = is_big ? mme_p_idx_dot_t32_2048_ : (is256 ? mme_p_idx_dot_t16_2048_ : mme_p_idx_dot_t8_2048_);
    const uint32_t idx_tw = is_big ? 32u : (is256 ? 16u : 8u);
    // Phase 5 W1.1a: Single source of truth sc_.idx_stream_cap (identical to init_scratch()) prevents
    // max_seq_len <= 65532 SP4 big-bucket o_isc overrun into o_cbm / o_tkv (bm_buf)!
    const PrefillIdxStrideChoice idx_strides = calc_prefill_idx_strides(
        sc_.idx_stream_cap, is_big, sc_.idx_scores_stride, sc_.cand_bmax_stride, kv_.max_cmp_r2);
    const uint32_t isc_stride = idx_strides.isc_stride;
    const uint32_t bmax_stride = idx_strides.bmax_stride;
    const uint64_t idx_t_rows = std::min<uint64_t>(uint64_t(chunk_T), 1024ull);
    if (idx_t_rows * uint64_t(isc_stride) > sc_.idx_scores_elems ||
        idx_t_rows * uint64_t(bmax_stride) > sc_.cand_bmax_elems) {
        throw std::logic_error(
            "dsv41: prefill indexer scratch stride overrun (T=" + std::to_string(chunk_T) +
            ", stream_cap=" + std::to_string(sc_.idx_stream_cap ? 1 : 0) +
            ", isc_stride=" + std::to_string(isc_stride) +
            ", o_isc_elems=" + std::to_string(sc_.idx_scores_elems) +
            ", bmax_stride=" + std::to_string(bmax_stride) +
            ", o_cbm_elems=" + std::to_string(sc_.cand_bmax_elems) + ")");
    }
    const uint64_t my_win_base = sc_.sp4_kv_glob + uint64_t(cfg_.rank) * uint64_t(UT) * kHeadDim * 2ull;

    if (!pf.built) {
        // Measured post-att_sp640-merge 8x HL-225 KiB sizes: flat_moe=4.02 MiB, pf2048(sp4)=6.83 MiB,
        // pf1024(sp4)=3.06 MiB, pf512(sp4)=5.46 MiB, pf256=4.19 MiB, pf128=3.08 MiB.
        const bool will_use_sram_moe = !use_hbm_fp8_moe_ && use_sram_fp8_moe_ && (use_tp4_moe_ || (e_loc >= 96 && e_loc <= 128));
        // On Full TP8-MoE (e_loc=384), restrict HBM flat_moe to SP8 macro buckets (sp4_only: pf512/1024/2048),
        // EXCEPT when WHT rotation is enabled (pf128/pf256 non-flat dyn_moe_exec_c1 has no WHT variant, so all
        // TP8 prefill buckets must use flat_hbm_exec_*_wht64_ to keep PF/Dec rotation symmetric!).
        const bool will_use_hbm_flat = use_hbm_fp8_moe_ &&
                                       ((use_tp8_moe_ && (sp4_only || (layer_wht64_mask_ != 0ull))) ||
                                        (!use_tp8_moe_ && e_loc >= 48 && e_loc <= 64));
        const bool will_use_flat_moe = use_pf_paged_moe_ && ((will_use_sram_moe && use_moe_fp8_143_) || will_use_hbm_flat);
        const uint64_t flat_extra = (will_use_flat_moe && !flat_moe_built_) ? (4608ull << 10) : 0ull;
        const uint64_t pf_need = (sp4_only
                                ? (is2048 ? (7680ull << 10)
                                 : (is1024 ? ((cfg_.world_size == 8)
                                                  ? ((pf_macro_T_ >= 2048) ? (7680ull << 10) : (6144ull << 10))
                                                  : (3840ull << 10))
                                           : (5888ull << 10)))
                                : (is2048 ? (15ull << 20)
                                 : is1024 ? (14ull << 20)
                                 : is512  ? (10ull << 20)
                                 : is256  ? (4864ull << 10)
                                          : (3584ull << 10))) + flat_extra;
        ensure_code_pool_headroom(pf_need, -1, &pf, -1, /*allow_pf=*/true);
        pf.sp4_only = sp4_only;
        pf.linear_win = linear_win;
        pf.idx_scores_stride = isc_stride;
        pf.cand_bmax_stride = bmax_stride;
        pf.use_sram_moe = !use_hbm_fp8_moe_ && use_sram_fp8_moe_ && (use_tp4_moe_ || (e_loc >= 96 && e_loc <= 128));
        pf.use_flat_moe = use_pf_paged_moe_ && ((pf.use_sram_moe && use_moe_fp8_143_) || will_use_hbm_flat);
        pf.use_v41f_wqkv = use_v41f_wqkv;
        if (pf.use_flat_moe) ensure_flat_moe_plans();
        if (tp4_fsdp_sp4 && !sp4_unpack_wqb_) {
            sp4_unpack_wqb_ = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_up[2] = {
                t3(sc_.sp4_w_wob, DType::BF16, 8192u, kQLora, 4u),
                t2(sc_.sp4_w_wqb, DType::BF16, 32768u, kQLora),
            };
            sp4_unpack_wqb_->add_tpc_grid(k_.tp4_unpack_wqb, t_up, {}, {5120u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            sp4_unpack_wqb_->prepare();
        }
        uint32_t sram_m_cap = (pf.use_sram_moe || use_moe_w2_hilo_) ? std::min<uint32_t>(UT, 128u) : UT;
        if (use_tp4_moe_ && pf.use_sram_moe) sram_m_cap = std::min<uint32_t>(sram_m_cap, use_moe_w2_hilo_ ? 32u : 64u);
        pf.sram_m_cap = sram_m_cap;
        const bool pf_cp_prof = (cfg_.rank == 0) && (env_int_or("G2M_PF_PROFILE", 0) != 0);
        const uint64_t pf_cp_t0 = rt_.code_pool_used_bytes();
        uint64_t pf_cp_prev = pf_cp_t0;
        auto log_pf_cp = [&](const char* stage) {
            if (!pf_cp_prof) return;
            const uint64_t cur = rt_.code_pool_used_bytes();
            std::printf("[dsv41][CODE_POOL][PF%d%s] stage=%-16s delta=%+8.1f KiB (total=%.2f MiB)\n",
                        chunk_T, sp4_only ? "_sp4" : "", stage,
                        double(int64_t(cur) - int64_t(pf_cp_prev)) / 1024.0,
                        double(cur) / double(1ull << 20));
            pf_cp_prev = cur;
        };
        // 1. embed (no patches when !tbo_tag; kH/kPreMixA when Wave 3B-P2 TBO active)
        pf.embed = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_em[4] = {
                t1(sc_.tok_ids, DType::I32, UT),
                t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
            };
            const int tt_em[4] = {-1, -1, ttag(TboPatchTag::kH), ttag(TboPatchTag::kPreMixA)};
            pf.embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa,
                                   tbo_tag ? std::span<const int>(tt_em, 4) : std::span<const int>{});
            pf.embed->prepare();
        }

        // 2. hmean (L37..L39 for DSpark; srf 0 = slice_idx; skipped on sp4_only)
        if (!sp4_only) {
            pf.hmean = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_hm[2] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.main_hidden, DType::BF16, 15360, UT),
            };
            const uint32_t s_hm[1] = {0u};
            const int st_hm[1] = {0};
            pf.hmean->add_tpc_grid(k_.h_mean4, t_hm, s_hm, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                   0xa, {}, 0, st_hm);
            pf.hmean->prepare();
        }

        // 3. engram (L1, L14; tags 0=emb, 1=engwkv, 2=qk_w, [3=f8_engwkv_scale])
        auto build_engram = [&](bool eng_hilo_v) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            SobTracker sob;
            const uint32_t hm_e = eng_hilo_v ? 2u : 1u;
            if (use_fp8_engwkv_) {
                DirectTpcTensor t_eq[3] = {
                    t2(sc_.engram_emb_l1, DType::BF16, 6144, UT),
                    t2(sc_.act_f8, DType::U8, 6144, hm_e * UT),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                };
                const int tt_eq[3] = {0, -1, -1};
                sob.add_tpc(pl, eng_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_eq, {}, UT,
                            false, -2, 0, 24, tt_eq);
                const F8TiledPick eng_pick = pick_f8_tiled(f8_engwkv_, hm_e * UT);
                if (eng_pick.slices > 1u) {
                    const int s_ekv = sob.next_sob++;
                    const uint32_t c_ekv = emit_mme_tiled(sob, pl, *eng_pick.tmpl,
                                                          sc_.act_f8, bf16_engwkv_addr_[0], sc_.engram_kv,
                                                          eng_pick.slices,
                                                          uint64_t(eng_pick.slice_rows) * 6144ull,
                                                          uint64_t(eng_pick.slice_rows) * 25600ull * 2ull,
                                                          sob.last_sob, sob.last_credits, s_ekv, {-1, 1, -1, -1});
                    sob.last_sob = s_ekv;
                    sob.last_credits = c_ekv;
                } else {
                    sob.add_mme(pl, *eng_pick.tmpl, sc_.act_f8, bf16_engwkv_addr_[0], sc_.engram_kv,
                                false, -2, 0, {-1, 1, -1, -1});
                }
                DirectTpcTensor t_eg[6] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.engram_kv, DType::BF16, 25600, hm_e * UT),
                    t2(shared_w_->addr("l1.engram.qk_w"), DType::F32, kDim, 4),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t1(f8_engwkv_scale_addr_[0], DType::F32, 25600),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                };
                const uint32_t s_eg[2] = {f32_bits(kNormEps), eng_hilo_v ? 1u : 0u};
                const int tt_eg[6] = {ttag(TboPatchTag::kH), -1, 2, ttag(TboPatchTag::kH), 3, -1};
                sob.add_tpc(pl, k_.engram_gate_f8, t_eg, s_eg, 4u * UT, true, -2, 0, 24, tt_eg);
            } else if (use_mxfp8_engwkv_) {
                DirectTpcTensor t_ew[4] = {
                    t3(sc_.engram_emb_l1, DType::BF16, 6144, 1, UT),
                    t3(shared_w_->addr("l1.engram.wkv.w"), DType::U8, 25600, 6144, 1),
                    t3(shared_w_->addr("l1.engram.wkv.s"), DType::U8, 25600, 192, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, UT),
                };
                const int tt_ew[4] = {0, 1, 3, -1};
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_ew, {}, 100u * tb4, false, -2, 0, 24, tt_ew);
                DirectTpcTensor t_eg[4] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.engram_kv, DType::BF16, 25600, UT),
                    t2(shared_w_->addr("l1.engram.qk_w"), DType::F32, kDim, 4),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                };
                const int tt_eg[4] = {ttag(TboPatchTag::kH), -1, 2, ttag(TboPatchTag::kH)};
                sob.add_tpc(pl, k_.engram_gate, t_eg, s_eps, 4u * UT, true, -2, 0, 24, tt_eg);
            } else {
                if (big_m_slices > 1u) {
                    const int s_ekv = sob.next_sob++;
                    uint32_t c_ekv = 0u;
                    static constexpr int kEngTag[4] = {0, 4, 5, 6};
                    for (uint32_t s = 0u; s < big_m_slices; ++s) {
                        c_ekv += sob.add_mme_into(pl, tm_engwkv,
                                                  sc_.engram_emb_l1 + uint64_t(s) * 512ull * 6144ull * 2ull,
                                                  bf16_engwkv_addr_[0],
                                                  sc_.engram_kv + uint64_t(s) * 512ull * 25600ull * 2ull,
                                                  -1, 0u, s_ekv, {kEngTag[s], 1, -1, -1});
                    }
                    sob.last_sob = s_ekv;
                    sob.last_credits = c_ekv;
                } else {
                    sob.add_mme(pl, tm_engwkv, sc_.engram_emb_l1, bf16_engwkv_addr_[0], sc_.engram_kv,
                                false, -2, 0, {0, 1, -1, -1});
                }
                DirectTpcTensor t_eg[4] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.engram_kv, DType::BF16, 25600, UT),
                    t2(shared_w_->addr("l1.engram.qk_w"), DType::F32, kDim, 4),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                };
                const int tt_eg[4] = {ttag(TboPatchTag::kH), -1, 2, ttag(TboPatchTag::kH)};
                sob.add_tpc(pl, k_.engram_gate, t_eg, s_eps, 4u * UT, true, -2, 0, 24, tt_eg);
            }
            pl.prepare();
            return plp;
        };
        pf.engram = build_engram(pf_eng_hilo);
        pf.engram_var[0].reset();
        pf.engram_var[1].reset();
        if (per_layer_dense_active && use_fp8_engwkv_) {
            for (int k = 0; k < 2; ++k) {
                if (dsv41_engram_pf_hilo_variant_needed(layer_hilo_mask_, pf_eng_hilo, k != 0)) {
                    pf.engram_var[k] = build_engram(k != 0);
                }
            }
        }
        log_pf_cp("1-3_emb_eng");

        // 4. qkv (+ Wave 1.5 R1-2 qkv_idx / q_proj_idx colocating wq_b+idx.wq_b in one merged MME FIFO, +0 B HBM!)
        //    tags: 0=hc_fn, 1=hc_scale, 2=hc_base, 3=attn_norm, 4=wqa, 5=wkv, 6=q_norm, 7=kv_norm,
        //          8=wqb, 9=cos, 10=sin, 11=win_kv (non-linear_win), [12=f8_wqb_scale, 13=f8_wqa_scale, 14=f8_wkv_scale],
        //          15=win_sc, 16=idx_qb (qkv_idx only)
        const bool can_fuse_idx_qb =
            (bf16_idxqb_addr_[2] != 0ull) &&
            (use_fp8_idxqb_ ? (f8_idxqb_.p128.signal_count > 0) : (tm_idxqb.signal_count > 0));
        const bool split_q_proj = sp4_only && (cfg_.world_size == 8 || tbo_tag) && linear_win;
        auto build_q_proj_plan = [&](bool fuse_iq, bool wqb_hilo_v) -> std::unique_ptr<DirectPlan> {
            const uint32_t hm_wqb_v = wqb_hilo_v ? 2u : 1u;
            const F8TiledPick wqb_pick_v = use_hbm_fp8_dense_
                                               ? pick_f8_tiled(g_wqb, hm_wqb_v * UT)
                                               : F8TiledPick{&tm_wqb, big_m_slices, 512u};
            const uint64_t wqb_a_slice_v = uint64_t(wqb_pick_v.slice_rows) * kQLora * (use_hbm_fp8_dense_ ? 1ull : 2ull);
            const uint64_t wqb_c_slice_v = uint64_t(wqb_pick_v.slice_rows) * H_loc * kHeadDim * 2ull;
            const uint64_t qr_w3_addr_v = use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.qr;
            auto pqp = std::make_unique<DirectPlan>(rt_);
            SobTracker sobq;
            auto& pq = *pqp;
            if (cfg_.dsv41_mme_merge) pq.set_mme_merge(true);
            const int sob_q = sobq.next_sob++;
            uint32_t cred_q = 0u;
            cred_q += emit_mme_tiled(sobq, pq, *wqb_pick_v.tmpl, qr_w3_addr_v, bf16_wqb_addr_[0], sc_.q,
                                     wqb_pick_v.slices, wqb_a_slice_v, wqb_c_slice_v,
                                     -1, 0u, sob_q, {-1, 0, -1, -1});
            if (fuse_iq) {
                if (use_fp8_idxqb_) {
                    const F8TiledPick iq_pick = pick_f8_tiled(f8_idxqb_, hm_wqb_v * UT);
                    cred_q += emit_mme_tiled(sobq, pq, *iq_pick.tmpl, sc_.act_f8, bf16_idxqb_addr_[2], sc_.iq,
                                             iq_pick.slices,
                                             uint64_t(iq_pick.slice_rows) * kQLora,
                                             uint64_t(iq_pick.slice_rows) * kIdxHeads * kIdxDim * 2ull,
                                             -1, 0u, sob_q, {-1, 4, -1, -1});
                } else {
                    cred_q += emit_mme_tiled(sobq, pq, tm_idxqb, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                             big_m_slices, 512ull * kQLora * 2ull, 512ull * kIdxHeads * kIdxDim * 2ull,
                                             -1, 0u, sob_q, {-1, 4, -1, -1});
                }
            }
            if (use_s64 && use_v41f_wqkv) {
                DirectTpcTensor t_sh[2] = {
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                };
                const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                cred_q += sobq.add_tpc_into(pq, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u, -1, 0u, sob_q, 24,
                                            tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
            }
            sobq.last_sob = sob_q;
            sobq.last_credits = cred_q;
            if (use_hbm_fp8_dense_) {
                const uint32_t s_rp1_f8[4] = {s_rp1[0], s_rp1[1], s_rp1[2], wqb_hilo_v ? 1u : 0u};
                DirectTpcTensor t_qrp[6] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb_v * UT),
                    t2(f8_wqb_scale_addr_[0], DType::F32, kHeadDim, H_loc),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    rope_tensor(cos_win, rope_, 0x3f800000u),
                    rope_tensor(sin_win, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const int tt_qrp[6] = {-1, 3, -1, 1, 2, -1};
                sobq.add_tpc(pq, k_.q_rescale_rope, t_qrp, s_rp1_f8, H_loc * UT, true, -2, 0, 24, tt_qrp);
            } else {
                DirectTpcTensor t_qrp[4] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_win, rope_, 0x3f800000u),
                    rope_tensor(sin_win, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const int tt_rp_q[4] = {-1, 1, 2, -1};
                sobq.add_tpc(pq, k_.rope_64, t_qrp, s_rp1, H_loc * UT, true, -2, 0, 24, tt_rp_q);
            }
            pq.prepare();
            return pqp;
        };
        auto build_qkv_plan = [&](bool fuse_idx_qb, bool wqkv_hilo_v, bool wqb_hilo_v) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            SobTracker sob;
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            const bool use_sk2_hc = cfg_.mme_splitk && use_mme_hcmix && (UT == 128u) &&
                                    (mme_p_hcmix_sk2_128_.signal_count > 0) &&
                                    (rt_.sram_usable() >= (512ull << 10));
            const uint32_t hc_sk_rows = use_sk2_hc ? dsv41_split_k2_row_stride(UT, 24u) : UT;
            const uint64_t hc_mix_dst = use_sk2_hc ? align256(rt_.sram_base()) : sc_.hc_mixes;
            if (use_sk2_hc) {
                sob.add_mme(pl, mme_p_hcmix_sk2_128_, sc_.h, bf16_hc_attn_fn_[0], hc_mix_dst,
                            false, -2, 0, {ttag(TboPatchTag::kH), 0, -1, -1});
            } else if (use_mme_hcmix) {
                if (hcmix_slices > 1u) {
                    const int s_hc = sob.next_sob++;
                    const uint32_t c_hc = emit_mme_tiled(sob, pl, tm_hcmix, sc_.h, bf16_hc_attn_fn_[0], sc_.hc_mixes,
                                                         hcmix_slices, 512ull * 4ull * kDim * 2ull, 512ull * 24ull * 4ull,
                                                         -1, 0u, s_hc, {ttag(TboPatchTag::kH), 0, -1, -1});
                    sob.last_sob = s_hc;
                    sob.last_credits = c_hc;
                } else {
                    sob.add_mme(pl, tm_hcmix, sc_.h, bf16_hc_attn_fn_[0], sc_.hc_mixes,
                                false, -2, 0, {ttag(TboPatchTag::kH), 0, -1, -1});
                }
            } else {
                DirectTpcTensor t_mp[3] = {
                    t2(sc_.h, DType::BF16, 4 * kDim, UT),
                    t2(shared_w_->addr("l0.hc_attn.fn"), DType::F32, 4 * kDim, 24),
                    t2(sc_.hc_mixes, DType::F32, 24, UT),
                };
                const uint32_t s_mp[1] = {f32_bits(kNormEps)};
                const int tt_mp[3] = {ttag(TboPatchTag::kH), 0, -1};
                sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * ((UT + 5u) / 6u), false, -2, 0, 24, tt_mp);
            }
            const bool fuse_qkv_f8 = cfg_.epilogue_f8_fuse && use_s64 && (use_fp8_wqa_ || use_fp8_wkv_) && !wqkv_hilo_v;
            if (use_s64) {
                DirectTpcTensor t_sk[12] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t2(hc_mix_dst, DType::F32, 24, use_sk2_hc ? (2u * hc_sk_rows) : UT),
                    t1(shared_w_->addr("l0.hc_attn.scale"), DType::F32, 3),
                    t1(shared_w_->addr("l0.hc_attn.base"), DType::F32, 24),
                    t1(shared_w_->addr("l0.attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                    t2(sc_.x_ffn_f8 ? sc_.x_ffn_f8 : sc_.x_norm, DType::U8, kDim, UT),
                    t2(sc_.dense_x_scale_b ? sc_.dense_x_scale_b : sc_.pre_mix_b, DType::F32, 64, UT),
                };
                const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                          (use_mme_hcmix ? 0x100u : 0u) | (use_sk2_hc ? 0x200u : 0u) |
                                          (fuse_qkv_f8 ? 0x400u : 0u)};
                const int tt_sk[12] = {
                    ttag(TboPatchTag::kH), ttag(TboPatchTag::kPreMixA), -1, 1, 2, 3,
                    ttag(TboPatchTag::kXNorm), -1, ttag(TboPatchTag::kHcPost), ttag(TboPatchTag::kHcComb),
                    sc_.x_ffn_f8 ? ttag(TboPatchTag::kXFfnF8) : ttag(TboPatchTag::kXNorm), -1
                };
                sob.add_tpc(pl, k_.hc_pre_norm_s64, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);
            } else {
                DirectTpcTensor t_sk[10] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t2(hc_mix_dst, DType::F32, 24, use_sk2_hc ? (2u * hc_sk_rows) : UT),
                    t1(shared_w_->addr("l0.hc_attn.scale"), DType::F32, 3),
                    t1(shared_w_->addr("l0.hc_attn.base"), DType::F32, 24),
                    t1(shared_w_->addr("l0.attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                };
                const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                          20u | (use_mme_hcmix ? 0x100u : 0u) | (use_sk2_hc ? 0x400u : 0u)};
                const int tt_sk[10] = {
                    ttag(TboPatchTag::kH), ttag(TboPatchTag::kPreMixA), -1, 1, 2, 3,
                    ttag(TboPatchTag::kXNorm), -1, ttag(TboPatchTag::kHcPost), ttag(TboPatchTag::kHcComb)
                };
                sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);
            }

            const uint32_t hm_wqkv = wqkv_hilo_v ? 2u : 1u;
            const uint32_t hm_wqb  = wqb_hilo_v ? 2u : 1u;
            if ((use_fp8_wqa_ || use_fp8_wkv_) && !fuse_qkv_f8) {
                DirectTpcTensor t_xf[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_wqkv * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const int tt_xf[3] = {ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kXFfnF8), -1};
                sob.add_tpc(pl, wqkv_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, UT,
                            false, -2, 0, 24, tbo_tag ? std::span<const int>(tt_xf, 3) : std::span<const int>{});
            }

            const int sob_w1 = sob.next_sob++;
            uint32_t cred_w1 = 0;
            if (use_v41f_wqkv) {
                const F8TiledPick wqkv_pick = pick_f8_tiled(f8_wqkv_, hm_wqkv * UT);
                // Write merged [1792, hm_wqkv*UT] BF16 into sc_.q (128+ MiB buffer unused until wqb!) -> 0 aliasing!
                cred_w1 += emit_mme_tiled(sob, pl, *wqkv_pick.tmpl, sc_.x_ffn_f8, f8_wqkv_addr_[0], sc_.q,
                                          wqkv_pick.slices,
                                          uint64_t(wqkv_pick.slice_rows) * kDim,
                                          uint64_t(wqkv_pick.slice_rows) * (kQLora + kHeadDim) * 2ull,
                                          sob.last_sob, sob.last_credits, sob_w1,
                                          {ttag(TboPatchTag::kXFfnF8), 4, -1, -1});
            } else {
                if (use_fp8_wqa_) {
                    const F8TiledPick wqa_pick = pick_f8_tiled(f8_wqa_, hm_wqkv * UT);
                    cred_w1 += emit_mme_tiled(sob, pl, *wqa_pick.tmpl, sc_.x_ffn_f8, bf16_wqa_addr_[0], sc_.qr,
                                              wqa_pick.slices,
                                              uint64_t(wqa_pick.slice_rows) * kDim,
                                              uint64_t(wqa_pick.slice_rows) * kQLora * 2ull,
                                              sob.last_sob, sob.last_credits, sob_w1,
                                              {ttag(TboPatchTag::kXFfnF8), 4, -1, -1});
                } else {
                    cred_w1 += emit_mme_tiled(sob, pl, tm_wqa, sc_.x_norm, bf16_wqa_addr_[0], sc_.qr,
                                              big_m_slices, 512ull * kDim * 2ull, 512ull * kQLora * 2ull,
                                              sob.last_sob, sob.last_credits, sob_w1,
                                              {ttag(TboPatchTag::kXNorm), 4, -1, -1});
                }
                if (use_fp8_wkv_) {
                    const F8TiledPick wkv_pick = pick_f8_tiled(f8_wkv_, hm_wqkv * UT);
                    cred_w1 += emit_mme_tiled(sob, pl, *wkv_pick.tmpl, sc_.x_ffn_f8, bf16_wkv_addr_[0], sc_.kv_cur,
                                              wkv_pick.slices,
                                              uint64_t(wkv_pick.slice_rows) * kDim,
                                              uint64_t(wkv_pick.slice_rows) * kHeadDim * 2ull,
                                              -1, 0u, sob_w1, {ttag(TboPatchTag::kXFfnF8), 5, -1, -1});
                } else {
                    cred_w1 += emit_mme_tiled(sob, pl, tm_wkv, sc_.x_norm, bf16_wkv_addr_[0], sc_.kv_cur,
                                              big_m_slices, 512ull * kDim * 2ull, 512ull * kHeadDim * 2ull,
                                              -1, 0, sob_w1, {ttag(TboPatchTag::kXNorm), 5, -1, -1});
                }
            }
            if (use_s64 && !use_v41f_wqkv) {
                // 64-lane zero-shuffle Sinkhorn overlapped 100% on TPC behind wqa + wkv MMEs!
                DirectTpcTensor t_sh[2] = {
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                };
                const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                cred_w1 += sob.add_tpc_into(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u,
                                            sob.last_sob, sob.last_credits, sob_w1, 24,
                                            tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
            }

            const int sob_w2 = sob.next_sob++;
            uint32_t cred_w2 = 0;
            if (use_fp8_wqa_) {
                DirectTpcTensor t_qr_in = use_v41f_wqkv ? t2(sc_.q, DType::BF16, kQLora, hm_wqkv * UT)
                                                        : t2(sc_.qr, DType::BF16, kQLora, hm_wqkv * UT);
                if (use_v41f_wqkv) t_qr_in.strides[1] = uint32_t(kQLora + kHeadDim);
                DirectTpcTensor t_qn[7] = {
                    t_qr_in,
                    t1(f8_wqa_scale_addr_[0], DType::F32, kQLora),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t1(shared_w_->addr("l0.attn.q_norm"), DType::BF16, kQLora),
                    t2(sc_.qr, DType::BF16, kQLora, UT),
                    t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                };
                const uint32_t s_qnr[2] = {f32_bits(kNormEps), (wqkv_hilo_v ? 1u : 0u) | 2u | (wqb_hilo_v ? 4u : 0u)};
                const int tt_qn[7] = {-1, 13, -1, 6, -1, -1, -1};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qn, s_qnr, UT, sob_w1, cred_w1, sob_w2, 24, tt_qn);
            } else {
                DirectTpcTensor t_qn[3] = {
                    t2(sc_.qr, DType::BF16, kQLora, UT),
                    t1(shared_w_->addr("l0.attn.q_norm"), DType::BF16, kQLora),
                    t2(sc_.qr, DType::BF16, kQLora, UT),
                };
                const int tt_qn[3] = {-1, 6, -1};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_eps, UT, sob_w1, cred_w1, sob_w2, 24, tt_qn);
            }

            if (use_fp8_wkv_) {
                DirectTpcTensor t_kv_in = use_v41f_wqkv ? t2(sc_.q + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, hm_wqkv * UT)
                                                        : t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv * UT);
                if (use_v41f_wqkv) t_kv_in.strides[1] = uint32_t(kQLora + kHeadDim);
                DirectTpcTensor t_kvn[7] = {
                    t_kv_in,
                    t1(f8_wkv_scale_addr_[0], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t1(shared_w_->addr("l0.attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t2(sc_.act_f8, DType::U8, kHeadDim, hm_wqb * UT),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                };
                const uint32_t s_kvnr[2] = {f32_bits(kNormEps), wqkv_hilo_v ? 1u : 0u};
                const int tt_kvn[7] = {-1, 14, -1, 7, -1, -1, -1};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvnr, UT, -1, 0, sob_w2, 24, tt_kvn);
            } else {
                DirectTpcTensor t_kvn[3] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr("l0.attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                };
                const int tt_kvn[3] = {-1, 7, -1};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_eps, UT, -1, 0, sob_w2, 24, tt_kvn);
            }

            const bool ran_qrf8_tpc = use_hbm_fp8_dense_ && !use_fp8_wqa_;
            int sob_wqb_wait = sob_w2;
            uint32_t cred_wqb_wait = cred_w2;
            uint64_t qr_w3_addr = use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.qr;
            if (ran_qrf8_tpc) {
                const int sob_qrf8 = sob.next_sob++;
                DirectTpcTensor t_qf8[3] = {
                    t3(sc_.qr, DType::BF16, kQLora, UT, 1),
                    t3(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT, 1),
                    t3(sc_.dense_x_scale, DType::F32, 64, UT, 1),
                };
                const uint32_t cred_qrf8 = sob.add_tpc_into(pl, wqb_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_qf8, {}, UT,
                                                            sob_w2, cred_w2, sob_qrf8, 24);
                sob_wqb_wait = sob_qrf8;
                cred_wqb_wait = cred_qrf8;
            }

            const F8TiledPick wqb_pick = use_hbm_fp8_dense_
                                             ? pick_f8_tiled(g_wqb, hm_wqb * UT)
                                             : F8TiledPick{&tm_wqb, big_m_slices, 512u};
            const uint64_t wqb_a_slice = uint64_t(wqb_pick.slice_rows) * kQLora * (use_hbm_fp8_dense_ ? 1ull : 2ull);
            const uint64_t wqb_c_slice = uint64_t(wqb_pick.slice_rows) * H_loc * kHeadDim * 2ull;
            DirectTpcTensor t_kvrp[4] = {
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(cos_win, rope_, 0x3f800000u),
                rope_tensor(sin_win, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            const int tt_rp[4] = {-1, 9, 10, -1};

            if (split_q_proj) {
                // Phase 9B W9B.2: Split wqb + q_rope + sinkhorn into pf.q_proj so ag_kv fires immediately after
                // kv_cur RoPE and hides >85% of RoCE ag_kv latency behind wqb + q_rescale_rope!
                sob.add_tpc(pl, k_.rope_64, t_kvrp, s_rp1, UT, (qm_win == 0u), sob_wqb_wait, cred_wqb_wait, 24, tt_rp);
                if (qm_win != 0u) {
                    DirectTpcTensor t_qd[3] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_qd[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, UT, true, -2, 0, 24);
                }
                pl.prepare();
            } else {
                const int sob_w3 = sob.next_sob++;
                uint32_t cred_w3 = 0;
                cred_w3 += emit_mme_tiled(sob, pl, *wqb_pick.tmpl, qr_w3_addr, bf16_wqb_addr_[0], sc_.q,
                                          wqb_pick.slices, wqb_a_slice, wqb_c_slice,
                                          sob_wqb_wait, cred_wqb_wait, sob_w3, {-1, 8, -1, -1});
                if (fuse_idx_qb) {
                    if (use_fp8_idxqb_) {
                        const F8TiledPick iq_pick = pick_f8_tiled(f8_idxqb_, hm_wqb * UT);
                        cred_w3 += emit_mme_tiled(sob, pl, *iq_pick.tmpl, sc_.act_f8, bf16_idxqb_addr_[2], sc_.iq,
                                                  iq_pick.slices,
                                                  uint64_t(iq_pick.slice_rows) * kQLora,
                                                  uint64_t(iq_pick.slice_rows) * kIdxHeads * kIdxDim * 2ull,
                                                  -1, 0u, sob_w3, {-1, 16, -1, -1});
                    } else {
                        cred_w3 += emit_mme_tiled(sob, pl, tm_idxqb, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                                  big_m_slices, 512ull * kQLora * 2ull, 512ull * kIdxHeads * kIdxDim * 2ull,
                                                  -1, 0u, sob_w3, {-1, 16, -1, -1});
                    }
                }
                cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_rp1, UT,
                                            ran_qrf8_tpc ? -1 : sob_w2,
                                            ran_qrf8_tpc ? 0u : cred_w2,
                                            sob_w3, 24, tt_rp);
                if (use_s64 && use_v41f_wqkv) {
                    // Hide ATTN Sinkhorn inside the 225 us wqb MME window (instead of stalling 58 us wqkv!)
                    DirectTpcTensor t_sh[2] = {
                        t2(sc_.hc_comb, DType::F32, UT, 16),
                        t2(sc_.hc_comb, DType::F32, UT, 16),
                    };
                    const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                    const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                    cred_w3 += sob.add_tpc_into(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u,
                                                -1, 0u, sob_w3, 24,
                                                tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
                }

                sob.last_sob = sob_w3;
                sob.last_credits = cred_w3;
                const bool need_qkv_commit = !linear_win || (qm_win != 0u);
                if (use_hbm_fp8_dense_) {
                    const uint32_t s_rp1_f8[4] = {s_rp1[0], s_rp1[1], s_rp1[2], wqb_hilo_v ? 1u : 0u};
                    DirectTpcTensor t_qrp[6] = {
                        t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb * UT),
                        t2(f8_wqb_scale_addr_[0], DType::F32, kHeadDim, H_loc),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                        rope_tensor(cos_win, rope_, 0x3f800000u),
                        rope_tensor(sin_win, rope_),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const int tt_qrp[6] = {-1, 12, -1, 9, 10, -1};
                    sob.add_tpc(pl, k_.q_rescale_rope, t_qrp, s_rp1_f8, H_loc * UT,
                                !need_qkv_commit, -2, 0, 24, tt_qrp);
                } else {
                    DirectTpcTensor t_qrp[4] = {
                        t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                        rope_tensor(cos_win, rope_, 0x3f800000u),
                        rope_tensor(sin_win, rope_),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    sob.add_tpc(pl, k_.rope_64, t_qrp, s_rp1, H_loc * UT,
                                !need_qkv_commit, -2, 0, 24, tt_rp);
                }

                if (linear_win) {
                    if (qm_win != 0u) {
                        DirectTpcTensor t_qd[3] = {
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                            t1(sc_.pos_buf, DType::I32, 1),
                        };
                        const uint32_t s_qd[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
                        sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, UT, true, -2, 0, 24);
                    }
                } else if (kv_.compact_win) {
                    DirectTpcTensor t_qd[5] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                        t2(kv_.win_addr(0, 0), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    const int tt_qd[5] = {-1, 11, 15, -1, -1};
                    sob.add_tpc(pl, k_.kv_commit_f4, t_qd, s_qd, uint32_t(kWinSize), true, -2, 0, 24, tt_qd);
                } else {
                    DirectTpcTensor t_qd[3] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                        t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    const int tt_qd[3] = {-1, 11, -1};
                    sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, uint32_t(kWinSize), true, -2, 0, 24, tt_qd);
                }
                pl.prepare();
            }
            return plp;
        };
        pf.qkv = build_qkv_plan(false, pf_wqkv_hilo, pf_wqb_hilo);
        if (split_q_proj) {
            pf.q_proj = build_q_proj_plan(false, pf_wqb_hilo);
            if (can_fuse_idx_qb) pf.q_proj_idx = build_q_proj_plan(true, pf_wqb_hilo);
        } else if (can_fuse_idx_qb) {
            pf.qkv_idx = build_qkv_plan(true, pf_wqkv_hilo, pf_wqb_hilo);
        }
        if ((pf_var_bits & (kDenseHiloBitWqkv | kDenseHiloBitWqb)) != 0u) {
            bool need_qkv_k[4] = {false, false, false, false};
            bool need_wqb_k[2] = {false, false};
            for (int l = 0; l < 40; ++l) {
                const int wqkv_b = (layer_hilo_mask_[size_t(l)] & kDenseHiloBitWqkv) ? 1 : 0;
                const int wqb_b  = (layer_hilo_mask_[size_t(l)] & kDenseHiloBitWqb)  ? 1 : 0;
                need_qkv_k[(wqkv_b << 1) | wqb_b] = true;
                need_wqb_k[wqb_b] = true;
            }
            const int base_qkv_k = (pf_wqkv_hilo ? 2 : 0) | (pf_wqb_hilo ? 1 : 0);
            for (int k = 0; k < 4; ++k) {
                if (!need_qkv_k[k] || k == base_qkv_k) continue;
                pf.qkv_var[k] = build_qkv_plan(false, (k & 2) != 0, (k & 1) != 0);
                if (!split_q_proj && can_fuse_idx_qb) {
                    pf.qkv_idx_var[k] = build_qkv_plan(true, (k & 2) != 0, (k & 1) != 0);
                }
            }
            if (split_q_proj) {
                for (int w = 0; w < 2; ++w) {
                    if (!need_wqb_k[w] || (w != 0) == pf_wqb_hilo) continue;
                    pf.q_proj_var[w] = build_q_proj_plan(false, w != 0);
                    if (can_fuse_idx_qb) pf.q_proj_idx_var[w] = build_q_proj_plan(true, w != 0);
                }
            }
        }
        // 4b. qkv_kv_only (L20 prefix-only fast path: skips hcmix, sinkhorn, wqa, q_norm, bf16_to_f8, wqb, q_rope!)
        //     tags: 0=attn_norm, 1=wkv, 2=kv_norm, 3=win_kv (non-linear_win only), 4=f8_wkv_scale (when use_fp8_wkv_)
        if (is256 || is_big) {
            pf.qkv_kv_only = std::make_unique<DirectPlan>(rt_);
            SobTracker sob;
            auto& pl = *pf.qkv_kv_only;
            const bool l20_wqkv_hilo = per_layer_dense_active ? layer_dense_hilo(20, kDenseHiloBitWqkv, pf_wqkv_hilo) : pf_wqkv_hilo;
            const uint32_t hm_kv = l20_wqkv_hilo ? 2u : 1u;
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t1(shared_w_->addr("l20.attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
            };
            const int tt_fn[4] = {ttag(TboPatchTag::kH), ttag(TboPatchTag::kPreMixA), 0, ttag(TboPatchTag::kXNorm)};
            sob.add_tpc(pl, k_.final_norm, t_fn, s_eps, UT, false, -2, 0, 24, tt_fn);
            if (use_fp8_wkv_) {
                DirectTpcTensor t_xf[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_kv * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const int tt_xf[3] = {ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kXFfnF8), -1};
                sob.add_tpc(pl, l20_wqkv_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, UT,
                            false, -2, 0, 24, tbo_tag ? std::span<const int>(tt_xf, 3) : std::span<const int>{});
                const F8TiledPick wkv_pick = pick_f8_tiled(f8_wkv_, hm_kv * UT);
                if (wkv_pick.slices > 1u) {
                    const int s_wk = sob.next_sob++;
                    const uint32_t c_wk = emit_mme_tiled(sob, pl, *wkv_pick.tmpl, sc_.x_ffn_f8, bf16_wkv_addr_[20], sc_.kv_cur,
                                                         wkv_pick.slices,
                                                         uint64_t(wkv_pick.slice_rows) * kDim,
                                                         uint64_t(wkv_pick.slice_rows) * kHeadDim * 2ull,
                                                         sob.last_sob, sob.last_credits, s_wk,
                                                         {ttag(TboPatchTag::kXFfnF8), 1, -1, -1});
                    sob.last_sob = s_wk;
                    sob.last_credits = c_wk;
                } else {
                    sob.add_mme(pl, *wkv_pick.tmpl, sc_.x_ffn_f8, bf16_wkv_addr_[20], sc_.kv_cur,
                                false, -2, 0, {ttag(TboPatchTag::kXFfnF8), 1, -1, -1});
                }
                DirectTpcTensor t_kvn[7] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_kv * UT),
                    t1(f8_wkv_scale_addr_[20], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t1(shared_w_->addr("l20.attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t s_kvn[2] = {f32_bits(kNormEps), l20_wqkv_hilo ? 1u : 0u};
                const int tt_kvn[7] = {-1, 4, -1, 2, -1, -1, -1};
                sob.add_tpc(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvn, UT, false, -2, 0, 24, tt_kvn);
            } else {
                // Phase 4A W4.8 (E8-a): YOCO reads the merged wkv sub-block with ldb = 1792 (bf16_wkv_addr_[20]).
                const MmeTemplate& tm_wkv_eff = use_bf16_wqkv_
                    ? (is_big ? mme_p_wkv_s1792_512_ : (is256 ? mme_p_wkv_s1792_256_ : mme_p_wkv_s1792_128_))
                    : tm_wkv;
                if (big_m_slices > 1u) {
                    const int s_wk = sob.next_sob++;
                    const uint32_t c_wk = emit_mme_tiled(sob, pl, tm_wkv_eff, sc_.x_norm, bf16_wkv_addr_[20], sc_.kv_cur,
                                                         big_m_slices, 512ull * kDim * 2ull, 512ull * kHeadDim * 2ull,
                                                         sob.last_sob, sob.last_credits, s_wk,
                                                         {ttag(TboPatchTag::kXNorm), 1, -1, -1});
                    sob.last_sob = s_wk;
                    sob.last_credits = c_wk;
                } else {
                    sob.add_mme(pl, tm_wkv_eff, sc_.x_norm, bf16_wkv_addr_[20], sc_.kv_cur, false, -2, 0,
                                {ttag(TboPatchTag::kXNorm), 1, -1, -1});
                }
                DirectTpcTensor t_kvn[3] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr("l20.attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                };
                const int tt_kvn[3] = {-1, 2, -1};
                sob.add_tpc(pl, k_.rmsnorm, t_kvn, s_eps, UT, false, -2, 0, 24, tt_kvn);
            }
            const bool need_kv_commit = !linear_win || (qm_win != 0u);
            DirectTpcTensor t_kvrp[4] = {
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            sob.add_tpc(pl, k_.rope_64, t_kvrp, s_rp1, UT, !need_kv_commit);
            if (linear_win) {
                if (qm_win != 0u) {
                    DirectTpcTensor t_qd[3] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_qd[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, UT, true, -2, 0, 24);
                }
            } else if (kv_.compact_win) {
                DirectTpcTensor t_qd[5] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t2(kv_.win_addr(20, 0), DType::U8, kHeadDim, kWinCap),
                    t2(kv_.win_sc_addr(20, 0), DType::U8, 16u, kWinCap),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                const int tt_qd[5] = {-1, 3, 5, -1, -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_qd, s_qd, uint32_t(kWinSize), true, -2, 0, 24, tt_qd);
            } else {
                DirectTpcTensor t_qd[3] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t2(kv_.win_addr(20, 0), DType::BF16, kHeadDim, kWinCap),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                const int tt_qd[3] = {-1, 3, -1};
                sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, uint32_t(kWinSize), true, -2, 0, 24, tt_qd);
            }
            pl.prepare();
        }
        if (is256) {
            pf.win_commit_hi = std::make_unique<DirectPlan>(rt_);
            if (kv_.compact_win) {
                DirectTpcTensor t_qd2[5] = {
                    t2(sc_.kv_cur + uint64_t(kWinSize) * kHeadDim * 2ull, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t2(kv_.win_addr(0, 0), DType::U8, kHeadDim, kWinCap),
                    t2(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap),
                    t1(sc_.pos_buf + uint64_t(kWinSize) * 4ull, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf + uint64_t(kWinSize) * 4ull),
                };
                const uint32_t s_qd2[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                const int tt_qd2[5] = {-1, 0, 1, -1, -1};
                pf.win_commit_hi->add_tpc_grid(k_.kv_commit_f4, t_qd2, s_qd2, {uint32_t(kWinSize), 1, 1, 1, 1},
                                               0, 24, -1, 0, -1, 0xa, tt_qd2);
            } else {
                DirectTpcTensor t_qd2[3] = {
                    t2(sc_.kv_cur + uint64_t(kWinSize) * kHeadDim * 2ull, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
                    t1(sc_.pos_buf + uint64_t(kWinSize) * 4ull, DType::I32, 1),
                };
                const uint32_t s_qd2[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                const int tt_qd2[3] = {-1, 0, -1};
                pf.win_commit_hi->add_tpc_grid(k_.kv_commit, t_qd2, s_qd2, {uint32_t(kWinSize), 1, 1, 1, 1},
                                               0, 24, -1, 0, -1, 0xa, tt_qd2);
            }
            pf.win_commit_hi->prepare();
        }

        // 5. comp_r2 (L2, L8, L14; tags: 0=wkv, 1=wgate, 2=ckv_st, 3=csc_st, 4=comp_norm,
        //                                5=idx_wk, 6=idx_knorm, 7=idx_k, 8=cmp_kv)
        pf.comp_r2 = std::make_unique<DirectPlan>(rt_);
        {
            SobTracker sob;
            auto& pl = *pf.comp_r2;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            const uint32_t max_cmp = uint32_t(kv_.max_cmp_r2);
            const int s_cp_mme = sob.next_sob++;
            uint32_t cred_cp = 0;
            if (use_comp_pair_) {
                const MmeTemplate& tm_cp_pair =
                    is2048 ? mme_p_comp_pair_2048_
                           : (is1024 ? mme_p_comp_pair_1024_
                                     : (is_big ? mme_p_comp_pair_512_
                                               : (is256 ? mme_p_comp_pair_256_ : mme_p_comp_pair_128_)));
                cred_cp += sob.add_mme_into(pl, tm_cp_pair, sc_.x_norm, shared_w_->addr("l2.comp.wkv"),
                                            sc_.ckv_f32, -1, 0u, s_cp_mme, {ttag(TboPatchTag::kXNorm), 0, -1, -1});
            } else {
                cred_cp += emit_mme_tiled(sob, pl, tm_comp, sc_.x_norm, shared_w_->addr("l2.comp.wkv"), sc_.ckv_f32,
                                          comp_slices, 512ull * kDim * 2ull, 512ull * kHeadDim * 4ull,
                                          -1, 0u, s_cp_mme, {ttag(TboPatchTag::kXNorm), 0, -1, -1});
                cred_cp += emit_mme_tiled(sob, pl, tm_comp, sc_.x_norm, shared_w_->addr("l2.comp.wgate"), sc_.csc_f32,
                                          comp_slices, 512ull * kDim * 2ull, 512ull * kHeadDim * 4ull,
                                          -1, 0u, s_cp_mme, {ttag(TboPatchTag::kXNorm), 1, -1, -1});
            }
            sob.last_sob = s_cp_mme;
            sob.last_credits = cred_cp;

            DirectTpcTensor t_cp[7] = {
                t2(sc_.ckv_f32, DType::F32, kHeadDim, UT),
                t2(use_comp_pair_ ? (sc_.ckv_f32 + uint64_t(kHeadDim) * 4ull) : sc_.csc_f32, DType::F32, kHeadDim, UT),
                t2(kv_.comp_kv_addr(0, 0), DType::F32, kHeadDim, 2),
                t2(kv_.comp_sc_addr(0, 0), DType::F32, kHeadDim, 2),
                t1(shared_w_->addr("l2.comp.norm"), DType::BF16, kHeadDim),
                t1(sc_.pos_buf, DType::I32, 1),
                t2(sc_.latent, DType::BF16, kHeadDim, r2_lat),
            };
            if (use_comp_pair_) {
                t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
                t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
            }
            const uint32_t s_cp[3] = {f32_bits(kNormEps), 1u, kSlotFoldLegacy};
            const int tt_cp[7] = {-1, -1, 2, 3, 4, -1, -1};
            sob.add_tpc(pl, k_.compressor, t_cp, s_cp, r2_lat, false, -2, 0, 24, tt_cp);

            sob.add_mme(pl, tm_idxwk_r2, sc_.latent, shared_w_->addr("l2.idx.wk"), sc_.ik_new,
                        false, -2, 0, {-1, 5, -1, -1});

            DirectTpcTensor t_ikn[3] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, r2_lat),
                t1(shared_w_->addr("l2.idx.k_norm"), DType::BF16, kIdxDim),
                t2(sc_.ik_new, DType::BF16, kIdxDim, r2_lat),
            };
            const int tt_ikn[3] = {-1, 6, -1};
            sob.add_tpc(pl, k_.rmsnorm, t_ikn, s_eps, r2_lat, false, -2, 0, 24, tt_ikn);

            DirectTpcTensor t_ikrp[4] = {
                t3(sc_.ik_new, DType::BF16, kIdxDim, 1, r2_lat),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            sob.add_tpc(pl, k_.rope_64, t_ikrp, s_rp2, r2_lat);

            if (kv_.compact_idx) {
                DirectTpcTensor t_ikc[5] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, r2_lat),
                    t_idx_data_commit(kv_, 0, 0, 1u),
                    t_idx_sc_commit(kv_, 0, 0, 1u),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt(kv_, 0, sc_.pos_buf),
                };
                const uint32_t s_ikc[4] = {3u, 0u, 1u, kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                const int tt_ikc[5] = {-1, kv_.paged_idx ? -1 : 7, kv_.paged_idx ? -1 : 10, -1, kv_.paged_idx ? 7 : -1};
                const int st_ikc[4] = {-1, -1, -1, kv_.paged_idx ? 1 : -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, r2_lat, false, -2, 0, 24, tt_ikc, st_ikc);
            } else {
                DirectTpcTensor t_ikc[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, r2_lat),
                    t2(kv_.idx_addr(0, 0), DType::BF16, kIdxDim, max_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_ikc[4] = {qm_idx, 0u, 1u, kSlotFoldLegacy};
                const int tt_ikc[3] = {-1, 7, -1};
                sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, r2_lat, false, -2, 0, 24, tt_ikc);
            }

            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, r2_lat),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            sob.add_tpc(pl, k_.rope_64, t_lrp, s_rp2, r2_lat);

            if (kv_.compact_cmp) {
                const uint32_t hbm_cmp = uint32_t(kv_.pf_cmp_cap(0));
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, r2_lat),
                    t2(kv_.cmp_addr(0, 0), DType::U8, 256u, hbm_cmp),
                    t2(kv_.cmp_sc_addr(0, 0), DType::U8, 32u, hbm_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, kv_.host_offload ? hbm_cmp : 0u, 1u, kSlotFoldLegacy};
                const int tt_lc[5] = {-1, 8, 9, -1, -1};
                const int st_lc[4] = {-1, 0, -1, -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc, s_lc, r2_lat, true, -2, 0, 24, tt_lc, st_lc);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, r2_lat),
                    t2(kv_.cmp_addr(0, 0), DType::BF16, kHeadDim, max_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, 1u, kSlotFoldLegacy};
                const int tt_lc[3] = {-1, 8, -1};
                sob.add_tpc(pl, k_.kv_commit, t_lc, s_lc, r2_lat, true, -2, 0, 24, tt_lc);
            }
            pl.prepare();
        }

        // 6. comp_r1 (L20 only; tags: 0=idx_k[3], 1=cmp_kv[3], 2=cmp_sc[3])
        pf.comp_r1 = std::make_unique<DirectPlan>(rt_);
        {
            SobTracker sob;
            auto& pl = *pf.comp_r1;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            const uint32_t max_cmp = uint32_t(kv_.max_cmp_r1);
            if (comp_bf_slices > 1u) {
                const int s_c1 = sob.next_sob++;
                const uint32_t c_c1 = emit_mme_tiled(sob, pl, tm_comp_bf, sc_.x_norm, shared_w_->addr("l20.comp.wkv"), sc_.latent,
                                                     comp_bf_slices, 512ull * kDim * 2ull, 512ull * kHeadDim * 2ull,
                                                     -1, 0u, s_c1, {ttag(TboPatchTag::kXNorm), -1, -1, -1});
                sob.last_sob = s_c1;
                sob.last_credits = c_c1;
            } else {
                sob.add_mme(pl, tm_comp_bf, sc_.x_norm, shared_w_->addr("l20.comp.wkv"), sc_.latent,
                            false, -2, 0, {ttag(TboPatchTag::kXNorm), -1, -1, -1});
            }

            DirectTpcTensor t_cn[3] = {
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
                t1(shared_w_->addr("l20.comp.norm"), DType::BF16, kHeadDim),
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
            };
            sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, UT);

            if (idxwk_r1_slices > 1u) {
                const int s_wk1 = sob.next_sob++;
                const uint32_t c_wk1 = emit_mme_tiled(sob, pl, tm_idxwk_r1, sc_.latent, shared_w_->addr("l20.idx.wk"), sc_.ik_new,
                                                      idxwk_r1_slices, 512ull * kHeadDim * 2ull, 512ull * kIdxDim * 2ull,
                                                      sob.last_sob, sob.last_credits, s_wk1);
                sob.last_sob = s_wk1;
                sob.last_credits = c_wk1;
            } else {
                sob.add_mme(pl, tm_idxwk_r1, sc_.latent, shared_w_->addr("l20.idx.wk"), sc_.ik_new);
            }

            DirectTpcTensor t_ikn[3] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t1(shared_w_->addr("l20.idx.k_norm"), DType::BF16, kIdxDim),
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            };
            sob.add_tpc(pl, k_.rmsnorm, t_ikn, s_eps, UT);

            DirectTpcTensor t_ikrp[4] = {
                t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            sob.add_tpc(pl, k_.rope_64, t_ikrp, s_rp1, UT);

            if (kv_.compact_idx) {
                DirectTpcTensor t_ikc[5] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    t_idx_data_commit(kv_, 3, 0, 1u),
                    t_idx_sc_commit(kv_, 3, 0, 1u),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                const uint32_t s_ikc[4] = {3u, 0u, 0u, kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                const int tt_ikc[5] = {-1, kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 3, -1, -1};
                const int st_ikc[4] = {-1, -1, -1, kv_.paged_idx ? 1 : -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, UT, false, -2, 0, 24, tt_ikc, st_ikc);
            } else {
                DirectTpcTensor t_ikc[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    t2(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, max_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_ikc[4] = {qm_idx, 0u, 0u, kSlotFoldLegacy};
                const int tt_ikc[3] = {-1, 0, -1};
                sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, UT, false, -2, 0, 24, tt_ikc);
            }

            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            sob.add_tpc(pl, k_.rope_64, t_lrp, s_rp1, UT);

            if (kv_.compact_cmp) {
                const uint32_t hbm_cmp = uint32_t(kv_.pf_cmp_cap(3));
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t2(kv_.cmp_addr(3, 0), DType::U8, 256u, hbm_cmp),
                    t2(kv_.cmp_sc_addr(3, 0), DType::U8, 32u, hbm_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, kv_.host_offload ? hbm_cmp : 0u, 0u, kSlotFoldLegacy};
                const int tt_lc[5] = {-1, 1, 2, -1, -1};
                const int st_lc[4] = {-1, 0, -1, -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc, s_lc, UT, true, -2, 0, 24, tt_lc, st_lc);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t2(kv_.cmp_addr(3, 0), DType::BF16, kHeadDim, max_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, 0u, kSlotFoldLegacy};
                const int tt_lc[3] = {-1, 1, -1};
                sob.add_tpc(pl, k_.kv_commit, t_lc, s_lc, UT, true, -2, 0, 24, tt_lc);
            }
            pl.prepare();
        }
        log_pf_cp("4-6_qkv_comp");

        // 7. idx_score_r2 & idx_score_r1 (tags: 0=idx_qb, 1=idx_wproj, 2=idx_k, [3=f8_idxqb_scale]; srf tag 0=cand_mode)
        auto build_idx_score = [&](int ratio, bool wqb_hilo_v) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            SobTracker sob;
            const uint32_t max_cmp = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const uint32_t hm_i = wqb_hilo_v ? 2u : 1u;

            const int sob_iq = sob.next_sob++;
            uint32_t cred_iq = 0;
            if (use_fp8_idxqb_) {
                const F8TiledPick iq_pick = pick_f8_tiled(f8_idxqb_, hm_i * UT);
                cred_iq += emit_mme_tiled(sob, pl, *iq_pick.tmpl, sc_.act_f8, bf16_idxqb_addr_[2], sc_.iq,
                                          iq_pick.slices,
                                          uint64_t(iq_pick.slice_rows) * kQLora,
                                          uint64_t(iq_pick.slice_rows) * kIdxHeads * kIdxDim * 2ull,
                                          -1, 0u, sob_iq, {-1, 0, -1, -1});
            } else {
                cred_iq += emit_mme_tiled(sob, pl, tm_idxqb, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                          big_m_slices, 512ull * kQLora * 2ull, 512ull * kIdxHeads * kIdxDim * 2ull,
                                          -1, 0, sob_iq, {-1, 0, -1, -1});
            }
            DirectTpcTensor t_iwp[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(shared_w_->addr("l2.idx.wproj"), DType::BF16, kDim, kIdxHeads),
                t2(sc_.iw, DType::F32, kIdxHeads, UT),
            };
            const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
            const int tt_iwp[3] = {ttag(TboPatchTag::kXNorm), 1, -1};
            cred_iq += sob.add_tpc_into(pl, k_.bf16_gemm4, t_iwp, s_iwp, uint32_t(kIdxHeads) * tb4,
                                        -1, 0, sob_iq, 24, tt_iwp);
            sob.last_sob = sob_iq;
            sob.last_credits = cred_iq;

            if (use_fp8_idxqb_) {
                DirectTpcTensor t_iqrp[6] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_i * UT),
                    t2(f8_idxqb_scale_addr_[2], DType::F32, kIdxDim, kIdxHeads),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    rope_tensor(cos_cmp, rope_, 0x3f800000u),
                    rope_tensor(sin_cmp, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqrp[4] = {0u, 1u, 0u, wqb_hilo_v ? 1u : 0u};
                const int tt_iqrp[6] = {-1, 3, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UT, false, -2, 0, 24, tt_iqrp);
            } else {
                DirectTpcTensor t_iqrp[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    rope_tensor(cos_cmp, rope_, 0x3f800000u),
                    rope_tensor(sin_cmp, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                sob.add_tpc(pl, k_.rope_64, t_iqrp, s_rp1, uint32_t(kIdxHeads) * UT);
            }

            if (qm_idx != 0) {
                DirectTpcTensor t_iqq[3] = {
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UT);
            }

            const uint32_t s_isc[3] = {uint32_t(ratio), 1u, 0u};
            const int st_isc[3] = {-1, -1, 0};
            const uint32_t s_isc_v2[4] = {uint32_t(ratio), 1u, 0u,
                                          kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            const int st_isc_v2[4] = {-1, -1, 0, kv_.paged_idx ? 1 : -1};
            if (kv_.compact_idx) {
                const int s_src = (ratio == 2) ? 0 : 3;
                DirectTpcTensor t_isc[9] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t_idx_data_quad(kv_, s_src, 0, 1u),
                    t_idx_sc_quad(kv_, s_src, 0, 1u),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                    t_idx_pt(kv_, s_src, sc_.pos_buf),
                };
                const int tt_isc[9] = {-1, kv_.paged_idx ? -1 : 2, kv_.paged_idx ? -1 : 4,
                                       -1, -1, -1, -1, -1, kv_.paged_idx ? 2 : -1};
                sob.add_tpc(pl, k_.indexer_score_f4, t_isc, s_isc_v2, 24u * UT, false, -2, 0, 24, tt_isc, st_isc_v2);
            } else {
                DirectTpcTensor t_isc[7] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t2(kv_.idx_addr((ratio == 2) ? 0 : 3, 0), DType::BF16, kIdxDim, max_cmp),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                };
                const int tt_isc[7] = {-1, 2, -1, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_score, t_isc, s_isc, 24u * UT, false, -2, 0, 24, tt_isc, st_isc);
            }

            DirectTpcTensor t_p1[8] = {
                t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                t1(sc_.pos_buf, DType::I32, 1),
                t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                t2(sc_.cand_cnt, DType::I32, 64u, UT),
                t2(sc_.cand_bmax, DType::F32, bmax_stride, UT),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
            };
            const uint32_t s_p1_0[6] = {uint32_t(ratio), 1u, 0u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {uint32_t(ratio), 1u, 0u, uint32_t(kIdxTopK), 2048u, 1u};
            const int st_p1[6] = {-1, -1, 0, -1, -1, -1};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UT, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UT, false, -2, 0, 24, {}, st_p1);

            DirectTpcTensor t_p2[10] = {
                t1(sc_.pos_buf, DType::I32, 1),
                t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                t2(sc_.cand_cnt, DType::I32, 64u, UT),
                t2(sc_.cand_bmax, DType::F32, bmax_stride, UT),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UT),
                t2(sc_.stream_cand_val, DType::F32, 2048u, UT),
            };
            const int tt_p2[10] = {-1, -1, -1, -1, -1, -1, -1, ttag(TboPatchTag::kCIdxs), -1, -1};
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, UT, false, -2, 0, 24,
                        tbo_tag ? std::span<const int>(tt_p2, 10) : std::span<const int>{}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, UT, true, -2, 0, 24,
                        tbo_tag ? std::span<const int>(tt_p2, 10) : std::span<const int>{}, st_p1);
            pl.prepare();
            return plp;
        };
        const uint32_t idx_sub_T = is2048 ? 1024u : UT;
        const int n_idx_halves = is2048 ? 2 : 1;
        const bool have_idx_4k =
            (use_pf_idx_fp8_ &&
             ((is_big && mme_p_idx_dot_f8_152_t32_4096_.signal_count > 0) ||
              (is256 && mme_p_idx_dot_f8_152_t16_4096_.signal_count > 0) ||
              (!is_big && !is256 && mme_p_idx_dot_f8_152_t8_4096_.signal_count > 0))) ||
            (!use_pf_idx_fp8_ && is_big &&
             ((use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_4096_.signal_count > 0) ||
              mme_p_idx_dot_t32_4096_.signal_count > 0 ||
              mme_p_idx_dot_t16_4096_.signal_count > 0)) ||
            (!use_pf_idx_fp8_ && (is256 || is128) &&
             ((use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_4096_.signal_count > 0) ||
              mme_p_idx_dot_t16_4096_.signal_count > 0));
        const bool have_idx_8k =
            (use_pf_idx_fp8_ &&
             ((is_big && mme_p_idx_dot_f8_152_t32_8192_.signal_count > 0) ||
              (is256 && mme_p_idx_dot_f8_152_t16_8192_.signal_count > 0))) ||
            (!use_pf_idx_fp8_ && is_big && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_8192_.signal_count > 0) ||
            (!use_pf_idx_fp8_ && is_big && idx_sub_T <= 512u && mme_p_idx_dot_t16_8192_.signal_count > 0) ||
            (!use_pf_idx_fp8_ && (is256 || is128) && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_8192_.signal_count > 0) ||
            (!use_pf_idx_fp8_ && (is256 || is128) && mme_p_idx_dot_t16_8192_.signal_count > 0);
        const PfIdxPoolPolicyDecision idx_pool_pol = resolve_pf_idx_pool_policy({
            chunk_T,
            pf_macro_T_,
            sp4_only,
            /*use_tiled_mme_idx=*/(!kv_.compact_idx || kv_.index_mirror),
            use_pf_cand_l24_,
            have_idx_4k,
            have_idx_8k,
            use_pf_stream_idx_,
            kv_.max_cmp_r2,
            kv_.max_cmp_r1,
            isc_stride});
        const bool need_tpc_idx = idx_pool_pol.need_tpc_idx;
        for (int k = 0; k < 2; ++k) {
            pf.idx_score_r2_var[k].reset();
            pf.idx_score_r1_var[k].reset();
        }
        if (need_tpc_idx) {
            pf.idx_score_r2 = build_idx_score(2, pf_wqb_hilo);
            pf.idx_score_r1 = build_idx_score(1, pf_wqb_hilo);
            if (per_layer_dense_active && use_fp8_idxqb_ && ((dense_hilo_var_bits_ & kDenseHiloBitWqb) != 0)) {
                const int alt_k = pf_wqb_hilo ? 0 : 1;
                pf.idx_score_r2_var[alt_k] = build_idx_score(2, alt_k != 0);
                pf.idx_score_r1_var[alt_k] = build_idx_score(1, alt_k != 0);
            }
        }

        // 7b. Direct MME Indexer plans for chunked Prefill (T=128, 256, or 512!)
        // idx_prep / idx_prep_nomme: idx_qb + iw + rope_idx + kv_commit(iq); tags: 0=idx_qb, 1=idx_wproj, [2=f8_idxqb_scale]
        auto build_idx_prep = [&](bool skip_idx_qb, bool wqb_hilo_v) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            SobTracker sob;
            const uint32_t hm_i = wqb_hilo_v ? 2u : 1u;
            const int sob_iq = sob.next_sob++;
            uint32_t cred_iq = 0;
            if (!skip_idx_qb) {
                if (use_fp8_idxqb_) {
                    const F8TiledPick iq_pick = pick_f8_tiled(f8_idxqb_, hm_i * UT);
                    cred_iq += emit_mme_tiled(sob, pl, *iq_pick.tmpl, sc_.act_f8, bf16_idxqb_addr_[2], sc_.iq,
                                              iq_pick.slices,
                                              uint64_t(iq_pick.slice_rows) * kQLora,
                                              uint64_t(iq_pick.slice_rows) * kIdxHeads * kIdxDim * 2ull,
                                              -1, 0u, sob_iq, {-1, 0, -1, -1});
                } else {
                    cred_iq += emit_mme_tiled(sob, pl, tm_idxqb, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                              big_m_slices, 512ull * kQLora * 2ull, 512ull * kIdxHeads * kIdxDim * 2ull,
                                              -1, 0, sob_iq, {-1, 0, -1, -1});
                }
            }
            DirectTpcTensor t_iwp[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(shared_w_->addr("l2.idx.wproj"), DType::BF16, kDim, kIdxHeads),
                t2(sc_.iw, DType::F32, kIdxHeads, UT),
            };
            const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
            const int tt_iwp[3] = {ttag(TboPatchTag::kXNorm), 1, -1};
            cred_iq += sob.add_tpc_into(pl, k_.bf16_gemm4, t_iwp, s_iwp, uint32_t(kIdxHeads) * tb4,
                                        -1, 0, sob_iq, 24, tt_iwp);
            sob.last_sob = sob_iq;
            sob.last_credits = cred_iq;

            if (use_fp8_idxqb_) {
                DirectTpcTensor t_iqrp[6] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_i * UT),
                    t2(f8_idxqb_scale_addr_[2], DType::F32, kIdxDim, kIdxHeads),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    rope_tensor(cos_cmp, rope_, 0x3f800000u),
                    rope_tensor(sin_cmp, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqrp[4] = {0u, 1u, 0u, wqb_hilo_v ? 1u : 0u};
                const int tt_iqrp[6] = {-1, 2, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UT,
                            /*is_final=*/(qm_idx == 0 && !use_pf_idx_fp8_), -2, 0, 24, tt_iqrp);
            } else {
                DirectTpcTensor t_iqrp[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    rope_tensor(cos_cmp, rope_, 0x3f800000u),
                    rope_tensor(sin_cmp, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                sob.add_tpc(pl, k_.rope_64, t_iqrp, s_rp1, uint32_t(kIdxHeads) * UT,
                            /*is_final=*/(qm_idx == 0 && !use_pf_idx_fp8_));
            }
            if (qm_idx != 0) {
                DirectTpcTensor t_iqq[3] = {
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UT,
                            /*is_final=*/!use_pf_idx_fp8_);
            }
            if (use_pf_idx_fp8_) {
                const auto iq_out = dsv41_iq_to_f8_out_dims(uint32_t(kIdxDim), uint32_t(kIdxHeads));
                validate_iq_to_f8_out_shape(iq_out.dim0, iq_out.dim1, uint32_t(kIdxDim), uint32_t(kIdxHeads));
                DirectTpcTensor t_q8[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t3(sc_.iq_f8, DType::U8, iq_out.dim0, iq_out.dim1, UT),
                    t2(sc_.iw_eff, DType::F32, kIdxHeads, UT),
                };
                sob.add_tpc(pl, k_.iq_to_f8, t_q8, {}, UT, /*is_final=*/true);
            }
            pl.prepare();
            return plp;
        };
        pf.idx_prep = build_idx_prep(false, pf_wqb_hilo);
        pf.idx_prep_nomme = build_idx_prep(true, pf_wqb_hilo);
        for (int k = 0; k < 2; ++k) {
            pf.idx_prep_var[k].reset();
            pf.idx_prep_nomme_var[k].reset();
        }
        if (per_layer_dense_active && use_fp8_idxqb_ && ((dense_hilo_var_bits_ & kDenseHiloBitWqb) != 0)) {
            for (int k = 0; k < 2; ++k) {
                pf.idx_prep_var[k] = build_idx_prep(false, k != 0);
                pf.idx_prep_nomme_var[k] = build_idx_prep(true, k != 0);
            }
        }
        // idx_mme_tile builder: 16 or 32 waves x TW tokens double-buffered in 2-32 MiB SRAM via 3-SOB Parity FIFO!
        // For is2048, splits UT=2048 into 2 halves of 1024 tokens (reusing idx_scores[0..1023] & staying <= 880 monitors!).
        // Tags: addr 0=ik_tile_addr, srf 0=k_base, srf 1=ratio
        auto build_pf_idx_mme = [&](const MmeTemplate& tmpl, uint32_t tile_n, bool split_2x = false,
                                    int half_idx = 0, bool bf16_out = false, uint32_t tw_override = 0u,
                                    bool f8_mode = false, bool half_patchable = false) -> std::shared_ptr<DirectPlan> {
            auto plp = std::make_shared<DirectPlan>(rt_);
            auto& pl = *plp;
            SobTracker sob;
            const uint32_t TW = (tw_override > 0u) ? tw_override : idx_tw;
            const uint32_t NW = idx_sub_T / TW;  // 16..64 waves
            const uint32_t half_off = uint32_t(half_idx) * idx_sub_T;
            const uint64_t iq_elem_b = f8_mode ? 1ull : 2ull;
            const uint64_t iq_base = (f8_mode ? sc_.iq_f8 : sc_.iq) + uint64_t(half_off) * kIdxHeads * kIdxDim * iq_elem_b;
            const uint64_t iw_base = (f8_mode ? sc_.iw_eff : sc_.iw) + uint64_t(half_off) * kIdxHeads * 4ull;
            const uint64_t pos_base = sc_.pos_buf + uint64_t(half_off) * 4ull;
            const uint64_t ccnt_base = sc_.cand_cnt + uint64_t(half_off) * 64ull * 4ull;
            const uint64_t elem_b = f8_mode ? 1ull : (bf16_out ? 2ull : 4ull);
            const uint64_t wave_out_bytes = uint64_t(TW) * kIdxHeads * tile_n * elem_b;
            const uint64_t s_d0 = align256(rt_.sram_base());
            const uint64_t s_d1 = align256(s_d0 + wave_out_bytes);
            const uint64_t s_d[2] = {s_d0, s_d1};
            const uint64_t iq_wave_bytes = uint64_t(TW) * kIdxHeads * kIdxDim * iq_elem_b;
            const int sob_m[2] = {0, 1};
            const int sob_r[2] = {2, 3};
            uint32_t acc_m[2] = {0u, 0u};
            uint32_t acc_r[2] = {0u, 0u};
            const uint32_t cm = tmpl.signal_count * (split_2x ? 2u : 1u);
            const uint64_t idx_mme_def = f8_mode
                                             ? sc_.ik_f8
                                             : (kv_.index_mirror ? kv_.idx_mirror(3)
                                                                 : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr()
                                                                                  : kv_.idx_addr(3, 0)));
            const DType dot_dt = f8_mode ? DType::U8 : (bf16_out ? DType::BF16 : DType::F32);
            const uint64_t red_kern = f8_mode ? k_.indexer_mme_reduce_f8_152_sqz
                                              : (bf16_out ? k_.indexer_mme_reduce_bf16 : k_.indexer_mme_reduce);
            const uint32_t red_grid = f8_mode ? (((tile_n == 8192u || tile_n == 4096u) ? 3u : (tile_n >> 7)) * TW)
                                              : (bf16_out ? (((tile_n == 8192u || tile_n == 4096u) ? 3u : (tile_n >> 7)) * TW)
                                                          : ((tile_n >> 6) * TW));
            auto emit_idx_mme_wave = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const std::array<int, 4> mtags = {half_patchable ? 1 : -1, 0, -1, -1};
                pl.add_mme(tmpl, iq_base + uint64_t(w) * iq_wave_bytes, idx_mme_def, s_d[b], 0,
                           (w < 2u) ? -1 : sob_r[b], (w < 2u) ? 0u : acc_r[b], sob_m[b], mtags, f_buf);
                if (split_2x) {
                    pl.add_mme(tmpl, iq_base + uint64_t(w) * iq_wave_bytes + iq_wave_bytes / 2ull, idx_mme_def,
                               s_d[b] + wave_out_bytes / 2ull, 0, -1, 0u, sob_m[b], mtags, f_buf);
                }
                acc_m[b] += cm;
            };
            auto emit_idx_tpc_wave = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t sr[5] = {w * TW, 0u, 1u, 1u /*is_prefill=1*/, 0u};
                const int st[5] = {-1, 0, 1, -1, -1};
                const int sig = (w + 2u < NW) ? sob_r[b] : -1;
                uint32_t cr = 0u;
                if (f8_mode) {
                    // W7.5-PF: FP8_152 (E5M2, bias_a/b=11, bias_out=15, HW relu=true) + 24-chunk Dual-SQZ filter.
                    DirectTpcTensor tr[8] = {
                        t3(s_d[b], dot_dt, tile_n, kIdxHeads, TW),
                        t2(iw_base, DType::F32, kIdxHeads, idx_sub_T),
                        t1(pos_base, DType::I32, 1u),
                        t2(ccnt_base, DType::I32, 64u, idx_sub_T),
                        t2(sc_.idx_scores, DType::F32, isc_stride, idx_sub_T),
                        t2(sc_.topk_tmp_val, DType::F32, 12288u, idx_sub_T),
                        t2(sc_.cand_bmax, DType::F32, bmax_stride, idx_sub_T),
                        t1(sc_.ik_kscale, DType::F32, 65536u),
                    };
                    const int tt8[8] = {-1, 2, 3, 4, -1, -1, -1, -1};
                    cr = sob.add_tpc_into(pl, red_kern, tr, sr, red_grid, sob_m[b], acc_m[b], sig, 24,
                                          half_patchable ? std::span<const int>(tt8) : std::span<const int>{}, st, f_buf);
                } else if (bf16_out) {
                    DirectTpcTensor tr[7] = {
                        t3(s_d[b], dot_dt, tile_n, kIdxHeads, TW),
                        t2(iw_base, DType::F32, kIdxHeads, idx_sub_T),
                        t1(pos_base, DType::I32, 1u),
                        t2(ccnt_base, DType::I32, 64u, idx_sub_T),
                        t2(sc_.idx_scores, DType::F32, isc_stride, idx_sub_T),
                        t2(sc_.topk_tmp_val, DType::F32, 12288u, idx_sub_T),
                        t2(sc_.cand_bmax, DType::F32, bmax_stride, idx_sub_T),
                    };
                    const int tt7[7] = {-1, 2, 3, 4, -1, -1, -1};
                    cr = sob.add_tpc_into(pl, red_kern, tr, sr, red_grid, sob_m[b], acc_m[b], sig, 24,
                                          half_patchable ? std::span<const int>(tt7) : std::span<const int>{}, st, f_buf);
                } else {
                    DirectTpcTensor tr[5] = {
                        t3(s_d[b], dot_dt, tile_n, kIdxHeads, TW),
                        t2(iw_base, DType::F32, kIdxHeads, idx_sub_T),
                        t1(pos_base, DType::I32, 1u),
                        t2(ccnt_base, DType::I32, 64u, idx_sub_T),
                        t2(sc_.idx_scores, DType::F32, isc_stride, idx_sub_T),
                    };
                    const int tt5[5] = {-1, 2, 3, 4, -1};
                    cr = sob.add_tpc_into(pl, red_kern, tr, sr, red_grid, sob_m[b], acc_m[b], sig, 24,
                                          half_patchable ? std::span<const int>(tt5) : std::span<const int>{}, st, f_buf);
                }
                if (sig >= 0) acc_r[b] += cr;
            };
            // True 4-SOB zero-bubble ping-pong: prime MME(0), then interleave MME(w+1) with TPC(w)!
            emit_idx_mme_wave(0u);
            for (uint32_t w = 0u; w < NW; ++w) {
                if (w + 1u < NW) emit_idx_mme_wave(w + 1u);
                emit_idx_tpc_wave(w);
            }
            pl.prepare();
            return plp;
        };
        // Reclaim code_pool when 8192-key tiles exist (Lane A25 SSOT: idx_pool_pol):
        // - sp4_only big buckets (pf2048_/pf1024_): drop unused idx_mme_1024/2048
        // - all 8K-capable buckets (pf256/pf1024/pf2048): keep only needed 4K remainder slots ([0,2] for pf2048, [0] otherwise)
        //   and 2 8K ping-pong slots per active half ([0..3] when pf2048_ eligible, [0..1] on 8c pf1024_/pf512_/pf256_).
        const bool trim_idx_pool = idx_pool_pol.trim_idx_pool;
        SharedPfIdxPlans* shared_idx = (idx_sub_T == 1024u) ? &shared_idx1024_
                                                            : ((idx_sub_T == 256u) ? &shared_idx256_ : nullptr);
        const bool reuse_shared_idx = shared_idx && shared_idx->built &&
                                      (shared_idx->isc_stride == isc_stride) &&
                                      (shared_idx->bmax_stride == bmax_stride) &&
                                      (shared_idx->trim_idx_pool == trim_idx_pool);
        if (reuse_shared_idx) {
            pf.idx_half_shared = shared_idx->half_shared;
            pf.idx_mme_4k_bf16 = shared_idx->mme_4k_bf16;
            pf.idx_mme_8k_bf16 = shared_idx->mme_8k_bf16;
            for (int k = 0; k < 2; ++k) pf.idx_mme_1024[k] = shared_idx->mme_1024[k];
            for (int k = 0; k < 2; ++k) pf.idx_mme_2048[k] = shared_idx->mme_2048[k];
            for (int k = 0; k < 4; ++k) pf.idx_mme_4096[k] = shared_idx->mme_4096[k];
            for (int k = 0; k < 8; ++k) pf.idx_mme_8192[k] = shared_idx->mme_8192[k];
            pf.idx_8k_last_hi_ptr = shared_idx->mme_8k_last_hi;
            pf.idx_4k_last_hi_ptr = &shared_idx->mme_4k_last_hi;
        } else {
            if (!use_pf_idx_fp8_ && !trim_idx_pool && tm_idxdot1k.signal_count > 0) {
                for (int hi = 0; hi < n_idx_halves; ++hi)
                    pf.idx_mme_1024[hi] = build_pf_idx_mme(tm_idxdot1k, 1024u, /*split_2x=*/false, hi);
            }
            if (!use_pf_idx_fp8_ && !trim_idx_pool && tm_idxdot2k.signal_count > 0) {
                if (is2048) {
                    pf.idx_mme_2048[0] = build_pf_idx_mme(tm_idxdot2k, 2048u, /*split_2x=*/false, 0);
                    pf.idx_mme_2048[1] = build_pf_idx_mme(tm_idxdot2k, 2048u, /*split_2x=*/false, 1);
                } else {
                    pf.idx_mme_2048[0] = build_pf_idx_mme(tm_idxdot2k, 2048u);
                    if (!sp4_only && !have_idx_8k) pf.idx_mme_2048[1] = build_pf_idx_mme(tm_idxdot2k, 2048u);
                }
            }
            // Phase 1B.3a + Lane A25: Share idx_mme_8192 & idx_mme_4096 across BOTH halves of pf2048_
            // when pf2048_ is eligible (pf_macro_T_ >= 2048 || is2048); on 8c default (pf_macro_T_ == 1024,
            // no pf2048_), keep single-half 2-slot ping-pong (reclaims ~2.5 MiB code_pool, 0-ULP identical).
            const bool share_idx_halves = idx_pool_pol.share_idx_halves;
            pf.idx_half_shared = share_idx_halves;
            const int n8k_slots = idx_pool_pol.n8k_slots;
            auto want_4k_slot = [&](int ti) -> bool {
                if (!have_idx_8k) return true;
                if (share_idx_halves) return ti == 0;
                return is2048 ? (ti == 0 || ti == 2) : (ti == 0);
            };
            auto want_8k_slot = [&](int ti) -> bool {
                return ti < n8k_slots;
            };
            if (use_pf_idx_fp8_) {
                if (is_big) {
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_f8_152_t32_4096_, 4096u, /*split_2x=*/false,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, /*bf16_out=*/true, 32u, /*f8_mode=*/true, share_idx_halves);
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_f8_152_t32_8192_, 8192u, /*split_2x=*/false,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, /*bf16_out=*/true, 32u, /*f8_mode=*/true, share_idx_halves);
                } else if (is256) {
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_f8_152_t16_4096_, 4096u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/true, 16u, /*f8_mode=*/true);
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_f8_152_t16_8192_, 8192u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/true, 16u, /*f8_mode=*/true);
                } else {
                    for (int ti = 0; ti < 4; ++ti)
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_f8_152_t8_4096_, 4096u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/true, 8u, /*f8_mode=*/true);
                }
            } else {
                if (is_big && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_4096_.signal_count > 0) {
                    pf.idx_mme_4k_bf16 = true;
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_bf16_t16_4096_, 4096u, /*split_2x=*/true,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, /*bf16_out=*/true, 32u, false, share_idx_halves);
                } else if (is_big && mme_p_idx_dot_t32_4096_.signal_count > 0) {
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_t32_4096_, 4096u, /*split_2x=*/false,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, false, 0u, false, share_idx_halves);
                } else if (is_big && mme_p_idx_dot_t16_4096_.signal_count > 0) {
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_t16_4096_, 4096u, /*split_2x=*/true,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, false, 0u, false, share_idx_halves);
                } else if ((is256 || is128) && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_4096_.signal_count > 0) {
                    pf.idx_mme_4k_bf16 = true;
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_bf16_t16_4096_, 4096u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/true, 16u);
                } else if ((is256 || is128) && mme_p_idx_dot_t16_4096_.signal_count > 0) {
                    for (int ti = 0; ti < 4; ++ti) if (want_4k_slot(ti))
                        pf.idx_mme_4096[ti] = build_pf_idx_mme(mme_p_idx_dot_t16_4096_, 4096u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/false, 16u);
                }
                // 8192-key double-buffered SRAM tiles (2x fewer tiles + 2x smaller BF16 SRAM traffic when BF16-out enabled!)
                if (is_big && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_8192_.signal_count > 0) {
                    pf.idx_mme_8k_bf16 = true;
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_bf16_t16_8192_, 8192u, /*split_2x=*/true,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, /*bf16_out=*/true, 32u, false, share_idx_halves);
                } else if (is_big && idx_sub_T <= 512u && mme_p_idx_dot_t16_8192_.signal_count > 0) {
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_t16_8192_, 8192u, /*split_2x=*/false,
                                                               (is2048 && !share_idx_halves) ? (ti >> 1) : 0, /*bf16_out=*/false, 16u, false, share_idx_halves);
                } else if ((is256 || is128) && use_pf_idx_bf16_out_ && mme_p_idx_dot_bf16_t16_8192_.signal_count > 0) {
                    pf.idx_mme_8k_bf16 = true;
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_bf16_t16_8192_, 8192u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/true, 16u);
                } else if ((is256 || is128) && mme_p_idx_dot_t16_8192_.signal_count > 0) {
                    for (int ti = 0; ti < n8k_slots; ++ti) if (want_8k_slot(ti))
                        pf.idx_mme_8192[ti] = build_pf_idx_mme(mme_p_idx_dot_t16_8192_, 8192u, /*split_2x=*/false,
                                                               0, /*bf16_out=*/false, 16u);
                }
            }
            if (shared_idx) {
                shared_idx->built = true;
                shared_idx->half_shared = pf.idx_half_shared;
                shared_idx->mme_4k_bf16 = pf.idx_mme_4k_bf16;
                shared_idx->mme_8k_bf16 = pf.idx_mme_8k_bf16;
                shared_idx->trim_idx_pool = trim_idx_pool;
                shared_idx->isc_stride = isc_stride;
                shared_idx->bmax_stride = bmax_stride;
                for (int k = 0; k < 2; ++k) shared_idx->mme_1024[k] = pf.idx_mme_1024[k];
                for (int k = 0; k < 2; ++k) shared_idx->mme_2048[k] = pf.idx_mme_2048[k];
                for (int k = 0; k < 4; ++k) shared_idx->mme_4096[k] = pf.idx_mme_4096[k];
                for (int k = 0; k < 8; ++k) shared_idx->mme_8192[k] = pf.idx_mme_8192[k];
                pf.idx_8k_last_hi_ptr = shared_idx->mme_8k_last_hi;
                pf.idx_4k_last_hi_ptr = &shared_idx->mme_4k_last_hi;
            } else {
                pf.idx_8k_last_hi_ptr = pf.idx_8k_last_hi;
                pf.idx_4k_last_hi_ptr = &pf.idx_4k_last_hi;
            }
        }

        // idx_topk: 1-token-per-workitem 3-phase direct emit / VPU radix / 24-chunk SQZ merge (G2M_PF_TOPK_1T=1),
        // or fallback 24-slice topk_p1(0,1) + topk_p2(0,1); srf tag 0=ratio, srf tag 1=cand_mode
        // Lane B18 (G2-BUG-79): When tbo_tag==true, build dedicated idx_topk with TboPatchTag::kCIdxs on sc_.c_idxs
        // so MB0 and MB1 never clobber each other's Top-512 indices across L2->L3..7, L8->L9..13, L14->L15..19!
        for (int hi = 0; hi < n_idx_halves; ++hi) {
            if (!tbo_tag && reuse_shared_idx && shared_idx->topk[hi]) {
                pf.idx_topk[hi] = shared_idx->topk[hi];
                continue;
            }
            const uint32_t half_off = uint32_t(hi) * idx_sub_T;
            pf.idx_topk[hi] = std::make_shared<DirectPlan>(rt_);
            auto& pl = *pf.idx_topk[hi];
            SobTracker sob;
            const uint32_t s_p1_0[6] = {1u, 1u, 0u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {1u, 1u, 0u, uint32_t(kIdxTopK), 2048u, 1u};
            const uint32_t s_p1_2[6] = {1u, 1u, 0u, uint32_t(kIdxTopK), 2048u, 2u};
            const int st_p1[6] = {0, -1, 1, -1, -1, -1};
            const int tt_ci10[10] = {-1, -1, -1, -1, -1, -1, -1, ttag(TboPatchTag::kCIdxs), -1, -1};
            const std::span<const int> tt_ci_sp = tbo_tag ? std::span<const int>(tt_ci10, 10) : std::span<const int>{};
            if (use_pf_topk_1t_ && isc_stride <= 65536u && idx_sub_T >= 64u) {
                DirectTpcTensor t_pf[10] = {
                    t2(sc_.idx_scores, DType::F32, isc_stride, idx_sub_T),
                    t1(sc_.pos_buf + uint64_t(half_off) * 4ull, DType::I32, 1),
                    t2(sc_.cand_blocks + uint64_t(half_off) * 2048ull * 4ull, DType::I32, 2048u, idx_sub_T),
                    t2(sc_.cand_cnt + uint64_t(half_off) * 64ull * 4ull, DType::I32, 64u, idx_sub_T),
                    t2(sc_.cand_bmax, DType::F32, bmax_stride, idx_sub_T),
                    t2(sc_.topk_tmp_val, DType::F32, 12288u, idx_sub_T),
                    t2(sc_.topk_tmp_cnt, DType::I32, 64u, idx_sub_T),
                    t2(sc_.c_idxs + uint64_t(half_off) * kIdxTopK * 4ull, DType::I32, kIdxTopK, idx_sub_T),
                    t2(sc_.stream_topk_val + uint64_t(half_off) * kIdxTopK * 4ull, DType::F32, kIdxTopK, idx_sub_T),
                    t2(sc_.stream_cand_val + uint64_t(half_off) * 2048ull * 4ull, DType::F32, 2048u, idx_sub_T),
                };
                sob.add_tpc(pl, k_.indexer_topk_pf0, t_pf, s_p1_0, idx_sub_T, false, -2, 0, 24, tt_ci_sp, st_p1);
                sob.add_tpc(pl, k_.indexer_topk_pf1, t_pf, s_p1_1, idx_sub_T, false, -2, 0, 24, tt_ci_sp, st_p1);
                sob.add_tpc(pl, k_.indexer_topk_pf2, t_pf, s_p1_2, idx_sub_T, true, -2, 0, 24, tt_ci_sp, st_p1);
            } else {
                DirectTpcTensor t_p1[8] = {
                    t2(sc_.idx_scores, DType::F32, isc_stride, idx_sub_T),
                    t1(sc_.pos_buf + uint64_t(half_off) * 4ull, DType::I32, 1),
                    t2(sc_.cand_blocks + uint64_t(half_off) * 2048ull * 4ull, DType::I32, 2048u, idx_sub_T),
                    t2(sc_.cand_cnt + uint64_t(half_off) * 64ull * 4ull, DType::I32, 64u, idx_sub_T),
                    t2(sc_.cand_bmax, DType::F32, bmax_stride, idx_sub_T),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, idx_sub_T),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, idx_sub_T),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, idx_sub_T),
                };
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * idx_sub_T, false, -2, 0, 24, {}, st_p1);
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * idx_sub_T, false, -2, 0, 24, {}, st_p1);
                DirectTpcTensor t_p2[10] = {
                    t1(sc_.pos_buf + uint64_t(half_off) * 4ull, DType::I32, 1),
                    t2(sc_.cand_blocks + uint64_t(half_off) * 2048ull * 4ull, DType::I32, 2048u, idx_sub_T),
                    t2(sc_.cand_cnt + uint64_t(half_off) * 64ull * 4ull, DType::I32, 64u, idx_sub_T),
                    t2(sc_.cand_bmax, DType::F32, bmax_stride, idx_sub_T),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, idx_sub_T),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, idx_sub_T),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, idx_sub_T),
                    t2(sc_.c_idxs + uint64_t(half_off) * kIdxTopK * 4ull, DType::I32, kIdxTopK, idx_sub_T),
                    t2(sc_.stream_topk_val + uint64_t(half_off) * kIdxTopK * 4ull, DType::F32, kIdxTopK, idx_sub_T),
                    t2(sc_.stream_cand_val + uint64_t(half_off) * 2048ull * 4ull, DType::F32, 2048u, idx_sub_T),
                };
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, idx_sub_T, false, -2, 0, 24, tt_ci_sp, st_p1);
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, idx_sub_T, true, -2, 0, 24, tt_ci_sp, st_p1);
            }
            pl.prepare();
            if (!tbo_tag && shared_idx && shared_idx->built && (shared_idx->isc_stride == isc_stride) &&
                (shared_idx->bmax_stride == bmax_stride) && (shared_idx->trim_idx_pool == trim_idx_pool)) {
                shared_idx->topk[hi] = pf.idx_topk[hi];
            }
        }

        // 8. dfly_save (L28/32/36 on last chunk; srf tag 0 = (kv_slot << 2) | m_idx; skipped on sp4_only)
        if (!sp4_only) {
            pf.dfly_save = std::make_unique<DirectPlan>(rt_);
            const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
            DirectTpcTensor t_sv[5] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
                t3(sc_.c_idxs, DType::I32, kIdxTopK, UT, 1),
                t3(sc_.dfly_c_idxs, DType::I32, kIdxTopK, max_sl, 3),
                t1(sc_.committed_buf, DType::I32, 1),
            };
            const uint32_t s_sv[3] = {3u, UT - 1u, 0u};
            const int st_sv[3] = {-1, -1, 0};
            pf.dfly_save->add_tpc_grid(k_.dfly_save_state, t_sv, s_sv, {8u, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                       0xa, {}, 0, st_sv);
            pf.dfly_save->prepare();
        }
        log_pf_cp("7-8_idx_dfly");

        // Precompute union-attn eligibility so fused InvRoPE->FP8 (Wave 4C) can eliminate sc_.o_grp whenever union-attn is off!
        uint32_t u_Q = uint32_t(pf_union_q_);
        if (UT / u_Q > 64u) u_Q = 32u;
        if (UT / u_Q > 64u) u_Q = 64u;
        const uint32_t u_B = UT / u_Q;
        const uint32_t u_nsg = u_Q >> 4;
        const uint32_t mon_avail = (rt_.monitor_count() > 176u) ? (rt_.monitor_count() - 176u) : 0u;
        const uint32_t mon_tiles = std::min<uint32_t>(24u, mon_avail / 48u);
        const uint32_t q_tile_cap = (u_Q == 16u) ? 10u : ((u_Q == 32u) ? 16u : 22u);
        const uint32_t u_max_tiles = std::min<uint32_t>(q_tile_cap, mon_tiles);
        const bool can_union_attn = use_pf_union_attn_ && is_big && linear_win && kv_.compact_cmp &&
                                    (u_max_tiles >= 8u) && (u_B <= 64u) && ((UT / 128u) <= 16u) &&
                                    mme_p_att_qk_1024_512_.signal_count > 0 && mme_p_att_pv_1024_512_.signal_count > 0 &&
                                    mme_p_att_qk_512_256_.signal_count > 0 && mme_p_att_pv_512_256_.signal_count > 0;
        const bool woa_varies = per_layer_dense_active && ((dense_hilo_var_bits_ & kDenseHiloBitWoa) != 0);
        const bool fuse_pf_o_f8 = use_hbm_fp8_dense_ && !can_union_attn && !woa_varies;
        const uint32_t hm_att = pf_woa_hilo ? 2u : 1u;

        // 9. att_win (L0..L1, N_kv=256, 20.25 MiB SRAM; tags: 0=win_kv (non-linear_win), 1=sink)
        //    For T=512 linear_win: 1 plan covering all 4 slices x 128 tokens (19 SOBs << 64, 8 MME waits << 48)!
        auto build_att_win = [&](int slice_beg, int n_slices) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            SobTracker sob;
            const uint32_t UH = uint32_t(kWinSize);
            const uint32_t n_k = (UH * H_loc) / 512u;
            uint64_t sp = align256(rt_.sram_base());
            const uint64_t s_kv = sp; sp = align256(sp + 256ull * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align256(sp + uint64_t(UH) * H_loc * 256ull * 4ull);
            const uint64_t s_P  = sp; sp = align256(sp + uint64_t(UH) * H_loc * 256ull * 2ull);
            const uint64_t s_O  = sp;

            for (int sl = 0; sl < n_slices; ++sl) {
                const uint32_t h_off = uint32_t(slice_beg + sl) * UH;
                const bool is_last_sl = (sl + 1 == n_slices);
                const uint64_t q_h = sc_.q + uint64_t(h_off) * H_loc * kHeadDim * 2ull;
                const uint64_t ci_h = sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull;
                const uint64_t pos_h = sc_.pos_buf + uint64_t(h_off) * 4ull;
                const uint64_t win_addr = linear_win ? (my_win_base + uint64_t(h_off) * kHeadDim * 2ull) : kv_.win_addr(0, 0);

                const uint32_t s_pk[4] = {3u, 0u, 0u, uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u)};
                const uint32_t s_pk_v2[5] = {3u, 0u, 0u, uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u), kSlotFoldLegacy};
                if (!linear_win && kv_.compact_win) {
                    DirectTpcTensor t_pk[7] = {
                        t3(win_addr, DType::U8, kHeadDim, kWinCap, 1),
                        t3(kv_.win_sc_addr(0, 0), DType::U8, 16u, kWinCap, 1),
                        t3(kv_.cmp_kv_addr[0], DType::U8, 256u, uint32_t(kv_.pf_cmp_cap(0)), 1),
                        t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, uint32_t(kv_.pf_cmp_cap(0)), 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv, DType::BF16, kHeadDim, 256u, 1u),
                    };
                    const int tt_pk[7] = {0, 4, -1, -1, -1, -1, -1};
                    sob.add_tpc(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, 256u, false, -2, 0, 24, tt_pk);
                } else {
                    DirectTpcTensor t_pk[5] = {
                        t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                        t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv, DType::BF16, kHeadDim, 256u, 1u),
                    };
                    const int tt_pk[5] = {linear_win ? -1 : 0, linear_win ? -1 : 0, -1, -1, -1};
                    sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, 256u, false, -2, 0, 24, tt_pk);
                }

                const int s_qk = sob.next_sob++;
                for (uint32_t k = 0; k < n_k; ++k) {
                    pl.add_mme(mme_p_att_qk_512_256_,
                               q_h + uint64_t(k) * 512ull * kHeadDim * 2ull,
                               s_kv,
                               s_S + uint64_t(k) * 512ull * 256ull * 4ull,
                               0, (k == 0) ? sob.last_sob : -1, (k == 0) ? sob.last_credits : 0u, s_qk);
                }
                sob.last_sob = s_qk;
                sob.last_credits = mme_p_att_qk_512_256_.signal_count * n_k;

                const bool use_fixed_sink = (sc_.cur_attn_sink != 0);
                const uint64_t win_sink_a = use_fixed_sink
                    ? (plan_tp4_attn ? attn_sink_addr(sc_.cur_attn_sink) : sc_.cur_attn_sink)
                    : (plan_tp4_attn ? attn_sink_addr(shared_w_->addr("l0.attn.sink")) : shared_w_->addr("l0.attn.sink"));
                DirectTpcTensor t_sm[5] = {
                    t3(s_S, DType::F32, 256u, H_loc, UH),
                    t1(win_sink_a, DType::F32, H_loc),
                    t2(ci_h, DType::I32, kIdxTopK, UH),
                    t1(pos_h, DType::I32, 1),
                    t3(s_P, DType::BF16, 256u, H_loc, UH),
                };
                const uint32_t s_sm[5] = {1000u, 0u, 0u, uint32_t(kWinSize), f32_bits(kAttnScale)};
                const int tt_sm[5] = {-1, use_fixed_sink ? -1 : 1, -1, -1, -1};
                sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc * UH, false, -2, 0, 24, tt_sm);

                const int s_pv = sob.next_sob++;
                for (uint32_t k = 0; k < n_k; ++k) {
                    pl.add_mme(mme_p_att_pv_512_256_,
                               s_P + uint64_t(k) * 512ull * 256ull * 2ull,
                               s_kv,
                               s_O + uint64_t(k) * 512ull * kHeadDim * 2ull,
                               0, (k == 0) ? sob.last_sob : -1, (k == 0) ? sob.last_credits : 0u, s_pv);
                }
                sob.last_sob = s_pv;
                sob.last_credits = mme_p_att_pv_512_256_.signal_count * n_k;

                if (fuse_pf_o_f8) {
                    DirectTpcTensor t_ir[6] = {
                        t3(s_O, DType::BF16, kHeadDim, H_loc, UH),
                        rope_tensor(cos_win, rope_, 0x3f800000u),
                        rope_tensor(sin_win, rope_),
                        t1(pos_h, DType::I32, UH),
                        t3(sc_.act_f8, DType::U8, 4096u, hm_att * UT, G_loc),
                        t3(sc_.dense_x_scale, DType::F32, 64u, UT, G_loc),
                    };
                    const uint32_t sir[3] = {UT, h_off, pf_woa_hilo ? 1u : 0u};
                    sob.add_tpc(pl, k_.o_invrope_f8_hilo, t_ir, sir, G_loc * UH, is_last_sl);
                } else {
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off) * 4096ull * 2ull, DType::BF16, 4096, UH, G_loc);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UT * 4096u;
                    DirectTpcTensor t_ir[5] = {
                        t3(s_O, DType::BF16, kHeadDim, H_loc, UH),
                        rope_tensor(cos_win, rope_, 0x3f800000u),
                        rope_tensor(sin_win, rope_),
                        t1(pos_h, DType::I32, UH),
                        t_ogrp,
                    };
                    sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc * UH, is_last_sl);
                }
            }
            pl.prepare();
            return plp;
        };
        if (is2048) {
            for (int p = 0; p < 4; ++p) pf.att_win[p] = build_att_win(p * 4, 4);
        } else if (is1024) {
            pf.att_win[0] = build_att_win(0, 4);
            pf.att_win[1] = build_att_win(4, 4);
        } else if (is512) {
            pf.att_win[0] = build_att_win(0, 4);
        } else {
            for (int h = 0; h < n_halves; ++h) pf.att_win[h] = build_att_win(h, 1);
        }

        // 10. att_sh768_{r2,r1} (N_kv=768, 2 waves x 64 tokens/slice, 22.75 MiB SRAM; tags: 0=win_kv, 1=cmp_kv, 2=sink, 3=cmp_sc)
        //     For T=512 linear_win: 1 plan covering all 4 slices x 128 tokens (35 SOBs << 64, 16 MME waits << 48)!
        auto build_att_sh768 = [&](int ratio, int slice_beg, int n_slices) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            SobTracker sob;
            const uint32_t UH = uint32_t(kWinSize);
            const uint32_t n_k = (64u * H_loc) / 512u;
            const uint32_t cmp_cap = uint32_t(kv_.pf_cmp_cap((ratio == 2) ? 0 : 3));
            uint64_t sp = align256(rt_.sram_base());
            const uint64_t s_kv = sp; sp = align256(sp + 768ull * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align256(sp + 64ull * H_loc * 768ull * 4ull);
            const uint64_t s_P  = sp; sp = align256(sp + 64ull * H_loc * 768ull * 2ull);
            const uint64_t s_O  = sp;

            for (int sl = 0; sl < n_slices; ++sl) {
                const uint32_t h_off = uint32_t(slice_beg + sl) * UH;
                const bool is_last_sl = (sl + 1 == n_slices);
                const uint64_t q_h = sc_.q + uint64_t(h_off) * H_loc * kHeadDim * 2ull;
                const uint64_t ci_h = sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull;
                const uint64_t pos_h = sc_.pos_buf + uint64_t(h_off) * 4ull;
                const uint64_t win_addr = linear_win ? (my_win_base + uint64_t(h_off) * kHeadDim * 2ull) : kv_.win_addr(2, 0);

                const uint32_t s_pk[4] = {3u, 1u, uint32_t(ratio), uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u)};
                const uint32_t s_pk_v2[5] = {3u, 1u, uint32_t(ratio), uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u),
                                             kSlotFoldLegacy};
                if (!linear_win && kv_.compact_win) {
                    DirectTpcTensor t_pk[7] = {
                        t3(win_addr, DType::U8, kHeadDim, kWinCap, 1),
                        t3(kv_.win_sc_addr(2, 0), DType::U8, 16u, kWinCap, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv, DType::BF16, kHeadDim, 768u, 1u),
                    };
                    const int tt_pk[7] = {0, 4, 1, 3, -1, -1, -1};
                    sob.add_tpc(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, 768u, false, -2, 0, 24, tt_pk);
                } else if (kv_.compact_cmp) {
                    DirectTpcTensor t_pk[6] = {
                        t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv, DType::BF16, kHeadDim, 768u, 1u),
                    };
                    const int tt_pk[6] = {linear_win ? -1 : 0, 1, 3, ttag(TboPatchTag::kCIdxs), -1, -1};
                    sob.add_tpc(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, 768u, false, -2, 0, 24, tt_pk);
                } else {
                    DirectTpcTensor t_pk[5] = {
                        t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::BF16, kHeadDim, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv, DType::BF16, kHeadDim, 768u, 1u),
                    };
                    const int tt_pk[5] = {linear_win ? -1 : 0, 1, ttag(TboPatchTag::kCIdxs), -1, -1};
                    sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, 768u, false, -2, 0, 24, tt_pk);
                }

                for (uint32_t w = 0; w < 2u; ++w) {
                    const uint32_t t_base = w * 64u;
                    const int s_qk = sob.next_sob++;
                    for (uint32_t k = 0; k < n_k; ++k) {
                        pl.add_mme(mme_p_att_qk_512_768_,
                                   q_h + (uint64_t(t_base) * H_loc + uint64_t(k) * 512ull) * kHeadDim * 2ull,
                                   s_kv,
                                   s_S + uint64_t(k) * 512ull * 768ull * 4ull,
                                   0, (k == 0) ? sob.last_sob : -1, (k == 0) ? sob.last_credits : 0u, s_qk);
                    }
                    sob.last_sob = s_qk;
                    sob.last_credits = mme_p_att_qk_512_768_.signal_count * n_k;

                    const bool use_fixed_sink = (sc_.cur_attn_sink != 0);
                    const uint64_t sh_sink_a = use_fixed_sink
                        ? (plan_tp4_attn ? attn_sink_addr(sc_.cur_attn_sink) : sc_.cur_attn_sink)
                        : (plan_tp4_attn ? attn_sink_addr(shared_w_->addr("l2.attn.sink")) : shared_w_->addr("l2.attn.sink"));
                    DirectTpcTensor t_sm[5] = {
                        t3(s_S, DType::F32, 768u, H_loc, 64u),
                        t1(sh_sink_a, DType::F32, H_loc),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_P, DType::BF16, 768u, H_loc, 64u),
                    };
                    const uint32_t s_sm[5] = {1000u + t_base, 1u, uint32_t(ratio), uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[5] = {-1, use_fixed_sink ? -1 : 2, ttag(TboPatchTag::kCIdxs), -1, -1};
                    const int st_sm_r1[5] = {-1, -1, -1, 0, -1};
                    sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc * 64u, false, -2, 0, 24, tt_sm,
                                (ratio == 1) ? std::span<const int>(st_sm_r1) : std::span<const int>{});

                    const int s_pv = sob.next_sob++;
                    for (uint32_t k = 0; k < n_k; ++k) {
                        pl.add_mme(mme_p_att_pv_512_768_,
                                   s_P + uint64_t(k) * 512ull * 768ull * 2ull,
                                   s_kv,
                                   s_O + uint64_t(k) * 512ull * kHeadDim * 2ull,
                                   0, (k == 0) ? sob.last_sob : -1, (k == 0) ? sob.last_credits : 0u, s_pv);
                    }
                    sob.last_sob = s_pv;
                    sob.last_credits = mme_p_att_pv_512_768_.signal_count * n_k;

                    if (fuse_pf_o_f8) {
                        DirectTpcTensor t_ir[6] = {
                            t3(s_O, DType::BF16, kHeadDim, H_loc, 64u),
                            rope_tensor(cos_cmp, rope_, 0x3f800000u),
                            rope_tensor(sin_cmp, rope_),
                            t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, 64u),
                            t3(sc_.act_f8, DType::U8, 4096u, hm_att * UT, G_loc),
                            t3(sc_.dense_x_scale, DType::F32, 64u, UT, G_loc),
                        };
                        const uint32_t sir[3] = {UT, h_off + t_base, pf_woa_hilo ? 1u : 0u};
                        sob.add_tpc(pl, k_.o_invrope_f8_hilo, t_ir, sir, G_loc * 64u, /*is_final=*/(is_last_sl && w == 1u));
                    } else {
                        DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off + t_base) * 4096ull * 2ull, DType::BF16, 4096, 64u, G_loc);
                        t_ogrp.strides[0] = 1;
                        t_ogrp.strides[1] = 4096;
                        t_ogrp.strides[2] = UT * 4096u;
                        DirectTpcTensor t_ir[5] = {
                            t3(s_O, DType::BF16, kHeadDim, H_loc, 64u),
                            rope_tensor(cos_cmp, rope_, 0x3f800000u),
                            rope_tensor(sin_cmp, rope_),
                            t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, 64u),
                            t_ogrp,
                        };
                        sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc * 64u, /*is_final=*/(is_last_sl && w == 1u));
                    }
                }
            }
            pl.prepare();
            return plp;
        };
        if (is2048) {
            // For T=2048, (start_pos + T) >> 1 >= 1024 > kIdxTopK(512), so all_sh768 is always false;
            // skip building 4 unreachable att_sh768_r2 plans (~6 MiB code_pool reclaimed!).
        } else if (is1024) {
            pf.att_sh768_r2[0] = build_att_sh768(2, 0, 4);
            pf.att_sh768_r2[1] = build_att_sh768(2, 4, 4);
        } else if (is512) {
            pf.att_sh768_r2[0] = build_att_sh768(2, 0, 4);
        } else {
            for (int h = 0; h < n_halves; ++h) {
                pf.att_sh768_r2[h] = build_att_sh768(2, h, 1);
                pf.att_sh768_r1[h] = build_att_sh768(1, h, 1);
            }
        }

        // 11. att_sp640_{r2,r1} (N_kv=640, 8 or 16 waves x 16 tokens double-buffered in 29.5 MiB SRAM, 6-Parity-SOB FIFO!)
        //     Layer tags: 0=win_kv (non-linear_win), 1=cmp_kv, 2=sink, 3=cmp_sc, 4=win_sc
        //     Sub-plan p delta tags (when multi_p): 10=q_h, 11=ci_h, 12=pos_h, 14=o_grp, 17=linear_win_addr; srf 10+w=h_off+t_base
        auto build_att_sp640 = [&](int ratio, uint32_t h_off, uint32_t UH, bool multi_p) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            SobTracker sob;
            auto pt_mp = [&](int tag) -> int { return multi_p ? tag : -1; };
            const int ci_tag = multi_p ? 11 : ttag(TboPatchTag::kCIdxs);
            const MmeTemplate& tm_sp_qk = plan_tp4_attn ? mme_att_qk_16_640_ : mme_att_qk_64_640_;
            const MmeTemplate& tm_sp_pv = plan_tp4_attn ? mme_att_pv_16_640_ : mme_att_pv_64_640_;
            const uint64_t q_h = sc_.q + uint64_t(h_off) * H_loc * kHeadDim * 2ull;
            const uint64_t ci_h = sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull;
            const uint64_t pos_h = sc_.pos_buf + uint64_t(h_off) * 4ull;
            const uint32_t cmp_cap = uint32_t(kv_.pf_cmp_cap((ratio == 2) ? 0 : 3));
            const uint64_t win_addr = linear_win ? (my_win_base + uint64_t(h_off) * kHeadDim * 2ull) : kv_.win_addr(2, 0);
            const uint32_t win_rows = linear_win ? (uint32_t(kWinSize) + UH) : uint32_t(kWinCap);
            constexpr uint32_t W = 16u;
            const uint32_t NW = UH / W;  // 8 (UH=128) or 16 (UH=256)
            uint64_t sp = align256(rt_.sram_base());
            uint64_t s_kv[2], s_S[2], s_P[2], s_O[2];
            for (int b = 0; b < 2; ++b) {
                s_kv[b] = sp; sp = align256(sp + uint64_t(W) * 640ull * kHeadDim * 2ull);
                s_S[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * 640ull * 4ull);
                s_P[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * 640ull * 2ull);
                s_O[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * kHeadDim * 2ull);
            }
            // 5 Parity SOBs (strict FIFO monitor ordering on shared TPC/MME fences; max SOB = 512 << 32767):
            //   0,1 = TPC pk/sm parity; 2,3 = MME qk/pv parity; 4 = combined ir(w0)+ir(w1) pair barrier
            // CRITICAL: All TPC stages share p.fence_id, so monitors firing tpc_fence MUST be strictly causally ordered:
            //   pk(w0) waits sob_ir (BOTH ir(w0-2) & ir(w1-2) done — NEVER ir(w0-2) alone, which would steal ir(w1-2)'s credit!),
            //   pk(w1) waits sob_tpc[0] (pk(w0) done — guarantees sob_tpc[1] cannot overtake sob_tpc[0] on MME fence!).
            const int sob_tpc[2] = {0, 1};
            const int sob_mme[2] = {2, 3};
            const int sob_ir     = 4;
            uint32_t acc_tpc[2] = {0u, 0u};
            uint32_t acc_mme[2] = {0u, 0u};
            uint32_t acc_ir     = 0u;

            auto emit_pk = [&](uint32_t w, int wsob, uint32_t wcred) {
                const uint32_t b = w & 1u;
                const uint32_t t_base = w * W;
                const uint32_t spk[4] = {4u + t_base, 1u, uint32_t(ratio),
                                         uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u)};
                const uint32_t spk_v2[5] = {4u + t_base, 1u, uint32_t(ratio),
                                            uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u), kSlotFoldLegacy};
                if (!linear_win && kv_.compact_win) {
                    DirectTpcTensor t_pk[7] = {
                        t3(win_addr, DType::U8, kHeadDim, win_rows, 1),
                        t3(kv_.win_sc_addr(2, 0), DType::U8, 16u, win_rows, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv[b], DType::BF16, kHeadDim, 640u, W),
                    };
                    const int tt_pk[7] = {0, 4, 1, 3, ci_tag, pt_mp(12), -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, spk_v2, 640u * W, wsob, wcred, sob_tpc[b], 24, tt_pk);
                } else if (kv_.compact_cmp) {
                    DirectTpcTensor t_pk[6] = {
                        t3(win_addr, DType::BF16, kHeadDim, win_rows, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv[b], DType::BF16, kHeadDim, 640u, W),
                    };
                    const int tt_pk[6] = {linear_win ? pt_mp(17) : 0, 1, 3, ci_tag, pt_mp(12), -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, spk_v2, 640u * W, wsob, wcred, sob_tpc[b], 24, tt_pk);
                } else {
                    DirectTpcTensor t_pk[5] = {
                        t3(win_addr, DType::BF16, kHeadDim, win_rows, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::BF16, kHeadDim, cmp_cap, 1),
                        t2(ci_h, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(s_kv[b], DType::BF16, kHeadDim, 640u, W),
                    };
                    const int tt_pk[5] = {linear_win ? pt_mp(17) : 0, 1, ci_tag, pt_mp(12), -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, spk, 640u * W, wsob, wcred, sob_tpc[b], 24, tt_pk);
                }
            };
            auto emit_qk = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const uint32_t t_base = w * W;
                const std::array<int, 4> pt_qk = {pt_mp(10), -1, -1, -1};
                for (uint32_t g = 0; g < W; ++g) {
                    pl.add_mme(tm_sp_qk,
                               q_h + uint64_t(t_base + g) * H_loc * kHeadDim * 2ull,
                               s_kv[b] + uint64_t(g) * 640ull * kHeadDim * 2ull,
                               s_S[b] + uint64_t(g) * H_loc * 640ull * 4ull,
                               0, (g == 0) ? sob_tpc[b] : -1, (g == 0) ? acc_tpc[b] : 0u, sob_mme[b], pt_qk);
                }
                acc_mme[b] += tm_sp_qk.signal_count * W;
            };
            auto emit_sm = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const uint32_t t_base = w * W;
                const bool use_fixed_sink = (sc_.cur_attn_sink != 0);
                const uint64_t sp_sink_a = use_fixed_sink
                    ? (plan_tp4_attn ? attn_sink_addr(sc_.cur_attn_sink) : sc_.cur_attn_sink)
                    : (plan_tp4_attn ? attn_sink_addr(shared_w_->addr("l2.attn.sink")) : shared_w_->addr("l2.attn.sink"));
                DirectTpcTensor t_sm[5] = {
                    t3(s_S[b], DType::F32, 640u, H_loc, W),
                    t1(sp_sink_a, DType::F32, H_loc),
                    t2(ci_h, DType::I32, kIdxTopK, UH),
                    t1(pos_h, DType::I32, 1),
                    t3(s_P[b], DType::BF16, 640u, H_loc, W),
                };
                const uint32_t ssm[5] = {4u + t_base, 1u, uint32_t(ratio), uint32_t(kWinSize), f32_bits(kAttnScale)};
                const int tt_sm[5] = {-1, use_fixed_sink ? -1 : 2, ci_tag, pt_mp(12), -1};
                const int st_sm_r1[5] = {-1, -1, -1, 0, -1};
                acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, ssm, H_loc * W,
                                               sob_mme[b], acc_mme[b], sob_tpc[b], 24, tt_sm,
                                               (ratio == 1) ? std::span<const int>(st_sm_r1) : std::span<const int>{});
            };
            auto emit_pv = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                for (uint32_t g = 0; g < W; ++g) {
                    pl.add_mme(tm_sp_pv,
                               s_P[b] + uint64_t(g) * H_loc * 640ull * 2ull,
                               s_kv[b] + uint64_t(g) * 640ull * kHeadDim * 2ull,
                               s_O[b] + uint64_t(g) * H_loc * kHeadDim * 2ull,
                               0, (g == 0) ? sob_tpc[b] : -1, (g == 0) ? acc_tpc[b] : 0u, sob_mme[b]);
                }
                acc_mme[b] += tm_sp_pv.signal_count * W;
            };
            auto emit_ir = [&](uint32_t w, bool is_final) {
                const uint32_t b = w & 1u;
                const uint32_t t_base = w * W;
                const int ssob = is_final ? -1 : sob_ir;
                uint32_t cr = 0u;
                if (fuse_pf_o_f8) {
                    DirectTpcTensor t_ir[6] = {
                        t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                        t3(sc_.act_f8, DType::U8, 4096u, hm_att * UT, G_loc),
                        t3(sc_.dense_x_scale, DType::F32, 64u, UT, G_loc),
                    };
                    const uint32_t sir[3] = {UT, h_off + t_base, pf_woa_hilo ? 1u : 0u};
                    const int tt_ir[6] = {-1, -1, -1, pt_mp(12), -1, -1};
                    const int st_ir[3] = {-1, pt_mp(10 + int(w)), -1};
                    cr = sob.add_tpc_into(pl, k_.o_invrope_f8_hilo, t_ir, sir, G_loc * W,
                                          sob_mme[b], acc_mme[b], ssob, 24,
                                          multi_p ? std::span<const int>(tt_ir) : std::span<const int>{},
                                          multi_p ? std::span<const int>(st_ir) : std::span<const int>{});
                } else {
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off + t_base) * 4096ull * 2ull, DType::BF16, 4096, W, G_loc);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UT * 4096u;
                    DirectTpcTensor t_ir[5] = {
                        t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                        t_ogrp,
                    };
                    const int tt_ir[5] = {-1, -1, -1, pt_mp(12), pt_mp(14)};
                    cr = sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W,
                                          sob_mme[b], acc_mme[b], ssob, 24,
                                          multi_p ? std::span<const int>(tt_ir) : std::span<const int>{});
                }
                if (!is_final) acc_ir += cr;
            };

            // Strictly FIFO-ordered double-buffered 2-wave pairs across NW waves (5 SOBs, zero shared-fence races!):
            for (uint32_t w0 = 0u; w0 < NW; w0 += 2u) {
                const uint32_t w1 = w0 + 1u;
                const bool last_pair = (w1 + 1u == NW);
                emit_pk(w0, (w0 == 0u) ? -1 : sob_ir, (w0 == 0u) ? 0u : acc_ir);
                emit_qk(w0);
                emit_pk(w1, sob_tpc[0], acc_tpc[0]);
                emit_qk(w1);
                emit_sm(w0);
                emit_pv(w0);
                emit_sm(w1);
                emit_pv(w1);
                emit_ir(w0, last_pair);
                emit_ir(w1, last_pair);
            }
            pl.prepare();
            return plp;
        };
        // 11b. P7-3d Split Sparse Attention (Shared 256 Window via p_att_{qk,pv}_512_256 + 512 Sparse via d_att_{qk,pv}_64_512!)
        //      N=512 is 2 systolic passes vs 3 for N=640 (-33% MME) + 20% less pack_kv_f4 + 64x less window packing!
        const bool can_split_attn = use_pf_split_attn_ && !plan_tp4_attn &&
                                    mme_att_qk_64_512_.signal_count > 0 && mme_att_pv_64_512_.signal_count > 0 &&
                                    mme_p_att_qk_512_256_.signal_count > 0 && mme_p_att_pv_512_256_.signal_count > 0;
        auto build_att_sp512_split = [&](int ratio, uint32_t h_off, uint32_t UH, bool multi_p) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            SobTracker sob;
            auto pt_mp = [&](int tag) -> int { return multi_p ? tag : -1; };
            const int ci_tag = multi_p ? 11 : ttag(TboPatchTag::kCIdxs);
            const uint64_t q_h = sc_.q + uint64_t(h_off) * kNumHeads * kHeadDim * 2ull;
            const uint64_t ci_h = sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull;
            const uint64_t pos_h = sc_.pos_buf + uint64_t(h_off) * 4ull;
            const uint32_t cmp_cap = uint32_t(kv_.pf_cmp_cap((ratio == 2) ? 0 : 3));
            const bool use_fp8_qk = (pf_attn_fp8_ >= 1) && linear_win && kv_.compact_cmp &&
                                    (mme_p_att_qk_f8_b16_.signal_count > 0) &&
                                    (mme_p_att_qk_f8_win_.signal_count > 0) &&
                                    ((UH % 32u) == 0u);
            const bool use_fp8_pv = use_fp8_qk && (pf_attn_fp8_ >= 2) &&
                                    (mme_p_att_pv_f8_b32_.signal_count > 0) &&
                                    (mme_p_att_pv_f8_win_.signal_count > 0);
            const uint64_t preunpack_max_rows = std::max(sc_.pf_cmp_kv_f8_cap_rows, sc_.pf_cmp_kv_f8_persist_rows);
            const uint64_t preunpack_default_addr = (sc_.pf_cmp_kv_f8 != 0ull) ? sc_.pf_cmp_kv_f8 : sc_.pf_cmp_kv_f8_persist;
            const bool can_preunpack_f8 = use_fp8_qk && kv_.compact_cmp && (preunpack_default_addr != 0ull) &&
                                          (preunpack_max_rows > 0ull);
            if (can_preunpack_f8 && !pf_pack_cmp_kv_f8_) {
                pf_pack_cmp_kv_f8_ = std::make_unique<DirectPlan>(rt_);
                const uint32_t cmp_cap_all = uint32_t(kv_.max_cmp_kv_rows_all());
                const uint32_t out_cap_rows = uint32_t(preunpack_max_rows);
                DirectTpcTensor t_pre[9] = {
                    t3(preunpack_default_addr, DType::U8, kHeadDim, out_cap_rows, 1u),
                    t3(kv_.cmp_addr(0, 0), DType::U8, 256u, cmp_cap_all, 1u),
                    t3(kv_.cmp_sc_addr(0, 0), DType::U8, 32u, cmp_cap_all, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, 1u),
                    t3(preunpack_default_addr, DType::U8, kHeadDim, out_cap_rows, 1u),
                    t3(preunpack_default_addr, DType::U8, kHeadDim, 1u, 1u),
                    t3(sc_.dense_x_scale, DType::F32, 4u, 16u, 1u),
                };
                const uint32_t s_pre[3] = {2u, 0u, 0u};
                const int tt_pre[9] = {-1, 0, 1, -1, -1, -1, 2, -1, -1};
                const int st_pre[3] = {-1, 0, -1};
                pf_pack_cmp_kv_f8_->add_tpc_grid(k_.mme_attn_pack_kv_f8, t_pre, s_pre, {24u, 1u, 1u, 1u, 1u},
                                                 0, 24, -1, 0, -1, 0xa, tt_pre, 0, st_pre);
                if (rt_.device_tick_enabled()) pf_pack_cmp_kv_f8_->set_prof_tag("pf_pack_cmp_kv_f8");
                pf_pack_cmp_kv_f8_->prepare();
            }
            if (can_preunpack_f8) pf.sp640_has_preunpack = true;
            const uint32_t W = (use_fp8_pv && UH >= 64u && (UH % 64u) == 0u) ? 32u : 16u;
            const uint32_t NW = UH / W;                                   // 2..16 (even)
            const uint32_t n_slices = std::max(1u, UH / uint32_t(kWinSize));  // 1 (<=128), 2 (256), or 4 (512)
            if (n_slices > 4u) throw std::runtime_error("dsv41: build_att_sp512_split n_slices > 4");
            const uint32_t sl_base = h_off & ~uint32_t(kWinSize - 1);
            uint64_t sp = align256(rt_.sram_base());
            uint64_t s_kv_win[4] = {};
            uint64_t s_kv_win_f8[4] = {};
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                if (!use_fp8_pv) {
                    s_kv_win[sl] = sp;
                    sp = align256(sp + 256ull * kHeadDim * 2ull);
                }
                if (use_fp8_qk) {
                    s_kv_win_f8[sl] = sp;
                    sp = align256(sp + 256ull * kHeadDim * 1ull);
                }
            }
            uint64_t s_kv_cmp[2] = {}, s_kv_cmp_f8[2] = {}, s_q_f8[2] = {}, s_q_sc[2] = {}, s_o_sc[2] = {};
            uint64_t s_S_cmp[2], s_P_cmp[2], s_S_win[2], s_P_win[2], s_O_cmp[2], s_O_win[2];
            const uint64_t p_elem_b = use_fp8_pv ? 1ull : 2ull;
            for (int b = 0; b < 2; ++b) {
                if (!use_fp8_pv) {
                    s_kv_cmp[b] = sp; sp = align256(sp + uint64_t(W) * 512ull * kHeadDim * 2ull);
                }
                if (use_fp8_qk) {
                    s_kv_cmp_f8[b] = sp; sp = align256(sp + uint64_t(W) * 512ull * kHeadDim * 1ull);
                    s_q_f8[b]      = sp; sp = align256(sp + uint64_t(W) * kNumHeads * kHeadDim * 1ull);
                    s_q_sc[b]      = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 4ull);
                }
                if (use_fp8_pv) {
                    s_o_sc[b] = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 4ull);
                }
                s_S_cmp[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 512ull * 4ull);
                s_P_cmp[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 512ull * p_elem_b);
                s_S_win[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 256ull * 4ull);
                s_P_win[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * 256ull * p_elem_b);
                s_O_cmp[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * kHeadDim * 2ull);
                s_O_win[b]  = sp; sp = align256(sp + uint64_t(W) * kNumHeads * kHeadDim * 2ull);
            }
            const bool use_sram_ci = kv_.compact_cmp && (sp + uint64_t(UH) * kIdxTopK * 4ull <= rt_.sram_base() + rt_.sram_usable());
            const uint64_t ci_eff = use_sram_ci ? sp : ci_h;
            if (use_sram_ci) sp = align256(sp + uint64_t(UH) * kIdxTopK * 4ull);
            if (sp > rt_.sram_base() + rt_.sram_usable()) {
                throw std::runtime_error("dsv41: build_att_sp512_split SRAM overflow");
            }
            const int sob_tpc[2] = {0, 1};
            const int sob_mme[2] = {2, 3};
            const int sob_ir[2]  = {4, 5};
            const int sob_win    = 6;
            uint32_t acc_tpc[2] = {0u, 0u};
            uint32_t acc_mme[2] = {0u, 0u};
            uint32_t acc_ir[2]  = {0u, 0u};
            uint32_t acc_win    = 0u;

            // Pre-copy UH * 512 int32 c_idxs (256-512 KiB) into SRAM once per plan (~3 us) -> eliminates HBM scalar ld_g stalls!
            if (use_sram_ci) {
                const uint32_t n_ci = UH * uint32_t(kIdxTopK);
                DirectTpcTensor t_ci[6] = {
                    t3(use_fp8_pv ? s_kv_win_f8[0] : s_kv_win[0], DType::BF16, kHeadDim, 256u, 1),
                    t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                    t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                    t1(ci_h, DType::I32, n_ci),
                    t1(pos_h, DType::I32, 1),
                    t1(ci_eff, DType::I32, n_ci),
                };
                const uint32_t sci[5] = {uint32_t(-2), 0u, 0u, 0u, kSlotFoldLegacy};
                const int tt_ci[6] = {-1, -1, -1, ci_tag, pt_mp(12), -1};
                acc_win += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_ci, sci, n_ci / 64u, -1, 0u, sob_win, 24,
                                            (multi_p || tbo_tag) ? std::span<const int>(tt_ci) : std::span<const int>{});
            }

            // Pack 256 shared window KV rows once per 128-token slice (64x fewer window copies!)
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                const uint64_t win_addr_sl = linear_win
                                                 ? (my_win_base + uint64_t(sl_base + sl * uint32_t(kWinSize)) * kHeadDim * 2ull)
                                                 : kv_.win_addr(2, 0);
                const uint64_t pos_sl = sc_.pos_buf + uint64_t(sl_base + sl * uint32_t(kWinSize)) * 4ull;
                const uint32_t spkw[4] = {3u, 0u, 0u, uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u)};
                const uint32_t spkw_v2[5] = {3u, 0u, 0u, uint32_t(kWinSize) | (linear_win ? (1u << 16) : 0u), kSlotFoldLegacy};
                if (!use_fp8_pv) {
                    if (!linear_win && kv_.compact_win) {
                        DirectTpcTensor t_pkw[7] = {
                            t3(win_addr_sl, DType::U8, kHeadDim, kWinCap, 1),
                            t3(kv_.win_sc_addr(2, 0), DType::U8, 16u, kWinCap, 1),
                            t3(kv_.cmp_kv_addr[0], DType::U8, 256u, uint32_t(kv_.pf_cmp_cap(0)), 1),
                            t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, uint32_t(kv_.pf_cmp_cap(0)), 1),
                            t2(ci_h, DType::I32, kIdxTopK, UH),
                            t1(pos_sl, DType::I32, 1),
                            t3(s_kv_win[sl], DType::BF16, kHeadDim, 256u, 1u),
                        };
                        const int tt_pkw[7] = {0, 4, -1, -1, ci_tag, pt_mp(15), -1};
                        acc_win += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pkw, spkw_v2, 256u, -1, 0u, sob_win, 24, tt_pkw);
                    } else {
                        DirectTpcTensor t_pkw[5] = {
                            t3(win_addr_sl, DType::BF16, kHeadDim, kWinCap, 1),
                            t3(win_addr_sl, DType::BF16, kHeadDim, kWinCap, 1),
                            t2(ci_h, DType::I32, kIdxTopK, UH),
                            t1(pos_sl, DType::I32, 1),
                            t3(s_kv_win[sl], DType::BF16, kHeadDim, 256u, 1u),
                        };
                        const int tt_pkw[5] = {linear_win ? pt_mp(13) : 0, linear_win ? pt_mp(13) : 0, ci_tag, pt_mp(15), -1};
                        acc_win += sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pkw, spkw, 256u, -1, 0u, sob_win, 24, tt_pkw);
                    }
                }
                if (use_fp8_qk) {
                    DirectTpcTensor t_pkw8[9] = {
                        t3(win_addr_sl, DType::BF16, kHeadDim, kWinCap, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_eff, DType::I32, kIdxTopK, UH),
                        t1(pos_sl, DType::I32, 1),
                        t3(q_h, DType::BF16, kHeadDim, kNumHeads, W),
                        t3(s_kv_win_f8[sl], DType::U8, kHeadDim, 256u, 1u),
                        t3(s_q_f8[0], DType::U8, kHeadDim, kNumHeads, W),
                        t3(s_q_sc[0], DType::F32, 4u, 16u, W),
                    };
                    const uint32_t spkw8[3] = {0u, uint32_t(kWinSize) | (1u << 16), 0u};
                    const int tt_pkw8[9] = {pt_mp(13), -1, -1, use_sram_ci ? -1 : ci_tag, pt_mp(15), -1, -1, -1, -1};
                    acc_win += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f8, t_pkw8, spkw8, 256u, -1, 0u, sob_win, 24,
                                                (multi_p || (!use_sram_ci && tbo_tag)) ? std::span<const int>(tt_pkw8) : std::span<const int>{});
                }
            }

            // Dual hardware fences (F3 for buffer 0, F2 for buffer 1): each buffer forms a strict causal chain!
            auto emit_pk = [&](uint32_t w, int wsob, uint32_t wcred) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t t_base = w * W;
                const uint32_t spk[4] = {4u + t_base, 3u /*sparse-only N_kv=512*/, uint32_t(ratio), uint32_t(kWinSize)};
                const uint32_t spk_v2[5] = {4u + t_base, 3u /*sparse-only N_kv=512*/, uint32_t(ratio), uint32_t(kWinSize),
                                            kSlotFoldLegacy};
                bool waited = false;
                if (!use_fp8_pv) {
                    if (kv_.compact_cmp) {
                        DirectTpcTensor t_pk[6] = {
                            t3(s_kv_win[0], DType::BF16, kHeadDim, 256u, 1),
                            t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                            t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                            t2(ci_eff, DType::I32, kIdxTopK, UH),
                            t1(pos_h, DType::I32, 1),
                            t3(s_kv_cmp[b], DType::BF16, kHeadDim, 512u, W),
                        };
                        const int tt_pk[6] = {-1, 1, 3, use_sram_ci ? -1 : ci_tag, pt_mp(12), -1};
                        acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, spk_v2, 512u * W, wsob, wcred, sob_tpc[b], 24, tt_pk, {}, f_buf);
                    } else {
                        DirectTpcTensor t_pk[5] = {
                            t3(s_kv_win[0], DType::BF16, kHeadDim, 256u, 1),
                            t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::BF16, kHeadDim, cmp_cap, 1),
                            t2(ci_h, DType::I32, kIdxTopK, UH),
                            t1(pos_h, DType::I32, 1),
                            t3(s_kv_cmp[b], DType::BF16, kHeadDim, 512u, W),
                        };
                        const int tt_pk[5] = {-1, 1, ci_tag, pt_mp(12), -1};
                        acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, spk, 512u * W, wsob, wcred, sob_tpc[b], 24, tt_pk, {}, f_buf);
                    }
                    waited = true;
                }
                if (use_fp8_qk) {
                    DirectTpcTensor t_pk8[9] = {
                        can_preunpack_f8
                            ? t3(preunpack_default_addr, DType::U8, kHeadDim, uint32_t(preunpack_max_rows), 1u)
                            : t3(my_win_base, DType::BF16, kHeadDim, kWinCap, 1),
                        t3(kv_.cmp_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr((ratio == 2) ? 0 : 3, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(ci_eff, DType::I32, kIdxTopK, UH),
                        t1(pos_h, DType::I32, 1),
                        t3(q_h + uint64_t(t_base) * kNumHeads * kHeadDim * 2ull, DType::BF16, kHeadDim, kNumHeads, W),
                        t3(s_kv_cmp_f8[b], DType::U8, kHeadDim, 512u, W),
                        t3(s_q_f8[b], DType::U8, kHeadDim, kNumHeads, W),
                        t3(s_q_sc[b], DType::F32, 4u, 16u, W),
                    };
                    const uint32_t spk8[3] = {1u, t_base, 0u};
                    const int tt_pk8[9] = {can_preunpack_f8 ? 18 : -1, 1, 3,
                                           use_sram_ci ? -1 : ci_tag, pt_mp(12), pt_mp(10), -1, -1, -1};
                    const int st_pk8[3] = {can_preunpack_f8 ? 1 : -1, -1, -1};
                    acc_tpc[b] += sob.add_tpc_into(
                        pl, k_.mme_attn_pack_kv_f8, t_pk8, spk8, 512u * W,
                        waited ? -1 : wsob, waited ? 0u : wcred, sob_tpc[b], 24, tt_pk8,
                        can_preunpack_f8 ? std::span<const int>(st_pk8, 3) : std::span<const int>{}, f_buf);
                }
            };
            const MmeTemplate* bg_qk = nullptr;
            const MmeTemplate* bg_pv = nullptr;
            uint32_t bg_B = 1u;
            if (use_fp8_qk) {
                bg_qk = (W == 32u) ? &mme_p_att_qk_f8_b32_ : &mme_p_att_qk_f8_b16_;
                bg_pv = use_fp8_pv ? ((W == 32u) ? &mme_p_att_pv_f8_b32_ : &mme_p_att_pv_f8_b16_)
                                   : &mme_p_att_bgemm_pv_16_64_512_;
                bg_B = W;
            } else if (use_pf_attn_bgemm_) {
                if (mme_p_att_bgemm_qk_16_64_512_.signal_count > 0 && mme_p_att_bgemm_pv_16_64_512_.signal_count > 0) {
                    bg_qk = &mme_p_att_bgemm_qk_16_64_512_;
                    bg_pv = &mme_p_att_bgemm_pv_16_64_512_;
                    bg_B = 16u;
                } else if (mme_p_att_bgemm_qk_8_64_512_.signal_count > 0 && mme_p_att_bgemm_pv_8_64_512_.signal_count > 0) {
                    bg_qk = &mme_p_att_bgemm_qk_8_64_512_;
                    bg_pv = &mme_p_att_bgemm_pv_8_64_512_;
                    bg_B = 8u;
                } else if (mme_p_att_bgemm_qk_4_64_512_.signal_count > 0 && mme_p_att_bgemm_pv_4_64_512_.signal_count > 0) {
                    bg_qk = &mme_p_att_bgemm_qk_4_64_512_;
                    bg_pv = &mme_p_att_bgemm_pv_4_64_512_;
                    bg_B = 4u;
                }
            }
            auto emit_qk = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t t_base = w * W;
                const uint32_t sl = t_base >> 7;
                const uint32_t n_win_calls = W / 8u;
                if (use_fp8_qk) {
                    for (uint32_t k = 0; k < n_win_calls; ++k) {
                        pl.add_mme(mme_p_att_qk_f8_win_,
                                   s_q_f8[b] + uint64_t(k) * 512ull * kHeadDim * 1ull,
                                   s_kv_win_f8[sl],
                                   s_S_win[b] + uint64_t(k) * 512ull * 256ull * 4ull,
                                   0, (k == 0) ? sob_tpc[b] : -1, (k == 0) ? acc_tpc[b] : 0u, sob_mme[b],
                                   {-1, -1, -1, -1}, f_buf);
                    }
                    pl.add_mme(*bg_qk, s_q_f8[b], s_kv_cmp_f8[b], s_S_cmp[b],
                               0, -1, 0u, sob_mme[b], {-1, -1, -1, -1}, f_buf);
                    acc_mme[b] += n_win_calls * mme_p_att_qk_f8_win_.signal_count + bg_qk->signal_count;
                } else {
                    const std::array<int, 4> pt_qk = {pt_mp(10), -1, -1, -1};
                    for (uint32_t k = 0; k < n_win_calls; ++k) {
                        pl.add_mme(mme_p_att_qk_512_256_,
                                   q_h + uint64_t(t_base + k * 8u) * kNumHeads * kHeadDim * 2ull,
                                   s_kv_win[sl],
                                   s_S_win[b] + uint64_t(k) * 512ull * 256ull * 4ull,
                                   0, (k == 0) ? sob_tpc[b] : -1, (k == 0) ? acc_tpc[b] : 0u, sob_mme[b],
                                   pt_qk, f_buf);
                    }
                    if (bg_qk) {
                        const uint32_t n_bg = W / bg_B;
                        for (uint32_t g = 0; g < n_bg; ++g) {
                            pl.add_mme(*bg_qk,
                                       q_h + uint64_t(t_base + g * bg_B) * kNumHeads * kHeadDim * 2ull,
                                       s_kv_cmp[b] + uint64_t(g * bg_B) * 512ull * kHeadDim * 2ull,
                                       s_S_cmp[b] + uint64_t(g * bg_B) * kNumHeads * 512ull * 4ull,
                                       0, -1, 0u, sob_mme[b], pt_qk, f_buf);
                        }
                        acc_mme[b] += n_win_calls * mme_p_att_qk_512_256_.signal_count + n_bg * bg_qk->signal_count;
                    } else {
                        for (uint32_t g = 0; g < W; ++g) {
                            pl.add_mme(mme_att_qk_64_512_,
                                       q_h + uint64_t(t_base + g) * kNumHeads * kHeadDim * 2ull,
                                       s_kv_cmp[b] + uint64_t(g) * 512ull * kHeadDim * 2ull,
                                       s_S_cmp[b] + uint64_t(g) * kNumHeads * 512ull * 4ull,
                                       0, -1, 0u, sob_mme[b], pt_qk, f_buf);
                        }
                        acc_mme[b] += n_win_calls * mme_p_att_qk_512_256_.signal_count + W * mme_att_qk_64_512_.signal_count;
                    }
                }
            };
            auto emit_sm = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t t_base = w * W;
                const uint32_t sl = t_base >> 7;
                const uint32_t t_in_sl = (h_off & uint32_t(kWinSize - 1)) + (t_base & uint32_t(kWinSize - 1));
                const uint64_t ci_sl = (UH < uint32_t(kWinSize))
                                           ? (sc_.c_idxs + uint64_t(sl_base) * kIdxTopK * 4ull)
                                           : (ci_eff + uint64_t(sl * uint32_t(kWinSize)) * kIdxTopK * 4ull);
                const uint64_t pos_sl = sc_.pos_buf + uint64_t(sl_base + sl * uint32_t(kWinSize)) * 4ull;
                const bool use_fixed_sink = (sc_.cur_attn_sink != 0);
                const int ci_sl_tag = (UH < uint32_t(kWinSize))
                                          ? (multi_p ? 16 : ttag(TboPatchTag::kCIdxs))
                                          : (use_sram_ci ? -1 : ci_tag);
                const bool need_srf_sm = (ratio == 1) || (multi_p && UH < uint32_t(kWinSize));
                if (use_fp8_pv) {
                    DirectTpcTensor t_sm[9] = {
                        t3(s_S_win[b], DType::F32, 256u, kNumHeads, W),
                        t3(s_S_cmp[b], DType::F32, 512u, kNumHeads, W),
                        t1(use_fixed_sink ? sc_.cur_attn_sink : shared_w_->addr("l2.attn.sink"), DType::F32, kNumHeads),
                        t2(ci_sl, DType::I32, kIdxTopK, uint32_t(kWinSize)),
                        t1(pos_sl, DType::I32, 1),
                        t3(s_q_sc[b], DType::F32, 4u, 16u, W),
                        t3(s_P_win[b], DType::U8, 256u, kNumHeads, W),
                        t3(s_P_cmp[b], DType::U8, 512u, kNumHeads, W),
                        t3(s_o_sc[b], DType::F32, 4u, 16u, W),
                    };
                    const uint32_t ssm[3] = {t_in_sl, uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[9] = {-1, -1, use_fixed_sink ? -1 : 2, ci_sl_tag, pt_mp(15), -1, -1, -1, -1};
                    const int st_sm[3] = {(multi_p && UH < uint32_t(kWinSize)) ? (30 + int(w)) : -1,
                                          (ratio == 1) ? 0 : -1, -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_softmax_split_f8, t_sm, ssm, (uint32_t(kNumHeads) >> 2) * W,
                                                   sob_mme[b], acc_mme[b], sob_tpc[b], 24, tt_sm,
                                                   need_srf_sm ? std::span<const int>(st_sm) : std::span<const int>{}, f_buf);
                } else if (use_fp8_qk) {
                    DirectTpcTensor t_sm[8] = {
                        t3(s_S_win[b], DType::F32, 256u, kNumHeads, W),
                        t3(s_S_cmp[b], DType::F32, 512u, kNumHeads, W),
                        t1(use_fixed_sink ? sc_.cur_attn_sink : shared_w_->addr("l2.attn.sink"), DType::F32, kNumHeads),
                        t2(ci_sl, DType::I32, kIdxTopK, uint32_t(kWinSize)),
                        t1(pos_sl, DType::I32, 1),
                        t3(s_q_sc[b], DType::F32, 4u, 16u, W),
                        t3(s_P_win[b], DType::BF16, 256u, kNumHeads, W),
                        t3(s_P_cmp[b], DType::BF16, 512u, kNumHeads, W),
                    };
                    const uint32_t ssm[3] = {t_in_sl, uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[8] = {-1, -1, use_fixed_sink ? -1 : 2, ci_sl_tag, pt_mp(15), -1, -1, -1};
                    const int st_sm[3] = {(multi_p && UH < uint32_t(kWinSize)) ? (30 + int(w)) : -1,
                                          (ratio == 1) ? 0 : -1, -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_softmax_split_qsc, t_sm, ssm, uint32_t(kNumHeads) * W,
                                                   sob_mme[b], acc_mme[b], sob_tpc[b], 24, tt_sm,
                                                   need_srf_sm ? std::span<const int>(st_sm) : std::span<const int>{}, f_buf);
                } else {
                    DirectTpcTensor t_sm[7] = {
                        t3(s_S_win[b], DType::F32, 256u, kNumHeads, W),
                        t3(s_S_cmp[b], DType::F32, 512u, kNumHeads, W),
                        t1(use_fixed_sink ? sc_.cur_attn_sink : shared_w_->addr("l2.attn.sink"), DType::F32, kNumHeads),
                        t2(ci_sl, DType::I32, kIdxTopK, uint32_t(kWinSize)),
                        t1(pos_sl, DType::I32, 1),
                        t3(s_P_win[b], DType::BF16, 256u, kNumHeads, W),
                        t3(s_P_cmp[b], DType::BF16, 512u, kNumHeads, W),
                    };
                    const uint32_t ssm[3] = {t_in_sl, uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[7] = {-1, -1, use_fixed_sink ? -1 : 2, ci_sl_tag, pt_mp(15), -1, -1};
                    const int st_sm[3] = {(multi_p && UH < uint32_t(kWinSize)) ? (30 + int(w)) : -1,
                                          (ratio == 1) ? 0 : -1, -1};
                    acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_softmax_split, t_sm, ssm, (uint32_t(kNumHeads) >> 2) * W,
                                                   sob_mme[b], acc_mme[b], sob_tpc[b], 24, tt_sm,
                                                   need_srf_sm ? std::span<const int>(st_sm) : std::span<const int>{}, f_buf);
                }
            };
            auto emit_pv = [&](uint32_t w) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t sl = (w * W) >> 7;
                const uint32_t n_win_calls = W / 8u;
                if (use_fp8_pv) {
                    for (uint32_t k = 0; k < n_win_calls; ++k) {
                        pl.add_mme(mme_p_att_pv_f8_win_,
                                   s_P_win[b] + uint64_t(k) * 512ull * 256ull * 1ull,
                                   s_kv_win_f8[sl],
                                   s_O_win[b] + uint64_t(k) * 512ull * kHeadDim * 2ull,
                                   0, (k == 0) ? sob_tpc[b] : -1, (k == 0) ? acc_tpc[b] : 0u, sob_mme[b],
                                   {-1, -1, -1, -1}, f_buf);
                    }
                    pl.add_mme(*bg_pv, s_P_cmp[b], s_kv_cmp_f8[b], s_O_cmp[b],
                               0, -1, 0u, sob_mme[b], {-1, -1, -1, -1}, f_buf);
                    acc_mme[b] += n_win_calls * mme_p_att_pv_f8_win_.signal_count + bg_pv->signal_count;
                } else {
                    for (uint32_t k = 0; k < n_win_calls; ++k) {
                        pl.add_mme(mme_p_att_pv_512_256_,
                                   s_P_win[b] + uint64_t(k) * 512ull * 256ull * 2ull,
                                   s_kv_win[sl],
                                   s_O_win[b] + uint64_t(k) * 512ull * kHeadDim * 2ull,
                                   0, (k == 0) ? sob_tpc[b] : -1, (k == 0) ? acc_tpc[b] : 0u, sob_mme[b],
                                   {-1, -1, -1, -1}, f_buf);
                    }
                    if (bg_pv) {
                        const uint32_t n_bg = W / bg_B;
                        for (uint32_t g = 0; g < n_bg; ++g) {
                            pl.add_mme(*bg_pv,
                                       s_P_cmp[b] + uint64_t(g * bg_B) * kNumHeads * 512ull * 2ull,
                                       s_kv_cmp[b] + uint64_t(g * bg_B) * 512ull * kHeadDim * 2ull,
                                       s_O_cmp[b] + uint64_t(g * bg_B) * kNumHeads * kHeadDim * 2ull,
                                       0, -1, 0u, sob_mme[b], {-1, -1, -1, -1}, f_buf);
                        }
                        acc_mme[b] += n_win_calls * mme_p_att_pv_512_256_.signal_count + n_bg * bg_pv->signal_count;
                    } else {
                        for (uint32_t g = 0; g < W; ++g) {
                            pl.add_mme(mme_att_pv_64_512_,
                                       s_P_cmp[b] + uint64_t(g) * kNumHeads * 512ull * 2ull,
                                       s_kv_cmp[b] + uint64_t(g) * 512ull * kHeadDim * 2ull,
                                       s_O_cmp[b] + uint64_t(g) * kNumHeads * kHeadDim * 2ull,
                                       0, -1, 0u, sob_mme[b], {-1, -1, -1, -1}, f_buf);
                        }
                        acc_mme[b] += n_win_calls * mme_p_att_pv_512_256_.signal_count + W * mme_att_pv_64_512_.signal_count;
                    }
                }
            };
            auto emit_ir = [&](uint32_t w, bool is_final) {
                const uint32_t b = w & 1u;
                const int f_buf = (b == 0u) ? 3 : 2;
                const uint32_t t_base = w * W;
                const int ssob = is_final ? -1 : sob_ir[b];
                uint32_t cr = 0u;
                if (fuse_pf_o_f8) {
                    DirectTpcTensor t_ir[8] = {
                        t3(s_O_cmp[b], DType::BF16, kHeadDim, kNumHeads, W),
                        t3(s_O_win[b], DType::BF16, kHeadDim, kNumHeads, W),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                        t3(sc_.act_f8, DType::U8, 4096u, hm_att * UT, kOGroups),
                        t3(sc_.dense_x_scale, DType::F32, 64u, UT, kOGroups),
                        use_fp8_pv ? t3(s_o_sc[b], DType::F32, 4u, 16u, W)
                                   : t3(sc_.dense_x_scale, DType::F32, 1u, 1u, 1u),
                    };
                    const uint32_t sir[3] = {UT, h_off + t_base, pf_woa_hilo ? 1u : 0u};
                    const int tt_ir[8] = {-1, -1, -1, -1, pt_mp(12), -1, -1, -1};
                    const int st_ir[3] = {-1, pt_mp(10 + int(w)), -1};
                    cr = sob.add_tpc_into(pl, k_.o_invrope_add_f8, t_ir, sir, uint32_t(kOGroups) * W,
                                          sob_mme[b], acc_mme[b], ssob, 24,
                                          multi_p ? std::span<const int>(tt_ir) : std::span<const int>{},
                                          multi_p ? std::span<const int>(st_ir) : std::span<const int>{}, f_buf);
                } else if (use_fp8_pv) {
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off + t_base) * 4096ull * 2ull, DType::BF16, 4096, W, kOGroups);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UT * 4096u;
                    DirectTpcTensor t_ir[7] = {
                        t3(s_O_cmp[b], DType::BF16, kHeadDim, kNumHeads, W),
                        t3(s_O_win[b], DType::BF16, kHeadDim, kNumHeads, W),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                        t3(s_o_sc[b], DType::F32, 4u, 16u, W),
                        t_ogrp,
                    };
                    const int tt_ir[7] = {-1, -1, -1, -1, pt_mp(12), -1, pt_mp(14)};
                    cr = sob.add_tpc_into(pl, k_.o_invrope_add_tr_sc, t_ir, {}, uint32_t(kNumHeads) * W,
                                          sob_mme[b], acc_mme[b], ssob, 24,
                                          multi_p ? std::span<const int>(tt_ir) : std::span<const int>{}, {}, f_buf);
                } else {
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off + t_base) * 4096ull * 2ull, DType::BF16, 4096, W, kOGroups);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UT * 4096u;
                    DirectTpcTensor t_ir[6] = {
                        t3(s_O_cmp[b], DType::BF16, kHeadDim, kNumHeads, W),
                        t3(s_O_win[b], DType::BF16, kHeadDim, kNumHeads, W),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                        t_ogrp,
                    };
                    const int tt_ir[6] = {-1, -1, -1, -1, pt_mp(12), pt_mp(14)};
                    cr = sob.add_tpc_into(pl, k_.o_invrope_add_tr, t_ir, {}, uint32_t(kNumHeads) * W,
                                          sob_mme[b], acc_mme[b], ssob, 24,
                                          multi_p ? std::span<const int>(tt_ir) : std::span<const int>{}, {}, f_buf);
                }
                if (!is_final) acc_ir[b] += cr;
            };

            // Zero-bubble dual-fence pipeline: ir(w-2) + pk(w) overlap behind pv(w-1) / qk(w-1)!
            emit_pk(0u, sob_win, acc_win);
            emit_qk(0u);
            emit_pk(1u, sob_win, acc_win);
            emit_qk(1u);
            emit_sm(0u);
            emit_pv(0u);
            emit_sm(1u);
            emit_pv(1u);
            for (uint32_t w0 = 2u; w0 < NW; w0 += 2u) {
                const uint32_t w1 = w0 + 1u;
                emit_ir(w0 - 2u, false);
                emit_pk(w0, sob_ir[0], acc_ir[0]);
                emit_qk(w0);
                emit_ir(w1 - 2u, false);
                emit_pk(w1, sob_ir[1], acc_ir[1]);
                emit_qk(w1);
                emit_sm(w0);
                emit_pv(w0);
                emit_sm(w1);
                emit_pv(w1);
            }
            emit_ir(NW - 2u, true);
            emit_ir(NW - 1u, true);
            pl.prepare();
            return plp;
        };

        auto build_att_sparse = [&](int ratio, uint32_t h_off, uint32_t UH, bool multi_p) -> std::unique_ptr<DirectPlan> {
            return can_split_attn ? build_att_sp512_split(ratio, h_off, UH, multi_p)
                                  : build_att_sp640(ratio, h_off, UH, multi_p);
        };
        // 11c. Boost Wave 4A: Unified Q=16/32/64 Union-Gather Big-M (M=1024, N_tile=512) 100%-SRAM FlashAttention!
        //      Eliminates 100% of HBM accumulator spills + 100% of scalar mask HBM loads (4 vector loads/subgroup),
        //      overlaps pack_kv(t+1)||PV(t) and QK(t+1)||acc(t), and skips unused tiles via DirectPlan::set_opt_mask!
        // Guarantee plan_uh * kIdxTopK <= hbm_cap when host_offload is active (and hbm_cap < logical_cap)
        // so single sub-plan remap is mathematically guaranteed NEVER to exhaust HBM hot-row capacity!
        auto safe_hk_uh = [&](uint32_t max_uh, int ratio_k) -> uint32_t {
            if (!kv_.host_offload || kv_.has_prefill_stage()) return max_uh;
            const int hcap = (ratio_k == 2) ? kv_.hbm_cmp_r2 : kv_.hbm_cmp_r1;
            const int lcap = (ratio_k == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1;
            if (hcap >= lcap) return max_uh;
            uint32_t uh = max_uh;
            while (uh > 32u && uh * uint32_t(kIdxTopK) > uint32_t(hcap)) uh >>= 1;
            return uh;
        };
        log_pf_cp("9-10_win_sh768");
        pf.sp640_q_h_loc = can_split_attn ? uint32_t(kNumHeads) : H_loc;
        pf.sp640_has_preunpack = false;
        if (is_big) {
            const bool can_w32_sp = can_split_attn && (pf_attn_fp8_ >= 2) && linear_win && kv_.compact_cmp &&
                                    (mme_p_att_qk_f8_b16_.signal_count > 0) &&
                                    (mme_p_att_qk_f8_win_.signal_count > 0) &&
                                    (mme_p_att_pv_f8_b32_.signal_count > 0) &&
                                    (mme_p_att_pv_f8_win_.signal_count > 0);
            const uint32_t base_uh = dsv41_pf_att_sp_base_uh(cfg_.pf_att_sp_dedup, can_w32_sp,
                                                             rt_.monitor_count(), UT);
            const uint32_t plan_uh = safe_hk_uh(base_uh, 2);
            pf.n_sp640_plans = int(UT / plan_uh);
            pf.sp640_plan_uh = int(plan_uh);
            pf.sp640_wave_w = (can_w32_sp && plan_uh >= 64u && (plan_uh % 64u) == 0u) ? 32u : 16u;
            // Wave 1.5 R1-1: On 4c T=2048, UH=512 (W=32, NW=16) cuts 8->4 dedicated plans -> 0 host sync drains!
            const bool ded_sp640 = dsv41_pf_att_sp_dedup_enabled(cfg_.pf_att_sp_dedup, cfg_.world_size,
                                                                 pf.n_sp640_plans);
            if (ded_sp640) {
                pf.att_sp640_r2 = build_att_sparse(2, 0u, plan_uh, false);
                for (int pp = 1; pp < pf.n_sp640_plans; ++pp) {
                    pf.att_sp640_r2_extra[pp - 1] = build_att_sparse(2, uint32_t(pp) * plan_uh, plan_uh, false);
                }
            } else {
                pf.att_sp640_r2 = build_att_sparse(2, 0u, plan_uh, pf.n_sp640_plans > 1);
            }
            log_pf_cp("11_sp640_r2");
        } else {
            const uint32_t plan_uh = std::min(safe_hk_uh(uint32_t(kWinSize), 2), safe_hk_uh(uint32_t(kWinSize), 1));
            pf.n_sp640_plans = int(UT / plan_uh);
            pf.sp640_plan_uh = int(plan_uh);
            pf.sp640_wave_w = (can_split_attn && pf_attn_fp8_ >= 2 && linear_win && kv_.compact_cmp &&
                               mme_p_att_pv_f8_b32_.signal_count > 0 && plan_uh >= 64u && (plan_uh % 64u) == 0u)
                                  ? 32u : 16u;
            pf.att_sp640_r2 = build_att_sparse(2, 0u, plan_uh, pf.n_sp640_plans > 1);
            log_pf_cp("11_sp640_r2");
            pf.att_sp640_r1 = build_att_sparse(1, 0u, plan_uh, pf.n_sp640_plans > 1);
            log_pf_cp("11_sp640_r1");
        }

        pf.use_union_attn = can_union_attn;
        pf.union_q_blk = u_Q;
        pf.union_max_tiles = u_max_tiles;
        pf.union_last_cmp_a = 0;
        if (can_union_attn) {
            const uint32_t cmp_cap = uint32_t(kv_.pf_cmp_cap(0));
            const uint64_t s_kv_win_base = align256(rt_.sram_base());

            // 1. Union builder plan (runs ONCE per segment on L2, L8, L14; uses 2..8 MiB SRAM hash table!)
            pf.att_union_build = std::make_unique<DirectPlan>(rt_);
            {
                const uint64_t s_ht = align256(rt_.sram_base());
                DirectTpcTensor t_ub[5] = {
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t2(s_ht, DType::I32, 32768u, u_B),
                    t2(sc_.u_keys, DType::I32, 12288u, u_B),
                    t4(sc_.u_bmask, DType::I32, 256u, 24u, u_nsg, u_B),
                    t2(sc_.u_cnt, DType::I32, 64u, u_B),
                };
                const uint32_t sub[2] = {u_Q, u_max_tiles};
                pf.att_union_build->add_tpc_grid(k_.attn_union_build, t_ub, sub, {u_B, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                pf.att_union_build->prepare();
            }

            // 2. Per-128-token-slice shared window KV packer into s_kv_win_base (0.25 MiB SRAM, zero patches!)
            pf.n_union_win = int(UT / 128u);
            for (int sl = 0; sl < pf.n_union_win; ++sl) {
                const uint32_t h_off = uint32_t(sl) * 128u;
                const uint64_t win_addr = my_win_base + uint64_t(h_off) * kHeadDim * 2ull;
                const uint64_t pos_sl = sc_.pos_buf + uint64_t(h_off) * 4ull;
                pf.att_union_win[sl] = std::make_unique<DirectPlan>(rt_);
                const uint32_t spkw[4] = {3u, 0u, 0u, uint32_t(kWinSize) | (1u << 16)};
                DirectTpcTensor t_pkw[5] = {
                    t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                    t3(win_addr, DType::BF16, kHeadDim, kWinCap, 1),
                    t2(sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull, DType::I32, kIdxTopK, 128u),
                    t1(pos_sl, DType::I32, 1),
                    t3(s_kv_win_base, DType::BF16, kHeadDim, 256u, 1u),
                };
                pf.att_union_win[sl]->add_tpc_grid(k_.mme_attn_pack_kv, t_pkw, spkw, {256u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                pf.att_union_win[sl]->prepare();
            }

            // 3. Single reusable patched 100%-SRAM dynamic-tile (opt_mask!) Union Attention plan (saves ~62-96 MiB code_pool!):
            //    Addr tags: 0=cmp_kv, 1=cmp_sc, 2=attn_sink, 3=pos_sl, 4=pos_blk, 5=o_grp_blk,
            //               10..13=q_blk+sg*16*64*512*2, 20..27=q_blk+(sg*16+k*8)*64*512*2.
            //    SRF tags:  0=b_idx, 1=t_in_sl.
            //    Total SRAM <= 36.25 MiB (Q=64), 18.75 MiB (Q=32), 10.0 MiB (Q=16) << 47 MiB!
            auto build_att_union_blk = [&]() -> std::unique_ptr<DirectPlan> {
                auto plp = std::make_unique<DirectPlan>(rt_);
                auto& pl = *plp;
                const uint32_t b_idx = 0u;
                const uint32_t t_blk = 0u;
                const uint32_t t_in_sl = 0u;
                const uint64_t pos_sl = sc_.pos_buf;
                const uint64_t pos_blk = sc_.pos_buf;
                const uint64_t q_blk_addr = sc_.q;

                uint64_t sp = align256(s_kv_win_base + 256ull * kHeadDim * 2ull);
                const uint64_t s_kv_cmp[2] = {sp, align256(sp + 512ull * kHeadDim * 2ull)};
                sp = align256(s_kv_cmp[1] + 512ull * kHeadDim * 2ull);
                const uint64_t s_O_acc = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * kHeadDim * 4ull);
                const uint64_t s_ml    = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * 64ull * 4ull);
                const uint64_t s_S_win = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * 256ull * 4ull);
                const uint64_t s_P_win = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * 256ull * 2ull);
                const uint64_t s_O_win = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * kHeadDim * 2ull);
                const uint64_t s_S_cmp = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * 512ull * 4ull);
                const uint64_t s_P_cmp = sp; sp = align256(sp + uint64_t(u_nsg) * 1024ull * 512ull * 2ull);
                const uint64_t s_O_tmp = sp;

                const uint32_t c_qk_cmp = u_nsg * mme_p_att_qk_1024_512_.signal_count;
                const uint32_t c_pv_cmp = u_nsg * mme_p_att_pv_1024_512_.signal_count;
                const uint32_t c_qk0 = c_qk_cmp + 2u * u_nsg * mme_p_att_qk_512_256_.signal_count;
                const uint32_t c_pv0 = c_pv_cmp + 2u * u_nsg * mme_p_att_pv_512_256_.signal_count;

                auto emit_pack = [&](uint32_t ti) {
                    const int sob_t = int(2u * ti);
                    DirectTpcTensor t_pk[5] = {
                        t3(kv_.cmp_addr(0, 0), DType::U8, 256u, cmp_cap, 1),
                        t3(kv_.cmp_sc_addr(0, 0), DType::U8, 32u, cmp_cap, 1),
                        t2(sc_.u_keys, DType::I32, 12288u, u_B),
                        t2(sc_.u_cnt, DType::I32, 64u, u_B),
                        t3(s_kv_cmp[ti & 1u], DType::BF16, kHeadDim, 512u, 1u),
                    };
                    const uint32_t spk[2] = {b_idx, ti};
                    const int tt_pk[5] = {0, 1, -1, -1, -1};
                    const int st_pk[2] = {0, -1};
                    pl.add_tpc_grid(k_.attn_union_pack_kv_f4, t_pk, spk, {512u, 1, 1, 1, 1},
                                    0, 24, -1, 0u, sob_t, 0xa, tt_pk, 0u, st_pk);
                };
                auto emit_qk = [&](uint32_t ti) {
                    const int sob_t = int(2u * ti);
                    const int sob_m = int(2u * ti + 1u);
                    // Emit full-engine (engine_mask=3) 1024x512 FIRST so BOTH MME0 and MME2 wait on pack(ti)!
                    for (uint32_t sg = 0u; sg < u_nsg; ++sg) {
                        pl.add_mme(mme_p_att_qk_1024_512_,
                                   q_blk_addr + uint64_t(sg) * 16ull * kNumHeads * kHeadDim * 2ull,
                                   s_kv_cmp[ti & 1u],
                                   s_S_cmp + uint64_t(sg) * 1024ull * 512ull * 4ull,
                                   0, (sg == 0u) ? sob_t : -1, (sg == 0u) ? 24u : 0u, sob_m,
                                   {10 + int(sg), -1, -1, -1});
                    }
                    if (ti == 0u) {
                        for (uint32_t sg = 0u; sg < u_nsg; ++sg) {
                            for (uint32_t k = 0u; k < 2u; ++k) {
                                pl.add_mme(mme_p_att_qk_512_256_,
                                           q_blk_addr + uint64_t(sg * 16u + k * 8u) * kNumHeads * kHeadDim * 2ull,
                                           s_kv_win_base,
                                           s_S_win + uint64_t(sg * 2u + k) * 512ull * 256ull * 4ull,
                                           0, -1, 0u, sob_m,
                                           {20 + int(sg * 2u + k), -1, -1, -1});
                            }
                        }
                    }
                };
                auto emit_sm = [&](uint32_t ti) {
                    const int sob_t = int(2u * ti);
                    const int sob_m = int(2u * ti + 1u);
                    const uint32_t w_tgt = (ti == 0u) ? c_qk0 : c_qk_cmp;
                    const bool use_fixed_sink = (sc_.cur_attn_sink != 0);
                    DirectTpcTensor t_sm[9] = {
                        t3(s_S_win, DType::F32, 256u, 1024u, u_nsg),
                        t3(s_S_cmp, DType::F32, 512u, 1024u, u_nsg),
                        t1(use_fixed_sink ? sc_.cur_attn_sink : shared_w_->addr("l2.attn.sink"), DType::F32, kNumHeads),
                        t4(sc_.u_bmask, DType::I32, 256u, 24u, u_nsg, u_B),
                        t2(sc_.u_cnt, DType::I32, 64u, u_B),
                        t1(pos_sl, DType::I32, 1),
                        t3(s_P_win, DType::BF16, 256u, 1024u, u_nsg),
                        t3(s_P_cmp, DType::BF16, 512u, 1024u, u_nsg),
                        t3(s_ml, DType::F32, 64u, 1024u, u_nsg),
                    };
                    const uint32_t ssm[5] = {b_idx, t_in_sl, uint32_t(kWinSize), ti, f32_bits(kAttnScale)};
                    const int tt_sm0[9] = {-1, -1, use_fixed_sink ? -1 : 2, -1, -1, 3, -1, -1, -1};
                    const int st_sm[5] = {0, 1, -1, -1, -1};
                    pl.add_tpc_grid(k_.attn_union_sm, t_sm, ssm, {1024u * u_nsg, 1, 1, 1, 1},
                                    0, 24, sob_m, w_tgt, sob_t, 0xa,
                                    (ti == 0u) ? std::span<const int>(tt_sm0, 9) : std::span<const int>{},
                                    0u, st_sm);
                };
                auto emit_pv = [&](uint32_t ti) {
                    const int sob_t = int(2u * ti);
                    const int sob_m = int(2u * ti + 1u);
                    // Emit full-engine (engine_mask=3) 1024x512 FIRST so BOTH MME0 and MME2 wait on sm(ti)!
                    for (uint32_t sg = 0u; sg < u_nsg; ++sg) {
                        pl.add_mme(mme_p_att_pv_1024_512_,
                                   s_P_cmp + uint64_t(sg) * 1024ull * 512ull * 2ull,
                                   s_kv_cmp[ti & 1u],
                                   s_O_tmp + uint64_t(sg) * 1024ull * kHeadDim * 2ull,
                                   0, (sg == 0u) ? sob_t : -1, (sg == 0u) ? 48u : 0u, sob_m);
                    }
                    if (ti == 0u) {
                        for (uint32_t sg = 0u; sg < u_nsg; ++sg) {
                            for (uint32_t k = 0u; k < 2u; ++k) {
                                pl.add_mme(mme_p_att_pv_512_256_,
                                           s_P_win + uint64_t(sg * 2u + k) * 512ull * 256ull * 2ull,
                                           s_kv_win_base,
                                           s_O_win + uint64_t(sg * 2u + k) * 512ull * kHeadDim * 2ull,
                                           0, -1, 0u, sob_m);
                            }
                        }
                    }
                };
                auto emit_acc = [&](uint32_t ti) {
                    const int sob_m = int(2u * ti + 1u);
                    const uint32_t w_tgt = (ti == 0u) ? (c_qk0 + c_pv0) : (c_qk_cmp + c_pv_cmp);
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(t_blk) * 4096ull * 2ull,
                                                DType::BF16, 4096u, u_Q, kOGroups);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UT * 4096u;
                    DirectTpcTensor t_ac[9] = {
                        t3(s_O_tmp, DType::BF16, kHeadDim, 1024u, u_nsg),
                        t3(s_O_win, DType::BF16, kHeadDim, 1024u, u_nsg),
                        t3(s_O_acc, DType::F32, kHeadDim, 1024u, u_nsg),
                        t3(s_ml, DType::F32, 64u, 1024u, u_nsg),
                        t2(sc_.u_cnt, DType::I32, 64u, u_B),
                        rope_tensor(cos_cmp, rope_, 0x3f800000u),
                        rope_tensor(sin_cmp, rope_),
                        t1(pos_blk, DType::I32, u_Q),
                        t_ogrp,
                    };
                    const uint32_t sac[2] = {b_idx, ti};
                    const int tt_ac[9] = {-1, -1, -1, -1, -1, -1, -1, 4, 5};
                    const int st_ac[2] = {0, -1};
                    pl.add_tpc_grid(k_.attn_union_acc, t_ac, sac, {1024u * u_nsg, 1, 1, 1, 1},
                                    0, 24, sob_m, w_tgt, -1, 0xa, tt_ac, 0u, st_ac);
                };

                // Overlapped zero-hazard schedule: pack(t+1)||PV(t) and QK(t+1)||acc(t)!
                pl.set_opt_id(0);
                emit_pack(0u);
                emit_qk(0u);
                emit_sm(0u);
                emit_pv(0u);
                for (uint32_t ti = 1u; ti < u_max_tiles; ++ti) {
                    pl.set_opt_id(int(ti));
                    emit_pack(ti);
                    pl.set_opt_id(int(ti - 1u));
                    emit_acc(ti - 1u);
                    pl.set_opt_id(int(ti));
                    emit_qk(ti);
                    emit_sm(ti);
                    emit_pv(ti);
                }
                pl.set_opt_id(int(u_max_tiles - 1u));
                emit_acc(u_max_tiles - 1u);
                pl.set_opt_id(-1);
                pl.prepare();
                return plp;
            };

            pf.n_union_blk = int(u_B);
            pf.att_union_blk[0] = build_att_union_blk();
        }
        log_pf_cp("11c_union");

        // 12. post_attn (tags: 0..7=woa_grp, 8=wob, 9=hc_ffn_fn, 10=hc_ffn_scale, 11=hc_ffn_base, 12=ffn_norm, 13=f8_woa_scale, 14=f8_wob_scale)
        const bool sh13_varies = per_layer_dense_active && ((dense_hilo_var_bits_ & kDenseHiloBitSh13) != 0);
        const bool fuse_sh_ep = cfg_.epilogue_f8_fuse && use_s64 && use_fp8_shared_expert_ && !plan_tp4_attn &&
                                ((!pf_sh_hilo) || sh13_varies);
        pf.shared_fused_epilogue = fuse_sh_ep;
        auto build_post_attn = [&](bool woa_hilo_v, bool wob_hilo_v) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            SobTracker sob;
            auto& pl = *plp;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            const uint32_t hm = woa_hilo_v ? 2u : 1u;
            const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
            const uint64_t a_grp_bytes = uint64_t(UT) * 4096ull * (use_hbm_fp8_dense_ ? hm : 2ull);
            const uint64_t c_grp_bytes = uint64_t(UT) * kOLora * 2ull * (use_hbm_fp8_dense_ ? hm : 1ull);
            if (use_hbm_fp8_dense_ && !fuse_pf_o_f8) {
                DirectTpcTensor t_of8[3] = {
                    t3(sc_.o_grp, DType::BF16, 4096, UT, G_loc),
                    t3(sc_.act_f8, DType::U8, 4096, hm * UT, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                };
                sob.add_tpc(pl, woa_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_of8, {}, G_loc * UT);
            }
            const uint64_t o_in_base = use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.o_grp;
            const F8TiledPick woa_pick = use_hbm_fp8_dense_
                                             ? pick_f8_tiled(f8_woa_, hm * UT)
                                             : F8TiledPick{&tm_woa, big_m_slices, 512u};
            const uint32_t woa_n_slices = woa_pick.slices;
            const uint64_t woa_a_slice = uint64_t(woa_pick.slice_rows) * 4096ull * (use_hbm_fp8_dense_ ? 1ull : 2ull);
            const uint64_t woa_c_slice = uint64_t(woa_pick.slice_rows) * (use_hbm_fp8_dense_ ? uint64_t(kOLora) : uint64_t(G_loc * kOLora)) * 2ull;
            const int s_woa = sob.next_sob++;
            for (int gr = 0; gr < int(G_loc); ++gr) {
                const uint64_t c_dst = use_hbm_fp8_dense_
                                           ? (sc_.o_proj_grp + uint64_t(gr) * c_grp_bytes)
                                           : (sc_.o_proj + uint64_t(gr) * uint64_t(kOLora) * 2ull);
                emit_mme_tiled(sob, pl, *woa_pick.tmpl,
                               o_in_base + uint64_t(gr) * a_grp_bytes,
                               bf16_woa_addr_[0] + uint64_t(gr) * kWoaGrpW,
                               c_dst,
                               woa_n_slices, woa_a_slice, woa_c_slice,
                               (gr == 0 && use_hbm_fp8_dense_ && !fuse_pf_o_f8) ? sob.last_sob : -1,
                               (gr == 0 && use_hbm_fp8_dense_ && !fuse_pf_o_f8) ? sob.last_credits : 0u,
                               s_woa, {-1, gr, -1, -1});
            }
            sob.last_sob = s_woa;
            sob.last_credits = woa_pick.tmpl->signal_count * G_loc * woa_n_slices;

            const uint32_t hm_wob = wob_hilo_v ? 2u : 1u;
            if (use_hbm_fp8_dense_) {
                DirectTpcTensor t_wq[5] = {
                    t3(sc_.o_proj_grp, DType::BF16, kOLora, hm * UT, G_loc),
                    t2(f8_woa_scale_addr_[0], DType::F32, kOLora, G_loc),
                    t2(sc_.dense_x_scale, DType::F32, 64, G_loc * UT),
                    t2(sc_.act_f8, DType::U8, Wob_K, hm_wob * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t s_wq[1] = {4u | (woa_hilo_v ? 1u : 0u) | (wob_hilo_v ? 2u : 0u)};
                const int tt_wq[5] = {-1, 13, -1, -1, -1};
                sob.add_tpc(pl, k_.woa_rescale_quant, t_wq, s_wq, UT, false, -2, 0, 24, tt_wq);
            }
            const F8TiledPick wob_pick = use_hbm_fp8_dense_
                                             ? pick_f8_tiled(g_wob, hm_wob * UT)
                                             : F8TiledPick{&tm_wob, big_m_slices, 512u};
            const uint32_t wob_slices = wob_pick.slices;
            const uint64_t wob_dst = (plan_tp4_attn && !use_hbm_fp8_dense_) ? sc_.attn_out_part : sc_.attn_out;
            const bool wob_is_final = plan_tp4_attn && !use_hbm_fp8_dense_;
            if (wob_slices > 1u) {
                const int s_wob = wob_is_final ? -1 : sob.next_sob++;
                const uint64_t wob_a_slice = uint64_t(wob_pick.slice_rows) * Wob_K * (use_hbm_fp8_dense_ ? 1ull : 2ull);
                const uint64_t wob_c_slice = uint64_t(wob_pick.slice_rows) * kDim * 2ull;
                const uint32_t c_wob = emit_mme_tiled(sob, pl, *wob_pick.tmpl,
                                                      use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.o_proj,
                                                      bf16_wob_addr_[0], wob_dst,
                                                      wob_slices, wob_a_slice, wob_c_slice,
                                                      sob.last_sob, sob.last_credits, s_wob, {-1, 8, -1, -1});
                if (!wob_is_final) {
                    sob.last_sob = s_wob;
                    sob.last_credits = c_wob;
                }
            } else {
                sob.add_mme(pl, *wob_pick.tmpl, use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.o_proj, bf16_wob_addr_[0], wob_dst,
                            wob_is_final, -2, 0, {-1, 8, -1, -1});
            }

            if (plan_tp4_attn) {
                if (use_hbm_fp8_dense_) {
                    DirectTpcTensor t_wr[4] = {
                        t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UT),
                        t1(f8_wob_scale_addr_[0], DType::F32, kDim),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                        t2(sc_.attn_out_part, DType::BF16, kDim, UT),
                    };
                    const uint32_t s_wr[1] = {wob_hilo_v ? 1u : 0u};
                    const int tt_wr[4] = {-1, 14, -1, -1};
                    sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true, -2, 0, 24, tt_wr);
                }
                pl.prepare();
            } else {
                if (use_hbm_fp8_dense_) {
                    DirectTpcTensor t_hp[8] = {
                        t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UT),
                        t2(sc_.attn_out, DType::BF16, kDim, UT),
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t2(sc_.hc_post, DType::F32, 4, UT),
                        t2(sc_.hc_comb, DType::F32, use_s64 ? UT : 16u, use_s64 ? 16u : UT),
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t1(f8_wob_scale_addr_[0], DType::F32, kDim),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    };
                    const uint32_t s_hp[2] = {use_s64 ? 8u : 0u, wob_hilo_v ? 1u : 0u};
                    const int tt_hp[8] = {
                        -1, -1, ttag(TboPatchTag::kH), ttag(TboPatchTag::kHcPost),
                        ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kH), 14, -1
                    };
                    sob.add_tpc(pl, k_.hc_post_f8, t_hp, s_hp, 40u * UT, false, -2, 0, 24, tt_hp);
                } else {
                    DirectTpcTensor t_hp[6] = {
                        t2(sc_.attn_out, DType::BF16, kDim, UT),
                        t2(sc_.attn_out, DType::BF16, kDim, UT),
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t2(sc_.hc_post, DType::F32, 4, UT),
                        t2(sc_.hc_comb, DType::F32, use_s64 ? UT : 16u, use_s64 ? 16u : UT),
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                    };
                    const uint32_t s_hp[1] = {use_s64 ? 8u : 0u};
                    const int tt_hp[6] = {
                        -1, -1, ttag(TboPatchTag::kH), ttag(TboPatchTag::kHcPost),
                        ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kH)
                    };
                    sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT, false, -2, 0, 24,
                                tbo_tag ? std::span<const int>(tt_hp, 6) : std::span<const int>{});
                }

                if (use_mme_hcmix) {
                    if (hcmix_slices > 1u) {
                        const int s_hc = sob.next_sob++;
                        const uint32_t c_hc = emit_mme_tiled(sob, pl, tm_hcmix, sc_.h, bf16_hc_ffn_fn_[0], sc_.hc_mixes,
                                                             hcmix_slices, 512ull * 4ull * kDim * 2ull, 512ull * 24ull * 4ull,
                                                             sob.last_sob, sob.last_credits, s_hc,
                                                             {ttag(TboPatchTag::kH), 9, -1, -1});
                        sob.last_sob = s_hc;
                        sob.last_credits = c_hc;
                    } else {
                        sob.add_mme(pl, tm_hcmix, sc_.h, bf16_hc_ffn_fn_[0], sc_.hc_mixes,
                                    false, -2, 0, {ttag(TboPatchTag::kH), 9, -1, -1});
                    }
                } else {
                    DirectTpcTensor t_mp[3] = {
                        t2(sc_.h, DType::BF16, 4 * kDim, UT),
                        t2(shared_w_->addr("l0.hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                        t2(sc_.hc_mixes, DType::F32, 24, UT),
                    };
                    const uint32_t s_mp[1] = {f32_bits(kNormEps)};
                    const int tt_mp[3] = {ttag(TboPatchTag::kH), 9, -1};
                    sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * ((UT + 5u) / 6u), false, -2, 0, 24, tt_mp);
                }

                if (use_s64) {
                    DirectTpcTensor t_sk[12] = {
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t2(sc_.pre_mix_b, DType::F32, 4, UT),
                        t2(sc_.hc_mixes, DType::F32, 24, UT),
                        t1(shared_w_->addr("l0.hc_ffn.scale"), DType::F32, 3),
                        t1(shared_w_->addr("l0.hc_ffn.base"), DType::F32, 24),
                        t1(shared_w_->addr("l0.ffn_norm"), DType::BF16, kDim),
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(sc_.pre_mix_a, DType::F32, 4, UT),
                        t2(sc_.hc_post, DType::F32, 4, UT),
                        t2(sc_.hc_comb, DType::F32, UT, 16),
                        t2(sc_.x_ffn_f8 ? sc_.x_ffn_f8 : sc_.x_norm, DType::U8, kDim, UT),
                        t2(sc_.sh_x_scale ? sc_.sh_x_scale : sc_.pre_mix_a, DType::F32, 64, UT),
                    };
                    const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                              (use_mme_hcmix ? 0x100u : 0u) | (fuse_sh_ep ? 0x400u : 0u)};
                    const int tt_sk[12] = {
                        ttag(TboPatchTag::kH), -1, -1, 10, 11, 12,
                        ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kPreMixA),
                        ttag(TboPatchTag::kHcPost), ttag(TboPatchTag::kHcComb),
                        sc_.x_ffn_f8 ? ttag(TboPatchTag::kXFfnF8) : ttag(TboPatchTag::kXNorm),
                        sc_.sh_x_scale ? ttag(TboPatchTag::kShXScale) : ttag(TboPatchTag::kPreMixA)
                    };
                    // On sp4_only, defer FFN sinkhorn_64lane into shared_dn[db] (overlapped 100% with sh2 MME + ReduceScatter!)
                    sob.add_tpc(pl, k_.hc_pre_norm_s64, t_sk, s_sk, UT, /*is_final=*/sp4_only, -2, 0, 24, tt_sk);
                    if (!sp4_only) {
                        DirectTpcTensor t_sh[2] = {
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                        };
                        const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                        const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                        sob.add_tpc(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u, true, -2, 0, 24,
                                    tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
                    }
                } else {
                    DirectTpcTensor t_sk[10] = {
                        t3(sc_.h, DType::BF16, kDim, 4, UT),
                        t2(sc_.pre_mix_b, DType::F32, 4, UT),
                        t2(sc_.hc_mixes, DType::F32, 24, UT),
                        t1(shared_w_->addr("l0.hc_ffn.scale"), DType::F32, 3),
                        t1(shared_w_->addr("l0.hc_ffn.base"), DType::F32, 24),
                        t1(shared_w_->addr("l0.ffn_norm"), DType::BF16, kDim),
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(sc_.pre_mix_a, DType::F32, 4, UT),
                        t2(sc_.hc_post, DType::F32, 4, UT),
                        t2(sc_.hc_comb, DType::F32, 16, UT),
                    };
                    const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
                    const int tt_sk[10] = {
                        ttag(TboPatchTag::kH), -1, -1, 10, 11, 12,
                        ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kPreMixA),
                        ttag(TboPatchTag::kHcPost), ttag(TboPatchTag::kHcComb)
                    };
                    sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, true, -2, 0, 24, tt_sk);
                }
                pl.prepare();
            }
            return plp;
        };
        pf.post_attn = build_post_attn(pf_woa_hilo, pf_wob_hilo);
        for (int k = 0; k < 4; ++k) pf.post_attn_var[k].reset();
        if (per_layer_dense_active && ((dense_hilo_var_bits_ & (kDenseHiloBitWoa | kDenseHiloBitWob)) != 0)) {
            uint8_t used_pa = 0u;
            for (int l = 0; l < 40; ++l) {
                const uint8_t m = layer_hilo_mask_[size_t(l)];
                const int k = (((m & kDenseHiloBitWoa) != 0) ? 2 : 0) | (((m & kDenseHiloBitWob) != 0) ? 1 : 0);
                used_pa |= uint8_t(1u << k);
            }
            for (int k = 0; k < 4; ++k) {
                if ((used_pa & uint8_t(1u << k)) == 0) continue;
                pf.post_attn_var[k] = build_post_attn((k & 2) != 0, (k & 1) != 0);
            }
        }
        if (plan_tp4_attn) {
            // 12b. TP4 post_attn_b (after Attn AllReduce or AllGather(attn_out_part -> attn_out), tags: 0=hc_ffn_fn, 1=hc_ffn_scale, 2=hc_ffn_base, 3=ffn_norm)
            const bool pf_tp4_ag = use_tp4_dense_ && !is_dp2_tp4() && !sp4_only && tp4_use_ag(chunk_T);
            pf.post_attn_b = std::make_unique<DirectPlan>(rt_);
            SobTracker sob;
            auto& pl = *pf.post_attn_b;
            if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
            DirectTpcTensor t_hp[6] = {
                pf_tp4_ag ? t3(sc_.attn_out, DType::BF16, kDim, UT, uint32_t(cfg_.world_size))
                          : t2(sc_.attn_out, DType::BF16, kDim, UT),
                t2(sc_.attn_out, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, use_s64 ? UT : 16u, use_s64 ? 16u : UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
            };
            const uint32_t s_hp[1] = {(use_s64 ? 8u : 0u) | (pf_tp4_ag ? 4u : 0u)};
            sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
            if (use_mme_hcmix) {
                if (hcmix_slices > 1u) {
                    const int s_hc = sob.next_sob++;
                    const uint32_t c_hc = emit_mme_tiled(sob, pl, tm_hcmix, sc_.h, bf16_hc_ffn_fn_[0], sc_.hc_mixes,
                                                         hcmix_slices, 512ull * 4ull * kDim * 2ull, 512ull * 24ull * 4ull,
                                                         sob.last_sob, sob.last_credits, s_hc, {-1, 0, -1, -1});
                    sob.last_sob = s_hc;
                    sob.last_credits = c_hc;
                } else {
                    sob.add_mme(pl, tm_hcmix, sc_.h, bf16_hc_ffn_fn_[0], sc_.hc_mixes,
                                false, -2, 0, {-1, 0, -1, -1});
                }
            } else {
                DirectTpcTensor t_mp[3] = {
                    t2(sc_.h, DType::BF16, 4 * kDim, UT),
                    t2(shared_w_->addr("l0.hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                    t2(sc_.hc_mixes, DType::F32, 24, UT),
                };
                const uint32_t s_mp[1] = {f32_bits(kNormEps)};
                const int tt_mp[3] = {-1, 0, -1};
                sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * ((UT + 5u) / 6u), false, -2, 0, 24, tt_mp);
            }
            if (use_s64) {
                DirectTpcTensor t_sk[12] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_mixes, DType::F32, 24, UT),
                    t1(shared_w_->addr("l0.hc_ffn.scale"), DType::F32, 3),
                    t1(shared_w_->addr("l0.hc_ffn.base"), DType::F32, 24),
                    t1(shared_w_->addr("l0.ffn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                    t2(sc_.x_ffn_f8 ? sc_.x_ffn_f8 : sc_.x_norm, DType::U8, kDim, UT),
                    t2(sc_.sh_x_scale ? sc_.sh_x_scale : sc_.pre_mix_a, DType::F32, 64, UT),
                };
                const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), use_mme_hcmix ? 0x100u : 0u};
                const int tt_sk[12] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.hc_pre_norm_s64, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);
                DirectTpcTensor t_sh[2] = {
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                    t2(sc_.hc_comb, DType::F32, UT, 16),
                };
                const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                sob.add_tpc(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u, /*is_final=*/true, -2, 0, 24);
            } else {
                DirectTpcTensor t_sk[10] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_mixes, DType::F32, 24, UT),
                    t1(shared_w_->addr("l0.hc_ffn.scale"), DType::F32, 3),
                    t1(shared_w_->addr("l0.hc_ffn.base"), DType::F32, 24),
                    t1(shared_w_->addr("l0.ffn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                };
                const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
                const int tt_sk[10] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/true, -2, 0, 24, tt_sk);
            }
            pl.prepare();
        }
        log_pf_cp("12_post_attn");

        // 13. MoE for C1: 8-card full HBM FP8 DynMME OR 4-card DP4xEP4 Hybrid (Promoted HBM FP8 + SRAM Ping-Pong)
        {
            const uint32_t dyn_m_cap = sram_m_cap;
            const bool pf_f8_143 = use_moe_fp8_143_;
            const bool pf_w2_hilo = use_moe_w2_hilo_;
            const uint32_t dyn_m_cap_w2 = pf_w2_hilo ? (2u * dyn_m_cap) : dyn_m_cap;
            const uint32_t e_loc_u = uint32_t(e_loc);
            const uint32_t F_loc = uint32_t(moe_inter_dim());
            const uint32_t e_half = (pf.use_sram_moe || use_tp_moe()) ? (e_loc_u / 2u) : 16u;
            const uint32_t c1_mpt = is256 ? 16u : 8u;
            const uint64_t y_out_addr = (cfg_.world_size > 1 && comm_) ? sc_.y_moe_part : sc_.y_moe_sum;
            const uint64_t y13_stride = uint64_t(dyn_m_cap) * uint64_t(2u * F_loc) * 2ull;
            const uint64_t a_stride   = uint64_t(dyn_m_cap_w2) * uint64_t(F_loc);
            const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
            const uint32_t sw_hilo_bit = pf_w2_hilo ? 0x100u : 0u;
            const uint32_t rd_hilo_bit = pf_w2_hilo ? 0x200u : 0u;
            const bool pf_f32 = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
            const DType y_out_dt = pf_f32 ? DType::F32 : DType::BF16;
            const uint32_t rd_f32_bit = pf_f32 ? 0x400u : 0u;
            const uint32_t par_shift = use_tp_moe() ? ((dyn_m_cap >= 32u) ? 1u : 0u)
                                                    : ((dyn_m_cap >= 32u) ? 2u : 1u);
            const uint32_t p_step = 1u << par_shift;

            if (pf.use_flat_moe) {
                if (!sp4_only) {
                    uint64_t s_cnt = 0, s_hits = 0;
                    uint32_t cnt_stride = 128u;
                    sram_route_addrs(rt_.sram_base(), /*high_sram=*/pf.use_sram_moe, s_cnt, s_hits, cnt_stride, e_loc_u);
                    const bool pf_flat_w2_hilo = use_moe_fp8_143_ && any_w2_hilo_any(/*is_prefill=*/true);
                    const uint32_t flat_max_rows = sc_.moe_flat_max_rows;
                    const uint32_t flat_max_rows_1p = sc_.moe_flat_max_rows_1p;
                    const uint32_t flat_w2_rows = pf_flat_w2_hilo ? (2u * flat_max_rows) : flat_max_rows;
                    const uint32_t flat_rd_hilo_bit = pf_flat_w2_hilo ? 0x200u : 0u;

                    pf.moe_route_c1 = std::make_unique<DirectPlan>(rt_);
                    {
                        SobTracker sob;
                        auto& pl = *pf.moe_route_c1;
                        const int s_gate = sob.next_sob++;
                        pl.add_mme(tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
                                   -1, 0, s_gate, {-1, 0, -1, -1});
                        const int s_ready = sob.next_sob++;
                        uint32_t cred_ready = 0;
                        if (use_moe_fp8_143_) {
                            DirectTpcTensor t_cast[3] = {
                                t2(sc_.x_norm, DType::BF16, kDim, UT),
                                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                            };
                            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_ready);
                        } else {
                            DirectTpcTensor t_cast[2] = {
                                t2(sc_.x_norm, DType::BF16, kDim, UT),
                                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            };
                            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_ready);
                        }
                        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};
                        if (ep4_eplb_active_) {
                            DirectTpcTensor t_rg[6] = {
                                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                                t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t2(sc_.top_w, DType::F32, kTopK, UT),
                                t2(sc_.idx_glob, DType::I32, kTopK, UT),
                            };
                            const int tt_rg[6] = {-1, 1, 2, -1, -1, -1};
                            cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT,
                                                           s_gate, tm_gate.signal_count, s_ready, 24, tt_rg);
                        } else {
                            DirectTpcTensor t_rg[5] = {
                                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t2(sc_.top_w, DType::F32, kTopK, UT),
                                t2(sc_.idx_glob, DType::I32, kTopK, UT),
                            };
                            const int tt_rg[5] = {-1, 1, -1, -1, -1};
                            cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT,
                                                           s_gate, tm_gate.signal_count, s_ready, 24, tt_rg);
                        }
                        sob.last_sob = s_ready;
                        sob.last_credits = cred_ready;
                        DirectTpcTensor t_rp[5] = {
                            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_cnt, DType::I32, 1u, 1u, 1u),
                            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                            t1(sc_.tok_active, DType::I32, 1u),
                        };
                        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16)};
                        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
                        pl.prepare();
                    }

                    pf.moe_gather_flat_c1 = std::make_unique<DirectPlan>(rt_);
                    {
                        const uint32_t gather_rows_c1 = std::max(flat_max_rows, flat_max_rows_1p);
                        DirectTpcTensor t_gf[10] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t2(sc_.idx_local, DType::I32, kTopK, UT),
                            t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                            t2(sc_.moe_x_exp, DType::U8, kDim, gather_rows_c1),
                            t2(sc_.moe_exp_tw, DType::F32, 64u, gather_rows_c1),
                            t2(sc_.moe_exp_sx, DType::F32, 64u, gather_rows_c1),
                            t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                        };
                        const uint32_t s_gf[1] = {uint32_t(kTopK) | (4u << 8) | (e_loc_u << 12)};
                        pf.moe_gather_flat_c1->add_tpc_grid(k_.moe_gather_flat_f8, t_gf, s_gf, {24u, 1, 1, 1, 1},
                                                            0, 24, -1, 0, -1);
                        pf.moe_gather_flat_c1->prepare();
                    }

                    const bool do_1cat_c1 = !use_tp4_dense_ && use_pf_1cat_moe_;
                    const uint32_t flat_1cat_c1 = do_1cat_c1 ? 0x800u : 0u;
                    const uint32_t g_sh_c1 = (UT >= 256u) ? 0u : ((UT >= 48u) ? 1u : 0u);
                    auto build_flat_red_c1 = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                        out_pl = std::make_unique<DirectPlan>(rt_);
                        if (use_moe_fp8_143_) {
                            DirectTpcTensor t_rd[7] = {
                                t2(sc_.moe_y_w2, DType::BF16, kDim, flat_w2_rows),
                                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                                t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                                t2(y_out_addr, y_out_dt, kDim, UT),
                                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                            };
                            const uint32_t s_rd[2] = {g_sh_c1 | (accum ? 0x100u : 0u) | flat_rd_hilo_bit | rd_f32_bit | flat_1cat_c1, uint32_t(-1)};
                            out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UT << g_sh_c1, 1, 1, 1, 1},
                                                 0, 24, -1, 0, -1);
                        } else {
                            DirectTpcTensor t_rd[4] = {
                                t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                                t2(y_out_addr, y_out_dt, kDim, UT),
                            };
                            const uint32_t s_rd[1] = {g_sh_c1 | (accum ? 0x100u : 0u) | rd_f32_bit | flat_1cat_c1};
                            out_pl->add_tpc_grid(k_.moe_reduce_flat_h8, t_rd, s_rd, {UT << g_sh_c1, 1, 1, 1, 1},
                                                 0, 24, -1, 0, -1);
                        }
                        out_pl->prepare();
                    };
                    build_flat_red_c1(pf.moe_reduce_flat_c1, false);
                    build_flat_red_c1(pf.moe_reduce_flat_acc_c1, true);
                    if (layer_wht64_mask_ != 0ull && use_moe_fp8_143_) {
                        // Wave 3A code_pool slimming: reuse pf.moe_gather_flat_c1 (sized to max(flat_max_rows, flat_max_rows_1p)).
                        pf.moe_gather_flat_c1_wht64.reset();
                        auto build_flat_red_c1_wht64 = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                            out_pl = std::make_unique<DirectPlan>(rt_);
                            DirectTpcTensor t_rd[7] = {
                                t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows_1p),
                                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                                t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows_1p),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                                t2(y_out_addr, y_out_dt, kDim, UT),
                                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                            };
                            const uint32_t s_rd[2] = {g_sh_c1 | (accum ? 0x100u : 0u) | rd_f32_bit | flat_1cat_c1, uint32_t(-1)};
                            out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UT << g_sh_c1, 1, 1, 1, 1},
                                                 0, 24, -1, 0, -1);
                            out_pl->prepare();
                        };
                        build_flat_red_c1_wht64(pf.moe_reduce_flat_c1_wht64, false);
                        build_flat_red_c1_wht64(pf.moe_reduce_flat_acc_c1_wht64, true);
                    }
                }
            } else {
            if (layer_wht64_mask_ != 0ull) {
                throw std::logic_error("dsv41: fail-closed: non-flat prefill C1 MoE does not support WHT rotation");
            }
            if (!sp4_only) {
                pf.moe_prep_c1 = std::make_unique<DirectPlan>(rt_);
                SobTracker sob;
                auto& pl = *pf.moe_prep_c1;
                const int s_gate = sob.next_sob++;
                pl.add_mme(tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
                           -1, 0, s_gate, {-1, 0, -1, -1});
                const int s_ready = sob.next_sob++;
                uint32_t cred_ready = 0;
                if (pf_f8_143) {
                    DirectTpcTensor t_cast[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                        t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    };
                    cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_ready);
                } else {
                    DirectTpcTensor t_cast[2] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    };
                    cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_ready);
                }
                const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};
                if (ep4_eplb_active_) {
                    DirectTpcTensor t_rg[6] = {
                        t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                        t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                        t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                        t2(sc_.idx_local, DType::I32, kTopK, UT),
                        t2(sc_.top_w, DType::F32, kTopK, UT),
                        t2(sc_.idx_glob, DType::I32, kTopK, UT),
                    };
                    const int tt_rg[6] = {-1, 1, 2, -1, -1, -1};
                    cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT,
                                                   s_gate, tm_gate.signal_count, s_ready, 24, tt_rg);
                } else {
                    DirectTpcTensor t_rg[5] = {
                        t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                        t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                        t2(sc_.idx_local, DType::I32, kTopK, UT),
                        t2(sc_.top_w, DType::F32, kTopK, UT),
                        t2(sc_.idx_glob, DType::I32, kTopK, UT),
                    };
                    const int tt_rg[5] = {-1, 1, -1, -1, -1};
                    cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT,
                                                   s_gate, tm_gate.signal_count, s_ready, 24, tt_rg);
                }
                sob.last_sob = s_ready;
                sob.last_credits = cred_ready;

                if (pf.use_sram_moe) {
                    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
                    uint64_t s_cnt = 0, s_hits = 0;
                    uint32_t cnt_stride = 128u;
                    sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);
                    DirectTpcTensor t_rp[5] = {
                        t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t1(sc_.tok_active, DType::I32, 1u),
                    };
                    const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u};
                    sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u);

                    const uint32_t s_shift = (e_loc_u >= 48u && UT >= 48u) ? 2u : 0u;
                    const uint32_t n_slices = 1u << s_shift;
                    const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK) | (s_shift << 8)};
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor t_gs[10] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                        };
                        sob.add_tpc(pl, k_.moe_gather_sram_f8, t_gs, s_gs, n_slices * e_loc_u, /*is_final=*/true);
                    } else {
                        DirectTpcTensor t_gs[8] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                        };
                        sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, n_slices * e_loc_u, /*is_final=*/true);
                    }
                } else {
                    uint64_t s_cnt = 0, s_hits = 0;
                    uint32_t cnt_stride = 64u;
                    sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, e_loc_u);
                    DirectTpcTensor t_rp[5] = {
                        t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t1(sc_.tok_active, DType::I32, 1u),
                    };
                    const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u};
                    sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u);

                    if (pf_f8_143) {
                        DirectTpcTensor t_gs[10] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                        };
                        const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
                        sob.add_tpc(pl, k_.moe_gather_sram_f8, t_gs, s_gs, e_loc_u, /*is_final=*/true);
                    } else {
                        DirectTpcTensor t_gs[8] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                        };
                        const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
                        sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, e_loc_u, /*is_final=*/true);
                    }
                }
                pl.prepare();
            }

            if (pf.use_sram_moe) {
                pf.sram_dyn_set = std::make_unique<DirectDynMmeSet>(rt_, 160u, 256u, 768u << 10);
                emit_sram_moe_chunks(int(UT), sram_m_cap, y_out_addr, pf.sram_dyn_set.get(),
                                     pf.sram_w13, pf.sram_w2, pf.sram_reduce_c1);
                if (!sp4_only) {
                    emit_sram_moe_overflow_plans(int(UT), sram_m_cap, y_out_addr,
                                                 pf.moe_gather_ovf_c1, pf.sram_ovf_exp, pf.sram_ovf_red_c1);
                } else {
                    pf.sram_reduce_c1.reset();
                }
            }

            const bool need_dyn_exec = !pf.use_sram_moe || (hbm_fp8_layers_ > 0);
            if (need_dyn_exec) {
                pf.dyn_moe_set = std::make_unique<DirectDynMmeSet>(
                    rt_, 4u, use_tp_moe() ? 512u : (pf.use_sram_moe ? 128u : 64u), 512u << 10);
                auto build_dyn_exec = [&](uint32_t TG_u, uint64_t y_dst,
                                          std::unique_ptr<DirectPlan>& out_2s,
                                          std::unique_ptr<DirectPlan>& out_4s) {
                    const bool f8_143 = pf_f8_143;
                    out_2s = std::make_unique<DirectPlan>(rt_);
                    {
                        auto& pe = *out_2s;
                        pe.add_dyn_mme(pf.dyn_moe_set.get(), 0u, -1, 0);
                        pe.set_next_dyn_wait(0);
                        if (f8_143) {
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
                                t2(sc_.idx_local, DType::I32, kTopK, TG_u),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, TG_u),
                                t2(y_dst, y_out_dt, kDim, TG_u),
                                t1(sc_.moe_meta, DType::I32, 384),
                            };
                            const uint32_t g_sh = (TG_u >= 48u) ? 1u : 0u;
                            const uint32_t s_rd[2] = {g_sh | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                            pe.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {TG_u << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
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
                                t2(sc_.idx_local, DType::I32, kTopK, TG_u),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, TG_u),
                                t2(y_dst, y_out_dt, kDim, TG_u),
                            };
                            const uint32_t g_sh = (TG_u >= 48u) ? 1u : 0u;
                            const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                            pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {TG_u << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                        }
                        pe.prepare();
                    }
                    out_4s = std::make_unique<DirectPlan>(rt_);
                    {
                        auto& pp = *out_4s;
                        pp.add_dyn_mme(pf.dyn_moe_set.get(), 0u, -1, 0, 3);
                        pp.add_dyn_mme(pf.dyn_moe_set.get(), 1u, -1, 1, 2);
                        if (f8_143) {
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
                                use_tp_w13_tb() ? t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, F_loc, 2u * dyn_m_cap, e_loc_u - e_half)
                                                : t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2u * F_loc, dyn_m_cap, e_loc_u - e_half),
                                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                                t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                                t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, F_loc, dyn_m_cap_w2, e_loc_u - e_half),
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
                                t2(sc_.idx_local, DType::I32, kTopK, TG_u),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, TG_u),
                                t2(y_dst, y_out_dt, kDim, TG_u),
                                t1(sc_.moe_meta, DType::I32, 384),
                            };
                            const uint32_t g_sh = (TG_u >= 48u) ? 1u : 0u;
                            const uint32_t s_rd[2] = {g_sh | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                            pp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {TG_u << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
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
                                t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u - e_half),
                                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                                t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, dyn_m_cap, e_loc_u - e_half),
                            };
                            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                            0xa, {}, 0, {}, 2);
                            pp.add_dyn_mme(pf.dyn_moe_set.get(), 2u, 2, 4, 3);
                            pp.add_dyn_mme(pf.dyn_moe_set.get(), 3u, 3, 4, 2);
                            pp.set_next_dyn_wait(2);
                            DirectTpcTensor t_rd[4] = {
                                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                                t2(sc_.idx_local, DType::I32, kTopK, TG_u),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, TG_u),
                                t2(y_dst, y_out_dt, kDim, TG_u),
                            };
                            const uint32_t g_sh = (TG_u >= 48u) ? 1u : 0u;
                            const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                            pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {TG_u << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                                            0xa, {}, 0, {}, 3);
                        }
                        pp.prepare();
                    }
                };
                if (!sp4_only) {
                    build_dyn_exec(UT, y_out_addr, pf.dyn_moe_exec_c1, pf.dyn_moe_exec_pipe_c1);
                }

                if ((pf.use_sram_moe || pf_f8_143) && hbm_fp8_layers_ > 0 &&
                    sram_m_cap < UT * uint32_t(std::max(1, cfg_.world_size))) {
                    const MmeTemplate& tm13 = use_moe_fp8_143_ ? mme_moe13_f8_t128_ : mme_moe13_fp8_t128_;
                    const MmeTemplate& tm2  = use_moe_fp8_143_
                                                  ? (use_moe_w2_hilo_ ? mme_moe2_f8_t256_ : mme_moe2_f8_t128_)
                                                  : mme_moe2_fp8_t128_;
                    pf.hbm_ovf_exp_c1 = std::make_unique<DirectPlan>(rt_);
                    auto& ho = *pf.hbm_ovf_exp_c1;
                    ho.add_mme(tm13, sc_.moe_x_exp, fp8_w13_addr_[0], sc_.moe_y_w13, 0, -1, 0, 0, {0, 1, -1, -1});
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor t_sw[8] = {
                            use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * sram_m_cap, 1u)
                                            : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, sram_m_cap, 1u),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, 1u),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, dyn_m_cap_w2, 1u),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, 1u),
                            t1(sc_.moe_meta, DType::I32, 384),
                        };
                        const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, 2u | sw_hilo_bit | (use_tp_w13_tb() ? 0x1000u : 0u)};
                        const int tsw_tags[8] = {-1, -1, 2, 3, 4, 5, 6, -1};
                        const int st_sw[3] = {-1, 0, -1};
                        ho.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {4u, 1, 1, 1, 1},
                                        0, 4, 0, tm13.signal_count, 1, 0xa, tsw_tags, 0, st_sw);
                        ho.add_mme(tm2, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2, 0, 1, 4u, -1, {5, 7, 8, -1});
                    } else {
                        DirectTpcTensor t_sw[4] = {
                            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, sram_m_cap, 1u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                            t3(sc_.moe_act_exp, DType::U8, kInterDim, sram_m_cap, 1u),
                        };
                        const int tsw_tags[4] = {-1, 2, 3, 4};
                        ho.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1}, 0, 3, 0, tm13.signal_count, 1, 0xa, tsw_tags);
                        ho.add_mme(tm2, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2, 0, 1, 3u, -1, {4, 5, 6, -1});
                    }
                    ho.prepare();

                    if (!pf.use_sram_moe && pf_f8_143 && !sp4_only && UT > sram_m_cap) {
                        uint64_t s_cnt = 0, s_hits = 0;
                        uint32_t cnt_stride = 64u;
                        sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, e_loc_u);
                        pf.moe_gather_ovf_c1 = std::make_unique<DirectPlan>(rt_);
                        {
                            const uint32_t s_gs[2] = {dyn_m_cap | ((dyn_m_cap >> 4) << 24), uint32_t(kTopK)};
                            const int st_gs[2] = {0, -1};
                            DirectTpcTensor t_gs[10] = {
                                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                                t2(s_cnt, DType::I32, cnt_stride, 24u),
                                t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                                t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                                t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                            };
                            pf.moe_gather_ovf_c1->add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs, {e_loc_u, 1, 1, 1, 1},
                                                               0, 24, -1, 0, -1, 0xa, {}, 0, st_gs);
                            pf.moe_gather_ovf_c1->prepare();
                        }
                        pf.sram_ovf_red_c1 = std::make_unique<DirectPlan>(rt_);
                        {
                            const uint32_t g_sh = (UT >= 48u) ? 1u : 0u;
                            DirectTpcTensor t_rd[7] = {
                                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap_w2, e_loc_u),
                                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                                t2(sc_.idx_local, DType::I32, kTopK, UT),
                                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                                t2(y_out_addr, y_out_dt, kDim, UT),
                                t1(sc_.moe_meta, DType::I32, 384u),
                            };
                            const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | rd_f32_bit, 0u};
                            const int srd_tags[2] = {-1, 0};
                            pf.sram_ovf_red_c1->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UT << g_sh, 1, 1, 1, 1},
                                                             0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                            pf.sram_ovf_red_c1->prepare();
                        }
                    }
                }
            }
            }  // !pf.use_flat_moe
        }
        log_pf_cp("13_moe");

        // 14. Double-buffered shared[0..1] (for C1 AR overlap) + split shared_up/shared_dn[0..1] (for DP AG & RS overlap!)
        for (int db = 0; db < 2; ++db) {
            if (tp4_fsdp_sp4) {
                if (db == 0 && use_s64) {
                    pf.shared_up[0] = std::make_unique<DirectPlan>(rt_);
                    DirectTpcTensor t_sh[2] = {
                        t2(sc_.hc_comb, DType::F32, UT, 16),
                        t2(sc_.hc_comb, DType::F32, UT, 16),
                    };
                    const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                    pf.shared_up[0]->add_tpc_grid(k_.sinkhorn_64lane, t_sh, s_sh, {UT / 64u, 1, 1, 1, 1},
                                                  0, 24, -1, 0, -1);
                    pf.shared_up[0]->prepare();
                }
                pf.shared_tp4_sp4[db] = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sob;
                    auto& pl = *pf.shared_tp4_sp4[db];
                    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                    const bool pf_sp_f32 = dp2_moe_f32();
                    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                    const uint32_t s_wr[1] = {4u | (pf_sp_f32 ? 8u : 0u)};  // pure_add: y_moe_glob += s_out
                    const uint32_t seg_base = uint32_t(dp_rank_) * 4u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t seg = seg_base + s;
                        const uint64_t x_seg = sc_.x_glob + uint64_t(seg) * uint64_t(UT) * kDim * 2ull;
                        const uint64_t y_seg = sc_.y_moe_glob + uint64_t(seg) * uint64_t(UT) * kDim * (pf_sp_f32 ? 4ull : 2ull);
                        const int s_s13 = sob.next_sob++;
                        const uint32_t c_s13 = emit_mme_tiled(
                            sob, pl, tm_sh13, x_seg, bf16_sh13_addr_[0], sc_.sh_y,
                            big_m_slices, 512ull * kDim * 2ull, 512ull * Sh_w13 * 2ull,
                            (s == 0u) ? -1 : sob.last_sob, (s == 0u) ? 0u : sob.last_credits,
                            s_s13, {-1, 0, -1, -1});
                        sob.last_sob = s_s13;
                        sob.last_credits = c_s13;

                        DirectTpcTensor t_sw[2] = {
                            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                        };
                        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);

                        const int s_s2 = sob.next_sob++;
                        const uint32_t c_s2 = emit_mme_tiled(
                            sob, pl, tm_sh2, sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                            big_m_slices, 512ull * Sh_in * 2ull, 512ull * kDim * 2ull,
                            sob.last_sob, sob.last_credits, s_s2, {-1, 1, -1, -1});
                        sob.last_sob = s_s2;
                        sob.last_credits = c_s2;

                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.s_out, DType::BF16, kDim, UT),
                            t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
                            t2(y_seg, pf_sp_f32 ? DType::F32 : DType::BF16, kDim, UT),
                        };
                        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/(s == 3u));
                    }
                    pl.prepare();
                }
            } else if (use_fp8_shared_expert_) {
                auto build_shared_fp8 = [&](bool sh_hilo_v, bool skip_q,
                                            std::unique_ptr<DirectPlan>& out_sh,
                                            std::unique_ptr<DirectPlan>& out_up) {
                    const uint32_t hm_v = sh_hilo_v ? 2u : 1u;
                    const uint32_t sw_flags_v = (sh_hilo_v ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
                    const F8TiledPick sh13_pick_v = pick_f8_tiled(g_sh13, hm_v * UT);
                    const F8TiledPick sh2_pick_v  = use_fp8_sh2_ ? pick_f8_tiled(g_sh2, hm_v * UT)
                                                                 : F8TiledPick{&tm_sh2, sh2_bf_slices, 512u};
                    const MmeTemplate& t_s13_v = *sh13_pick_v.tmpl;
                    const MmeTemplate& t_s2_v  = *sh2_pick_v.tmpl;
                    const uint32_t s_sw_v[2] = {f32_bits(kSwigluLimit), sw_flags_v};
                    const int tt_sw_v[5] = {
                        ttag(TboPatchTag::kShY), 1, ttag(TboPatchTag::kShXScale),
                        use_fp8_sh2_ ? ttag(TboPatchTag::kShActF8) : ttag(TboPatchTag::kShAct),
                        ttag(TboPatchTag::kShActScale)
                    };

                    if (!sp4_only) {
                        out_sh = std::make_unique<DirectPlan>(rt_);
                        SobTracker sob;
                        auto& pl = *out_sh;
                        if (!skip_q) {
                            DirectTpcTensor t_q[3] = {
                                t2(sc_.x_norm, DType::BF16, kDim, UT),
                                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_v * UT),
                                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                            };
                            sob.add_tpc(pl, sh_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, UT);
                        }
                        sob.add_mme(pl, t_s13_v, sc_.x_ffn_f8, bf16_sh13_addr_[0], sc_.sh_y,
                                    false, -2, 0, {-1, 0, -1, -1});
                        DirectTpcTensor t_sw[5] = {
                            t2(sc_.sh_y, DType::BF16, Sh_w13, hm_v * UT),
                            t1(f8_sh13_scale_addr_[0], DType::F32, Sh_w13),
                            t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                            use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, Sh_in, hm_v * UT)
                                         : t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
                        };
                        sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw_v, UT, false, -2, 0, 24, tt_sw_v);
                        sob.add_mme(pl, t_s2_v, use_fp8_sh2_ ? sc_.sh_act_f8 : sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                                    true, -2, 0, {-1, 2, -1, -1});
                        pl.prepare();
                    }
                    out_up = std::make_unique<DirectPlan>(rt_);
                    {
                        SobTracker sob;
                        auto& pl = *out_up;
                        if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                        if (!skip_q) {
                            DirectTpcTensor t_q[3] = {
                                t2(sc_.x_norm, DType::BF16, kDim, UT),
                                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_v * UT),
                                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                            };
                            const int tt_q[3] = {
                                ttag(TboPatchTag::kXNorm), ttag(TboPatchTag::kXFfnF8), ttag(TboPatchTag::kShXScale)
                            };
                            sob.add_tpc(pl, sh_hilo_v ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, UT,
                                        false, -2, 0, 24, tbo_tag ? std::span<const int>(tt_q, 3) : std::span<const int>{});
                        }
                        if (sh13_pick_v.slices > 1u) {
                            const int s_s13 = sob.next_sob++;
                            const uint64_t sh13_a_slice = uint64_t(sh13_pick_v.slice_rows) * kDim;
                            const uint64_t sh13_c_slice = uint64_t(sh13_pick_v.slice_rows) * Sh_w13 * 2ull;
                            const uint32_t c_s13 = emit_mme_tiled(sob, pl, t_s13_v, sc_.x_ffn_f8, bf16_sh13_addr_[0], sc_.sh_y,
                                                                  sh13_pick_v.slices, sh13_a_slice, sh13_c_slice,
                                                                  sob.last_sob, sob.last_credits, s_s13,
                                                                  {ttag(TboPatchTag::kXFfnF8), 0, ttag(TboPatchTag::kShY), -1});
                            sob.last_sob = s_s13;
                            sob.last_credits = c_s13;
                        } else {
                            sob.add_mme(pl, t_s13_v, sc_.x_ffn_f8, bf16_sh13_addr_[0], sc_.sh_y,
                                        false, -2, 0, {ttag(TboPatchTag::kXFfnF8), 0, ttag(TboPatchTag::kShY), -1});
                        }
                        DirectTpcTensor t_sw[5] = {
                            t2(sc_.sh_y, DType::BF16, Sh_w13, hm_v * UT),
                            t1(f8_sh13_scale_addr_[0], DType::F32, Sh_w13),
                            t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                            use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, Sh_in, hm_v * UT)
                                         : t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
                        };
                        sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw_v, UT, true, -2, 0, 24, tt_sw_v);
                        pl.prepare();
                    }
                };
                const F8TiledPick sh2_pick  = use_fp8_sh2_ ? pick_f8_tiled(g_sh2, (pf_sh_hilo ? 2u : 1u) * UT)
                                                           : F8TiledPick{&tm_sh2, sh2_bf_slices, 512u};
                const MmeTemplate& t_s2  = *sh2_pick.tmpl;
                build_shared_fp8(pf_sh_hilo, pf.shared_fused_epilogue && !pf_sh_hilo, pf.shared[db], pf.shared_up[db]);
                pf.shared_hilo[0][db].reset();
                pf.shared_hilo[1][db].reset();
                pf.shared_up_hilo[0][db].reset();
                pf.shared_up_hilo[1][db].reset();
                if (sh13_varies) {
                    build_shared_fp8(false, pf.shared_fused_epilogue, pf.shared_hilo[0][db], pf.shared_up_hilo[0][db]);
                    build_shared_fp8(true,  false, pf.shared_hilo[1][db], pf.shared_up_hilo[1][db]);
                }
                pf.shared_dn[db] = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sob;
                    auto& pl = *pf.shared_dn[db];
                    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                    const uint64_t sh2_a_slice = uint64_t(sh2_pick.slice_rows) * Sh_in * (use_fp8_sh2_ ? 1ull : 2ull);
                    const uint64_t sh2_c_slice = uint64_t(sh2_pick.slice_rows) * kDim * 2ull;
                    emit_mme_tiled(sob, pl, t_s2, use_fp8_sh2_ ? sc_.sh_act_f8 : sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                                   sh2_pick.slices, sh2_a_slice, sh2_c_slice, -1, 0u, -1,
                                   {use_fp8_sh2_ ? ttag(TboPatchTag::kShActF8) : ttag(TboPatchTag::kShAct), 0, ttag(TboPatchTag::kSOut), -1});
                    if (sp4_only && use_s64) {
                        DirectTpcTensor t_sh[2] = {
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                        };
                        const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                        const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                        sob.add_tpc_into(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u, -1, 0u, -1, 24,
                                         tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
                    }
                    pl.prepare();
                }
                if (use_fp8_sh2_ && !use_tp4_dense_) {
                    const bool do_1cat_pm = pf.use_flat_moe && use_pf_1cat_moe_;
                    pf.post_moe_db[db] = std::make_unique<DirectPlan>(rt_);
                    emit_layer_post_moe(*pf.post_moe_db[db], 0, chunk_T, !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1),
                                        /*fp8_sh2=*/true, /*c_scale_tag=*/0, /*ag_reduce=*/false, /*comb_tr=*/use_s64,
                                        /*sh_hilo_override=*/pf_sh_hilo ? 1 : 0, /*deinter_sub=*/do_1cat_pm,
                                        /*no_aux=*/false, /*y_sum_override=*/0ull, /*add_tbo_tags=*/tbo_tag);
                    pf.post_moe_db[db]->prepare();
                }
            } else {
                if (!sp4_only) {
                    pf.shared[db] = std::make_unique<DirectPlan>(rt_);
                    SobTracker sob;
                    auto& pl = *pf.shared[db];
                    sob.add_mme(pl, tm_sh13, sc_.x_norm, bf16_sh13_addr_[0], sc_.sh_y,
                                false, -2, 0, {-1, 0, -1, -1});
                    DirectTpcTensor t_sw[2] = {
                        t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                    };
                    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
                    sob.add_mme(pl, tm_sh2, sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                                true, -2, 0, {-1, 1, -1, -1});
                    pl.prepare();
                }
                pf.shared_up[db] = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sob;
                    auto& pl = *pf.shared_up[db];
                    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                    if (big_m_slices > 1u) {
                        const int s_s13 = sob.next_sob++;
                        const uint32_t c_s13 = emit_mme_tiled(sob, pl, tm_sh13, sc_.x_norm, bf16_sh13_addr_[0], sc_.sh_y,
                                                              big_m_slices, 512ull * kDim * 2ull, 512ull * Sh_w13 * 2ull,
                                                              -1, 0u, s_s13,
                                                              {ttag(TboPatchTag::kXNorm), 0, ttag(TboPatchTag::kShY), -1});
                        sob.last_sob = s_s13;
                        sob.last_credits = c_s13;
                    } else {
                        sob.add_mme(pl, tm_sh13, sc_.x_norm, bf16_sh13_addr_[0], sc_.sh_y,
                                    false, -2, 0, {ttag(TboPatchTag::kXNorm), 0, ttag(TboPatchTag::kShY), -1});
                    }
                    DirectTpcTensor t_sw[2] = {
                        t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                    };
                    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                    const int tt_sw2[2] = {ttag(TboPatchTag::kShY), ttag(TboPatchTag::kShAct)};
                    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT, /*is_final=*/true,
                                -2, 0, 24, tbo_tag ? std::span<const int>(tt_sw2, 2) : std::span<const int>{});
                    pl.prepare();
                }
                pf.shared_dn[db] = std::make_unique<DirectPlan>(rt_);
                {
                    SobTracker sob;
                    auto& pl = *pf.shared_dn[db];
                    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
                    emit_mme_tiled(sob, pl, tm_sh2, sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                                   big_m_slices, 512ull * Sh_in * 2ull, 512ull * kDim * 2ull,
                                   -1, 0u, -1, {ttag(TboPatchTag::kShAct), 0, ttag(TboPatchTag::kSOut), -1});
                    if (sp4_only && use_s64) {
                        DirectTpcTensor t_sh[2] = {
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                            t2(sc_.hc_comb, DType::F32, UT, 16),
                        };
                        const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
                        const int tt_sh[2] = {ttag(TboPatchTag::kHcComb), ttag(TboPatchTag::kHcComb)};
                        sob.add_tpc_into(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u, -1, 0u, -1, 24,
                                         tbo_tag ? std::span<const int>(tt_sh, 2) : std::span<const int>{});
                    }
                    pl.prepare();
                }
            }
            if (use_tp4_dense_ && !sp4_only) {
                const bool raw_f8_sh2 = use_fp8_shared_expert_ && use_fp8_sh2_;
                const bool add_f32 = dp2_moe_f32();
                const uint32_t wr_flags = (raw_f8_sh2 ? (2u | (pf_sh_hilo ? 1u : 0u)) : 4u) | (add_f32 ? 8u : 0u);
                const uint32_t sout_rows = (raw_f8_sh2 && pf_sh_hilo) ? (2u * UT) : UT;
                pf.add_sh_to_moe[db] = std::make_unique<DirectPlan>(rt_);
                DirectTpcTensor t_wr[4] = {
                    t2(sc_.s_out, DType::BF16, kDim, sout_rows),
                    t1(raw_f8_sh2 ? f8_sh2_scale_addr_[0] : shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                    t2(sc_.sh_act_scale, DType::F32, 64u, UT),
                    t2(sc_.y_moe_part, add_f32 ? DType::F32 : DType::BF16, kDim, UT),
                };
                const uint32_t s_wr[1] = {wr_flags};
                const int tt_wr[4] = {-1, raw_f8_sh2 ? 0 : -1, -1, -1};
                pf.add_sh_to_moe[db]->add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UT, 1, 1, 1, 1},
                                                    0, 24, -1, 0, -1, 0xa, tt_wr);
                pf.add_sh_to_moe[db]->prepare();
            }
        }

        // 15. post_moe (no patches) + reusable pre-built head (srf tag 0 = kv_slot for dfly_save_state)
        if (!use_fp8_sh2_ || use_tp4_dense_) {
            const bool do_1cat_pm = !use_tp4_dense_ && pf.use_flat_moe && use_pf_1cat_moe_;
            const bool pf_tp4_ag = use_tp4_dense_ && !is_dp2_tp4() && !sp4_only && tp4_use_ag(chunk_T);
            pf.post_moe = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_moe(*pf.post_moe, 0, chunk_T,
                                (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32(),
                                /*fp8_sh2=*/false, /*c_scale_tag=*/-1, /*ag_reduce=*/pf_tp4_ag, /*comb_tr=*/use_s64,
                                /*sh_hilo_override=*/-1, /*deinter_sub=*/do_1cat_pm, /*no_aux=*/use_tp4_dense_,
                                /*y_sum_override=*/0ull, /*add_tbo_tags=*/tbo_tag);
            pf.post_moe->prepare();
        }

        if (!sp4_only) {
            pf.head = std::make_unique<DirectPlan>(rt_);
            const uint32_t V_loc = uint32_t(tp4_vocab());
            const uint32_t v_off = uint32_t(tp4_vocab_off());
            const MmeTemplate& lm_t1 = use_tp4_dense_ ? mme_lmhead_tp4_t1_ : mme_lmhead_t1_;
            const uint64_t h_last = sc_.h + uint64_t(UT - 1u) * 4 * kDim * 2;
            const uint64_t pm_last = sc_.pre_mix_a + uint64_t(UT - 1u) * 4 * 4;
            auto& ph = *pf.head;
            DirectTpcTensor t_fn[4] = {
                t3(h_last, DType::BF16, kDim, 4, 1),
                t2(pm_last, DType::F32, 4, 1),
                t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
                t2(sc_.h_norm, DType::BF16, kDim, 1),
            };
            const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
            ph.add_tpc_grid(k_.final_norm, t_fn, s_eps_fn, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
            ph.add_mme(lm_t1, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0, 0, 1, 1);
            if (dfly2_enabled_) {
                const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
                DirectTpcTensor t_sv[5] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
                    t3(sc_.dfly_tmp_cidx, DType::I32, kIdxTopK, 1, 3),
                    t3(sc_.dfly_c_idxs, DType::I32, kIdxTopK, max_sl, 3),
                    t1(sc_.committed_buf, DType::I32, 1),
                };
                const uint32_t s_sv[3] = {1u, 0u, 0u};
                const int st_sv[3] = {-1, -1, 0};
                ph.add_tpc_grid(k_.dfly_save_state, t_sv, s_sv, {40u, 1, 1, 1, 1}, 0, 24, 0, 1, -1, 0xa, {}, 0, st_sv);
            }
            DirectTpcTensor t_am[3] = {
                t2(sc_.logits, DType::F32, V_loc, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_am[2] = {V_loc, v_off};
            ph.add_tpc_grid(k_.argmax, t_am, s_am, {24u, 1, 1, 1, 1}, 0, 24, 1, lm_t1.signal_count, use_tp4_dense_ ? 2 : -1);
            if (use_tp4_dense_) {
                DirectTpcTensor t_r3[7] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                    t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, 1),
                    t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                    t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                    t1(sc_.tok_ids, DType::I32, 1),
                    t2(sc_.tp4_ag_part, DType::F32, 64, 1),
                };
                const uint32_t s_r3[2] = {0u, 3u};
                ph.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {1u, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
            }
            ph.prepare();
        }
        log_pf_cp("14-15_sh_head");
        if (pf_cp_prof) {
            const uint64_t cur = rt_.code_pool_used_bytes();
            std::printf("[dsv41][CODE_POOL][PF%d%s] TOTAL            delta=%+8.1f KiB (n_sp640=%d uh=%d split=%d union=%d tp4=%d total=%.2f MiB)\n",
                        chunk_T, sp4_only ? "_sp4" : "",
                        double(int64_t(cur) - int64_t(pf_cp_t0)) / 1024.0,
                        pf.n_sp640_plans, pf.sp640_plan_uh, can_split_attn ? 1 : 0,
                        can_union_attn ? 1 : 0, plan_tp4_attn ? 1 : 0,
                        double(cur) / double(1ull << 20));
        }

        if (pf.use_sram_moe && cfg_.rank == 0) {
            const bool pf_flat_w2_hilo = use_moe_w2_hilo_ && !use_pf_w2_1pass_;
            std::printf("[dsv41] 4-card pf%d%s SRAM Ping-Pong ready: flat=%d m_cap=%u hbmL=%d/40 w2_hilo=%d hcl_fp32=%d s64=%d code_pool=%.1f MiB\n",
                        chunk_T, sp4_only ? "(sp4)" : "", pf.use_flat_moe ? 1 : 0, sram_m_cap, hbm_fp8_layers_,
                        (pf.use_flat_moe ? pf_flat_w2_hilo : use_moe_w2_hilo_) ? 1 : 0,
                        use_hcl_fp32_ ? 1 : 0, use_s64 ? 1 : 0,
                        double(rt_.code_pool_used_bytes()) / double(1ull << 20));
        }

        pf.built = true;
    }


    if (need_dp && !pf.dp_built) {
        build_prefill_dp_plans(pf, chunk_T);
    }
}

// =================================================================================================
// Wave 2.2: Forward-Only Padded MME Micro-Bucket pf48_ (T_pad = 48, even T_valid in [8..48])
//   Replaces slow run_forward_dynamic(8..127, 40L) (~200 ms CPU+TPC GEMV) on short full_40l tails
//   strictly forward from `off` (NEVER rewinding s0 < start_off into a restored Radix prefix!).
//   All padded rows t >= T_valid have pos_buf[t] = -6, tok_active[t] = 0, c_idxs[:, t] = -1 ->
//   ZERO writes to win_kv / comp_kv_state / cmp_kv / idx_k / mtp_win_kv and ZERO routed MoE tokens!
// =================================================================================================
void Dsv41Engine::prepare_pf48_plans() {
    auto& pf = pf48_;
    if (pf.built) return;
    if (!comm_ || cfg_.world_size != 4 ||
        !use_tp4_dense_ || !use_hbm_bf16_dense_ || use_hbm_fp8_dense_ || use_fp8_shared_expert_ ||
        use_fp8_wqa_ || use_fp8_wkv_ || use_fp8_engwkv_ || use_mxfp8_engwkv_ || use_fp8_idxqb_ ||
        use_hbm_fp8_moe_ || !use_sram_fp8_moe_ || !use_moe_fp8_143_ || !use_pf_paged_moe_ ||
        kv_.compact_win || rt_.sram_usable() < kDsv41HighSramMinUsable) {
        throw std::runtime_error("dsv41: prepare_pf48_plans requires 4-card TP4-Dense BF16 + paged flat SRAM MoE profile");
    }
    if (mme_hcmix_t48_.signal_count == 0 ||
        (use_bf16_wqkv_ ? (mme_wqa_s1792_t48_.signal_count == 0 || mme_wkv_s1792_t48_.signal_count == 0)
                        : (mme_wqa_t48_.signal_count == 0 || mme_wkv_t48_.signal_count == 0)) ||
        mme_wqb_tp4_t48_.signal_count == 0 || mme_woa_s8_t48_.signal_count == 0 || mme_wob_tp4_t48_.signal_count == 0 ||
        mme_sh13_tp4_t48_.signal_count == 0 || mme_sh2_tp4_t48_.signal_count == 0 || mme_engwkv_t48_.signal_count == 0 ||
        mme_idxqb_t48_.signal_count == 0 || mme_gate_t48_.signal_count == 0 || mme_comp_t48_.signal_count == 0 ||
        mme_comp_bf16_t48_.signal_count == 0 || mme_p_idxwk_64_.signal_count == 0 ||
        mme_att_qk_16_256_.signal_count == 0 || mme_att_pv_16_256_.signal_count == 0 ||
        mme_att_qk_16_640_.signal_count == 0 || mme_att_pv_16_640_.signal_count == 0 ||
        mme_moe13_f8_t8_.signal_count == 0 || mme_moe13_f8_t16_.signal_count == 0 ||
        mme_moe13_f8_t32_.signal_count == 0 || mme_moe13_f8_t64_.signal_count == 0 ||
        mme_moe2_f8_t8_.signal_count == 0 || mme_moe2_f8_t16_.signal_count == 0 ||
        mme_moe2_f8_t32_.signal_count == 0 || mme_moe2_f8_t64_.signal_count == 0 ||
        mme_moe2_f8_t128_.signal_count == 0 || mme_lmhead_tp4_t1_.signal_count == 0) {
        throw std::runtime_error("dsv41: prepare_pf48_plans missing required t48 / att_16 / idxwk_64 / moe_f8 MME templates");
    }

    const uint64_t flat_need = flat_moe_built_ ? 0ull : (4608ull << 10);
    ensure_code_pool_headroom((2304ull << 10) + flat_need, -1, &pf, -1, /*allow_pf=*/true);
    ensure_flat_moe_plans();
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    constexpr int kT = 48;
    constexpr uint32_t UT = 48u;
    constexpr uint32_t tb4 = UT / 4u;
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_rp1[3] = {0u, 1u, 0u};
    const uint32_t s_rp2_m1[3] = {0u, 2u, uint32_t(-1)};
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t e_loc_u = uint32_t(e_loc);
    // Under 4c TP4-Dense (both EP4 1M Track C and Full TP4-MoE), use exact-FP32 rank-order
    // AllGather + hc_post (+0 B HBM since 48 <= 96 <= ag_min_t) to match Decode B=1..16.
    const bool ag48 = use_tp4_dense_ && tp4_use_ag(48);
    const uint32_t isc_stride = sc_.idx_scores_stride;
    const uint32_t bmax_stride = sc_.cand_bmax_stride;
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };

    pf.use_sram_moe = true;
    pf.use_flat_moe = true;
    pf.linear_win = false;
    pf.sram_m_cap = 64u;
    pf.idx_scores_stride = isc_stride;
    pf.cand_bmax_stride = bmax_stride;
    pf.n_sp640_plans = 3;
    pf.sp640_plan_uh = 16;
    pf.sp640_q_h_loc = H_loc;

    // 1. embed
    pf.embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UT),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
        };
        pf.embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pf.embed->prepare();
    }

    // 2. hmean (L37..L39 for DSpark; srf 0 = slice_idx)
    pf.hmean = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_hm[2] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.main_hidden, DType::BF16, 15360, UT),
        };
        const uint32_t s_hm[1] = {0u};
        const int st_hm[1] = {0};
        pf.hmean->add_tpc_grid(k_.h_mean4, t_hm, s_hm, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0, st_hm);
        pf.hmean->prepare();
    }

    // 3. engram (L1, L14; tags 0=emb, 1=engwkv, 2=qk_w)
    pf.engram = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        sob.add_mme(*pf.engram, mme_engwkv_t48_, sc_.engram_emb_l1, bf16_engwkv_addr_[0], sc_.engram_kv,
                    false, -2, 0, {0, 1, -1, -1});
        DirectTpcTensor t_eg[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.engram_kv, DType::BF16, 25600, UT),
            t2(shared_w_->addr("l1.engram.qk_w"), DType::F32, kDim, 4),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const int tt_eg[4] = {-1, -1, 2, -1};
        sob.add_tpc(*pf.engram, k_.engram_gate, t_eg, s_eps, 4u * UT, true, -2, 0, 24, tt_eg);
        pf.engram->prepare();
    }

    // 4. qkv (multi_pos pos_buf[48]: padded rows pos=-6 skipped by rope_64 & kv_commit!)
    //    tags: 0=hc_attn_fn, 1=hc_scale, 2=hc_base, 3=attn_norm, 4=wqa, 5=wkv, 6=q_norm,
    //          7=kv_norm, 8=wqb, 9=cos, 10=sin, 11=win_kv
    pf.qkv = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.qkv;
        if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
        const bool use_sk2_hc = cfg_.mme_splitk && (mme_hcmix_sk2_t48_.signal_count > 0) &&
                                (rt_.sram_usable() >= (512ull << 10));
        const uint32_t hc_sk_rows = use_sk2_hc ? dsv41_split_k2_row_stride(UT, 24u) : UT;
        const uint64_t hc_mix_dst = use_sk2_hc ? align256(rt_.sram_base()) : sc_.hc_mixes;
        sob.add_mme(pl, use_sk2_hc ? mme_hcmix_sk2_t48_ : mme_hcmix_t48_, sc_.h, bf16_hc_attn_fn_[0],
                    hc_mix_dst, false, -2, 0, {-1, 0, -1, -1});
        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(hc_mix_dst, DType::F32, 24, use_sk2_hc ? (2u * hc_sk_rows) : UT),
            t1(shared_w_->addr("l0.hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr("l0.hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr("l0.attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | 0x100u | (use_sk2_hc ? 0x400u : 0u)};
        const int tt_sk[10] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);

        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0u;
        // Phase 4A W4.8 (E8-a): pf48 reads merged [5120, 1792] weights via 0-ULP strided wqa (k_chunk=2560) + wkv.
        cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wqa_s1792_t48_ : mme_wqa_t48_,
                                    sc_.x_norm, bf16_wqa_addr_[0], sc_.qr,
                                    sob.last_sob, sob.last_credits, sob_w1, {-1, 4, -1, -1});
        cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wkv_s1792_t48_ : mme_wkv_t48_,
                                    sc_.x_norm, bf16_wkv_addr_[0], sc_.kv_cur,
                                    -1, 0u, sob_w1, {-1, 5, -1, -1});

        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0u;
        DirectTpcTensor t_qn[3] = {
            t2(sc_.qr, DType::BF16, kQLora, UT),
            t1(shared_w_->addr("l0.attn.q_norm"), DType::BF16, kQLora),
            t2(sc_.qr, DType::BF16, kQLora, UT),
        };
        const int tt_qn[3] = {-1, 6, -1};
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_eps, UT, sob_w1, cred_w1, sob_w2, 24, tt_qn);

        DirectTpcTensor t_kvn[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr("l0.attn.kv_norm"), DType::BF16, kHeadDim),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
        };
        const int tt_kvn[3] = {-1, 7, -1};
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_eps, UT, -1, 0u, sob_w2, 24, tt_kvn);

        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0u;
        cred_w3 += sob.add_mme_into(pl, mme_wqb_tp4_t48_, sc_.qr, bf16_wqb_addr_[0], sc_.q,
                                    sob_w2, cred_w2, sob_w3, {-1, 8, -1, -1});
        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_win, rope_, 0x3f800000u),
            rope_tensor(sin_win, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        const int tt_rp[4] = {-1, 9, 10, -1};
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_rp1, UT, sob_w2, cred_w2, sob_w3, 24, tt_rp);
        sob.last_sob = sob_w3;
        sob.last_credits = cred_w3;

        DirectTpcTensor t_qrp[4] = {
            t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
            rope_tensor(cos_win, rope_, 0x3f800000u),
            rope_tensor(sin_win, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_qrp, s_rp1, H_loc * UT, false, -2, 0, 24, tt_rp);

        DirectTpcTensor t_qd[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
        const int tt_qd[3] = {-1, 11, -1};
        sob.add_tpc(pl, k_.kv_commit, t_qd, s_qd, UT, true, -2, 0, 24, tt_qd);
        pl.prepare();
    }

    // 5. comp_r2 (L2, L8, L14; is_prefill=0, multi_pos pos_buf[48]: padded pos=-6 untouched!)
    //    tags: 0=wkv, 1=wgate, 2=ckv_st, 3=csc_st, 4=comp_norm, 5=idx_wk, 6=idx_knorm,
    //          7=idx_pt/idx_k, 8=cmp_kv, 9=cmp_sc, 10=idx_sc; srf: 0=cmp_mod, 1=idx_sf
    pf.comp_r2 = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.comp_r2;
        if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
        const uint32_t max_cmp = uint32_t(kv_.max_cmp_r2);
        const int s_cp_mme = sob.next_sob++;
        uint32_t cred_cp = 0u;
        if (use_comp_pair_) {
            cred_cp += sob.add_mme_into(pl, mme_comp_pair_t48_, sc_.x_norm, shared_w_->addr("l2.comp.wkv"),
                                        sc_.ckv_f32, -1, 0u, s_cp_mme, {-1, 0, -1, -1});
        } else {
            cred_cp += sob.add_mme_into(pl, mme_comp_t48_, sc_.x_norm, shared_w_->addr("l2.comp.wkv"), sc_.ckv_f32,
                                        -1, 0u, s_cp_mme, {-1, 0, -1, -1});
            cred_cp += sob.add_mme_into(pl, mme_comp_t48_, sc_.x_norm, shared_w_->addr("l2.comp.wgate"), sc_.csc_f32,
                                        -1, 0u, s_cp_mme, {-1, 1, -1, -1});
        }
        sob.last_sob = s_cp_mme;
        sob.last_credits = cred_cp;

        DirectTpcTensor t_cp[7] = {
            t2(sc_.ckv_f32, DType::F32, kHeadDim, UT),
            t2(use_comp_pair_ ? (sc_.ckv_f32 + uint64_t(kHeadDim) * 4ull) : sc_.csc_f32, DType::F32, kHeadDim, UT),
            t2(kv_.comp_kv_addr(0, 0), DType::F32, kHeadDim, 2),
            t2(kv_.comp_sc_addr(0, 0), DType::F32, kHeadDim, 2),
            t1(shared_w_->addr("l2.comp.norm"), DType::BF16, kHeadDim),
            t1(sc_.pos_buf, DType::I32, UT),
            t2(sc_.latent, DType::BF16, kHeadDim, UT),
        };
        if (use_comp_pair_) {
            t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
            t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
        }
        const uint32_t s_cp[3] = {f32_bits(kNormEps), 0u /*is_prefill=0*/, kSlotFoldLegacy};
        const int tt_cp[7] = {-1, -1, 2, 3, 4, -1, -1};
        sob.add_tpc(pl, k_.compressor, t_cp, s_cp, 1u, false, -2, 0, 24, tt_cp);

        sob.add_mme(pl, mme_p_idxwk_64_, sc_.latent, shared_w_->addr("l2.idx.wk"), sc_.ik_new,
                    false, -2, 0, {-1, 5, -1, -1});

        const int sob_la = sob.next_sob++;
        uint32_t cred_la = 0u;
        DirectTpcTensor t_ikn[3] = {
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            t1(shared_w_->addr("l2.idx.k_norm"), DType::BF16, kIdxDim),
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
        };
        const int tt_ikn[3] = {-1, 6, -1};
        cred_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob.last_sob, sob.last_credits, sob_la, 24, tt_ikn);

        DirectTpcTensor t_lrp[4] = {
            t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_rp2_m1, UT, -1, 0u, sob_la);

        const int sob_lb = sob.next_sob++;
        uint32_t cred_lb = 0u;
        DirectTpcTensor t_ikrp[4] = {
            t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_lb += sob.add_tpc_into(pl, k_.rope_64, t_ikrp, s_rp2_m1, UT, sob_la, cred_la, sob_lb);

        if (kv_.compact_cmp) {
            const uint32_t hbm_cmp = uint32_t(kv_.pf_cmp_cap(0));
            DirectTpcTensor t_lc[5] = {
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
                t2(kv_.cmp_addr(0, 0), DType::U8, 256u, hbm_cmp),
                t2(kv_.cmp_sc_addr(0, 0), DType::U8, 32u, hbm_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
                t_idx_pt_legacy(sc_.pos_buf),
            };
            const uint32_t s_lc[4] = {qm_cmp, kv_.host_offload ? hbm_cmp : 0u, 1u, kSlotFoldLegacy};
            const int tt_lc[5] = {-1, 8, 9, -1, -1};
            const int st_lc[4] = {-1, 0, -1, -1};
            cred_lb += sob.add_tpc_into(pl, k_.kv_commit_f4, t_lc, s_lc, UT, -1, 0u, sob_lb, 24, tt_lc, st_lc);
        } else {
            DirectTpcTensor t_lc[3] = {
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
                t2(kv_.cmp_addr(0, 0), DType::BF16, kHeadDim, max_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            const uint32_t s_lc[4] = {qm_cmp, 0u, 1u, kSlotFoldLegacy};
            const int tt_lc[3] = {-1, 8, -1};
            cred_lb += sob.add_tpc_into(pl, k_.kv_commit, t_lc, s_lc, UT, -1, 0u, sob_lb, 24, tt_lc);
        }
        sob.last_sob = sob_lb;
        sob.last_credits = cred_lb;

        if (kv_.compact_idx) {
            DirectTpcTensor t_ikc[5] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t_idx_data_commit(kv_, 0, 0, 1u),
                t_idx_sc_commit(kv_, 0, 0, 1u),
                t1(sc_.pos_buf, DType::I32, UT),
                t_idx_pt(kv_, 0, sc_.pos_buf),
            };
            const uint32_t s_ikc[4] = {3u, 0u, 1u, kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            const int tt_ikc[5] = {-1, kv_.paged_idx ? -1 : 7, kv_.paged_idx ? -1 : 10, -1, kv_.paged_idx ? 7 : -1};
            const int st_ikc[4] = {-1, -1, -1, kv_.paged_idx ? 1 : -1};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, UT, true, -2, 0, 24, tt_ikc, st_ikc);
        } else {
            DirectTpcTensor t_ikc[3] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t2(kv_.idx_addr(0, 0), DType::BF16, kIdxDim, max_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            const uint32_t s_ikc[4] = {qm_idx, 0u, 1u, kSlotFoldLegacy};
            const int tt_ikc[3] = {-1, 7, -1};
            sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, UT, true, -2, 0, 24, tt_ikc);
        }
        pl.prepare();
    }

    // 6. comp_r1 (L20 only; multi_pos pos_buf[48]: padded pos=-6 untouched!)
    //    tags: 0=idx_k[3], 1=cmp_kv[3], 2=cmp_sc[3], 3=idx_sc[3]; srf: 0=cmp_mod, 1=idx_sf
    pf.comp_r1 = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.comp_r1;
        const uint32_t max_cmp = uint32_t(kv_.max_cmp_r1);
        sob.add_mme(pl, mme_comp_bf16_t48_, sc_.x_norm, shared_w_->addr("l20.comp.wkv"), sc_.latent);
        DirectTpcTensor t_cn[3] = {
            t2(sc_.latent, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr("l20.comp.norm"), DType::BF16, kHeadDim),
            t2(sc_.latent, DType::BF16, kHeadDim, UT),
        };
        sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, UT);
        sob.add_mme(pl, mme_p_idxwk_64_, sc_.latent, shared_w_->addr("l20.idx.wk"), sc_.ik_new);

        const int sob_la = sob.next_sob++;
        uint32_t cred_la = 0u;
        DirectTpcTensor t_ikn[3] = {
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            t1(shared_w_->addr("l20.idx.k_norm"), DType::BF16, kIdxDim),
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
        };
        cred_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob.last_sob, sob.last_credits, sob_la);

        DirectTpcTensor t_lrp[4] = {
            t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_rp1, UT, -1, 0u, sob_la);

        const int sob_lb = sob.next_sob++;
        uint32_t cred_lb = 0u;
        DirectTpcTensor t_ikrp[4] = {
            t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_lb += sob.add_tpc_into(pl, k_.rope_64, t_ikrp, s_rp1, UT, sob_la, cred_la, sob_lb);

        if (kv_.compact_cmp) {
            const uint32_t hbm_cmp = uint32_t(kv_.pf_cmp_cap(3));
            DirectTpcTensor t_lc[5] = {
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
                t2(kv_.cmp_addr(3, 0), DType::U8, 256u, hbm_cmp),
                t2(kv_.cmp_sc_addr(3, 0), DType::U8, 32u, hbm_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
                t_idx_pt_legacy(sc_.pos_buf),
            };
            const uint32_t s_lc[4] = {qm_cmp, kv_.host_offload ? hbm_cmp : 0u, 0u, kSlotFoldLegacy};
            const int tt_lc[5] = {-1, 1, 2, -1, -1};
            const int st_lc[4] = {-1, 0, -1, -1};
            cred_lb += sob.add_tpc_into(pl, k_.kv_commit_f4, t_lc, s_lc, UT, -1, 0u, sob_lb, 24, tt_lc, st_lc);
        } else {
            DirectTpcTensor t_lc[3] = {
                t2(sc_.latent, DType::BF16, kHeadDim, UT),
                t2(kv_.cmp_addr(3, 0), DType::BF16, kHeadDim, max_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            const uint32_t s_lc[4] = {qm_cmp, 0u, 0u, kSlotFoldLegacy};
            const int tt_lc[3] = {-1, 1, -1};
            cred_lb += sob.add_tpc_into(pl, k_.kv_commit, t_lc, s_lc, UT, -1, 0u, sob_lb, 24, tt_lc);
        }
        sob.last_sob = sob_lb;
        sob.last_credits = cred_lb;

        if (kv_.compact_idx) {
            DirectTpcTensor t_ikc[5] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t_idx_data_commit(kv_, 3, 0, 1u),
                t_idx_sc_commit(kv_, 3, 0, 1u),
                t1(sc_.pos_buf, DType::I32, UT),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const uint32_t s_ikc[4] = {3u, 0u, 0u, kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            const int tt_ikc[5] = {-1, kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 3, -1, -1};
            const int st_ikc[4] = {-1, -1, -1, kv_.paged_idx ? 1 : -1};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, UT, true, -2, 0, 24, tt_ikc, st_ikc);
        } else {
            DirectTpcTensor t_ikc[3] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t2(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, max_cmp),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            const uint32_t s_ikc[4] = {qm_idx, 0u, 0u, kSlotFoldLegacy};
            const int tt_ikc[3] = {-1, 0, -1};
            sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, UT, true, -2, 0, 24, tt_ikc);
        }
        pl.prepare();
    }

    // 7a. idx_prep (tags: 0=idx_qb, 1=idx_wproj)
    pf.idx_prep = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.idx_prep;
        const int sob_iq = sob.next_sob++;
        uint32_t cred_iq = 0u;
        cred_iq += sob.add_mme_into(pl, mme_idxqb_t48_, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                    -1, 0u, sob_iq, {-1, 0, -1, -1});
        DirectTpcTensor t_iwp[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(shared_w_->addr("l2.idx.wproj"), DType::BF16, kDim, kIdxHeads),
            t2(sc_.iw, DType::F32, kIdxHeads, UT),
        };
        const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
        const int tt_iwp[3] = {-1, 1, -1};
        cred_iq += sob.add_tpc_into(pl, k_.bf16_gemm4, t_iwp, s_iwp, uint32_t(kIdxHeads) * tb4,
                                    -1, 0u, sob_iq, 24, tt_iwp);
        sob.last_sob = sob_iq;
        sob.last_credits = cred_iq;

        DirectTpcTensor t_iqrp[4] = {
            t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_iqrp, s_rp1, uint32_t(kIdxHeads) * UT, /*is_final=*/(qm_idx == 0));
        if (qm_idx != 0) {
            DirectTpcTensor t_iqq[3] = {
                t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
            sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UT, true);
        }
        pl.prepare();
    }

    // 7b. Direct MME Indexer (idx_mme_8192[0] TW=16 8-tile ping-pong + idx_mme_4096[0] pruned 8-tok cand_mme
    //     + W=16 Top-K plans for p=0,1,2) with automatic fallback to TPC idx_score_{r2,r1} if templates absent!
    const bool pf48_mme_idx = kv_.compact_idx &&
                              (mme_p_idx_dot_t16_8192_.signal_count > 0) &&
                              (mme_d_idx_dot_t1_8192_.signal_count > 0);
    if (pf48_mme_idx) {
        // 7b-1. Flexible 8-tile ping-pong MME Indexer (TW=16, 36.0 MiB SRAM <= 47.0 MiB; supports <=64K & >64K streaming,
        //       both paged idx_pt and unpaged linear idx_k, skips padded pos_buf[t] < 0!).
        //       Tags: addr 0..7=iq[ti], 8=idx_pt(paged), 10..17=ik_f4[ti], 20..27=ik_sc[ti];
        //             srf 0..7=k_base[ti], 8..15=slot_tok[ti], 16=(16<<8)|ratio, 17=ratio, 18=flags(0 or 0x100).
        {
            constexpr int kSegTiles = 8;
            constexpr uint32_t kTW = 16u;
            const uint64_t k_sz = align_up(8192ull * kIdxDim * 2ull);
            const uint64_t d_sz = align_up(uint64_t(kTW) * kIdxHeads * 8192ull * 4ull);
            const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
            const uint64_t s_d[2] = {align_up(s_k[1] + k_sz), align_up(align_up(s_k[1] + k_sz) + d_sz)};
            const uint32_t cm = mme_p_idx_dot_t16_8192_.signal_count;
            const uint32_t red_grid = 128u * kTW;

            pf.idx_mme_8192[0] = std::make_shared<DirectPlan>(rt_);
            auto& pl = *pf.idx_mme_8192[0];
            SobTracker sob;
            int s_m_in[kSegTiles], s_m_out[kSegTiles];
            for (int ti = 0; ti < kSegTiles; ++ti) {
                s_m_in[ti] = sob.next_sob++;
                s_m_out[ti] = sob.next_sob++;
            }
            auto emit_unpack = [&](int ti) {
                const int buf = ti & 1;
                pl.set_opt_id(ti);
                DirectTpcTensor tu[5] = {
                    t_idx_data_quad(kv_, 3, 0, 1u),
                    t_idx_sc_quad(kv_, 3, 0, 1u),
                    t2(s_k[buf], DType::BF16, kIdxDim, 8192u),
                    t1(sc_.pos_buf, DType::I32, UT),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                const int ttu[5] = {
                    kv_.paged_idx ? -1 : (10 + ti),
                    kv_.paged_idx ? -1 : (20 + ti),
                    -1,
                    -1,
                    kv_.paged_idx ? 8 : -1,
                };
                const uint32_t su[4] = {uint32_t(ti * 8192), 0u, (kTW << 8) | 1u, 0u};
                const int stu[4] = {ti, 8 + ti, 16, -1};
                sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s_m_in[ti], 24, ttu, stu);
            };
            auto emit_mme = [&](int ti) {
                const int buf = ti & 1;
                const int b_fence = (buf == 0) ? 3 : 2;
                pl.set_opt_id(ti);
                const uint32_t wt = (ti < 2) ? 24u : 48u;
                pl.add_mme(mme_p_idx_dot_t16_8192_, sc_.iq, s_k[buf], s_d[buf], 0,
                           s_m_in[ti], wt, s_m_out[ti], {ti, -1, -1, -1}, b_fence);
            };
            auto emit_reduce = [&](int ti) {
                const int buf = ti & 1;
                const int b_fence = (buf == 0) ? 3 : 2;
                DirectTpcTensor tr[5] = {
                    t3(s_d[buf], DType::F32, 8192u, kIdxHeads, kTW),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, UT),
                    t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                const int ttr[5] = {-1, -1, -1, -1, kv_.paged_idx ? 8 : -1};
                const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, 0u};
                const int str[4] = {8 + ti, ti, 17, 18};
                if (ti < kSegTiles - 2) {
                    pl.set_opt_id(kSegTiles + ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                     s_m_out[ti], cm, s_m_in[ti + 2], 24, ttr, str, b_fence);
                    pl.set_opt_id(2 * kSegTiles + ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                     s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
                } else {
                    pl.set_opt_id(ti);
                    sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                     s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
                }
            };
            emit_unpack(0); emit_mme(0);
            emit_unpack(1); emit_mme(1);
            for (int ti = 2; ti < kSegTiles; ++ti) {
                emit_reduce(ti - 2);
                emit_unpack(ti);
                emit_mme(ti);
            }
            emit_reduce(kSegTiles - 2);
            emit_reduce(kSegTiles - 1);
            pl.set_opt_id(-1);
            pl.prepare();
        }

        // 7b-2. Pruned 8-token Direct MME Indexer (L24..36 when clen > 16384; uses sc_.idx_scores_stride!)
        //       Tags: addr 0..7=iq[t_off+k]; srf 0=(t_off<<8), srf 1=slot_fold_const(kv_slot).
        {
            constexpr int n_tok = 8;
            const uint64_t k_sz = align_up(16384ull * kIdxDim * 2ull);
            const uint64_t d_sz = align_up(32ull * 8192ull * 4ull);
            const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
            const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
            const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;

            pf.idx_mme_4096[0] = std::make_shared<DirectPlan>(rt_);
            auto& pl = *pf.idx_mme_4096[0];
            SobTracker sob;
            const int s_pk[2] = {sob.next_sob++, sob.next_sob++};
            const int s_md[2] = {sob.next_sob++, sob.next_sob++};
            uint32_t acc_pk[2] = {0u, 0u};
            uint32_t acc_md[2] = {0u, 0u};
            uint64_t sp = align_up(s_k[1] + k_sz);
            uint64_t s_d[n_tok][2]{};
            for (int t = 0; t < n_tok; ++t) {
                s_d[t][0] = sp; sp += d_sz;
                s_d[t][1] = sp; sp += d_sz;
            }
            for (int t = 0; t < n_tok; ++t) {
                const int b = t & 1;
                const int b_fence = (b == 0) ? 3 : 2;
                const int w_pk = (t < 2) ? -1 : s_md[b];
                const uint32_t wt_pk = (t < 2) ? 0u : acc_md[b];
                const uint32_t spk_v2[4] = {uint32_t(t), 1u, 0u, slot_fold_const(0)};
                const int st_pk_v2[4] = {-1, -1, 0, 1};
                DirectTpcTensor tpk[7] = {
                    t_idx_data_quad(kv_, 3, 0, uint32_t(kv_.max_slots)),
                    t_idx_sc_quad(kv_, 3, 0, uint32_t(kv_.max_slots)),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t1(sc_.pos_buf, DType::I32, UT),
                    t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                acc_pk[b] += sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, w_pk, wt_pk,
                                              s_pk[b], 24, {}, st_pk_v2, (w_pk >= 0) ? b_fence : -1);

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
                t2(sc_.iw, DType::F32, kIdxHeads, UT),
                t1(sc_.pos_buf, DType::I32, UT),
                t2(sc_.cand_cnt, DType::I32, 64u, UT),
                t2(sc_.idx_scores, DType::F32, isc_stride, UT),
            };
            const uint32_t sr[5] = {0u, 0u, 1u, 0u, 2u /*is_pruned=2 fused launch*/};
            const int st_r[5] = {-1, -1, -1, 0, -1};
            sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u * uint32_t(2 * n_tok),
                             s_md[1], acc_md[1], -1, 24, {}, st_r, 2);
            pl.prepare();
        }

        // 7b-3. W=16 Top-K-only plans for p=0,1,2 (r2 & r1 -> 3x better TPC balance + 0 cross-wave host syncs!)
        //       Stored in idx_topk[0..1] (p=0), idx_mme_1024[0..1] (p=1), idx_mme_2048[0..1] (p=2); [0]=r2, [1]=r1.
        auto build_pf48_topk16 = [&](int ratio, uint32_t p_idx) -> std::shared_ptr<DirectPlan> {
            auto plp = std::make_shared<DirectPlan>(rt_);
            auto& pl = *plp;
            SobTracker sob;
            constexpr uint32_t W = 16u;
            const uint64_t h_off = uint64_t(p_idx) * W;
            DirectTpcTensor t_p1[8] = {
                t2(sc_.idx_scores + h_off * isc_stride * 4ull, DType::F32, isc_stride, W),
                t1(sc_.pos_buf + h_off * 4ull, DType::I32, W),
                t2(sc_.cand_blocks + h_off * 2048ull * 4ull, DType::I32, 2048u, W),
                t2(sc_.cand_cnt + h_off * 64ull * 4ull, DType::I32, 64u, W),
                t2(sc_.cand_bmax + h_off * bmax_stride * 4ull, DType::F32, bmax_stride, W),
                t3(sc_.topk_tmp_val + h_off * kIdxTopK * 24ull * 4ull, DType::F32, kIdxTopK, 24u, W),
                t3(sc_.topk_tmp_idx + h_off * kIdxTopK * 24ull * 4ull, DType::I32, kIdxTopK, 24u, W),
                t3(sc_.topk_tmp_cnt + h_off * 64ull * 24ull * 4ull, DType::I32, 64u, 24u, W),
            };
            const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 1u};
            const int st_p1[6] = {-1, -1, 0, -1, -1, -1};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * W, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * W, false, -2, 0, 24, {}, st_p1);

            DirectTpcTensor t_p2[10] = {
                t1(sc_.pos_buf + h_off * 4ull, DType::I32, W),
                t2(sc_.cand_blocks + h_off * 2048ull * 4ull, DType::I32, 2048u, W),
                t2(sc_.cand_cnt + h_off * 64ull * 4ull, DType::I32, 64u, W),
                t2(sc_.cand_bmax + h_off * bmax_stride * 4ull, DType::F32, bmax_stride, W),
                t3(sc_.topk_tmp_val + h_off * kIdxTopK * 24ull * 4ull, DType::F32, kIdxTopK, 24u, W),
                t3(sc_.topk_tmp_idx + h_off * kIdxTopK * 24ull * 4ull, DType::I32, kIdxTopK, 24u, W),
                t3(sc_.topk_tmp_cnt + h_off * 64ull * 24ull * 4ull, DType::I32, 64u, 24u, W),
                t2(sc_.c_idxs + h_off * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                t2(sc_.stream_topk_val + h_off * kIdxTopK * 4ull, DType::F32, kIdxTopK, W),
                t2(sc_.stream_cand_val + h_off * 2048ull * 4ull, DType::F32, 2048u, W),
            };
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, W, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, W, true, -2, 0, 24, {}, st_p1);
            pl.prepare();
            return plp;
        };
        pf.idx_topk[0]     = build_pf48_topk16(2, 0u);
        pf.idx_topk[1]     = build_pf48_topk16(1, 0u);
        pf.idx_mme_1024[0] = build_pf48_topk16(2, 1u);
        pf.idx_mme_1024[1] = build_pf48_topk16(1, 1u);
        pf.idx_mme_2048[0] = build_pf48_topk16(2, 2u);
        pf.idx_mme_2048[1] = build_pf48_topk16(1, 2u);
    } else {
        auto build_pf48_idx_score = [&](int ratio) -> std::unique_ptr<DirectPlan> {
            auto plp = std::make_unique<DirectPlan>(rt_);
            auto& pl = *plp;
            SobTracker sob;
            const int s_src = (ratio == 2) ? 0 : 3;
            const uint32_t max_cmp = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const uint32_t s_isc_v2[4] = {uint32_t(ratio), 0u, 0u,
                                          kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            const int st_isc_v2[4] = {-1, -1, 0, kv_.paged_idx ? 2 : -1};
            if (kv_.compact_idx) {
                DirectTpcTensor t_isc[9] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t_idx_data_quad(kv_, s_src, 0, 1u),
                    t_idx_sc_quad(kv_, s_src, 0, 1u),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, UT),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                    t_idx_pt(kv_, s_src, sc_.pos_buf),
                };
                const int tt_isc[9] = {-1, kv_.paged_idx ? -1 : 0, kv_.paged_idx ? -1 : 1,
                                       -1, -1, -1, -1, -1, kv_.paged_idx ? 0 : -1};
                sob.add_tpc(pl, k_.indexer_score_f4, t_isc, s_isc_v2, 24u * UT, false, -2, 0, 24, tt_isc, st_isc_v2);
            } else {
                DirectTpcTensor t_isc[7] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t2(kv_.idx_addr(s_src, 0), DType::BF16, kIdxDim, max_cmp),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, UT),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                };
                const uint32_t s_isc[3] = {uint32_t(ratio), 0u, 0u};
                const int st_isc[3] = {-1, -1, 0};
                const int tt_isc[7] = {-1, 0, -1, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_score, t_isc, s_isc, 24u * UT, false, -2, 0, 24, tt_isc, st_isc);
            }
            DirectTpcTensor t_p1[8] = {
                t2(sc_.idx_scores, DType::F32, isc_stride, UT),
                t1(sc_.pos_buf, DType::I32, UT),
                t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                t2(sc_.cand_cnt, DType::I32, 64u, UT),
                t2(sc_.cand_bmax, DType::F32, bmax_stride, UT),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
            };
            const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 1u};
            const int st_p1[6] = {-1, -1, 1, -1, -1, -1};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UT, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UT, false, -2, 0, 24, {}, st_p1);

            DirectTpcTensor t_p2[10] = {
                t1(sc_.pos_buf, DType::I32, UT),
                t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                t2(sc_.cand_cnt, DType::I32, 64u, UT),
                t2(sc_.cand_bmax, DType::F32, bmax_stride, UT),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UT),
                t2(sc_.stream_cand_val, DType::F32, 2048u, UT),
            };
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, UT, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, UT, true, -2, 0, 24, {}, st_p1);
            pl.prepare();
            return plp;
        };
        pf.idx_score_r2 = build_pf48_idx_score(2);
        pf.idx_score_r1 = build_pf48_idx_score(1);
    }

    // 8. Pre-offset 16-token Attention subplans for p=0,1,2 (ZERO host syncs between waves!)
    //    att_win[0..2]: N_kv=256, has_cmp=0, tags: 0=win_kv, 1=sink
    //    att_sh768_r2[0..2]: sp640_r2 (p=0,1,2), tags: 0=win_kv, 1=cmp_kv, 2=sink, 3=cmp_sc
    //    att_sh768_r1[0..1] + att_sp640_r1: sp640_r1 (p=0,1,2), tags: 0=win_kv, 1=cmp_kv, 2=sink, 3=cmp_sc
    auto build_pf48_att = [&](int ratio, uint32_t p_idx) -> std::unique_ptr<DirectPlan> {
        auto plp = std::make_unique<DirectPlan>(rt_);
        auto& pl = *plp;
        SobTracker sob;
        constexpr uint32_t W = 16u;
        const uint64_t h_off = uint64_t(p_idx) * W;
        const bool has_cmp = (ratio > 0);
        const uint32_t N_kv = has_cmp ? 640u : 256u;
        const MmeTemplate& tm_qk = has_cmp ? mme_att_qk_16_640_ : mme_att_qk_16_256_;
        const MmeTemplate& tm_pv = has_cmp ? mme_att_pv_16_640_ : mme_att_pv_16_256_;
        const uint64_t cos_a = has_cmp ? cos_cmp : cos_win;
        const uint64_t sin_a = has_cmp ? sin_cmp : sin_win;
        const int s_src = (ratio == 2) ? 0 : 3;
        const uint32_t cmp_cap = has_cmp ? uint32_t(kv_.pf_cmp_cap(s_src)) : 1u;

        const uint64_t q_p    = sc_.q       + h_off * uint64_t(H_loc) * kHeadDim * 2ull;
        const uint64_t ci_p   = sc_.c_idxs  + h_off * kIdxTopK * 4ull;
        const uint64_t pos_p  = sc_.pos_buf + h_off * 4ull;
        const uint64_t ogrp_p = sc_.o_grp   + h_off * 4096ull * 2ull;

        uint64_t sp = align256(rt_.sram_base());
        const uint64_t s_kv = sp; sp = align256(sp + uint64_t(W) * N_kv * kHeadDim * 2ull);
        const uint64_t s_S  = sp; sp = align256(sp + uint64_t(W) * H_loc * N_kv * 4ull);
        const uint64_t s_P  = sp; sp = align256(sp + uint64_t(W) * H_loc * N_kv * 2ull);
        const uint64_t s_O  = sp;

        if (kv_.compact_cmp) {
            DirectTpcTensor t_pk[6] = {
                t3(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap, 1),
                t3(kv_.cmp_addr(s_src, 0), DType::U8, 256u, cmp_cap, 1),
                t3(kv_.cmp_sc_addr(s_src, 0), DType::U8, 32u, cmp_cap, 1),
                t2(ci_p, DType::I32, kIdxTopK, W),
                t1(pos_p, DType::I32, W),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, W),
            };
            const uint32_t s_pk[5] = {uint32_t(-13), has_cmp ? 1u : 0u, uint32_t(ratio), uint32_t(kWinSize), kSlotFoldLegacy};
            const int tt_pk[6] = {0, has_cmp ? 1 : -1, has_cmp ? 3 : -1, -1, -1, -1};
            sob.add_tpc(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk, N_kv * W, false, -2, 0, 24, tt_pk);
        } else {
            DirectTpcTensor t_pk[5] = {
                t3(kv_.win_addr(0, 0), DType::BF16, kHeadDim, kWinCap, 1),
                t3(kv_.cmp_addr(s_src, 0), DType::BF16, kHeadDim, cmp_cap, 1),
                t2(ci_p, DType::I32, kIdxTopK, W),
                t1(pos_p, DType::I32, W),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, W),
            };
            const uint32_t s_pk[4] = {uint32_t(-13), has_cmp ? 1u : 0u, uint32_t(ratio), uint32_t(kWinSize)};
            const int tt_pk[5] = {0, has_cmp ? 1 : -1, -1, -1, -1};
            sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, N_kv * W, false, -2, 0, 24, tt_pk);
        }

        const int s_qk = sob.next_sob++;
        for (uint32_t g = 0; g < W; ++g) {
            pl.add_mme(tm_qk,
                       q_p  + uint64_t(g) * H_loc * kHeadDim * 2ull,
                       s_kv + uint64_t(g) * N_kv * kHeadDim * 2ull,
                       s_S  + uint64_t(g) * H_loc * N_kv * 4ull,
                       0, (g == 0) ? sob.last_sob : -1, (g == 0) ? sob.last_credits : 0u, s_qk);
        }
        sob.last_sob = s_qk;
        sob.last_credits = tm_qk.signal_count * W;

        DirectTpcTensor t_sm[5] = {
            t3(s_S, DType::F32, N_kv, H_loc, W),
            t1(attn_sink_addr(shared_w_->addr("l0.attn.sink")), DType::F32, H_loc),
            t2(ci_p, DType::I32, kIdxTopK, W),
            t1(pos_p, DType::I32, W),
            t3(s_P, DType::BF16, N_kv, H_loc, W),
        };
        const uint32_t s_sm[5] = {2u /*mode=2 per-token pos_buf*/, has_cmp ? 1u : 0u, uint32_t(ratio),
                                  uint32_t(kWinSize), f32_bits(kAttnScale)};
        const int tt_sm[5] = {-1, has_cmp ? 2 : 1, -1, -1, -1};
        sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc * W, false, -2, 0, 24, tt_sm);

        const int s_pv = sob.next_sob++;
        for (uint32_t g = 0; g < W; ++g) {
            pl.add_mme(tm_pv,
                       s_P  + uint64_t(g) * H_loc * N_kv * 2ull,
                       s_kv + uint64_t(g) * N_kv * kHeadDim * 2ull,
                       s_O  + uint64_t(g) * H_loc * kHeadDim * 2ull,
                       0, (g == 0) ? sob.last_sob : -1, (g == 0) ? sob.last_credits : 0u, s_pv);
        }
        sob.last_sob = s_pv;
        sob.last_credits = tm_pv.signal_count * W;

        DirectTpcTensor t_ogrp = t3(ogrp_p, DType::BF16, 4096u, W, G_loc);
        t_ogrp.strides[0] = 1u;
        t_ogrp.strides[1] = 4096u;
        t_ogrp.strides[2] = UT * 4096u;
        DirectTpcTensor t_ir[5] = {
            t3(s_O, DType::BF16, kHeadDim, H_loc, W),
            rope_tensor(cos_a, rope_, 0x3f800000u),
            rope_tensor(sin_a, rope_),
            t1(pos_p, DType::I32, W),
            t_ogrp,
        };
        sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W, true, -2, 0, 24);
        pl.prepare();
        return plp;
    };
    for (uint32_t p = 0u; p < 3u; ++p) {
        pf.att_win[p]      = build_pf48_att(0, p);
        pf.att_sh768_r2[p] = build_pf48_att(2, p);
    }
    pf.att_sh768_r1[0] = build_pf48_att(1, 0u);
    pf.att_sh768_r1[1] = build_pf48_att(1, 1u);
    pf.att_sp640_r1    = build_pf48_att(1, 2u);

    // 9. post_attn (wo_a + wo_b -> sc_.attn_out_part; tags 0,1=woa, 8=wob)
    pf.post_attn = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.post_attn;
        const int s_woa = sob.next_sob++;
        constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * 2ull;
        const uint64_t a_grp_bytes = uint64_t(UT) * 4096ull * 2ull;
        for (int gr = 0; gr < int(G_loc); ++gr) {
            pl.add_mme(mme_woa_s8_t48_,
                       sc_.o_grp + uint64_t(gr) * a_grp_bytes,
                       bf16_woa_addr_[0] + uint64_t(gr) * kWoaGrpW,
                       sc_.o_proj + uint64_t(gr) * uint64_t(kOLora) * 2ull,
                       0, -1, 0u, s_woa, {-1, gr, -1, -1});
        }
        sob.last_sob = s_woa;
        sob.last_credits = mme_woa_s8_t48_.signal_count * G_loc;
        sob.add_mme(pl, mme_wob_tp4_t48_, sc_.o_proj, bf16_wob_addr_[0], sc_.attn_out_part,
                    true, -2, 0, {-1, 8, -1, -1});
        pl.prepare();
    }

    // 10. post_attn_b (after Attn AG/AR: hc_post + hcmix + hc_sinkhorn_pre_norm; tags 0=fn, 1=scale, 2=base, 3=ffn_norm)
    pf.post_attn_b = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *pf.post_attn_b;
        DirectTpcTensor t_sub = ag48
            ? t3(sc_.attn_out, DType::BF16, kDim, UT, uint32_t(cfg_.world_size))
            : t2(sc_.attn_out, DType::BF16, kDim, UT);
        DirectTpcTensor t_hp[6] = {
            t_sub,
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {ag48 ? 4u : 0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
        sob.add_mme(pl, mme_hcmix_t48_, sc_.h, bf16_hc_ffn_fn_[0], sc_.hc_mixes, false, -2, 0, {-1, 0, -1, -1});
        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(shared_w_->addr("l0.hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr("l0.hc_ffn.base"), DType::F32, 24),
            t1(shared_w_->addr("l0.ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | 0x100u};
        const int tt_sk[10] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, true, -2, 0, 24, tt_sk);
        pl.prepare();
    }

    // 11. Flat SRAM MoE plans (reusing shared flat_sram_* / flat_hbm_* core -> ~0 KiB extra code pool!)
    //     CRITICAL: moe_route_pack enables bit17 (use_tok_active) so padded rows t >= T_valid get idx_local = -1!
    {
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 128u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);
        const bool pf_flat_w2_hilo = any_w2_hilo_any(/*is_prefill=*/true);
        const uint32_t flat_max_rows = sc_.moe_flat_max_rows;
        const uint32_t flat_max_rows_1p = sc_.moe_flat_max_rows_1p;
        const uint32_t flat_w2_rows = pf_flat_w2_hilo ? (2u * flat_max_rows) : flat_max_rows;
        const uint32_t flat_rd_hilo_bit = pf_flat_w2_hilo ? 0x200u : 0u;

        pf.moe_route_c1 = std::make_unique<DirectPlan>(rt_);
        {
            SobTracker sob;
            auto& pl = *pf.moe_route_c1;
            const int s_gate = sob.next_sob++;
            pl.add_mme(mme_gate_t48_, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
                       -1, 0, s_gate, {-1, 0, -1, -1});
            const int s_ready = sob.next_sob++;
            uint32_t cred_ready = 0u;
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0u, s_ready);
            const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[6] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                    t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                const int tt_rg[6] = {-1, 1, 2, -1, -1, -1};
                cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT,
                                               s_gate, mme_gate_t48_.signal_count, s_ready, 24, tt_rg);
            } else {
                DirectTpcTensor t_rg[5] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                const int tt_rg[5] = {-1, 1, -1, -1, -1};
                cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT,
                                               s_gate, mme_gate_t48_.signal_count, s_ready, 24, tt_rg);
            }
            sob.last_sob = s_ready;
            sob.last_credits = cred_ready;
            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_cnt, DType::I32, 1u, 1u, 1u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.tok_active, DType::I32, UT),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16) | (1u << 17)};
            sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, true);
            pl.prepare();
        }

        pf.moe_gather_flat_c1 = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_gf[10] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                t2(sc_.moe_x_exp, DType::U8, kDim, flat_max_rows),
                t2(sc_.moe_exp_tw, DType::F32, 64u, flat_max_rows),
                t2(sc_.moe_exp_sx, DType::F32, 64u, flat_max_rows),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
            };
            const uint32_t s_gf[1] = {uint32_t(kTopK) | (4u << 8) | (e_loc_u << 12)};
            pf.moe_gather_flat_c1->add_tpc_grid(k_.moe_gather_flat_f8, t_gf, s_gf, {24u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            pf.moe_gather_flat_c1->prepare();
        }

        auto build_flat_red = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
            out_pl = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_rd[7] = {
                t2(sc_.moe_y_w2, DType::BF16, kDim, flat_w2_rows),
                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.y_moe_part, DType::BF16, kDim, UT),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
            };
            const uint32_t g_sh = 1u;
            const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u) | flat_rd_hilo_bit, uint32_t(-1)};
            out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UT << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            out_pl->prepare();
        };
        build_flat_red(pf.moe_reduce_flat_c1, false);
        build_flat_red(pf.moe_reduce_flat_acc_c1, true);
        if (layer_wht64_mask_ != 0ull && use_moe_fp8_143_) {
            pf.moe_gather_flat_c1_wht64 = std::make_unique<DirectPlan>(rt_);
            {
                DirectTpcTensor t_gf[10] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                    t2(sc_.moe_x_exp, DType::U8, kDim, flat_max_rows_1p),
                    t2(sc_.moe_exp_tw, DType::F32, 64u, flat_max_rows_1p),
                    t2(sc_.moe_exp_sx, DType::F32, 64u, flat_max_rows_1p),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                };
                const uint32_t s_gf[1] = {uint32_t(kTopK) | (4u << 8) | (e_loc_u << 12)};
                pf.moe_gather_flat_c1_wht64->add_tpc_grid(k_.moe_gather_flat_f8, t_gf, s_gf, {24u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                pf.moe_gather_flat_c1_wht64->prepare();
            }
            auto build_flat_red_wht64 = [&](std::unique_ptr<DirectPlan>& out_pl, bool accum) {
                out_pl = std::make_unique<DirectPlan>(rt_);
                DirectTpcTensor t_rd[7] = {
                    t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows_1p),
                    t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                    t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows_1p),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                    t2(sc_.y_moe_part, DType::BF16, kDim, UT),
                    t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 2688u : 1024u),
                };
                const uint32_t g_sh = 1u;
                const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u), uint32_t(-1)};
                out_pl->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UT << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                out_pl->prepare();
            };
            build_flat_red_wht64(pf.moe_reduce_flat_c1_wht64, false);
            build_flat_red_wht64(pf.moe_reduce_flat_acc_c1_wht64, true);
        }
    }

    // 12. shared[0..1] + add_sh_to_moe[0..1] + post_moe
    for (int db = 0; db < 2; ++db) {
        pf.shared[db] = std::make_unique<DirectPlan>(rt_);
        {
            SobTracker sob;
            auto& pl = *pf.shared[db];
            sob.add_mme(pl, mme_sh13_tp4_t48_, sc_.x_norm, bf16_sh13_addr_[0], sc_.sh_y,
                        false, -2, 0, {-1, 0, -1, -1});
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
            sob.add_mme(pl, mme_sh2_tp4_t48_, sc_.sh_act, bf16_sh2_addr_[0], sc_.s_out,
                        true, -2, 0, {-1, 1, -1, -1});
            pl.prepare();
        }
        pf.add_sh_to_moe[db] = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_wr[4] = {
                t2(sc_.s_out, DType::BF16, kDim, UT),
                t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                t2(sc_.sh_act_scale, DType::F32, 64u, UT),
                t2(sc_.y_moe_part, DType::BF16, kDim, UT),
            };
            const uint32_t s_wr[1] = {4u};
            pf.add_sh_to_moe[db]->add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            pf.add_sh_to_moe[db]->prepare();
        }
    }
    pf.post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*pf.post_moe, 0, kT, /*hcl_fp32=*/false, /*fp8_sh2=*/false, /*c_scale_tag=*/-1,
                        /*ag_reduce=*/ag48, /*comb_tr=*/false, /*sh_hilo_override=*/-1, /*deinter_sub=*/false,
                        /*no_aux=*/true);
    pf.post_moe->prepare();

    // 13. head (patchable addr tags 0=h_last, 1=pm_last -> extracts exact t = T_valid - 1!)
    pf.head = std::make_unique<DirectPlan>(rt_);
    {
        const uint32_t V_loc = uint32_t(tp4_vocab());
        const uint32_t v_off = uint32_t(tp4_vocab_off());
        auto& ph = *pf.head;
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, 1),
            t2(sc_.pre_mix_a, DType::F32, 4, 1),
            t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, 1),
        };
        const int tt_fn[4] = {0, 1, -1, -1};
        ph.add_tpc_grid(k_.final_norm, t_fn, s_eps, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0, 0xa, tt_fn);
        ph.add_mme(mme_lmhead_tp4_t1_, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0, 0, 1, 1);
        DirectTpcTensor t_am[3] = {
            t2(sc_.logits, DType::F32, V_loc, 1),
            t3(sc_.argmax_val, DType::F32, 64, 24, 1),
            t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
        };
        const uint32_t s_am[2] = {V_loc, v_off};
        ph.add_tpc_grid(k_.argmax, t_am, s_am, {24u, 1, 1, 1, 1}, 0, 24, 1, mme_lmhead_tp4_t1_.signal_count, 2);
        DirectTpcTensor t_r3[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, 1),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, 1),
            t3(sc_.argmax_val, DType::F32, 64, 24, 1),
            t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            t1(sc_.tok_ids, DType::I32, 1),
            t2(sc_.tp4_ag_part, DType::F32, 64, 1),
        };
        const uint32_t s_r3[2] = {0u, 3u};
        ph.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {1u, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
        ph.prepare();
    }

    pf.built = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][CODE_POOL][PF48] TOTAL delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB, ag48=%d)\n",
                    double(int64_t(cp_after) - int64_t(cp_before)) / 1024.0,
                    double(cp_after) / double(1ull << 20), ag48 ? 1 : 0);
    }
}

void Dsv41Engine::ensure_pf_vl_route_c1(Prefill128Plans& pf, int chunk_T, const Prefill128Plans* keep_pf) {
    if (pf.use_flat_moe ? (pf.moe_route_c1_vl != nullptr) : (pf.moe_prep_c1_vl != nullptr)) return;
    ensure_code_pool_headroom(512ull << 10, -1, keep_pf ? keep_pf : &pf, -1, /*allow_pf=*/true);
    ensure_vl_kernels_and_mask();
    const bool is2048 = (chunk_T == 2048);
    const bool is1024 = (chunk_T == 1024);
    const bool is512  = (chunk_T == 512);
    const bool is_big = is512 || is1024 || is2048;
    const bool is256  = (chunk_T == kWinCap);
    const uint32_t UT = uint32_t(chunk_T);
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t e_loc_u = uint32_t(e_loc);
    const MmeTemplate& tm_gate = (is2048 && mme_p_gate_2048_.signal_count > 0) ? mme_p_gate_2048_
        : ((is1024 && mme_p_gate_1024_.signal_count > 0) ? mme_p_gate_1024_
        : (is_big ? mme_p_gate_512_ : (is256 ? mme_p_gate_256_ : mme_p_gate_128_)));
    const bool pf_f8_143 = use_moe_fp8_143_;
    const uint32_t dyn_m_cap = pf.sram_m_cap;
    const uint32_t c1_mpt = is256 ? 16u : 8u;
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};

    auto emit_rg_vl = [&](SobTracker& sob, DirectPlan& pl, int s_gate, uint32_t gate_creds, int s_ready) -> uint32_t {
        if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[8] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                t1(bias_vl_addr(0), DType::F32, kNumExperts),
                t1(vl_mask_addr(), DType::I32, UT),
                t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[8] = {-1, 1, 2, -1, 3, -1, -1, -1};
            return sob.add_tpc_into(pl, k_.route_gate_eplb_vl, t_rg, s_rg, UT,
                                    s_gate, gate_creds, s_ready, 24, tt_rg);
        } else {
            DirectTpcTensor t_rg[7] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
                t1(bias_vl_addr(0), DType::F32, kNumExperts),
                t1(vl_mask_addr(), DType::I32, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[7] = {-1, 1, 2, -1, -1, -1, -1};
            return sob.add_tpc_into(pl, k_.route_gate_vl, t_rg, s_rg, UT,
                                    s_gate, gate_creds, s_ready, 24, tt_rg);
        }
    };

    if (pf.use_flat_moe) {
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 128u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/pf.use_sram_moe, s_cnt, s_hits, cnt_stride, e_loc_u);
        pf.moe_route_c1_vl = std::make_unique<DirectPlan>(rt_);
        SobTracker sob;
        auto& pl = *pf.moe_route_c1_vl;
        const int s_gate = sob.next_sob++;
        pl.add_mme(tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
                   -1, 0, s_gate, {-1, 0, -1, -1});
        const int s_ready = sob.next_sob++;
        uint32_t cred_ready = 0;
        if (pf_f8_143) {
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_ready);
        } else {
            DirectTpcTensor t_cast[2] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            };
            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_ready);
        }
        cred_ready += emit_rg_vl(sob, pl, s_gate, tm_gate.signal_count, s_ready);
        sob.last_sob = s_ready;
        sob.last_credits = cred_ready;
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_cnt, DType::I32, 1u, 1u, 1u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.tok_active, DType::I32, 1u),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16)};
        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        pl.prepare();
    } else {
        pf.moe_prep_c1_vl = std::make_unique<DirectPlan>(rt_);
        SobTracker sob;
        auto& pl = *pf.moe_prep_c1_vl;
        const int s_gate = sob.next_sob++;
        pl.add_mme(tm_gate, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
                   -1, 0, s_gate, {-1, 0, -1, -1});
        const int s_ready = sob.next_sob++;
        uint32_t cred_ready = 0;
        if (pf_f8_143) {
            DirectTpcTensor t_cast[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0, s_ready);
        } else {
            DirectTpcTensor t_cast[2] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            };
            cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, -1, 0, s_ready);
        }
        cred_ready += emit_rg_vl(sob, pl, s_gate, tm_gate.signal_count, s_ready);
        sob.last_sob = s_ready;
        sob.last_credits = cred_ready;
        if (pf.use_sram_moe) {
            const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 128u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);
            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.tok_active, DType::I32, 1u),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u};
            sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u);
            const uint32_t s_shift = (e_loc_u >= 48u && UT >= 48u) ? 2u : 0u;
            const uint32_t n_slices = 1u << s_shift;
            const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK) | (s_shift << 8)};
            if (use_moe_fp8_143_) {
                DirectTpcTensor t_gs[10] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                };
                sob.add_tpc(pl, k_.moe_gather_sram_f8, t_gs, s_gs, n_slices * e_loc_u, /*is_final=*/true);
            } else {
                DirectTpcTensor t_gs[8] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                };
                sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, n_slices * e_loc_u, /*is_final=*/true);
            }
        } else {
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 64u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, e_loc_u);
            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.tok_active, DType::I32, 1u),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u};
            sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u);
            if (pf_f8_143) {
                DirectTpcTensor t_gs[10] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                };
                const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
                sob.add_tpc(pl, k_.moe_gather_sram_f8, t_gs, s_gs, e_loc_u, /*is_final=*/true);
            } else {
                DirectTpcTensor t_gs[8] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, c1_mpt, e_loc_u, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UT),
                };
                const uint32_t s_gs[2] = {dyn_m_cap, uint32_t(kTopK)};
                sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, e_loc_u, /*is_final=*/true);
            }
        }
        pl.prepare();
    }
}

void Dsv41Engine::ensure_pf48_vl_route_c1() {
    auto& pf = pf48_;
    if (pf.moe_route_c1_vl) return;
    ensure_code_pool_headroom(512ull << 10, -1, &pf, -1, /*allow_pf=*/true);
    ensure_vl_kernels_and_mask();
    constexpr uint32_t UT = 48u;
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t e_loc_u = uint32_t(e_loc);
    uint64_t s_cnt = 0, s_hits = 0;
    uint32_t cnt_stride = 128u;
    sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);

    pf.moe_route_c1_vl = std::make_unique<DirectPlan>(rt_);
    SobTracker sob;
    auto& pl = *pf.moe_route_c1_vl;
    const int s_gate = sob.next_sob++;
    pl.add_mme(mme_gate_t48_, sc_.x_norm, shared_w_->addr("l0.gate.w"), sc_.gate_logits, 0,
               -1, 0, s_gate, {-1, 0, -1, -1});
    const int s_ready = sob.next_sob++;
    uint32_t cred_ready = 0u;
    DirectTpcTensor t_cast[3] = {
        t2(sc_.x_norm, DType::BF16, kDim, UT),
        t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
        t2(sc_.moe_x_scale, DType::F32, 64u, UT),
    };
    cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, -1, 0u, s_ready);
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc_u};
    if (ep4_eplb_active_) {
        DirectTpcTensor t_rg[8] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
            t1(bias_vl_addr(0), DType::F32, kNumExperts),
            t1(vl_mask_addr(), DType::I32, UT),
            t1(eplb_lut_addr(0), DType::I32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        const int tt_rg[8] = {-1, 1, 2, -1, 3, -1, -1, -1};
        cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb_vl, t_rg, s_rg, UT,
                                       s_gate, mme_gate_t48_.signal_count, s_ready, 24, tt_rg);
    } else {
        DirectTpcTensor t_rg[7] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr("l0.gate.bias"), DType::F32, kNumExperts),
            t1(bias_vl_addr(0), DType::F32, kNumExperts),
            t1(vl_mask_addr(), DType::I32, UT),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        const int tt_rg[7] = {-1, 1, 2, -1, -1, -1, -1};
        cred_ready += sob.add_tpc_into(pl, k_.route_gate_vl, t_rg, s_rg, UT,
                                       s_gate, mme_gate_t48_.signal_count, s_ready, 24, tt_rg);
    }
    sob.last_sob = s_ready;
    sob.last_credits = cred_ready;
    DirectTpcTensor t_rp[5] = {
        t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
        t2(s_cnt, DType::I32, cnt_stride, 24u),
        t3(s_cnt, DType::I32, 1u, 1u, 1u),
        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
        t1(sc_.tok_active, DType::I32, UT),
    };
    const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc_u | (1u << 16) | (1u << 17)};
    sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, true);
    pl.prepare();
}

}  // namespace g2m
