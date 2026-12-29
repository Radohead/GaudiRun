// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano Rolling-SRAM MoE (extracted from mistral5_prefill.cpp).
#include "mistral5_internal.hpp"
#include "g2m/tpc_validate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace g2m {
using namespace m5_detail;

void Mistral5Engine::ensure_sram_moe_plans() {
    if (sram_moe_ready_) return;
    const uint32_t H = cfg_.hidden;
    const uint32_t J = cfg_.topk;
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t D = cfg_.moe_latent;
    const bool is_tp = (tp_world_ > 1);

    sram_moe_W_ = (tp_world_ == 4) ? 12u : ((tp_world_ == 2) ? 6u : 3u);
    sram_moe_exp_bytes_ = uint64_t(mi_loc) * uint64_t(D) * 2ull;
    const uint64_t sram_stride = 18ull * 1024ull * 1024ull;
    sram_moe_buf_[0] = (rt_->sram_base() + 4095ull) & ~4095ull;
    sram_moe_buf_[1] = sram_moe_buf_[0] + sram_stride;
    if ((sram_moe_buf_[1] + sram_stride - rt_->sram_base()) > rt_->sram_usable()) {
        throw std::runtime_error("mistral5: Rolling-SRAM MoE ping-pong exceeds usable SRAM (need 36 MiB)");
    }

    const uint32_t max_waves = (cfg_.experts + sram_moe_W_ - 1u) / sram_moe_W_;
    const uint32_t n_chunk_plans = (max_waves + 42u) / 43u;
    const uint32_t total_stages = std::max(96u, n_chunk_plans * 43u * 2u);
    const uint32_t max_ecbs = (tp_world_ == 1) ? 1536u : ((tp_world_ == 2) ? 960u : 640u);
    const size_t max_code = (tp_world_ == 1) ? (8u << 20) : ((tp_world_ == 2) ? (6u << 20) : (4u << 20));
    sram_moe_dyn_ = std::make_unique<DirectDynMmeSet>(*rt_, total_stages, max_ecbs, max_code);

    uint32_t b0 = 0;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.ffn_types[b] == M5FfnKind::MoE) { b0 = b; break; }
    }
    const auto& w0 = bw_[b0];
    if (moe_3d_layout_.num_moe_layers == 0u || moe_3d_layout_.total_experts == 0u) {
        throw std::logic_error("mistral5: Rolling-SRAM MoE requires validated 3D contiguous trunk MoE layout");
    }

    auto build_sram_plan = [&](bool is_w2, uint32_t wave_base, uint32_t stage_base) -> M5SramChunkPlan {
        const uint32_t n_w = std::min(43u, max_waves - wave_base);
        const uint32_t N_out = is_w2 ? D : mi_loc;
        const uint32_t K_in = is_w2 ? mi_loc : D;
        const uint32_t NG = N_out / 256u;
        const uint32_t NB = K_in / 32u;
        (void)NG; (void)NB;
        const std::array<uint32_t, 5> grid = {24u, 1u, 1u, 1u, 1u};
        const uint64_t base_wq = is_w2 ? moe_3d_layout_.w2_wq_base : moe_3d_layout_.w1_wq_base;
        const uint64_t base_bs = is_w2 ? moe_3d_layout_.w2_bs_base : moe_3d_layout_.w1_bs_base;
        const uint32_t total_experts = moe_3d_layout_.total_experts;

        M5SramChunkPlan cp;
        cp.wave_base = wave_base;
        cp.wave_cnt = n_w;
        cp.stage_base = stage_base;

        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(is_w2 ? "pf_moe_sram_w2" : "pf_moe_sram_w1");
        for (uint32_t w = 0; w < n_w; ++w) {
            const int s_deq = int(w);
            const int s_mme = (w + 2u < n_w) ? int(48u + w) : 94;
            const int w_deq = (w < 2u) ? -1 : int(48u + w - 2u);
            const int f_buf = (w & 1u) ? 2 : 3;

            pl->set_opt_id(int(w));
            if (w >= 2u) pl->set_next_dyn_wait(int(w - 2u));
            const DirectTpcTensor td[5] = {
                tpc_tensor_3d(base_wq, DType::U8, N_out, K_in / 2u, total_experts),
                tpc_tensor_3d(base_bs, DType::U8, N_out, K_in / 32u, total_experts),
                tpc_tensor_1d(sc_.moe_exp_ids, DType::I32, 528u),
                tpc_tensor_3d(sram_moe_buf_[w & 1u], DType::BF16, N_out, K_in, sram_moe_W_),
                tpc_tensor_1d(sc_.moe_cur_layer, DType::I32, 1u),
            };
            if (w == 0u) {
                for (const auto& tdesc : td) validate_tpc_tensor_desc(tdesc);
            }
            const uint32_t srfs[3] = {(wave_base + w) * sram_moe_W_, sram_moe_W_, cfg_.experts};
            // Static 3D base_wq/base_bs + HBM cur_layer -> ZERO addr patches, ZERO dirty ECB bytes on w1/w2!
            pl->add_tpc_grid(k_.moe_deq_sram, td, srfs, grid, 0u, 24u, w_deq,
                             (w >= 2u) ? 2u : 0u, s_deq, 0xa, {}, 0u, {}, f_buf);
            pl->add_dyn_mme(sram_moe_dyn_.get(), stage_base + w, s_deq, s_mme, f_buf);
        }
        pl->prepare();
        const auto rep = pl->audit_sync_manager(~uint64_t(0));
        if (!rep.ok) {
            std::string msg = "mistral5: SRAM MoE SyncAudit failed:";
            for (const auto& e : rep.errors) msg += " " + e;
            throw std::runtime_error(msg);
        }
        cp.plan = std::move(pl);
        return cp;
    };

    sram_w1_plans_.clear();
    sram_w2_plans_.clear();
    sram_w1_plans_.reserve(n_chunk_plans);
    sram_w2_plans_.reserve(n_chunk_plans);
    for (uint32_t ci = 0; ci < n_chunk_plans; ++ci) {
        sram_w1_plans_.push_back(build_sram_plan(/*is_w2=*/false, ci * 43u, ci * 43u));
        sram_w2_plans_.push_back(build_sram_plan(/*is_w2=*/true, ci * 43u, (n_chunk_plans + ci) * 43u));
    }

    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    sram_mpad_buckets_ = {1024u, 2048u, 3072u, 4096u, 6144u, 8192u, 10240u,
                          16384u, 24576u, 32768u, 45056u, 53248u, 61440u};
    sram_gather_plans_.resize(sram_mpad_buckets_.size());
    for (size_t bi = 0; bi < sram_mpad_buckets_.size(); ++bi) {
        const uint32_t M_bkt = sram_mpad_buckets_[bi];
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag("pf_moe_sram_gather");
        PlanBuilder pb(*pl);
        DirectTpcTensor t[3] = {
            tpc_tensor_2d(sc_.moe_lat, DType::BF16, D, kMaxPrefillChunk),
            tpc_tensor_1d(sc_.moe_gather_tok, DType::I32, M_bkt),
            tpc_tensor_2d(sc_.moe_x_sorted, DType::BF16, D, M_bkt),
        };
        pb.tpc(k_.moe_pf_gather, t, {}, {M_bkt, 1u, 1u, 1u, 1u}, 0u, 24u, SobHandle{}, SobHandle{});
        pl->prepare();
        sram_gather_plans_[bi] = std::move(pl);
    }
    {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag("pf_moe_sram_relu2");
        PlanBuilder pb(*pl);
        sram_relu2_h_rtot_ = pb.alloc_srf_patch();
        DirectTpcTensor t[2] = {
            tpc_tensor_2d(sc_.moe_h_sorted, DType::BF16, mi_loc, kMoeSramMPadMax),
            tpc_tensor_2d(sc_.moe_a_sorted, DType::BF16, mi_loc, kMoeSramMPadMax),
        };
        const uint32_t s_relu2[2] = {s_clamp[0], kMoeSramMPadMax};
        const SrfPatchHandle sh_r[2] = {SrfPatchHandle{}, sram_relu2_h_rtot_};
        pb.tpc(k_.pf_clamped_relu2, t, s_relu2, {24u, 1u, 1u, 1u, 1u}, 0u, 24u,
               SobHandle{}, SobHandle{}, 0xa, {}, sh_r);
        pl->prepare();
        sram_relu2_plan_ = std::move(pl);
    }
    // Pre-allocate flat host scratch for zero-alloc run_sram_moe_layer.
    sram_host_.top_idx_host.reserve(size_t(kMaxPrefillChunk) * J);
    sram_host_.act_exps.reserve(cfg_.experts);
    sram_host_.csr_tok.reserve(size_t(kMaxPrefillChunk) * J);
    sram_host_.csr_pos.reserve(size_t(kMaxPrefillChunk) * J);
    sram_host_.tiles.reserve(cfg_.experts + 512u);
    sram_host_.gather_tok.reserve(kMoeSramMPadMax);
    sram_host_.scatter_pos.reserve(size_t(kMaxPrefillChunk) * J);
    sram_host_.exp_tile_head.reserve(cfg_.experts);
    sram_host_.exp_tile_next.reserve(cfg_.experts + 512u);
    sram_host_.exp_load.reserve(cfg_.experts);
    sram_host_.order.reserve(cfg_.experts);
    sram_host_.wave_load.reserve(max_waves);
    sram_host_.wave_exp_off.reserve(max_waves * sram_moe_W_);
    sram_host_.wave_exp_cnt.reserve(max_waves);
    sram_host_.all_exp_ids.reserve(size_t(max_waves) * sram_moe_W_);
    sram_host_.jobs_w.reserve(size_t(sram_moe_W_) * 8u);
    sram_host_.sjobs.reserve(size_t(sram_moe_W_) * 8u);

    const uint32_t Ts[4] = {128u, 512u, 2048u, 4096u};
    const uint32_t out_dim = is_tp ? (D + H) : D;
    const uint64_t out_addr = is_tp ? sc_.ar_send : sc_.moe_comb;
    const uint32_t s_scat[2] = {f32_bits(cfg_.rms_norm_eps), is_tp ? 1u : 0u};
    for (int ti = 0; ti < 4; ++ti) {
        const uint32_t T = Ts[ti];
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_lean(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag("pf_moe_sram_scatter");
        PlanBuilder pb(*pl);
        sram_scatter_h_norm_[ti] = pb.alloc_addr_patch();
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(sc_.moe_y_sorted, DType::BF16, D, kMoeSramMPadMax),
            tpc_tensor_2d(sc_.moe_scatter_pos, DType::I32, J, T),
            tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
            tpc_tensor_1d(w0.moe_norm, DType::BF16, D),
            tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
            tpc_tensor_2d(out_addr, DType::BF16, out_dim, T),
        };
        const AddrPatchHandle h[6] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                                      sram_scatter_h_norm_[ti], AddrPatchHandle{}, AddrPatchHandle{}};
        pb.tpc(k_.moe_pf_scatter, t, s_scat, {T, 1u, 1u, 1u, 1u}, 0u, 24u, SobHandle{}, SobHandle{}, 0xa, h);
        pl->prepare();
        sram_scatter_plans_[ti] = std::move(pl);
    }

    sram_moe_ready_ = true;
    std::fprintf(stderr, "[mistral5] Rolling-SRAM MoE ready: tp=%d W=%u chunks=%u shared_3d_layers=%u exp=%.2f MiB pingpong=36.00 MiB (buckets=%zu, code_pool=%.2f MiB)\n",
                 tp_world_, sram_moe_W_, n_chunk_plans, moe_3d_layout_.num_moe_layers,
                 double(sram_moe_exp_bytes_) / (1024.0 * 1024.0),
                 sram_mpad_buckets_.size(), double(rt_->code_pool_used_bytes()) / (1024.0 * 1024.0));
}

bool Mistral5Engine::prepare_sram_moe_host(uint32_t b, uint32_t T, const int32_t* top_idx_ptr,
                                           uint32_t T_valid, SramMoePrepared& out) {
    // Wave M5-P2: pure-CPU host build (ZERO SCAL/PDMA/submit calls) so callers can overlap it
    // behind an async device chain (Tier-2 HW-chain / DSA32 ping-pong half 0 / TP1 submit_chain).
    const bool hs_en = sram_host_stats_.enabled;
    const auto hs_t0 = hs_en ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ensure_sram_moe_plans();
    if (b >= moe_layer_idx_.size() || moe_layer_idx_[b] < 0 ||
        uint32_t(moe_layer_idx_[b]) >= moe_3d_layout_.num_moe_layers) {
        throw std::logic_error("mistral5: prepare_sram_moe_host called on non-MoE block " + std::to_string(b));
    }
    const int32_t moe_li = int32_t(moe_layer_idx_[b]);
    const uint32_t J = cfg_.topk;
    const uint32_t E = cfg_.experts;
    const uint32_t D = cfg_.moe_latent;
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t W = sram_moe_W_;
    const uint32_t t_eff = (T_valid > 0u && T_valid < T) ? T_valid : T;
    const int ti = (T == 128u) ? 0 : ((T == 512u) ? 1 : ((T == 2048u) ? 2 : 3));
    const auto& w = bw_[b];

    auto& sh = sram_host_;

    // Build flat CSR expert buckets across all t_eff * J routed assignments (0 heap allocs).
    sh.counts.fill(0u);
    const uint32_t total_assign = T * J;
    const uint32_t valid_assign = t_eff * J;
    for (uint32_t i = 0; i < valid_assign; ++i) {
        const int32_t e = top_idx_ptr[i];
        if (e >= 0 && uint32_t(e) < E) ++sh.counts[size_t(e)];
    }
    sh.offsets[0] = 0u;
    sh.act_exps.clear();
    for (uint32_t e = 0; e < E; ++e) {
        sh.offsets[e + 1u] = sh.offsets[e] + sh.counts[e];
        if (sh.counts[e] > 0u) sh.act_exps.push_back(e);
    }
    if (sh.act_exps.empty()) return false;

    sh.csr_tok.resize(sh.offsets[E]);
    sh.csr_pos.resize(sh.offsets[E]);
    std::memcpy(sh.cur_fill.data(), sh.offsets.data(), size_t(E) * sizeof(uint32_t));
    for (uint32_t t = 0; t < t_eff; ++t) {
        for (uint32_t j = 0; j < J; ++j) {
            const uint32_t idx = t * J + j;
            const int32_t e = top_idx_ptr[idx];
            if (e >= 0 && uint32_t(e) < E) {
                const uint32_t dst = sh.cur_fill[size_t(e)]++;
                sh.csr_tok[dst] = t;
                sh.csr_pos[dst] = idx;
            }
        }
    }

    // Tile packing: pass 1 uses smallest m in {4,8,16,32,64,96,128,192,256}; fallback uses exact 4-aligned binary decomp.
    auto& tiles = sh.tiles;
    auto pack_tiles = [&](bool exact_decomp) -> uint32_t {
        tiles.clear();
        uint32_t row = 0;
        for (uint32_t ei = 0; ei < uint32_t(sh.act_exps.size()); ++ei) {
            const uint32_t c = sh.counts[sh.act_exps[ei]];
            uint32_t rem = c;
            if (!exact_decomp) {
                while (rem > 256u) {
                    tiles.push_back({ei, row, 256u});
                    row += 256u;
                    rem -= 256u;
                }
                const uint32_t m = (rem <= 4u) ? 4u : ((rem <= 8u) ? 8u : ((rem <= 16u) ? 16u :
                                   ((rem <= 32u) ? 32u : ((rem <= 64u) ? 64u : ((rem <= 96u) ? 96u :
                                   ((rem <= 128u) ? 128u : ((rem <= 192u) ? 192u : 256u)))))));
                tiles.push_back({ei, row, m});
                row += m;
            } else {
                uint32_t c_pad = (c + 3u) & ~3u;
                while (c_pad >= 256u) { tiles.push_back({ei, row, 256u}); row += 256u; c_pad -= 256u; }
                for (uint32_t m : {128u, 64u, 32u, 16u, 8u, 4u}) {
                    if (c_pad & m) { tiles.push_back({ei, row, m}); row += m; }
                }
            }
        }
        return row;
    };
    uint32_t M_pad = pack_tiles(false);
    if (M_pad > kMoeSramMPadMax) {
        M_pad = pack_tiles(true);
    }
    if (M_pad > kMoeSramMPadMax) {
        throw std::runtime_error("mistral5: Rolling-SRAM MoE M_pad overflow: " + std::to_string(M_pad));
    }

    size_t bi = 0;
    while (bi + 1u < sram_mpad_buckets_.size() && sram_mpad_buckets_[bi] < M_pad) ++bi;
    const uint32_t M_bkt = sram_mpad_buckets_[bi];

    const uint32_t n_act = uint32_t(sh.act_exps.size());
    sh.gather_tok.assign(M_bkt, -1);
    sh.scatter_pos.assign(total_assign, -1);
    // Intrusive singly-linked tile lists per expert (zero inner std::vector allocs).
    sh.exp_tile_head.assign(n_act, ~0u);
    sh.exp_tile_next.resize(tiles.size());
    sh.exp_load.assign(n_act, 0u);
    for (int32_t tj = int32_t(tiles.size()) - 1; tj >= 0; --tj) {
        const uint32_t ei = tiles[size_t(tj)].exp_pos;
        sh.exp_tile_next[size_t(tj)] = sh.exp_tile_head[ei];
        sh.exp_tile_head[ei] = uint32_t(tj);
        sh.exp_load[ei] += tiles[size_t(tj)].m_tile;
    }
    for (uint32_t ei = 0; ei < n_act; ++ei) {
        const uint32_t e = sh.act_exps[ei];
        uint32_t src = sh.offsets[e];
        const uint32_t src_end = sh.offsets[e + 1u];
        for (uint32_t tj = sh.exp_tile_head[ei]; tj != ~0u; tj = sh.exp_tile_next[tj]) {
            const auto& tl = tiles[tj];
            const uint32_t take = std::min(tl.m_tile, src_end - src);
            for (uint32_t k = 0; k < take; ++k) {
                const uint32_t dst_row = tl.row_off + k;
                sh.gather_tok[dst_row] = int32_t(sh.csr_tok[src + k]);
                sh.scatter_pos[sh.csr_pos[src + k]] = int32_t(dst_row);
            }
            src += take;
        }
    }

    auto m_idx = [](uint32_t m) -> uint32_t {
        switch (m) {
            case 4u: return 0u;
            case 8u: return 1u;
            case 16u: return 2u;
            case 32u: return 3u;
            case 64u: return 4u;
            case 96u: return 5u;
            case 128u: return 6u;
            case 192u: return 7u;
            default: return 8u;
        }
    };
    const std::string tp_pfx = "m5_tp" + std::to_string(tp_world_) + "_moe_sram_";
    const MmeTemplate* w1_tmpls[9] = {
        &require_mme(tp_pfx + "w1_m4"),   &require_mme(tp_pfx + "w1_m8"),
        &require_mme(tp_pfx + "w1_m16"),  &require_mme(tp_pfx + "w1_m32"),
        &require_mme(tp_pfx + "w1_m64"),  &require_mme(tp_pfx + "w1_m96"),
        &require_mme(tp_pfx + "w1_m128"), &require_mme(tp_pfx + "w1_m192"),
        &require_mme(tp_pfx + "w1_m256"),
    };
    const MmeTemplate* w2_tmpls[9] = {
        &require_mme(tp_pfx + "w2_m4"),   &require_mme(tp_pfx + "w2_m8"),
        &require_mme(tp_pfx + "w2_m16"),  &require_mme(tp_pfx + "w2_m32"),
        &require_mme(tp_pfx + "w2_m64"),  &require_mme(tp_pfx + "w2_m96"),
        &require_mme(tp_pfx + "w2_m128"), &require_mme(tp_pfx + "w2_m192"),
        &require_mme(tp_pfx + "w2_m256"),
    };

    const uint32_t n_waves = (n_act + W - 1u) / W;
    const uint32_t n_chunks = (n_waves + 42u) / 43u;
    const uint32_t done_sob = rt_->chain_enabled() ? rt_->chain_sob() : rt_->host_sob();

    // LPT per-wave expert balancing so every wave has equalized MME load to hide next-wave TPC deq.
    sh.order.resize(n_act);
    for (uint32_t ei = 0; ei < n_act; ++ei) sh.order[ei] = ei;
    std::sort(sh.order.begin(), sh.order.end(),
              [&](uint32_t a, uint32_t c) { return sh.exp_load[a] > sh.exp_load[c]; });
    sh.wave_load.assign(n_waves, 0u);
    sh.wave_exp_cnt.assign(n_waves, 0u);
    sh.wave_exp_off.resize(size_t(n_waves) * W);
    for (uint32_t ei : sh.order) {
        uint32_t best_w = 0u;
        uint32_t best_load = ~0u;
        for (uint32_t wv = 0; wv < n_waves; ++wv) {
            if (sh.wave_exp_cnt[wv] >= W) continue;
            if (sh.wave_load[wv] < best_load) {
                best_load = sh.wave_load[wv];
                best_w = wv;
            }
        }
        sh.wave_exp_off[size_t(best_w) * W + sh.wave_exp_cnt[best_w]++] = ei;
        sh.wave_load[best_w] += sh.exp_load[ei];
    }

    sh.all_exp_ids.assign(size_t(n_waves) * W, -1);
    for (uint32_t wv = 0; wv < n_waves; ++wv) {
        for (uint32_t s = 0; s < sh.wave_exp_cnt[wv]; ++s) {
            sh.all_exp_ids[size_t(wv) * W + s] = int32_t(sh.act_exps[sh.wave_exp_off[size_t(wv) * W + s]]);
        }
    }

    const bool cap_sram_ticks = pf_tick_capture_armed_ && rt_->device_tick_enabled();
    const std::string pfx = "pf_b" + std::to_string(b) + "_moe_sram_";
    if (cap_sram_ticks) {
        sram_gather_plans_[bi]->rebind_tick_slots(pfx + "gather");
        sram_relu2_plan_->rebind_tick_slots(pfx + "relu2");
        sram_scatter_plans_[ti]->rebind_tick_slots(pfx + "scatter");
        sram_moe_dyn_->set_prof_tag(pfx + "mme");
        for (uint32_t ci = 0; ci < n_chunks; ++ci) {
            const std::string sfx = (ci == 0u) ? "" : ("_c" + std::to_string(ci));
            sram_w1_plans_[ci].plan->rebind_tick_slots(pfx + "w1" + sfx);
            sram_w2_plans_[ci].plan->rebind_tick_slots(pfx + "w2" + sfx);
        }
    }

    auto configure_chunk = [&](M5SramChunkPlan& cp, bool is_w2, uint32_t wave_off, uint32_t local_n_act) {
        const uint64_t a_base = is_w2 ? sc_.moe_a_sorted : sc_.moe_x_sorted;
        const uint64_t c_base = is_w2 ? sc_.moe_y_sorted : sc_.moe_h_sorted;
        const uint64_t a_row_b = uint64_t(is_w2 ? mi_loc : D) * 2ull;
        const uint64_t c_row_b = uint64_t(is_w2 ? D : mi_loc) * 2ull;
        const MmeTemplate* const* tmpls = is_w2 ? w2_tmpls : w1_tmpls;

        // Shared 3D packed trunk plans bind static base_wq/base_bs + 4 B HBM cur_layer:
        // ZERO patch_addr calls -> 0 dirty ECB bytes on w1/w2 across all TP1/TP2/TP4!

        uint32_t tail_credits = 0u;
        for (uint32_t lw = 0; lw < local_n_act; ++lw) {
            const uint32_t wv = wave_off + lw;
            sh.jobs_w.clear();
            sh.sjobs.clear();
            for (uint32_t s = 0; s < sh.wave_exp_cnt[wv]; ++s) {
                const uint32_t ei = sh.wave_exp_off[size_t(wv) * W + s];
                const uint64_t b_sram = sram_moe_buf_[lw & 1u] + uint64_t(s) * sram_moe_exp_bytes_;
                for (uint32_t tj = sh.exp_tile_head[ei]; tj != ~0u; tj = sh.exp_tile_next[tj]) {
                    const auto& tl = tiles[tj];
                    DirectMmeJob jm{tmpls[m_idx(tl.m_tile)],
                                    a_base + uint64_t(tl.row_off) * a_row_b,
                                    b_sram,
                                    c_base + uint64_t(tl.row_off) * c_row_b,
                                    0ull};
                    sh.sjobs.push_back({tl.m_tile, jm});
                }
            }
            std::sort(sh.sjobs.begin(), sh.sjobs.end(),
                      [](const M5SramHostScratch::SortJob& x, const M5SramHostScratch::SortJob& y) {
                          return x.m_tile < y.m_tile;
                      });
            for (const auto& sj : sh.sjobs) sh.jobs_w.push_back(sj.job);

            const bool is_tail = (lw + 2u >= local_n_act);
            const uint32_t sig_sob_abs = is_tail ? done_sob : (rt_->sob_base() + 48u + lw);
            const uint32_t f_buf = (lw & 1u) ? 2u : 3u;
            const uint32_t sig = sram_moe_dyn_->set_stage(cp.stage_base + lw, sh.jobs_w,
                                                          /*has_wait=*/true, 24u, f_buf, sig_sob_abs, false);
            if (is_tail) tail_credits += sig;
            else cp.plan->set_dyn_wait(int(lw), sig);
        }
        const uint64_t opt_mask = (local_n_act >= 64u) ? ~uint64_t(0) : ((uint64_t(1) << local_n_act) - 1ull);
        cp.plan->set_opt_mask(opt_mask);
        cp.plan->set_dyn_host_credits(tail_credits);
    };

    // Single-chain execution for ALL TP=1/2/4 handled by commit_sram_moe_device(): ONE combined PDMA TX
    // (host routing tables + zero-copy devva dyn MME code + dirty sram plan ECB patches).
    const auto hs_tdyn0 = hs_en ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    sram_moe_dyn_->reset();
    for (uint32_t ci = 0; ci < n_chunks; ++ci) {
        const uint32_t w_off = ci * 43u;
        const uint32_t local_n = std::min(43u, n_waves - w_off);
        configure_chunk(sram_w1_plans_[ci], /*is_w2=*/false, w_off, local_n);
        configure_chunk(sram_w2_plans_[ci], /*is_w2=*/true, w_off, local_n);
    }

    patch_srf(*sram_relu2_plan_, sram_relu2_h_rtot_, M_pad);
    patch_addr(*sram_scatter_plans_[ti], sram_scatter_h_norm_[ti], w.moe_norm);
    if (hs_en) {
        const auto hs_t1 = std::chrono::steady_clock::now();
        sram_host_stats_.prep_calls += 1u;
        sram_host_stats_.prep_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(hs_t1 - hs_t0).count());
        sram_host_stats_.prep_dyn_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(hs_t1 - hs_tdyn0).count());
        if (n_act > sram_host_stats_.max_n_act) sram_host_stats_.max_n_act = n_act;
        if (M_pad > sram_host_stats_.max_m_pad) sram_host_stats_.max_m_pad = M_pad;
        if (n_waves > sram_host_stats_.max_waves) sram_host_stats_.max_waves = n_waves;
    }
    out.b = b;
    out.moe_layer = moe_li;
    out.ti = ti;
    out.bi = bi;
    out.n_chunks = n_chunks;
    out.M_pad = M_pad;
    return true;
}

void Mistral5Engine::commit_sram_moe_device(const SramMoePrepared& prep, std::vector<DirectPlan*>& cur_seg) {
    auto& sh = sram_host_;
    sh.cur_layer_idx = prep.moe_layer;
    const DirectRuntime::PdmaH2D host_xfers[4] = {
        {sh.all_exp_ids.data(), sc_.moe_exp_ids, uint32_t(sh.all_exp_ids.size() * 4u)},
        {&sh.cur_layer_idx, sc_.moe_cur_layer, uint32_t(sizeof(int32_t))},
        {sh.gather_tok.data(), sc_.moe_gather_tok, uint32_t(sh.gather_tok.size() * 4u)},
        {sh.scatter_pos.data(), sc_.moe_scatter_pos, uint32_t(sh.scatter_pos.size() * 4u)},
    };
    DirectRuntime::PdmaDevVaXfer devva_storage[1] = {};
    std::span<const DirectRuntime::PdmaDevVaXfer> devva_span;
    uint64_t u_src = 0ull, u_dst = 0ull;
    uint32_t u_bytes = 0u;
    if (sram_moe_dyn_->get_upload_xfer(u_src, u_dst, u_bytes) && u_bytes > 0u) {
        devva_storage[0] = {u_src, u_dst, u_bytes};
        devva_span = std::span<const DirectRuntime::PdmaDevVaXfer>(devva_storage, 1u);
    }
    auto w1_ptr = [&](uint32_t ci) -> DirectPlan* {
        return sram_w1_plans_[ci].plan.get();
    };
    auto w2_ptr = [&](uint32_t ci) -> DirectPlan* {
        return sram_w2_plans_[ci].plan.get();
    };
    std::vector<DirectPlan*> dirty_plans;
    dirty_plans.reserve(size_t(prep.n_chunks) * 2u + 3u);
    dirty_plans.push_back(sram_gather_plans_[prep.bi].get());
    for (uint32_t ci = 0; ci < prep.n_chunks; ++ci) dirty_plans.push_back(w1_ptr(ci));
    dirty_plans.push_back(sram_relu2_plan_.get());
    for (uint32_t ci = 0; ci < prep.n_chunks; ++ci) dirty_plans.push_back(w2_ptr(ci));
    dirty_plans.push_back(sram_scatter_plans_[prep.ti].get());
    const bool hs_en = sram_host_stats_.enabled;
    const auto hs_t0 = hs_en ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto ps0 = hs_en ? rt_->pdma_scatter_stats() : DirectRuntime::PdmaScatterStats{};
    rt_->pdma_h2d_scatter_with_devva_sync(host_xfers, devva_span, dirty_plans);
    if (hs_en) {
        const auto hs_t1 = std::chrono::steady_clock::now();
        const auto ps1 = rt_->pdma_scatter_stats();
        sram_host_stats_.commit_calls += 1u;
        sram_host_stats_.commit_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(hs_t1 - hs_t0).count());
        sram_host_stats_.pdma_memcpy_us += (ps1.memcpy_us - ps0.memcpy_us);
        sram_host_stats_.pdma_submit_wait_us += (ps1.submit_wait_us - ps0.submit_wait_us);
        sram_host_stats_.pdma_host_bytes += (ps1.host_bytes - ps0.host_bytes);
        sram_host_stats_.pdma_devva_bytes += (ps1.devva_bytes - ps0.devva_bytes);
        sram_host_stats_.pdma_dirty_bytes += (ps1.dirty_bytes - ps0.dirty_bytes);
        if (ps1.max_xfers > sram_host_stats_.pdma_max_xfers) sram_host_stats_.pdma_max_xfers = ps1.max_xfers;
        sram_host_stats_.last_cpu = ps1.last_cpu;
    }

    cur_seg.push_back(sram_gather_plans_[prep.bi].get());
    for (uint32_t ci = 0; ci < prep.n_chunks; ++ci) cur_seg.push_back(w1_ptr(ci));
    cur_seg.push_back(sram_relu2_plan_.get());
    for (uint32_t ci = 0; ci < prep.n_chunks; ++ci) cur_seg.push_back(w2_ptr(ci));
    cur_seg.push_back(sram_scatter_plans_[prep.ti].get());
}

void Mistral5Engine::run_sram_moe_layer(uint32_t b, uint32_t T,
                                        std::vector<DirectPlan*>& cur_seg,
                                        std::vector<TpSegment>& tp_segs,
                                        const int32_t* host_top_idx_override,
                                        uint32_t T_valid) {
    ensure_sram_moe_plans();
    const uint32_t J = cfg_.topk;
    const uint32_t t_eff = (T_valid > 0u && T_valid < T) ? T_valid : T;
    auto& sh = sram_host_;
    const int32_t* top_idx_ptr = host_top_idx_override;
    if (!top_idx_ptr) {
        const bool is_tp = (tp_world_ > 1);
        if (is_tp) {
            if (!cur_seg.empty()) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
                cur_seg.clear();
            }
            run_tp_segments(tp_segs);
            tp_segs.clear();
        } else if (!cur_seg.empty()) {
            rt_->run_chain(cur_seg);
            cur_seg.clear();
        }
        sh.top_idx_host.resize(size_t(t_eff) * J);
        rt_->pdma_d2h_sync(sc_.top_idx_i32, sh.top_idx_host.data(), sh.top_idx_host.size() * 4u);
        top_idx_ptr = sh.top_idx_host.data();
    }
    SramMoePrepared prep{};
    if (!prepare_sram_moe_host(b, T, top_idx_ptr, T_valid, prep)) return;
    commit_sram_moe_device(prep, cur_seg);
}

bool Mistral5Engine::test_sram_moe() {
    ensure_sram_moe_plans();
    for (const auto& cp : sram_w1_plans_) {
        if (cp.plan && !cp.plan->audit_sync_manager(~uint64_t(0)).ok) {
            std::printf("[TEST_SRAM_MOE] FAIL: w1 audit_sync_manager error\n");
            return false;
        }
    }
    for (const auto& cp : sram_w2_plans_) {
        if (cp.plan && !cp.plan->audit_sync_manager(~uint64_t(0)).ok) {
            std::printf("[TEST_SRAM_MOE] FAIL: w2 audit_sync_manager error\n");
            return false;
        }
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t D = cfg_.moe_latent;
    const uint32_t J = cfg_.topk;
    const uint32_t E = cfg_.experts;
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t W = sram_moe_W_;
    const bool is_tp = (tp_world_ > 1);
    const uint32_t out_dim = is_tp ? (D + H) : D;
    const uint64_t out_addr = is_tp ? sc_.ar_send : sc_.moe_comb;
    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};
    const uint32_t s_e512[1] = {E};
    const bool is_r0 = (tp_rank_ == 0);

    // Find first MoE block and populate REAL activations on T=512 using layer-shared prefill chain.
    uint32_t b_moe = 0;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.ffn_types[b] == M5FfnKind::MoE) { b_moe = b; break; }
    }
    const auto& wm = bw_[b_moe];
    auto& pc512 = ensure_prefill_chain(512u);
    auto patch_gdp_pre_helper = [&](uint32_t b, uint64_t s_in, int ping, uint32_t slot, int b_in, int b_out) -> DirectPlan* {
        const bool is_moe_b = (cfg_.ffn_types[b] == M5FfnKind::MoE);
        auto& gp = pc512.gdp_pre[is_moe_b ? 1 : 0][ping];
        const auto& w = bw_[b];
        const uint32_t gi = uint32_t(gdp_idx_[b]);
        patch_addr(*gp.plan, gp.h_s_in, s_in);
        if (is_moe_b) {
            patch_addr(*gp.plan, gp.h_sc_rl, w.sc_read_logit);
            patch_addr(*gp.plan, gp.h_sc_norm, w.sc_norm);
            patch_addr(*gp.plan, gp.h_gate, w.moe_gate_bf16);
            patch_addr(*gp.plan, gp.h_bias, w.moe_bias);
        }
        patch_addr(*gp.plan, gp.h_attn_rl, w.attn_read_logit);
        patch_addr(*gp.plan, gp.h_attn_norm, w.attn_norm);
        patch_addr(*gp.plan, gp.h_wqkvg, w.gdp_wqkvg);
        patch_addr(*gp.plan, gp.h_wdb, w.gdp_wdb_pad);
        patch_addr(*gp.plan, gp.h_wqkvg_sc, w.gdp_wqkvg_sc);
        patch_addr(*gp.plan, gp.h_conv_in, conv_slice_addr(slot, b_in, gi));
        patch_addr(*gp.plan, gp.h_conv_w, w.gdp_conv);
        patch_addr(*gp.plan, gp.h_conv_out, conv_slice_addr(slot, b_out, gi));
        patch_srf(*gp.plan, gp.h_conv_n_valid, 512u);
        return gp.plan.get();
    };
    auto patch_gdp_post_helper = [&](uint32_t b, uint64_t s_in, uint64_t s_mid, int ping) -> DirectPlan* {
        auto& gp = pc512.gdp_post[ping];
        const auto& w = bw_[b];
        patch_addr(*gp.plan, gp.h_wqkvg_sc, w.gdp_wqkvg_sc);
        patch_addr(*gp.plan, gp.h_onorm, w.gdp_o_norm);
        patch_addr(*gp.plan, gp.h_wo, w.gdp_wo);
        if (!is_tp) {
            patch_addr(*gp.plan, gp.h_s_in, s_in);
            patch_addr(*gp.plan, gp.h_attn_wl, w.attn_write_logit);
            patch_addr(*gp.plan, gp.h_attn_ret, w.attn_ret_logit);
            patch_addr(*gp.plan, gp.h_s_mid, s_mid);
        }
        return gp.plan.get();
    };
    {
        std::vector<int32_t> toks(512u);
        for (uint32_t i = 0; i < 512u; ++i) toks[i] = int32_t((i * 131u + 17u) % 20000u + 100u);
        rt_->pdma_h2d_sync(toks.data(), sc_.tok_ids, toks.size() * 4u);
        std::vector<DirectPlan*> pre;
        uint64_t s_cur = sc_.streams_a, s_alt = sc_.streams_b;
        pre.push_back(pc512.embed.get());
        auto& wy0 = ensure_gdp_wy_slot(512u, 0u);
        auto flush_pre = [&]() {
            if (pre.empty()) return;
            rt_->run_chain(pre);
            pre.clear();
        };
        for (uint32_t b = 0; b <= b_moe; ++b) {
            if (b < b_moe && (cfg_.mixer_types[b] != M5MixerKind::GDP || cfg_.ffn_types[b] == M5FfnKind::MoE)) {
                throw std::runtime_error("mistral5: test_sram_moe expects GDP/non-MoE prefix before first MoE block");
            }
            if (b == b_moe && cfg_.mixer_types[b] != M5MixerKind::GDP) {
                auto& mpq = pc512.mqa_pre[1];
                const auto& w = bw_[b];
                patch_addr(*mpq.plan, mpq.h_s_in, s_cur);
                patch_addr(*mpq.plan, mpq.h_sc_rl, w.sc_read_logit);
                patch_addr(*mpq.plan, mpq.h_sc_norm, w.sc_norm);
                patch_addr(*mpq.plan, mpq.h_attn_rl, w.attn_read_logit);
                patch_addr(*mpq.plan, mpq.h_attn_norm, w.attn_norm);
                patch_addr(*mpq.plan, mpq.h_wqkv, w.mqa_wqkv);
                patch_addr(*mpq.plan, mpq.h_idx_wkw, w.idx_wkw);
                patch_addr(*mpq.plan, mpq.h_gate, w.moe_gate_bf16);
                patch_addr(*mpq.plan, mpq.h_bias, w.moe_bias);
                pre.push_back(mpq.plan.get());
                continue;
            }
            const uint32_t gi = uint32_t(gdp_idx_[b]);
            pre.push_back(patch_gdp_pre_helper(b, s_cur, 0, 0u, 0, 2));
            patch_addr(*wy0.s1_plan, wy0.h_a_log, bw_[b].gdp_a_log);
            patch_addr(*wy0.s1_plan, wy0.h_dt_bias, bw_[b].gdp_dt_bias);
            patch_addr(*wy0.s2_plans.front(), wy0.h_ssm_in, ssm_slice_addr(0u, 0, gi));
            patch_addr(*wy0.s2_plans.back(), wy0.h_ssm_out, ssm_slice_addr(0u, 2, gi));
            patch_addr(*wy0.s1_plan, wy0.h_db, sc_.db);
            patch_addr(*wy0.s1_plan, wy0.h_qkv_c, sc_.qkv_c);
            patch_addr(*wy0.post_plan, wy0.h_y_out, sc_.y_gdp);
            pre.push_back(wy0.s1_plan.get());
            for (auto& sp : wy0.s2_plans) pre.push_back(sp.get());
            pre.push_back(wy0.post_plan.get());
            pre.push_back(patch_gdp_post_helper(b, s_cur, s_alt, 0));
            if (is_tp) {
                std::vector<TpSegment> ts;
                ts.push_back(TpSegment{std::move(pre), sc_.upd_a, sc_.ar_recv, size_t(512u) * H, false, 0});
                pre.clear();
                run_tp_segments(ts);
                auto& wp = pc512.mix_post_ar[0];
                patch_addr(*wp.plan, wp.h_s_in, s_cur);
                patch_addr(*wp.plan, wp.h_wl, bw_[b].attn_write_logit);
                patch_addr(*wp.plan, wp.h_ret, bw_[b].attn_ret_logit);
                patch_addr(*wp.plan, wp.h_s_out, s_alt);
                pre.push_back(wp.plan.get());
            } else {
                flush_pre();
            }
            if (b < b_moe && cfg_.ffn_types[b] == M5FfnKind::Dense) {
                auto& df = pc512.dense_ffn[0];
                const auto& w = bw_[b];
                patch_addr(*df.plan, df.h_s_mid, s_alt);
                patch_addr(*df.plan, df.h_ffn_rl, w.ffn_read_logit);
                patch_addr(*df.plan, df.h_ffn_norm, w.ffn_norm);
                patch_addr(*df.plan, df.h_w1, w.ffn_w1);
                patch_addr(*df.plan, df.h_w1_sc, w.ffn_w1_sc);
                patch_addr(*df.plan, df.h_w2, w.ffn_w2);
                if (!is_tp) {
                    patch_addr(*df.plan, df.h_ffn_wl, w.ffn_write_logit);
                    patch_addr(*df.plan, df.h_ffn_ret, w.ffn_ret_logit);
                    patch_addr(*df.plan, df.h_s_out, s_cur);
                }
                pre.push_back(df.plan.get());
                if (is_tp) {
                    std::vector<TpSegment> ts;
                    ts.push_back(TpSegment{std::move(pre), sc_.upd_a, sc_.ar_recv, size_t(512u) * H, false, 0});
                    pre.clear();
                    run_tp_segments(ts);
                    auto& dp = pc512.dense_post_ar[0];
                    patch_addr(*dp.plan, dp.h_s_in, s_alt);
                    patch_addr(*dp.plan, dp.h_wl, w.ffn_write_logit);
                    patch_addr(*dp.plan, dp.h_ret, w.ffn_ret_logit);
                    patch_addr(*dp.plan, dp.h_s_out, s_cur);
                    pre.push_back(dp.plan.get());
                } else {
                    flush_pre();
                }
            } else {
                std::swap(s_cur, s_alt);
            }
        }
        auto& mp = pc512.moe_sram_pre;
        patch_addr(*mp.plan, mp.h_s_mid, s_cur);
        patch_addr(*mp.plan, mp.h_ffn_rl, wm.ffn_read_logit);
        patch_addr(*mp.plan, mp.h_ffn_norm, wm.ffn_norm);
        patch_addr(*mp.plan, mp.h_down, wm.moe_down);
        if (is_tp) {
            patch_addr(*mp.plan, mp.h_sh_w1, wm.sh_w1);
            patch_addr(*mp.plan, mp.h_sh_w1_sc, wm.sh_w1_sc);
            patch_addr(*mp.plan, mp.h_sh_w2, wm.sh_w2);
        }
        pre.push_back(mp.plan.get());
        flush_pre();
    }
    (void)S3; (void)si_loc; (void)s_routed;

    // Build reusable grouped-TPC T=128 reference plan (chunked 4x128 for T=512) for any MoE block or MTP.L0.
    DeviceBuffer ref_buf(*dev_, uint64_t(out_dim) * 512ull * 2ull);
    auto run_grouped_ref_w = [&](const M5BlockWeights& wb_ref, uint32_t T, std::vector<uint16_t>& out_h) {
        const uint32_t n_q = T / 128u;
        for (uint32_t q = 0; q < n_q; ++q) {
            const uint32_t off = q * 128u;
            DirectPlan pl(*rt_);
            PlanBuilder pb(pl);
            const auto s_pl = pb.alloc_sob();
            {
                DirectTpcTensor t_pl[3] = {
                    tpc_tensor_2d(sc_.top_idx_i32 + uint64_t(off) * J * 4ull, DType::I32, J, 128u),
                    tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                    tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                };
                pb.tpc(k_.moe_plan, t_pl, s_e512, {1u, 1u, 1u, 1u, 1u}, 0u, 1u, SobHandle{}, s_pl);
            }
            const auto s_mu = pb.alloc_sob();
            {
                DirectTpcTensor t_vu[6] = {
                    tpc_tensor_2d(sc_.moe_lat + uint64_t(off) * D * 2ull, DType::BF16, D, 128u),
                    tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                    tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                    tpc_tensor_3d(wb_ref.moe_w1_wq, DType::U8, mi_loc, D / 2u, E),
                    tpc_tensor_3d(wb_ref.moe_w1_bs, DType::U8, mi_loc, D / 32u, E),
                    tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, 128u),
                };
                pb.tpc(k_.moe_vup_mxfp4, t_vu, s_clamp, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, s_pl, s_mu);
            }
            const auto s_md = pb.alloc_sob();
            {
                DirectTpcTensor t_vd[6] = {
                    tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, 128u),
                    tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                    tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                    tpc_tensor_3d(wb_ref.moe_w2_wq, DType::U8, D, mi_loc / 2u, E),
                    tpc_tensor_3d(wb_ref.moe_w2_bs, DType::U8, D, mi_loc / 32u, E),
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
                };
                pb.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, s_mu, s_md);
            }
            if (is_tp) {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
                    tpc_tensor_2d(sc_.top_rw_f32 + uint64_t(off) * J * 4ull, DType::F32, J, 128u),
                    tpc_tensor_2d(sc_.upd_b + uint64_t(off) * H * 2ull, DType::BF16, H, 128u),
                    tpc_tensor_2d(ref_buf.address() + uint64_t(off) * out_dim * 2ull, DType::BF16, out_dim, 128u),
                };
                pb.tpc(k_.moe_pack_ar, t, {}, {out_dim / 128u, 128u, 1u, 1u, 1u}, 0u, 24u, s_md, SobHandle{});
            } else {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
                    tpc_tensor_2d(sc_.top_rw_f32 + uint64_t(off) * J * 4ull, DType::F32, J, 128u),
                    tpc_tensor_1d(wb_ref.moe_norm, DType::BF16, D),
                    tpc_tensor_2d(ref_buf.address() + uint64_t(off) * out_dim * 2ull, DType::BF16, out_dim, 128u),
                };
                pb.tpc(k_.moe_combine_norm, t, s_eps, {128u, 1u, 1u, 1u, 1u}, 0u, 24u, s_md, SobHandle{});
            }
            pl.prepare();
            DirectPlan* ps[1] = {&pl};
            rt_->run_chain(ps);
        }
        out_h.resize(size_t(T) * out_dim);
        rt_->pdma_d2h_sync(ref_buf.address(), out_h.data(), out_h.size() * 2u);
    };
    auto run_grouped_ref = [&](uint32_t T, std::vector<uint16_t>& out_h) {
        run_grouped_ref_w(wm, T, out_h);
    };

    auto check_case = [&](const char* label, uint32_t T, const int32_t* override_idx) -> bool {
        std::vector<uint16_t> ref_h, got_h(size_t(T) * out_dim);
        if (override_idx) {
            rt_->pdma_h2d_sync(override_idx, sc_.top_idx_i32, size_t(T) * J * 4u);
        }
        run_grouped_ref(T, ref_h);
        std::vector<DirectPlan*> cs;
        std::vector<TpSegment> ts;
        run_sram_moe_layer(b_moe, T, cs, ts, override_idx);
        if (!cs.empty()) rt_->run_chain(cs);
        rt_->pdma_d2h_sync(out_addr, got_h.data(), got_h.size() * 2u);

        double dot = 0.0, nr = 0.0, ng = 0.0, max_abs = 0.0;
        uint32_t nan_cnt = 0u, sh_diff = 0u;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < D; ++i) {
                const float r = bf16_to_f32(ref_h[size_t(t) * out_dim + i]);
                const float g = bf16_to_f32(got_h[size_t(t) * out_dim + i]);
                if (!std::isfinite(r) || !std::isfinite(g)) { ++nan_cnt; continue; }
                dot += double(r) * double(g);
                nr += double(r) * double(r);
                ng += double(g) * double(g);
                max_abs = std::max(max_abs, std::fabs(double(r) - double(g)));
            }
            if (is_tp) {
                for (uint32_t i = D; i < out_dim; ++i) {
                    if (ref_h[size_t(t) * out_dim + i] != got_h[size_t(t) * out_dim + i]) ++sh_diff;
                }
            }
        }
        const double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        const bool ok = (nan_cnt == 0u && sh_diff == 0u && cos >= 0.9999);
        if (is_r0) {
            std::printf("[TEST_SRAM_MOE] %-18s T=%3u cos=%.6f max_abs=%.4f nan=%u sh_diff=%u %s\n",
                        label, T, cos, max_abs, nan_cnt, sh_diff, ok ? "PASS" : "FAIL");
        }
        return ok;
    };

    std::vector<int32_t> real_top(512u * J);
    rt_->pdma_d2h_sync(sc_.top_idx_i32, real_top.data(), real_top.size() * 4u);

    bool all_ok = true;
    all_ok &= check_case("real_t128", 128u, real_top.data());
    all_ok &= check_case("real_t512", 512u, real_top.data());

    // Wave M5-P0.1: syn_t2048 silicon test (4x tiled real T=512 -> exercises m in {96,128,192,256},
    // M_pad > 10240 bucket, in-place clamped_relu2, and LPT balancing).
    {
        constexpr uint32_t T2 = 2048u;
        std::vector<uint16_t> ref512;
        rt_->pdma_h2d_sync(real_top.data(), sc_.top_idx_i32, 512u * J * 4u);
        run_grouped_ref(512u, ref512);
        std::vector<int32_t> top2048(size_t(T2) * J);
        for (uint32_t q = 0; q < 4u; ++q) {
            std::memcpy(top2048.data() + size_t(q) * 512u * J, real_top.data(), 512u * J * sizeof(int32_t));
        }
        const uint64_t lat_512_b = uint64_t(D) * 512ull * 2ull;
        const uint64_t rw_512_b = uint64_t(J) * 512ull * 4ull;
        const uint64_t updb_512_b = uint64_t(H) * 512ull * 2ull;
        for (uint32_t q = 1; q < 4u; ++q) {
            rt_->copy_sync(sc_.moe_lat, sc_.moe_lat + q * lat_512_b, lat_512_b);
            rt_->copy_sync(sc_.top_rw_f32, sc_.top_rw_f32 + q * rw_512_b, rw_512_b);
            if (is_tp) rt_->copy_sync(sc_.upd_b, sc_.upd_b + q * updb_512_b, updb_512_b);
        }
        std::vector<DirectPlan*> cs;
        std::vector<TpSegment> ts;
        run_sram_moe_layer(b_moe, T2, cs, ts, top2048.data());
        if (!cs.empty()) rt_->run_chain(cs);
        std::vector<uint16_t> got2048(size_t(T2) * out_dim);
        rt_->pdma_d2h_sync(out_addr, got2048.data(), got2048.size() * 2u);

        double dot = 0.0, nr = 0.0, ng = 0.0, max_abs = 0.0;
        uint32_t nan_cnt = 0u, sh_diff = 0u;
        for (uint32_t t = 0; t < T2; ++t) {
            const uint32_t tr = t & 511u;
            for (uint32_t i = 0; i < D; ++i) {
                const float r = bf16_to_f32(ref512[size_t(tr) * out_dim + i]);
                const float g = bf16_to_f32(got2048[size_t(t) * out_dim + i]);
                if (!std::isfinite(r) || !std::isfinite(g)) { ++nan_cnt; continue; }
                dot += double(r) * double(g);
                nr += double(r) * double(r);
                ng += double(g) * double(g);
                max_abs = std::max(max_abs, std::fabs(double(r) - double(g)));
            }
            if (is_tp) {
                for (uint32_t i = D; i < out_dim; ++i) {
                    if (ref512[size_t(tr) * out_dim + i] != got2048[size_t(t) * out_dim + i]) ++sh_diff;
                }
            }
        }
        const double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        const bool ok = (nan_cnt == 0u && sh_diff == 0u && cos >= 0.9999);
        if (is_r0) {
            std::printf("[TEST_SRAM_MOE] %-18s T=%4u cos=%.6f max_abs=%.4f nan=%u sh_diff=%u %s\n",
                        "syn_t2048", T2, cos, max_abs, nan_cnt, sh_diff, ok ? "PASS" : "FAIL");
        }
        all_ok &= ok;
    }

    // Synthetic wave-edge tests targeting {1, 2, 3, 12, 43} waves (+512 experts for multi-chunk TP1/TP2).
    std::vector<uint32_t> edge_n = {1u, W + 1u, 2u * W + 1u, std::min(E, 12u * W), std::min(E, 43u * W), E};
    std::sort(edge_n.begin(), edge_n.end());
    edge_n.erase(std::unique(edge_n.begin(), edge_n.end()), edge_n.end());
    std::vector<int32_t> syn_top(512u * J);
    for (uint32_t n_exp : edge_n) {
        for (uint32_t i = 0; i < 512u * J; ++i) syn_top[i] = int32_t((i * 7u) % n_exp);
        // Guarantee every expert in [0..n_exp-1] is hit at least once.
        for (uint32_t e = 0; e < n_exp; ++e) syn_top[e] = int32_t(e);
        const std::string lbl = "syn_n" + std::to_string(n_exp) + "_w" + std::to_string((n_exp + W - 1u) / W);
        all_ok &= check_case(lbl.c_str(), 512u, syn_top.data());
    }

    // Lane B11: Multi-layer 3D WeightPack parity across layers {0, 1, 13, last} (crosses 4 GiB offset on TP1/2/4)
    // + explicit w1/w2 dirty_bytes == 0 B verification + MTP.L0 isolation sanity check.
    {
        std::vector<uint32_t> target_lis = {0u, 1u, 13u, uint32_t(moe_blocks_.size() - 1u)};
        std::vector<uint32_t> uniq_lis;
        for (uint32_t li : target_lis) {
            if (li < uint32_t(moe_blocks_.size()) &&
                std::find(uniq_lis.begin(), uniq_lis.end(), li) == uniq_lis.end()) {
                uniq_lis.push_back(li);
            }
        }
        rt_->pdma_h2d_sync(real_top.data(), sc_.top_idx_i32, 128u * J * 4u);
        std::vector<uint16_t> got_l0;
        uint32_t distinct_vs_l0_cnt = 0u;
        for (uint32_t li : uniq_lis) {
            const uint32_t b_tgt = moe_blocks_[li];
            std::vector<uint16_t> ref_h, got_h(size_t(128u) * out_dim);
            run_grouped_ref_w(bw_[b_tgt], 128u, ref_h);

            SramMoePrepared prep{};
            const bool prepared = prepare_sram_moe_host(b_tgt, 128u, real_top.data(), 0u, prep);
            uint64_t w12_dirty_b = 0ull;
            if (prepared) {
                std::vector<DirectPlan*> w12_only;
                w12_only.reserve(size_t(prep.n_chunks) * 2u);
                for (uint32_t ci = 0u; ci < prep.n_chunks; ++ci) {
                    w12_only.push_back(sram_w1_plans_[ci].plan.get());
                    w12_only.push_back(sram_w2_plans_[ci].plan.get());
                }
                const bool prev_ps = rt_->pdma_scatter_stats().enabled;
                rt_->set_pdma_scatter_stats_enabled(true);
                const uint64_t d0 = rt_->pdma_scatter_stats().dirty_bytes;
                rt_->pdma_h2d_scatter_with_devva_sync({}, {}, w12_only);
                const uint64_t d1 = rt_->pdma_scatter_stats().dirty_bytes;
                rt_->set_pdma_scatter_stats_enabled(prev_ps);
                w12_dirty_b = d1 - d0;

                std::vector<DirectPlan*> cs;
                commit_sram_moe_device(prep, cs);
                if (!cs.empty()) rt_->run_chain(cs);
            }
            rt_->pdma_d2h_sync(out_addr, got_h.data(), got_h.size() * 2u);

            double dot = 0.0, nr = 0.0, ng = 0.0, max_abs = 0.0;
            uint32_t nan_cnt = 0u, sh_diff = 0u;
            for (uint32_t t = 0; t < 128u; ++t) {
                for (uint32_t i = 0; i < D; ++i) {
                    const float r = bf16_to_f32(ref_h[size_t(t) * out_dim + i]);
                    const float g = bf16_to_f32(got_h[size_t(t) * out_dim + i]);
                    if (!std::isfinite(r) || !std::isfinite(g)) { ++nan_cnt; continue; }
                    dot += double(r) * double(g);
                    nr += double(r) * double(r);
                    ng += double(g) * double(g);
                    max_abs = std::max(max_abs, std::fabs(double(r) - double(g)));
                }
                if (is_tp) {
                    for (uint32_t i = D; i < out_dim; ++i) {
                        if (ref_h[size_t(t) * out_dim + i] != got_h[size_t(t) * out_dim + i]) ++sh_diff;
                    }
                }
            }
            const double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
            if (li == 0u) {
                got_l0 = got_h;
            } else if (!got_l0.empty() && got_h != got_l0) {
                ++distinct_vs_l0_cnt;
            }
            const bool ok = prepared && (w12_dirty_b == 0ull) && (nan_cnt == 0u) && (sh_diff == 0u) && (cos >= 0.9999);
            if (is_r0) {
                std::printf("[TEST_SRAM_MOE] 3d_layer_%02u(B%02u)  T=128 cos=%.6f max_abs=%.4f nan=%u sh_diff=%u w12_dirty=%lluB %s\n",
                            li, b_tgt, cos, max_abs, nan_cnt, sh_diff,
                            static_cast<unsigned long long>(w12_dirty_b), ok ? "PASS" : "FAIL");
            }
            all_ok &= ok;
        }
        if (uniq_lis.size() > 1u) {
            const bool distinct_ok = (distinct_vs_l0_cnt == uniq_lis.size() - 1u);
            if (is_r0) {
                std::printf("[TEST_SRAM_MOE] 3d_cross_layer_distinct %u/%zu %s\n",
                            distinct_vs_l0_cnt, uniq_lis.size() - 1u, distinct_ok ? "PASS" : "FAIL");
            }
            all_ok &= distinct_ok;
        }
        if (has_mtp_) {
            std::vector<uint16_t> mtp_ref;
            run_grouped_ref_w(mtp_.l0, 128u, mtp_ref);
            uint32_t mtp_nan = 0u;
            double mtp_n2 = 0.0;
            for (uint32_t t = 0; t < 128u; ++t) {
                for (uint32_t i = 0; i < D; ++i) {
                    const float v = bf16_to_f32(mtp_ref[size_t(t) * out_dim + i]);
                    if (!std::isfinite(v)) ++mtp_nan;
                    else mtp_n2 += double(v) * double(v);
                }
            }
            const bool mtp_ok = (mtp_nan == 0u && mtp_n2 > 0.0 && (!got_l0.empty() ? (mtp_ref != got_l0) : true));
            if (is_r0) {
                std::printf("[TEST_SRAM_MOE] mtp_l0_isolated   T=128 norm=%.4f nan=%u %s\n",
                            std::sqrt(mtp_n2), mtp_nan, mtp_ok ? "PASS" : "FAIL");
            }
            all_ok &= mtp_ok;
        }
    }

    // Restore real routing and benchmark T=128 grouped-TPC vs Rolling-SRAM (10 iters each).
    rt_->pdma_h2d_sync(real_top.data(), sc_.top_idx_i32, 128u * J * 4u);
    double grp_ms = 0.0, sram_ms = 0.0;
    {
        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        const auto s_pl = pb.alloc_sob();
        {
            DirectTpcTensor t_pl[3] = {
                tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, 128u),
                tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
            };
            pb.tpc(k_.moe_plan, t_pl, s_e512, {1u, 1u, 1u, 1u, 1u}, 0u, 1u, SobHandle{}, s_pl);
        }
        const auto s_mu = pb.alloc_sob();
        {
            DirectTpcTensor t_vu[6] = {
                tpc_tensor_2d(sc_.moe_lat, DType::BF16, D, 128u),
                tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                tpc_tensor_3d(wm.moe_w1_wq, DType::U8, mi_loc, D / 2u, E),
                tpc_tensor_3d(wm.moe_w1_bs, DType::U8, mi_loc, D / 32u, E),
                tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, 128u),
            };
            pb.tpc(k_.moe_vup_mxfp4, t_vu, s_clamp, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, s_pl, s_mu);
        }
        const auto s_md = pb.alloc_sob();
        {
            DirectTpcTensor t_vd[6] = {
                tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, 128u),
                tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                tpc_tensor_3d(wm.moe_w2_wq, DType::U8, D, mi_loc / 2u, E),
                tpc_tensor_3d(wm.moe_w2_bs, DType::U8, D, mi_loc / 32u, E),
                tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
            };
            pb.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, s_mu, s_md);
        }
        if (is_tp) {
            DirectTpcTensor t[4] = {
                tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
                tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, 128u),
                tpc_tensor_2d(sc_.upd_b, DType::BF16, H, 128u),
                tpc_tensor_2d(sc_.ar_send, DType::BF16, out_dim, 128u),
            };
            pb.tpc(k_.moe_pack_ar, t, {}, {out_dim / 128u, 128u, 1u, 1u, 1u}, 0u, 24u, s_md, SobHandle{});
        } else {
            DirectTpcTensor t[4] = {
                tpc_tensor_3d(sc_.moe_ys, DType::BF16, D, J, 128u),
                tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, 128u),
                tpc_tensor_1d(wm.moe_norm, DType::BF16, D),
                tpc_tensor_2d(sc_.moe_comb, DType::BF16, D, 128u),
            };
            pb.tpc(k_.moe_combine_norm, t, s_eps, {128u, 1u, 1u, 1u, 1u}, 0u, 24u, s_md, SobHandle{});
        }
        pl.prepare();
        DirectPlan* ps[1] = {&pl};
        rt_->run_chain(ps);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) rt_->run_chain(ps);
        grp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    }
    {
        for (int it = 0; it < 2; ++it) {
            std::vector<DirectPlan*> cs; std::vector<TpSegment> ts;
            run_sram_moe_layer(b_moe, 128u, cs, ts, real_top.data());
            if (!cs.empty()) rt_->run_chain(cs);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) {
            std::vector<DirectPlan*> cs; std::vector<TpSegment> ts;
            run_sram_moe_layer(b_moe, 128u, cs, ts, real_top.data());
            if (!cs.empty()) rt_->run_chain(cs);
        }
        sram_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    }
    if (is_r0) {
        std::printf("[TEST_SRAM_MOE_BENCH] tp=%d T=128 grouped_tpc=%.3f ms/layer vs rolling_sram=%.3f ms/layer (speedup=%.2fx) | code_pool=%.2f MiB\n",
                    tp_world_, grp_ms, sram_ms, (sram_ms > 0.0 ? grp_ms / sram_ms : 0.0),
                    double(rt_->code_pool_used_bytes()) / (1024.0 * 1024.0));
        std::printf("[TEST_SRAM_MOE] OVERALL=%s\n", all_ok ? "PASS" : "FAIL");
    }
    return all_ok;
}

}  // namespace g2m
