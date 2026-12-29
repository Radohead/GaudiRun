// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano Pure Direct-SCAL Engine.
#include "mistral5_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace g2m {
using namespace m5_detail;

void Mistral5Engine::run_tp_segments(const std::vector<TpSegment>& segs) {
    if (segs.empty()) return;
    if (tp_world_ == 1 || !comm_) {
        std::vector<DirectPlan*> all;
        for (const auto& s : segs) {
            for (DirectPlan* p : s.plans) {
                if (p) all.push_back(p);
            }
        }
        if (!all.empty()) rt_->run_chain(all);
        return;
    }

    // Collect non-empty segments and flush all dirty descriptor patches ONCE up front.
    std::vector<TpSegment> active;
    active.reserve(segs.size());
    std::vector<DirectPlan*> all_plans;
    for (const auto& s : segs) {
        std::vector<DirectPlan*> ps;
        ps.reserve(s.plans.size());
        for (DirectPlan* p : s.plans) {
            if (p) {
                ps.push_back(p);
                all_plans.push_back(p);
            }
        }
        if (ps.empty() && s.ar_elems == 0) continue;
        active.push_back(TpSegment{std::move(ps), s.ar_send_addr, s.ar_recv_addr, s.ar_elems, s.use_ag, s.ag_buf});
    }
    if (active.empty()) return;
    if (!all_plans.empty()) {
        if (comm_->tier() == 2 && comm_->hw_chain_supported() && rt_->chain_enabled()) {
            rt_->flush_patches_fence63(all_plans);
        } else {
            rt_->flush_patches(all_plans);
        }
    }

    if (active.size() == 1 && active[0].ar_elems == 0) {
        rt_->run_chain(active[0].plans);
        return;
    }

    auto exec_col = [&](const TpSegment& seg) {
        if (seg.use_ag && seg.ag_buf != 0) {
            comm_->all_gather(seg.ar_send_addr, seg.ag_buf, seg.ar_elems, hcclBfloat16);
        } else {
            comm_->all_reduce(seg.ar_send_addr, seg.ar_recv_addr, seg.ar_elems, hcclBfloat16, hcclSum);
        }
    };

    if (comm_->tier() == 2 && comm_->hw_chain_supported()) {
        constexpr size_t kCreditChunk = 16;
        int inflight = 0;
        HclSyncInfo ev{};
        bool have_ev = false;

        for (size_t i = 0; i < active.size(); ++i) {
            const auto& seg = active[i];
            const bool is_last = (i + 1 == active.size());
            const bool has_ar = (seg.ar_elems > 0);
            if (!seg.plans.empty()) {
                if (!have_ev) {
                    if (has_ar) {
                        const uint64_t sq = rt_->submit_chain_signal_hcl(seg.plans, /*also_fence63=*/false, /*also_host=*/false);
                        comm_->wait_long_so(rt_->hcl_out_long_so(), sq);
                        exec_col(seg);
                        ev = comm_->record_long_so();
                        have_ev = true;
                    } else {
                        rt_->run_chain(seg.plans);
                    }
                } else {
                    const bool sig_host = is_last || (((i + 1) % kCreditChunk) == 0);
                    if (has_ar) {
                        uint64_t sq = 0;
                        rt_->submit_overlap_chain_after_hcl(nullptr, uint32_t(ev.long_so_index), ev.target_value,
                                                            seg.plans, /*signal_host=*/sig_host, &sq, /*also_fence63=*/false);
                        if (sig_host) {
                            ++inflight;
                            if (!is_last && inflight >= 4) {
                                rt_->wait_host_credits(1);
                                --inflight;
                            }
                        }
                        comm_->wait_long_so(rt_->hcl_out_long_so(), sq);
                        exec_col(seg);
                        ev = comm_->record_long_so();
                        have_ev = true;
                    } else {
                        rt_->submit_overlap_chain_after_hcl(nullptr, uint32_t(ev.long_so_index), ev.target_value,
                                                            seg.plans, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                        ++inflight;
                        have_ev = false;
                        if (!is_last && inflight >= 4) {
                            rt_->wait_host_credits(1);
                            --inflight;
                        }
                    }
                }
            } else if (has_ar) {
                if (have_ev) {
                    exec_col(seg);
                    ev = comm_->record_long_so();
                } else {
                    exec_col(seg);
                    ev = comm_->record_long_so();
                    have_ev = true;
                }
            }
        }
        if (inflight > 0) rt_->wait_host_credits(uint64_t(inflight));
        if (have_ev) comm_->synchronize();
    } else {
        for (const auto& seg : active) {
            if (!seg.plans.empty()) rt_->run_chain(seg.plans);
            if (seg.ar_elems > 0) {
                exec_col(seg);
                comm_->synchronize();
            }
        }
    }
}

void Mistral5Engine::run_tp_segments_with_host_work(const std::vector<TpSegment>& segs,
                                                    const std::function<void()>& host_work) {
    // Wave M5-P2: identical to run_tp_segments() but invokes `host_work` on the host thread while the
    // last submitted device chain (and/or HCL collective) executes asynchronously on Gaudi2.
    if (segs.empty()) {
        if (host_work) host_work();
        return;
    }
    if (tp_world_ == 1 || !comm_) {
        std::vector<DirectPlan*> all;
        for (const auto& s : segs) {
            for (DirectPlan* p : s.plans) {
                if (p) all.push_back(p);
            }
        }
        const uint32_t inf = rt_->submit_chain(all, /*also_fence63=*/true);
        if (host_work) host_work();
        rt_->wait_chain(inf);
        return;
    }

    // Collect non-empty segments and flush all dirty descriptor patches ONCE up front.
    std::vector<TpSegment> active;
    active.reserve(segs.size());
    std::vector<DirectPlan*> all_plans;
    for (const auto& s : segs) {
        std::vector<DirectPlan*> ps;
        ps.reserve(s.plans.size());
        for (DirectPlan* p : s.plans) {
            if (p) {
                ps.push_back(p);
                all_plans.push_back(p);
            }
        }
        if (ps.empty() && s.ar_elems == 0) continue;
        active.push_back(TpSegment{std::move(ps), s.ar_send_addr, s.ar_recv_addr, s.ar_elems, s.use_ag, s.ag_buf});
    }
    if (active.empty()) {
        if (host_work) host_work();
        return;
    }
    if (!all_plans.empty()) {
        if (comm_->tier() == 2 && comm_->hw_chain_supported() && rt_->chain_enabled()) {
            rt_->flush_patches_fence63(all_plans);
        } else {
            rt_->flush_patches(all_plans);
        }
    }

    if (active.size() == 1 && active[0].ar_elems == 0) {
        const uint32_t inf = rt_->submit_chain(active[0].plans, /*also_fence63=*/true);
        if (host_work) host_work();
        rt_->wait_chain(inf);
        return;
    }

    auto exec_col = [&](const TpSegment& seg) {
        if (seg.use_ag && seg.ag_buf != 0) {
            comm_->all_gather(seg.ar_send_addr, seg.ag_buf, seg.ar_elems, hcclBfloat16);
        } else {
            comm_->all_reduce(seg.ar_send_addr, seg.ar_recv_addr, seg.ar_elems, hcclBfloat16, hcclSum);
        }
    };

    if (comm_->tier() == 2 && comm_->hw_chain_supported()) {
        constexpr size_t kCreditChunk = 16;
        int inflight = 0;
        HclSyncInfo ev{};
        bool have_ev = false;

        for (size_t i = 0; i < active.size(); ++i) {
            const auto& seg = active[i];
            const bool is_last = (i + 1 == active.size());
            const bool has_ar = (seg.ar_elems > 0);
            if (!seg.plans.empty()) {
                if (!have_ev) {
                    if (has_ar) {
                        const uint64_t sq = rt_->submit_chain_signal_hcl(seg.plans, /*also_fence63=*/false, /*also_host=*/false);
                        comm_->wait_long_so(rt_->hcl_out_long_so(), sq);
                        exec_col(seg);
                        ev = comm_->record_long_so();
                        have_ev = true;
                    } else {
                        rt_->run_chain(seg.plans);
                    }
                } else {
                    const bool sig_host = is_last || (((i + 1) % kCreditChunk) == 0);
                    if (has_ar) {
                        uint64_t sq = 0;
                        rt_->submit_overlap_chain_after_hcl(nullptr, uint32_t(ev.long_so_index), ev.target_value,
                                                            seg.plans, /*signal_host=*/sig_host, &sq, /*also_fence63=*/false);
                        if (sig_host) {
                            ++inflight;
                            if (!is_last && inflight >= 4) {
                                rt_->wait_host_credits(1);
                                --inflight;
                            }
                        }
                        comm_->wait_long_so(rt_->hcl_out_long_so(), sq);
                        exec_col(seg);
                        ev = comm_->record_long_so();
                        have_ev = true;
                    } else {
                        rt_->submit_overlap_chain_after_hcl(nullptr, uint32_t(ev.long_so_index), ev.target_value,
                                                            seg.plans, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                        ++inflight;
                        have_ev = false;
                        if (!is_last && inflight >= 4) {
                            rt_->wait_host_credits(1);
                            --inflight;
                        }
                    }
                }
            } else if (has_ar) {
                if (have_ev) {
                    exec_col(seg);
                    ev = comm_->record_long_so();
                } else {
                    exec_col(seg);
                    ev = comm_->record_long_so();
                    have_ev = true;
                }
            }
        }
        // Overlap host-side work with the still-in-flight tail of the device/HCL chain.
        if (host_work) host_work();
        if (inflight > 0) rt_->wait_host_credits(uint64_t(inflight));
        if (have_ev) comm_->synchronize();
    } else {
        for (const auto& seg : active) {
            if (!seg.plans.empty()) rt_->run_chain(seg.plans);
            if (seg.ar_elems > 0) {
                exec_col(seg);
                comm_->synchronize();
            }
        }
        if (host_work) host_work();
    }
}

void Mistral5Engine::merge_distributed_argmax(uint32_t n_real, std::vector<int32_t>& out_next) {
    const uint32_t V_loc = vocab_loc();
    if (n_real > kMaxVerifyTokens) {
        throw std::invalid_argument("mistral5: merge_distributed_argmax n_real exceeds kMaxVerifyTokens");
    }
    std::array<uint32_t, kMaxVerifyTokens * 2> loc{};
    rt_->download_sync(sc_.arg_out, loc.data(), size_t(n_real) * 8u);
    std::memcpy(coord_->board().model_scratch[tp_rank_], loc.data(), size_t(n_real) * 8u);
    coord_->barrier();

    out_next.resize(n_real);
    for (uint32_t b = 0; b < n_real; ++b) {
        float best_v = -1.0e38f;
        int32_t best_g = 0x7fffffff;
        for (int r = 0; r < tp_world_; ++r) {
            uint32_t pair[2] = {0u, 0u};
            std::memcpy(pair, coord_->board().model_scratch[r] + size_t(b) * 8u, 8u);
            float rv = 0.0f;
            std::memcpy(&rv, &pair[1], 4u);
            const int32_t g_idx = int32_t(uint32_t(r) * V_loc + pair[0]);
            if (r == 0 || rv > best_v || (rv == best_v && g_idx < best_g)) {
                best_v = rv;
                best_g = g_idx;
            }
        }
        out_next[b] = best_g;
    }
    coord_->barrier();
}

void Mistral5Engine::compute_chunk_prompt_logprobs(uint32_t score_n,
                                                   const int32_t* targets,
                                                   std::vector<PromptTokenLogprob>* out) {
    if (score_n == 0u || !targets) return;
    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2u;
    const uint32_t V_loc = vocab_loc();
    const bool is_tp = (tp_world_ > 1);
    const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;

    std::vector<float> lg_lo, lg_hi, lg_gat, row_buf;
    for (uint32_t row = 0; row < score_n;) {
        const uint32_t rem = score_n - row;
        const uint32_t b = (rem >= 8u) ? 8u : ((rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u));
        const uint64_t h_addr = sc_.h_final + uint64_t(row) * uint64_t(H) * 2ull;

        DirectPlan pl(*rt_);
        PlanBuilder pb(pl);
        if (is_tp) {
            pb.mme(require_mme(m5_mme_lmhead(tp_world_, b)), h_addr, lm_head_w_, sc_.logits_lo,
                   SobHandle{}, SobHandle{});
        } else {
            const auto s_l0 = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_name(b, "lmhead_h")), h_addr, lm_head_w_, sc_.logits_lo,
                   SobHandle{}, s_l0);
            pb.mme(require_mme(m5_mme_name(b, "lmhead_h")), h_addr, lm_hi, sc_.logits_hi,
                   s_l0, SobHandle{});
        }
        pl.prepare();
        DirectPlan* plist[1] = {&pl};
        rt_->run_chain(plist);

        if (is_tp) {
            comm_->all_gather(sc_.logits_lo, sc_.logits_gather, size_t(b) * size_t(V_loc), hcclFloat32);
            comm_->synchronize();
        }
        if (out != nullptr) {
            if (is_tp) {
                lg_gat.resize(size_t(tp_world_) * size_t(b) * size_t(V_loc));
                rt_->download_sync(sc_.logits_gather, lg_gat.data(), lg_gat.size() * sizeof(float));
                row_buf.resize(size_t(V));
            } else {
                lg_lo.resize(size_t(b) * size_t(VH));
                lg_hi.resize(size_t(b) * size_t(VH));
                rt_->download_sync(sc_.logits_lo, lg_lo.data(), lg_lo.size() * sizeof(float));
                rt_->download_sync(sc_.logits_hi, lg_hi.data(), lg_hi.size() * sizeof(float));
                row_buf.resize(size_t(V));
            }
            for (uint32_t r = 0; r < b; ++r) {
                if (is_tp) {
                    for (int rank = 0; rank < tp_world_; ++rank) {
                        const float* src = lg_gat.data() + (size_t(rank) * b + r) * size_t(V_loc);
                        std::memcpy(row_buf.data() + size_t(rank) * size_t(V_loc), src, size_t(V_loc) * sizeof(float));
                    }
                } else {
                    std::memcpy(row_buf.data(), lg_lo.data() + size_t(r) * size_t(VH), size_t(VH) * sizeof(float));
                    std::memcpy(row_buf.data() + size_t(VH), lg_hi.data() + size_t(r) * size_t(VH), size_t(VH) * sizeof(float));
                }
                const int32_t tgt = targets[row + r];
                double max_v = -std::numeric_limits<double>::infinity();
                int32_t top1_id = 0;
                for (uint32_t v = 0; v < V; ++v) {
                    const float xf = row_buf[v];
                    if (std::isfinite(xf) && double(xf) > max_v) {
                        max_v = double(xf);
                        top1_id = int32_t(v);
                    }
                }
                const double tgt_v = (tgt >= 0 && uint32_t(tgt) < V && std::isfinite(row_buf[size_t(tgt)]))
                                         ? double(row_buf[size_t(tgt)])
                                         : -1.0e30;
                double sum_exp = 0.0;
                int32_t rank = 1;
                if (std::isfinite(max_v)) {
                    for (uint32_t v = 0; v < V; ++v) {
                        const float xf = row_buf[v];
                        if (!std::isfinite(xf)) continue;
                        const double x = double(xf);
                        sum_exp += std::exp(x - max_v);
                        if (x > tgt_v || (x == tgt_v && int32_t(v) < tgt)) ++rank;
                    }
                }
                const double lse = std::isfinite(max_v) ? (max_v + std::log(std::max(sum_exp, 1.0e-300))) : 0.0;
                PromptTokenLogprob entry;
                entry.token_id = tgt;
                entry.logprob = float(tgt_v - lse);
                entry.rank = rank;
                entry.top1_id = top1_id;
                entry.top1_logprob = std::isfinite(max_v) ? float(max_v - lse) : 0.0f;
                out->push_back(entry);
            }
        }
        row += b;
    }
}

void Mistral5Engine::prefill_slot(uint32_t slot,
                                  std::span<const int32_t> tokens,
                                  int32_t* out_next,
                                  std::vector<float>* out_logits,
                                  M5BlockDump* dump,
                                  std::span<const VlSpan> vl_spans,
                                  std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                  bool compute_prompt_logprobs_all_ranks) {
    if (slot >= max_slots_) throw std::out_of_range("mistral5: prefill slot out of range");
    if (tokens.empty()) return;
    if (slots_[slot].pos + uint32_t(tokens.size()) > kv_cap_) {
        throw std::runtime_error("mistral5: prompt exceeds kv_cap");
    }
    ensure_slot_kv_cap(slot, slots_[slot].pos + uint32_t(tokens.size()));
    if (tp_rank_ == 0) {
        slots_[slot].history.add_prompt_tokens(tokens.data(), tokens.size());
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t old_pos = slots_[slot].pos;
    const bool do_plp = (out_prompt_logprobs != nullptr) || compute_prompt_logprobs_all_ranks;
    if (out_prompt_logprobs != nullptr) {
        out_prompt_logprobs->clear();
        if (tokens.size() > 1u) out_prompt_logprobs->reserve(tokens.size() - 1u);
    }

    static constexpr uint32_t kChunks[] = {4096, 2048, 512, 128, 32, 8, 4, 2, 1};
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t rem = tokens.size() - off;
        const uint32_t cur_pos = old_pos + uint32_t(off);
        uint32_t csz = 1;
        uint32_t csz_pad = 0;
        const bool can_partial = (!dump && vl_spans.empty() && !do_plp && !pf_tick_capture_armed_);
        for (uint32_t c : kChunks) {
            // M5-S1.2: for c==128 pad rem in [65..127] onto the already-cached T=128 chain (+0 B code_pool!),
            // eliminating the delta=65..95 -> 32+32+31 single-token plan cliff for both T=0 and T>0,
            // while keeping short 33..64-tok prompts on fast 32+4/2/1 without 3x padding tax.
            // For c>=512, only partial-pad on TP1 (TP>1 loses WY MME when T_valid < T).
            const bool partial_match =
                (c == 128u) ? (rem >= 65u && rem < 128u)
                            : (c >= 512u && tp_world_ == 1 && rem < c && rem * 4u >= c * 3u);
            if (can_partial && partial_match && cur_pos + c <= slots_[slot].kv_cap) {
                const bool straddles_2048_p = (cur_pos < cfg_.index_topk && cur_pos + c > cfg_.index_topk);
                if (!straddles_2048_p) {
                    csz = uint32_t(rem);
                    csz_pad = c;
                    break;
                }
            }
            if (rem < c) continue;
            if (c >= 512u) {
                const bool straddles_2048 = (cur_pos < cfg_.index_topk && cur_pos + c > cfg_.index_topk);
                const bool last_needs_dump = (rem == c && dump != nullptr);
                if (straddles_2048 || last_needs_dump || !vl_spans.empty()) continue;
            }
            // Wave P5.4: route rem in [8..31] through zero-prepare cached T=4/2/1 chunks.
            if (c == 8u && !dump && vl_spans.empty() && !do_plp && !pf_tick_capture_armed_) continue;
            csz = c;
            csz_pad = 0;
            break;
        }
        const bool is_last = (off + csz == tokens.size());
        std::vector<uint32_t> sls(csz, slot);

        // Stage M4: pack visual token embeddings overlapping this chunk (text tokens keep vl_idx = -1).
        std::vector<uint16_t> chunk_emb;
        std::vector<int32_t> chunk_idx;
        uint32_t vl_rows = 0;
        if (!vl_spans.empty()) {
            chunk_idx.assign(csz, -1);
            for (uint32_t t = 0; t < csz; ++t) {
                const int64_t pos = int64_t(old_pos) + int64_t(off) + int64_t(t);
                for (const auto& sp : vl_spans) {
                    if (sp.bf16_data == nullptr || sp.n_tokens <= 0) continue;
                    const int64_t s0 = int64_t(sp.start_pos);
                    const int64_t s1 = s0 + int64_t(sp.n_tokens);
                    if (pos < s0 || pos >= s1) continue;
                    const size_t row_off = size_t(pos - s0) * size_t(H);
                    chunk_emb.insert(chunk_emb.end(), sp.bf16_data + row_off,
                                     sp.bf16_data + row_off + size_t(H));
                    chunk_idx[t] = int32_t(vl_rows);
                    ++vl_rows;
                    break;
                }
            }
            if (vl_rows == 0) chunk_idx.clear();
        }

        if (csz_pad > csz) {
            run_cached_prefill_chunk(slot,
                                     tokens.subspan(off, csz),
                                     /*want_argmax=*/is_last && (out_next != nullptr),
                                     is_last ? out_next : nullptr,
                                     /*want_h_final=*/has_mtp_ || (do_plp && tokens.size() >= 2u),
                                     /*T_pad=*/csz_pad,
                                     /*want_logits=*/is_last && (out_logits != nullptr),
                                     is_last ? out_logits : nullptr);
        } else {
            run_forward_chunk(sls,
                              tokens.subspan(off, csz),
                              /*is_single_slot=*/true,
                              /*want_logits=*/is_last && (out_logits != nullptr || dump != nullptr),
                              /*want_argmax=*/is_last && (out_next != nullptr),
                              is_last ? out_next : nullptr,
                              (is_last && out_logits) ? out_logits : nullptr,
                              is_last ? dump : nullptr,
                              /*want_h_final=*/has_mtp_ || (do_plp && tokens.size() >= 2u),
                              /*want_all_argmax=*/false,
                              /*out_all_argmax=*/nullptr,
                              /*defer_slot_advance=*/false,
                              vl_rows > 0 ? chunk_emb.data() : nullptr,
                              vl_rows > 0 ? chunk_idx.data() : nullptr,
                              vl_rows);
        }
        if (do_plp && tokens.size() >= 2u && off + 1u < tokens.size()) {
            const uint32_t score_n = uint32_t(std::min<size_t>(csz, tokens.size() - 1u - off));
            compute_chunk_prompt_logprobs(score_n, tokens.data() + off + 1u, out_prompt_logprobs);
        }
        if (has_mtp_) {
            const bool had_prev = (old_pos + off > 0u && slots_[slot].has_last_h);
            if (had_prev) {
                sync_mtp_kv_chunk_device(slot, tokens.subspan(off, 1u),
                                         slots_[slot].last_h_final.address(),
                                         old_pos + uint32_t(off) - 1u);
            }
            if (csz >= 2u) {
                for (uint32_t mo = 1u; mo < csz; mo += kMaxMtpPrefillChunk) {
                    const uint32_t mn = std::min(kMaxMtpPrefillChunk, csz - mo);
                    sync_mtp_kv_chunk_device(slot, tokens.subspan(off + mo, mn),
                                             sc_.h_final + uint64_t(mo - 1u) * uint64_t(H) * 2ull,
                                             old_pos + uint32_t(off) + mo - 1u);
                }
            }
            const uint64_t h_last_dev = sc_.h_final + uint64_t(csz - 1u) * uint64_t(H) * 2ull;
            rt_->copy_sync(h_last_dev, slots_[slot].last_h_final.address(), size_t(H) * 2u);
            slots_[slot].has_last_h = true;
        }
        off += csz;
    }

    if (has_mtp_) {
        slots_[slot].last_h_host.resize(size_t(H));
        rt_->download_sync(slots_[slot].last_h_final.address(), slots_[slot].last_h_host.data(), size_t(H) * 2u);
        slots_[slot].has_last_h = true;
    }
}

void Mistral5Engine::decode_batch(std::span<const uint32_t> slots,
                                  std::span<const int32_t> tokens,
                                  std::vector<int32_t>* out_next,
                                  std::vector<float>* out_logits_batch) {
    const uint32_t B = uint32_t(slots.size());
    if (B == 0 || B != uint32_t(tokens.size()) || B > kMaxBatch) {
        throw std::invalid_argument("mistral5: decode_batch invalid batch size");
    }
    for (uint32_t i = 0; i < B; ++i) {
        if (slots[i] >= max_slots_) throw std::out_of_range("mistral5: decode slot out of range");
        if (slots_[slots[i]].pos + 1u > kv_cap_) throw std::runtime_error("mistral5: decode exceeds kv_cap");
        ensure_slot_kv_cap(slots[i], slots_[slots[i]].pos + 1u);
    }
    if (tp_rank_ == 0) {
        for (uint32_t i = 0; i < B; ++i) slots_[slots[i]].history.add_gen(tokens[i]);
    }

    // Pad B to {1,2,4,8} with the dedicated dummy slot so weights are read ONCE for all concurrent streams.
    const uint32_t T_pad = pad_decode_batch(B);
    std::vector<uint32_t> s_pad(T_pad, dummy_slot_);
    std::vector<int32_t> t_pad(T_pad, tokens[0]);
    for (uint32_t i = 0; i < B; ++i) { s_pad[i] = slots[i]; t_pad[i] = tokens[i]; }

    run_cached_decode(std::span<const uint32_t>(s_pad.data(), T_pad),
                      std::span<const int32_t>(t_pad.data(), T_pad),
                      B, out_next, out_logits_batch);
}

void Mistral5Engine::run_forward_chunk(std::span<const uint32_t> slot_per_tok,
                                       std::span<const int32_t> tokens,
                                       bool is_single_slot,
                                       bool want_logits,
                                       bool want_argmax,
                                       int32_t* out_argmax,
                                       std::vector<float>* out_logits,
                                       M5BlockDump* dump,
                                       bool want_h_final,
                                       bool want_all_argmax,
                                       std::vector<int32_t>* out_all_argmax,
                                       bool defer_slot_advance,
                                       const uint16_t* chunk_vl_emb,
                                       const int32_t* chunk_vl_idx,
                                       uint32_t chunk_vl_rows) {
    const uint32_t T = uint32_t(tokens.size());           // MME batch width: {1,2,4,8,32,128}
    const uint32_t n_real = uint32_t(slot_per_tok.size()); // real tokens/slots to advance (<= T)
    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2;
    const uint32_t V_loc = vocab_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t D = cfg_.head_dim;
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t gout_loc = gdp_out_dim_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t di_loc = dense_inter_loc();
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);

    // Wave P2.2/P2.3/M5-P0.1/M5-S1.2: Zero-prepare cached layer-shared prefill chain for single-slot
    // T in {128, 512, 2048, 4096} chunks (now supports want_logits via existing lmhead_last_plan, +0 B code_pool).
    if (is_single_slot && (T == 128u || T == 512u || T == 2048u || T == 4096u) &&
        n_real == T && !dump && chunk_vl_rows == 0u && !want_all_argmax) {
        const uint32_t sl0 = slot_per_tok[0];
        const uint32_t p0 = slots_[sl0].pos;
        const bool straddles_2048 = (p0 < cfg_.index_topk && p0 + T > cfg_.index_topk);
        if (!straddles_2048 && !defer_slot_advance) {
            run_cached_prefill_chunk(sl0, tokens, want_argmax, out_argmax, want_h_final,
                                     /*T_pad=*/0u, want_logits, out_logits);
            return;
        }
    }
    if (T > 128u) {
        throw std::logic_error("mistral5: uncached forward path only supports T<=128 (got T=" + std::to_string(T) + ")");
    }
    // Wave P4.2: Fast-path T=1 single-slot tail prefill (e.g. post-prefix-cache-hit final token)
    // through the zero-prepare cached T=1 decode chain (0 code_pool churn, ~4.5 ms!).
    if (is_single_slot && T == 1u && n_real == 1u && !dump && chunk_vl_rows == 0u &&
        !want_all_argmax && !defer_slot_advance && !pf_tick_capture_armed_) {
        const uint32_t sl0 = slot_per_tok[0];
        const bool saved_has_last_h = slots_[sl0].has_last_h;
        std::vector<int32_t> nx;
        run_cached_decode(slot_per_tok, tokens, /*n_real=*/1u,
                          want_argmax ? &nx : nullptr,
                          want_logits ? out_logits : nullptr);
        slots_[sl0].has_last_h = saved_has_last_h;
        if (want_argmax && out_argmax && !nx.empty()) *out_argmax = nx[0];
        return;
    }
    // Wave P5.4: zero-prepare cached T=2/4 single-slot tail prefill via the k_steps=2/4 verify chain
    // (keeps sc_.h_final rows intact for prefill_slot's MTP sync and compute_chunk_prompt_logprobs).
    if (is_single_slot && (T == 2u || T == 4u) && n_real == T && !dump && chunk_vl_rows == 0u &&
        !want_all_argmax && !defer_slot_advance && !pf_tick_capture_armed_) {
        const uint32_t sl0 = slot_per_tok[0];
        const uint32_t p0 = slots_[sl0].pos;
        const int b0 = slots_[sl0].state_bank;
        std::array<uint32_t, 4> slots_pad{};
        std::array<uint32_t, 4> pos_ver{};
        std::array<int32_t, 4> in_sb{};
        std::array<int32_t, 4> out_sb{};
        for (uint32_t t = 0; t < T; ++t) {
            slots_pad[t] = sl0;
            pos_ver[t] = p0 + t;
            const int b_in = (b0 + int(t)) % M5SlotState::kStateBanks;
            const int b_out = (b_in + 1) % M5SlotState::kStateBanks;
            in_sb[t] = int32_t(sb_index(sl0, b_in));
            out_sb[t] = int32_t(sb_index(sl0, b_out));
        }
        std::vector<int32_t> targets;
        std::vector<float> all_logits;
        run_cached_verify_batch(std::span<const uint32_t>(slots_pad.data(), T),
                                tokens,
                                std::span<const uint32_t>(pos_ver.data(), T),
                                std::span<const int32_t>(in_sb.data(), T),
                                std::span<const int32_t>(out_sb.data(), T),
                                /*B_ver=*/1u, T, targets,
                                /*k_steps=*/T,
                                want_logits ? &all_logits : nullptr);
        slots_[sl0].state_bank = (b0 + int(T)) % M5SlotState::kStateBanks;
        slots_[sl0].pos += T;
        if (want_logits && out_logits && (!is_tp || tp_rank_ == 0)) {
            const float* row = all_logits.data() + size_t(T - 1u) * size_t(V);
            out_logits->assign(row, row + size_t(V));
        }
        if (want_argmax && out_argmax) {
            if (!want_logits) {
                *out_argmax = targets[T - 1u];
            } else if (!is_tp || tp_rank_ == 0) {
                const float* row = all_logits.data() + size_t(T - 1u) * size_t(V);
                float bv = row[0];
                int32_t bi = 0;
                for (uint32_t v = 1; v < V; ++v) {
                    if (row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                }
                *out_argmax = bi;
            }
        }
        return;
    }

    // 1-shot upload of tokens and per-token starting positions into scratch arena (256B-aligned slots).
    std::vector<uint32_t> pos_buf(size_t(n_real) * 64u, 0u);
    if (is_single_slot) {
        const uint32_t p0 = slots_[slot_per_tok[0]].pos;
        for (uint32_t t = 0; t < n_real; ++t) pos_buf[size_t(t) * 64u] = p0 + t;
    } else {
        for (uint32_t t = 0; t < n_real; ++t) pos_buf[size_t(t) * 64u] = slots_[slot_per_tok[t]].pos;
    }
    rt_->pdma_h2d_sync(tokens.data(), sc_.tok_ids, size_t(T) * 4u);
    rt_->pdma_h2d_sync(pos_buf.data(), sc_.pos0, pos_buf.size() * 4u);

    const bool cap_pf_ticks = pf_tick_capture_armed_ && rt_->device_tick_enabled();
    std::chrono::steady_clock::time_point pf_t0{};
    if (cap_pf_ticks) {
        last_pf_tick_events_.clear();
        last_pf_tick_chunk_T_ = T;
        last_pf_tick_chunk_pos0_ = slots_[slot_per_tok[0]].pos;
        last_pf_tick_chunk_ms_ = 0.0;
        if (coord_) coord_->barrier();
        rt_->reset_device_tick_buffer();
        if (coord_) coord_->barrier();
        pf_t0 = std::chrono::steady_clock::now();
    }

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };
    std::vector<std::unique_ptr<DirectPlan>> owned_plans;
    owned_plans.reserve(cfg_.blocks * 4 + 4);
    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> tp_segs;
    auto push_plan = [&](std::unique_ptr<DirectPlan> pl) {
        DirectPlan* raw = pl.get();
        owned_plans.push_back(std::move(pl));
        cur_seg.push_back(raw);
    };
    auto split_ar = [&](uint64_t send_addr, uint64_t recv_addr, size_t elems) {
        if (!is_tp) return;
        const bool use_ag = (T <= kMaxBatch);
        tp_segs.push_back(TpSegment{std::move(cur_seg), send_addr, recv_addr, elems, use_ag, use_ag ? sc_.ag_buf : 0ull});
        cur_seg.clear();
    };
    auto flush_tp_now = [&]() {
        if (!cur_seg.empty()) {
            tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
            cur_seg.clear();
        }
        run_tp_segments(tp_segs);
        tp_segs.clear();
        if (cap_pf_ticks) {
            auto evs = rt_->collect_device_ticks();
            for (auto& e : evs) {
                if (e.plan_tag.rfind("pf_", 0) == 0) {
                    last_pf_tick_events_.push_back(std::move(e));
                }
            }
        }
        owned_plans.clear();
    };
    constexpr size_t kMaxOwnedPlans = 64u;
    const bool chunk_use_ag = (is_tp && T <= kMaxBatch);

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};
    const float idx_ws_f = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};
    const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
    const uint32_t s_arg0[1] = {0u};
    const uint32_t s_arg1[1] = {1u};

    // 1. Embed -> streams_a [9216, T] (VL path only when this chunk carries visual tokens)
    {
        auto pl = make_plan("pf_embed");
        PlanBuilder pb(*pl);
        if (chunk_vl_emb != nullptr && chunk_vl_idx != nullptr && chunk_vl_rows > 0) {
            rt_->pdma_h2d_sync(chunk_vl_idx, sc_.vl_idx, size_t(T) * 4u);
            rt_->pdma_h2d_sync(chunk_vl_emb, sc_.vl_emb, size_t(chunk_vl_rows) * size_t(H) * 2u);
            DirectTpcTensor t[5] = {
                tpc_tensor_2d(embed_w_, DType::BF16, H, V),
                tpc_tensor_1d(sc_.tok_ids, DType::I32, T),
                tpc_tensor_2d(sc_.vl_emb, DType::BF16, H, T),
                tpc_tensor_1d(sc_.vl_idx, DType::I32, T),
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
            };
            pb.tpc(k_.embed_wide_vl, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        } else {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(embed_w_, DType::BF16, H, V),
                tpc_tensor_1d(sc_.tok_ids, DType::I32, T),
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
            };
            pb.tpc(k_.embed_wide, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        }
        pl->prepare();
        push_plan(std::move(pl));
    }

    if (dump) {
        dump->block_traces.clear();
        dump->block_traces.reserve(cfg_.blocks);
    }

    // Track current stream buffer & execute block plans (one DirectPlan per block).
    uint64_t cur_streams = sc_.streams_a;
    uint64_t alt_streams = sc_.streams_b;

    auto flush_and_dump_if_needed = [&](uint32_t b_idx) {
        if (!dump) return;
        flush_tp_now();
        std::vector<uint16_t> h_row(S3);
        const uint64_t last_off = uint64_t(n_real - 1u) * S3 * 2ull;
        rt_->download_sync(cur_streams + last_off, h_row.data(), S3 * 2u);
        std::vector<float> f_row(S3);
        for (uint32_t i = 0; i < S3; ++i) f_row[i] = bf16_to_f32(h_row[i]);
        dump->block_traces.push_back(std::move(f_row));
        (void)b_idx;
    };

    // Keep local shadow of 5-bank GDP ring indices so we advance slots_[] once at the end.
    std::vector<int> s_bank(max_slots_);
    for (uint32_t s = 0; s < max_slots_; ++s) {
        s_bank[s] = slots_[s].state_bank;
    }

    // Run each block; for batched multi-slot GDP/MQA, slot state pointers are distinct per real slot.
    // Note: each token in `run_forward_chunk` advances its own slot's state sequentially inside block `b`.
    const uint32_t num_mqa = n_mqa_;
    const uint32_t num_gdp = n_gdp_;

    // Track per-slot base position snapshots (fixed during this chunk except sequential single-slot t).
    std::vector<uint32_t> slot_pos_cur(max_slots_);
    for (uint32_t s = 0; s < max_slots_; ++s) slot_pos_cur[s] = slots_[s].pos;

    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const auto& w = bw_[b];
        auto pl = make_plan("pf_b" + std::to_string(b) +
                            (cfg_.mixer_types[b] == M5MixerKind::GDP ? "_gdp_pre" : "_mqa_pre"));
        PlanBuilder pb(*pl);

        const uint64_t s_in = cur_streams;
        const uint64_t s_mid = alt_streams;

        // Optional shortcut wide read (for MoE layers, reads pre-mixer streams `s_in`)
        SobHandle s_rsc{};
        if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
            s_rsc = pb.alloc_sob();
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(s_in, DType::BF16, S3, T),
                tpc_tensor_1d(w.sc_read_logit, DType::F32, 3),
                tpc_tensor_1d(w.sc_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
            };
            pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rsc);
        }

        // Wide read for mixer (waits on s_rsc if MoE so every allocated SOB is consumed!)
        const auto s_ra = pb.alloc_sob();
        SobHandle s_mix_done{};
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            DirectTpcTensor t[6] = {
                tpc_tensor_2d(s_in, DType::BF16, S3, T),
                tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                tpc_tensor_2d(sc_.x_attn_f8, DType::U8, H, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
            };
            pb.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_rsc, s_ra);
            const uint32_t gi = uint32_t(gdp_idx_[b]);
            const auto s_qkvg = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_qkvg_f8")), sc_.x_attn_f8, w.gdp_wqkvg, sc_.qkvg, s_ra, s_qkvg);
            pb.mme(require_mme(m5_mme_name(T, "gdp_db")), sc_.x_attn, w.gdp_wdb_pad, sc_.db, s_qkvg, SobHandle{});
            pl->prepare();
            push_plan(std::move(pl));

            if (is_single_slot && T > 1u && n_real == T) {
                const uint32_t sl = slot_per_tok[0];
                const int b_in = s_bank[sl];
                int b_out = (b_in + int(n_real)) % M5SlotState::kStateBanks;
                if (b_out == b_in) {
                    b_out = (b_in + 1) % M5SlotState::kStateBanks;
                }
                const uint32_t T_pad64 = (T + 63u) & ~63u;
                pl = make_plan("pf_b" + std::to_string(b) + "_gdp_post");
                PlanBuilder pb_g(*pl);
                const auto s_cv = pb_g.alloc_sob();
                {
                    DirectTpcTensor tc[7] = {
                        tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                        tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                        tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                        tpc_tensor_2d(conv_slice_addr(sl, b_in, gi), DType::BF16, gconv_loc, 3u),
                        tpc_tensor_2d(w.gdp_conv, DType::BF16, gconv_loc, 4u),
                        tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                        tpc_tensor_2d(conv_slice_addr(sl, b_out, gi), DType::BF16, gconv_loc, 3u),
                    };
                    const uint32_t s_cv_p[2] = {0u, 1u};
                    pb_g.tpc(k_.gdp_conv_silu_f8s, tc, s_cv_p, {gconv_loc / 128u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_cv);
                }
                const auto s_pr = pb_g.alloc_sob();
                {
                    DirectTpcTensor tp[6] = {
                        tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                        tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                        tpc_tensor_1d(w.gdp_a_log, DType::F32, gh_loc),
                        tpc_tensor_1d(w.gdp_dt_bias, DType::F32, gh_loc),
                        tpc_tensor_3d(sc_.gdp_prep_qk, DType::F32, 512u, T, gh_loc),
                        tpc_tensor_3d(sc_.gdp_prep_db, DType::F32, 256u, T, gh_loc),
                    };
                    pb_g.tpc(k_.gdp_prep_qkv, tp, {}, {gh_loc * T, 1, 1, 1, 1}, 0, 24u, s_cv, s_pr);
                }
                const auto s_rc = pb_g.alloc_sob();
                {
                    DirectTpcTensor tr[5] = {
                        tpc_tensor_3d(ssm_slice_addr(sl, b_in, gi), DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_3d(sc_.gdp_prep_qk, DType::F32, 512u, T, gh_loc),
                        tpc_tensor_3d(sc_.gdp_prep_db, DType::F32, 256u, T, gh_loc),
                        tpc_tensor_3d(ssm_slice_addr(sl, b_out, gi), DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_3d(sc_.gdp_y_t, DType::F32, T_pad64, 64u, gh_loc),
                    };
                    pb_g.tpc(k_.gdp_recur_pf_f32, tr, {}, {16u * gh_loc, 1, 1, 1, 1}, 0, 24u, s_pr, s_rc);
                }
                const auto s_yt = pb_g.alloc_sob();
                {
                    const uint32_t yt_grid = ((T + 3u) >> 2) * gh_loc;
                    DirectTpcTensor ty[2] = {
                        tpc_tensor_3d(sc_.gdp_y_t, DType::F32, T_pad64, 64u, gh_loc),
                        tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                    };
                    pb_g.tpc(k_.gdp_y_transpose, ty, {}, {yt_grid, 1, 1, 1, 1}, 0, std::min(yt_grid, 24u), s_rc, s_yt);
                }
                const auto s_on = pb_g.alloc_sob();
                {
                    DirectTpcTensor to[6] = {
                        tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                        tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                        tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                        tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                        tpc_tensor_1d(w.gdp_o_norm, DType::BF16, gout_loc),
                        tpc_tensor_2d(sc_.og_gdp, DType::BF16, gout_loc, T),
                    };
                    const uint32_t on_sd = (T >= 24u) ? 1u : 0u;
                    const uint32_t on_tp = (T >= 24u) ? 24u : std::min(gout_loc / 128u, 12u);
                    pb_g.tpc(k_.gdp_onorm_f8s, to, s_eps, {gout_loc / 128u, T, 1, 1, 1}, on_sd, on_tp, s_yt, s_on);
                }
                if (is_tp) {
                    pb_g.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")), sc_.og_gdp, w.gdp_wo, sc_.upd_a, s_on, SobHandle{});
                    pl->prepare();
                    push_plan(std::move(pl));
                    split_ar(sc_.upd_a, sc_.ar_recv, size_t(T) * H);

                    auto pl_w = make_plan("pf_b" + std::to_string(b) + "_mix_post_ar");
                    PlanBuilder pb_w(*pl_w);
                    SobHandle s_ww_in{};
                    if (chunk_use_ag) {
                        s_ww_in = pb_w.alloc_sob();
                        DirectTpcTensor ta[2] = {
                            tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                            tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                        };
                        pb_w.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_ww_in);
                    }
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                        tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    };
                    pb_w.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_ww_in, SobHandle{});
                    pl_w->prepare();
                    push_plan(std::move(pl_w));
                } else {
                    const auto s_wo = pb_g.alloc_sob();
                    pb_g.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")), sc_.og_gdp, w.gdp_wo, sc_.upd_a, s_on, s_wo);
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    };
                    pb_g.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
                    pl->prepare();
                    push_plan(std::move(pl));
                }
            } else {
                // Mini-plan chunking for GDP conv + recur: each token consumes 2*24=48 TPC monitors,
                // so cap at 8 tokens/plan (384 mons << 1392 pool) for T==1 or multi-slot chunks.
                std::vector<int> b_layer = s_bank;
                constexpr uint32_t kGdpPlanToks = 8u;
                for (uint32_t t0 = 0; t0 < n_real; t0 += kGdpPlanToks) {
                const uint32_t t1 = std::min(n_real, t0 + kGdpPlanToks);
                const bool is_last_gdp_chunk = (t1 == n_real);
                pl = make_plan(is_last_gdp_chunk ? ("pf_b" + std::to_string(b) + "_gdp_post")
                                                 : ("pf_b" + std::to_string(b) + "_gdp_recur"));
                PlanBuilder pb_g(*pl);
                SobHandle s_last{};
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint32_t sl = slot_per_tok[t];
                    const int b_in = b_layer[sl];
                    const int b_out = (b_in + 1) % M5SlotState::kStateBanks;

                    const auto s_cv = pb_g.alloc_sob();
                    DirectTpcTensor tc[7] = {
                        tpc_tensor_2d(sc_.qkvg + uint64_t(t) * uint64_t(gqkvg_loc) * 2ull, DType::BF16, gqkvg_loc, 1u),
                        tpc_tensor_1d(sc_.x_attn_sc + uint64_t(t) * 4ull, DType::F32, 1u),
                        tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                        tpc_tensor_2d(conv_slice_addr(sl, b_in, gi), DType::BF16, gconv_loc, 3u),
                        tpc_tensor_2d(w.gdp_conv, DType::BF16, gconv_loc, 4u),
                        tpc_tensor_2d(sc_.qkv_c + uint64_t(t) * uint64_t(gconv_loc) * 2ull, DType::BF16, gconv_loc, 1u),
                        tpc_tensor_2d(conv_slice_addr(sl, b_out, gi), DType::BF16, gconv_loc, 3u),
                    };
                    const uint32_t s_cv_p[2] = {0u, 1u};
                    pb_g.tpc(k_.gdp_conv_silu_f8s, tc, s_cv_p, {gconv_loc / 128u, 1, 1, 1, 1}, 0, 24u, s_last, s_cv);

                    const bool is_plan_tail = (!is_last_gdp_chunk && (t + 1u == t1));
                    const SobHandle s_rc = is_plan_tail ? SobHandle{} : pb_g.alloc_sob();
                    DirectTpcTensor tr[7] = {
                        tpc_tensor_3d(ssm_slice_addr(sl, b_in, gi), DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_2d(sc_.qkv_c + uint64_t(t) * uint64_t(gconv_loc) * 2ull, DType::BF16, gconv_loc, 1u),
                        tpc_tensor_2d(sc_.db + uint64_t(t) * 128ull * 2ull, DType::BF16, 4u * gh_loc, 1u),
                        tpc_tensor_1d(w.gdp_a_log, DType::F32, gh_loc),
                        tpc_tensor_1d(w.gdp_dt_bias, DType::F32, gh_loc),
                        tpc_tensor_3d(ssm_slice_addr(sl, b_out, gi), DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_3d(sc_.y_gdp + uint64_t(t) * uint64_t(gout_loc) * 4ull, DType::F32, 64u, gh_loc, 1u),
                    };
                    pb_g.tpc(k_.gdp_recur_f32, tr, {}, {gh_loc, 1, 1, 1, 1}, 0, std::min(gh_loc, 24u), s_cv, s_rc);
                    s_last = s_rc;
                    b_layer[sl] = b_out;
                }
                if (is_last_gdp_chunk) {
                    const auto s_on = pb_g.alloc_sob();
                    {
                        DirectTpcTensor to[6] = {
                            tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                            tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                            tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                            tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                            tpc_tensor_1d(w.gdp_o_norm, DType::BF16, gout_loc),
                            tpc_tensor_2d(sc_.og_gdp, DType::BF16, gout_loc, T),
                        };
                        pb_g.tpc(k_.gdp_onorm_f8s, to, s_eps, {gout_loc / 128u, T, 1, 1, 1}, 0, std::min(gout_loc / 128u, 12u), s_last, s_on);
                    }
                    if (is_tp) {
                        pb_g.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")), sc_.og_gdp, w.gdp_wo, sc_.upd_a, s_on, SobHandle{});
                        pl->prepare();
                        push_plan(std::move(pl));
                        split_ar(sc_.upd_a, sc_.ar_recv, size_t(T) * H);

                        auto pl_w = make_plan("pf_b" + std::to_string(b) + "_mix_post_ar");
                        PlanBuilder pb_w(*pl_w);
                        SobHandle s_ww_in{};
                        if (chunk_use_ag) {
                            s_ww_in = pb_w.alloc_sob();
                            DirectTpcTensor ta[2] = {
                                tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                                tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                            };
                            pb_w.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_ww_in);
                        }
                        DirectTpcTensor tw[5] = {
                            tpc_tensor_2d(s_in, DType::BF16, S3, T),
                            tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                            tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                            tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                            tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                        };
                        pb_w.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_ww_in, SobHandle{});
                        pl_w->prepare();
                        push_plan(std::move(pl_w));
                    } else {
                        const auto s_wo = pb_g.alloc_sob();
                        pb_g.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")), sc_.og_gdp, w.gdp_wo, sc_.upd_a, s_on, s_wo);
                        DirectTpcTensor tw[5] = {
                            tpc_tensor_2d(s_in, DType::BF16, S3, T),
                            tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                            tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                            tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                            tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                        };
                        pb_g.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
                        pl->prepare();
                        push_plan(std::move(pl));
                    }
                } else {
                    pl->prepare();
                    push_plan(std::move(pl));
                }
            }
            }
            (void)num_gdp;
        } else {
            // Sparse MQA + DSA Lightning Indexer
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                };
                pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_rsc, s_ra);
            }
            const uint32_t mi = uint32_t(mqa_idx_[b]);
            const auto s_qkv = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_qkv")), sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, s_ra, s_qkv);
            pb.mme(require_mme(m5_mme_name(T, "idx_wkw")), sc_.x_attn, w.idx_wkw, sc_.idx_ikw, s_qkv, SobHandle{});
            pl->prepare();
            push_plan(std::move(pl));

            auto emit_mqa_tok_range = [&](uint32_t t_begin, uint32_t t_end, bool do_commit) {
                for (uint32_t t = t_begin; t < t_end; ++t) {
                    const uint32_t sl = slot_per_tok[t];
                    const uint32_t p = is_single_slot ? (slot_pos_cur[sl] + t) : slot_pos_cur[sl];
                    const uint32_t avail = p + 1u;
                    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;

                    auto mp = make_plan("pf_b" + std::to_string(b) + "_mqa_tok");
                    auto pbm = std::make_unique<PlanBuilder>(*mp);
                    SobHandle s_ready{};
                    if (do_commit) {
                        const auto s_cm = pbm->alloc_sob();
                        DirectTpcTensor t_cm[5] = {
                            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
                            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                            tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
                            tpc_tensor_2d(k_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                            tpc_tensor_2d(v_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                        };
                        const uint32_t s_cm_nv[1] = {0u};
                        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm);

                        s_ready = pbm->alloc_sob();
                        DirectTpcTensor t_ik[4] = {
                            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
                            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
                            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
                            tpc_tensor_2d(ik_slice_addr(sl, mi) + uint64_t(p) * 128ull * 2ull, DType::BF16, 128u, 1u),
                        };
                        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_cm, s_ready);
                    }

                    if (avail <= cfg_.index_topk) {
                        const uint32_t Sb = mqa_kv_bucket(avail);
                        const auto s_qk = pbm->alloc_sob();
                        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", Sb)),
                                 sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                                 k_slice_addr(sl, mi),
                                 sc_.mqa_scores_f32, s_ready, s_qk);
                        const auto s_sm = pbm->alloc_sob();
                        DirectTpcTensor t_sm[3] = {
                            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 1u),
                            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 1u),
                        };
                        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);
                        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", Sb)),
                                 sc_.mqa_probs_bf16,
                                 v_slice_addr(sl, mi),
                                 sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                                 s_sm, SobHandle{});
                    } else {
                        const auto s_qin = pbm->alloc_sob();
                        DirectTpcTensor t_qin[4] = {
                            tpc_tensor_2d(sc_.x_attn + uint64_t(t) * H * 2ull, DType::BF16, H, 1u),
                            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
                            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
                            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 1u),
                        };
                        pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_ready, s_qin);
                        const auto s_iq = pbm->alloc_sob();
                        pbm->mme(require_mme("m5_t1_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq);

                        const auto pp_d1 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32);
                        const auto chunks = idx_chunks_for(avail);
                        std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
                        uint32_t off_k = 0;
                        for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = off_k; off_k += chunks[ci]; }
                        const uint32_t kMaxD1PpChunks = 14u;
                        SobHandle s_cur = s_iq;
                        for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxD1PpChunks) {
                            const uint32_t m = uint32_t(std::min<size_t>(kMaxD1PpChunks, chunks.size() - c_begin));
                            const bool is_first = (c_begin == 0u);
                            const bool is_last = (c_begin + m == chunks.size());
                            const SobHandle s_init = is_first ? s_cur : SobHandle{};
                            if (!is_first) {
                                pbm.reset();
                                mp->prepare();
                                push_plan(std::move(mp));
                                if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
                                mp = make_plan("pf_b" + std::to_string(b) + "_mqa_tok_dsa");
                                pbm = std::make_unique<PlanBuilder>(*mp);
                            }
                            if (pp_d1.enabled && m >= 2u) {
                                const SobHandle sob_m[2] = {pbm->alloc_sob(), pbm->alloc_sob()};
                                const SobHandle sob_r[2] = {
                                    (m > 2u) ? pbm->alloc_sob() : SobHandle{},
                                    (m > 3u) ? pbm->alloc_sob() : SobHandle{},
                                };
                                const SobHandle s_done = is_last ? pbm->alloc_sob() : SobHandle{};
                                auto emit_m = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                                             sc_.idx_iq, ik_slice_addr(sl, mi) + uint64_t(ok) * 128ull * 2ull,
                                             pp_d1.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], {}, 0u, fb);
                                };
                                auto emit_t = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(pp_d1.buf[bi], DType::F32, csz, cfg_.index_heads, 1u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                                        tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                                        tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                                    };
                                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u,
                                             sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, {}, {}, fb);
                                };
                                emit_m(0u);
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    if (w_i + 1u < m) emit_m(w_i + 1u);
                                    emit_t(w_i);
                                }
                                s_cur = s_done;
                            } else {
                                SobHandle sc_l = s_init;
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint64_t raw_buf = pp_d1.enabled ? pp_d1.buf[0] : sc_.idx_raw_f32;
                                    const auto s_raw = pbm->alloc_sob();
                                    pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                                             sc_.idx_iq, ik_slice_addr(sl, mi) + uint64_t(ok) * 128ull * 2ull,
                                             raw_buf, sc_l, s_raw);
                                    const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbm->alloc_sob() : SobHandle{};
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 1u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                                        tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                                        tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                                    };
                                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc);
                                    sc_l = s_sc;
                                }
                                s_cur = sc_l;
                            }
                        }
                        // 4-pass VPU radix select (ping-pong idx_topk_hist / idx_topk_lo; pass 3 -> idx_topk_lo).
                        SobHandle s_rdx_prev = s_cur;
                        for (uint32_t pass = 0; pass < 4u; ++pass) {
                            const auto s_rdx = pbm->alloc_sob();
                            const uint64_t p_in = (pass & 1u) ? sc_.idx_topk_hist : sc_.idx_topk_lo;
                            const uint64_t p_out = (pass & 1u) ? sc_.idx_topk_lo : sc_.idx_topk_hist;
                            const uint32_t s_pass[1] = {pass};
                            DirectTpcTensor t_rdx[4] = {
                                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k, 1u),
                                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
                                tpc_tensor_3d(p_in, DType::I32, 64u, 24u, 1u),
                                tpc_tensor_3d(p_out, DType::I32, 64u, 24u, 1u),
                            };
                            pbm->tpc(k_.idx_topk2048_dec_vpu_radix, t_rdx, s_pass, {24u, 1, 1, 1, 1}, 0, 24u, s_rdx_prev, s_rdx);
                            s_rdx_prev = s_rdx;
                        }
                        const auto s_bm = pbm->alloc_sob();
                        {
                            DirectTpcTensor t_bm[4] = {
                                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k, 1u),
                                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
                                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k / 16u, 1u),
                            };
                            pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_rdx_prev, s_bm);
                        }
                        const auto s_tk = pbm->alloc_sob();
                        {
                            DirectTpcTensor t_em[4] = {
                                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
                                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k / 16u, 1u),
                                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 1u),
                            };
                            pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
                        }
                        const auto s_gt = pbm->alloc_sob();
                        DirectTpcTensor t_gt[5] = {
                            tpc_tensor_2d(k_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                            tpc_tensor_2d(v_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                            tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 1u),
                            tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 1u),
                            tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 1u),
                        };
                        pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt);
                        const auto s_qk = pbm->alloc_sob();
                        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", 2048u)),
                                 sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                                 sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk);
                        const auto s_sm = pbm->alloc_sob();
                        DirectTpcTensor t_sm[3] = {
                            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc, 1u),
                            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc, 1u),
                        };
                        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);
                        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", 2048u)),
                                 sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                                 sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{});
                    }
                    pbm.reset();
                    mp->prepare();
                    push_plan(std::move(mp));
                    if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
                }
            };

            if (is_single_slot && n_real >= 32u && (n_real % 32u == 0u)) {
                const uint32_t sl = slot_per_tok[0];
                const uint32_t p0_all = slot_pos_cur[sl];
                // 1. Batched KV commit + IK layernorm for all n_real tokens.
                {
                    auto cp = make_plan("pf_b" + std::to_string(b) + "_mqa_commit");
                    PlanBuilder pbc(*cp);
                    const auto s_cm = pbc.alloc_sob();
                    DirectTpcTensor t_cm[5] = {
                        tpc_tensor_2d(sc_.mqa_qkv, DType::BF16, mqkv_loc, n_real),
                        tpc_tensor_1d(sc_.pos0, DType::I32, 1u),
                        tpc_tensor_2d(sc_.mqa_q, DType::BF16, mq_loc, n_real),
                        tpc_tensor_2d(k_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                        tpc_tensor_2d(v_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                    };
                    const uint32_t s_cm_nv[1] = {0u};
                    pbc.tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, n_real, 1, 1, 1}, 0, 24u, SobHandle{}, s_cm);
                    DirectTpcTensor t_ik[4] = {
                        tpc_tensor_strided(sc_.idx_ikw, DType::BF16, 2, {128u, n_real, 1, 1, 1}, {1u, 132u, 0, 0, 0}),
                        tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
                        tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
                        tpc_tensor_2d(ik_slice_addr(sl, mi) + uint64_t(p0_all) * 128ull * 2ull, DType::BF16, 128u, n_real),
                    };
                    pbc.tpc(k_.layernorm, t_ik, s_idx_eps, {n_real, 1, 1, 1, 1}, 0, 24u, s_cm, SobHandle{});
                    cp->prepare();
                    push_plan(std::move(cp));
                }

                // 2. Sub-chunked batched attention (T_sub = 32): dense / sparse / single 2048-straddle fallback.
                std::unique_ptr<DirectPlan> dense_pl;
                std::unique_ptr<PlanBuilder> dense_pb;
                SobHandle s_dense_prev{};
                auto flush_dense_pl = [&]() {
                    if (dense_pl) {
                        dense_pl->prepare();
                        push_plan(std::move(dense_pl));
                        dense_pb.reset();
                        s_dense_prev = SobHandle{};
                    }
                };
                for (uint32_t off_t = 0; off_t < n_real; off_t += 32u) {
                    const uint32_t p0_sub = p0_all + off_t;
                    const uint32_t avail_last = p0_sub + 32u;
                    const uint64_t p_sub_addr = sc_.pos0 + uint64_t(off_t) * 256ull;

                    if (avail_last <= cfg_.index_topk) {
                        if (!dense_pl) {
                            dense_pl = make_plan("pf_b" + std::to_string(b) + "_mqa_dense32");
                            dense_pb = std::make_unique<PlanBuilder>(*dense_pl);
                        }
                        const uint32_t Sb = mqa_kv_bucket(avail_last);
                        const auto s_qk = dense_pb->alloc_sob();
                        dense_pb->mme(require_mme(m5_mme_mqa_pf_attn(tp_world_, "qk", Sb)),
                                      sc_.mqa_q + uint64_t(off_t) * uint64_t(mq_loc) * 2ull,
                                      k_slice_addr(sl, mi),
                                      sc_.mqa_scores_f32, s_dense_prev, s_qk);
                        const auto s_sm = dense_pb->alloc_sob();
                        DirectTpcTensor t_sm[3] = {
                            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 32u),
                            tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 32u),
                        };
                        dense_pb->tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 32u, 1, 1, 1}, 1u, 24u, s_qk, s_sm);
                        const bool is_last_sub = (off_t + 32u == n_real);
                        const SobHandle s_pv = is_last_sub ? SobHandle{} : dense_pb->alloc_sob();
                        dense_pb->mme(require_mme(m5_mme_mqa_pf_attn(tp_world_, "pv", Sb)),
                                      sc_.mqa_probs_bf16,
                                      v_slice_addr(sl, mi),
                                      sc_.mqa_o + uint64_t(off_t) * uint64_t(mq_loc) * 2ull,
                                      s_sm, s_pv);
                        s_dense_prev = s_pv;
                    } else if (p0_sub >= cfg_.index_topk) {
                        flush_dense_pl();
                        auto sp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32");
                        sp->set_tpc_merge(true);
                        sp->set_tpc_lean(true);
                        sp->set_mme_merge(true);
                        auto pbs = std::make_unique<PlanBuilder>(*sp);

                        const auto s_qin = pbs->alloc_sob();
                        DirectTpcTensor t_qin[4] = {
                            tpc_tensor_2d(sc_.x_attn + uint64_t(off_t) * H * 2ull, DType::BF16, H, 32u),
                            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
                            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
                            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 32u),
                        };
                        pbs->tpc(k_.layernorm, t_qin, s_idx_eps, {32u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_qin);
                        const auto s_iq = pbs->alloc_sob();
                        pbs->mme(require_mme("m5_t32_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq);

                        const auto pp32 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32, 16384u);
                        const std::vector<uint32_t> chunks = m5_idx_chunks_capped(avail_last, pp32.max_pf32_chunk);
                        std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
                        uint32_t S_total = 0;
                        for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = S_total; S_total += chunks[ci]; }

                        const uint32_t kMaxPf32PpChunks = pp32.enabled ? 32u : 15u;
                        SobHandle s_cur = s_iq;
                        for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxPf32PpChunks) {
                            const uint32_t m = uint32_t(std::min<size_t>(kMaxPf32PpChunks, chunks.size() - c_begin));
                            const bool is_first = (c_begin == 0u);
                            const bool is_last = (c_begin + m == chunks.size());
                            const SobHandle s_init = is_first ? s_cur : SobHandle{};
                            if (!is_first) {
                                pbs.reset();
                                sp->prepare();
                                push_plan(std::move(sp));
                                if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
                                sp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32_sc");
                                sp->set_tpc_merge(true);
                                sp->set_tpc_lean(true);
                                sp->set_mme_merge(true);
                                pbs = std::make_unique<PlanBuilder>(*sp);
                            }
                            if (pp32.enabled && m >= 2u) {
                                const SobHandle sob_m[2] = {pbs->alloc_sob(), pbs->alloc_sob()};
                                const SobHandle sob_r[2] = {
                                    (m > 2u) ? pbs->alloc_sob() : SobHandle{},
                                    (m > 3u) ? pbs->alloc_sob() : SobHandle{},
                                };
                                const SobHandle s_done = is_last ? pbs->alloc_sob() : SobHandle{};
                                auto emit_m = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    pbs->mme(require_mme("m5_pf32_idx_sc_" + std::to_string(csz)),
                                             sc_.idx_iq, ik_slice_addr(sl, mi) + uint64_t(ok) * 128ull * 2ull,
                                             pp32.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], {}, 0u, fb);
                                };
                                auto emit_t = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(pp32.buf[bi], DType::F32, csz, cfg_.index_heads, 32u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(off_t) * 132ull * 2ull, DType::BF16, 132u, 32u),
                                        tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                                           {csz, 32u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                                           {csz / 128u, 32u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                                    };
                                    pbs->tpc(k_.idx_score, t_is, s_idx_p, {(csz / 256u) * 32u, 1, 1, 1, 1}, 0, 24u,
                                             sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, {}, {}, fb);
                                };
                                emit_m(0u);
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    if (w_i + 1u < m) emit_m(w_i + 1u);
                                    emit_t(w_i);
                                }
                                s_cur = s_done;
                            } else {
                                SobHandle sc_l = s_init;
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint64_t raw_buf = pp32.enabled ? pp32.buf[0] : sc_.idx_raw_f32;
                                    const auto s_raw = pbs->alloc_sob();
                                    pbs->mme(require_mme("m5_pf32_idx_sc_" + std::to_string(csz)),
                                             sc_.idx_iq, ik_slice_addr(sl, mi) + uint64_t(ok) * 128ull * 2ull,
                                             raw_buf, sc_l, s_raw);
                                    const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbs->alloc_sob() : SobHandle{};
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 32u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(off_t) * 132ull * 2ull, DType::BF16, 132u, 32u),
                                        tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                                           {csz, 32u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                                           {csz / 128u, 32u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                                    };
                                    pbs->tpc(k_.idx_score, t_is, s_idx_p, {(csz / 256u) * 32u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc);
                                    sc_l = s_sc;
                                }
                                s_cur = sc_l;
                            }
                        }
                        {
                            DirectTpcTensor t_sqz[2] = {
                                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 32u),
                                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 32u),
                            };
                            pbs->tpc(k_.idx_topk2048_pf_sqz, t_sqz, {}, {32u, 1, 1, 1, 1}, 0, 24u, s_cur, SobHandle{});
                        }
                        pbs.reset();
                        sp->prepare();
                        push_plan(std::move(sp));
                        if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();

                        // 2 plans x 2 micro-groups of 8 tokens (32 MME stages = 64 mons << 96 limit)
                        const uint64_t bank_stride = 256ull * 2048ull * 8ull * 2ull;
                        for (uint32_t g_pair = 0; g_pair < 2u; ++g_pair) {
                            auto gp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32_g");
                            gp->set_tpc_lean(true);
                            PlanBuilder pbg(*gp);
                            SobHandle s_sm0{};
                            for (uint32_t gi = 0; gi < 2u; ++gi) {
                                const uint32_t g = g_pair * 2u + gi;
                                const uint32_t tg = g * 8u;
                                const uint64_t k_bank = sc_.mqa_k_sel + uint64_t(gi) * bank_stride;
                                const uint64_t v_bank = sc_.mqa_v_sel + uint64_t(gi) * bank_stride;
                                const auto s_gt = pbg.alloc_sob();
                                DirectTpcTensor t_gt[5] = {
                                    tpc_tensor_2d(k_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                                    tpc_tensor_2d(v_slice_addr(sl, mi), DType::BF16, D, kv_cap_),
                                    tpc_tensor_2d(sc_.idx_sel_i32 + uint64_t(tg) * 2048ull * 4ull, DType::I32, 2048u, 8u),
                                    tpc_tensor_3d(k_bank, DType::BF16, D, 2048u, 8u),
                                    tpc_tensor_3d(v_bank, DType::BF16, D, 2048u, 8u),
                                };
                                // gi==0: gather(0) starts immediately. gi==1: gather(1) waits softmax(0) so it
                                // overlaps PV(0) (bank 1 is disjoint from bank 0).
                                pbg.tpc(k_.mqa_gather_kv, t_gt, {}, {128u * 8u, 1, 1, 1, 1}, 0, 24u,
                                        gi == 0u ? SobHandle{} : s_sm0, s_gt);
                                // Wave V2.1b: one 3D batched QK (B=8 tokens) replaces the 8 per-token MMEs.
                                const auto s_qk = pbg.alloc_sob();
                                pbg.mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 8u, "qk", 2048u)),
                                        sc_.mqa_q + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull,
                                        k_bank, sc_.mqa_scores_f32, s_gt, s_qk, {}, 0u,
                                        (gi == 1u) ? 2 : -1);
                                const auto s_sm = pbg.alloc_sob();
                                DirectTpcTensor t_sm[3] = {
                                    tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc * 8u, 1u),
                                    tpc_tensor_1d(p_sub_addr + uint64_t(tg) * 256ull, DType::I32, 1u),
                                    tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc * 8u, 1u),
                                };
                                pbg.tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc * 8u, 1, 1, 1, 1}, 0, 24u, s_qk, s_sm);
                                if (gi == 0u) s_sm0 = s_sm;
                                // Wave V2.1b: one 3D batched PV (B=8 tokens) replaces the 8 per-token MMEs.
                                pbg.mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 8u, "pv", 2048u)),
                                        sc_.mqa_probs_bf16, v_bank,
                                        sc_.mqa_o + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull,
                                        s_sm, SobHandle{});
                            }
                            gp->prepare();
                            push_plan(std::move(gp));
                            if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
                        }
                    } else {
                        // Rare single sub-chunk straddling pos 2047->2048: exact per-token fallback (KV already committed).
                        flush_dense_pl();
                        emit_mqa_tok_range(off_t, off_t + 32u, /*do_commit=*/false);
                    }
                }
                flush_dense_pl();
            } else {
                emit_mqa_tok_range(0u, n_real, /*do_commit=*/true);
            }
            (void)num_mqa;

            // MQA output projection (+ AR if TP>1) + Wide Write (s_in -> s_mid)
            pl = make_plan("pf_b" + std::to_string(b) + "_mqa_wo");
            PlanBuilder pb_o(*pl);
            if (is_tp) {
                pb_o.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")), sc_.mqa_o, w.mqa_wo, sc_.upd_a, SobHandle{}, SobHandle{});
                pl->prepare();
                push_plan(std::move(pl));
                split_ar(sc_.upd_a, sc_.ar_recv, size_t(T) * H);

                auto pl_w = make_plan("pf_b" + std::to_string(b) + "_mix_post_ar");
                PlanBuilder pb_w(*pl_w);
                SobHandle s_ww_in{};
                if (chunk_use_ag) {
                    s_ww_in = pb_w.alloc_sob();
                    DirectTpcTensor ta[2] = {
                        tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    };
                    pb_w.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_ww_in);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_w.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_ww_in, SobHandle{});
                pl_w->prepare();
                push_plan(std::move(pl_w));
            } else {
                const auto s_wo = pb_o.alloc_sob();
                pb_o.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")), sc_.mqa_o, w.mqa_wo, sc_.upd_a, SobHandle{}, s_wo);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_o.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
                pl->prepare();
                push_plan(std::move(pl));
            }
        }

        // 2. FFN sublayer (None / Dense / Shortcut MXFP4 MoE)
        if (cfg_.ffn_types[b] == M5FfnKind::None) {
            cur_streams = s_mid;
            alt_streams = s_in;
        } else if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            auto pf = make_plan("pf_b" + std::to_string(b) + "_dense");
            PlanBuilder pbf(*pf);
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf);
            }
            const auto s_a1 = pbf.alloc_sob();
            const auto s_w1 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w1_f8")), sc_.x_ffn_f8, w.ffn_w1, sc_.dense_h1, s_rf, s_w1);
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.dense_h1, DType::BF16, di_loc, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                tpc_tensor_1d(w.ffn_w1_sc, DType::BF16, di_loc),
                tpc_tensor_2d(sc_.dense_a1, DType::BF16, di_loc, T),
            };
            pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {di_loc / 128u, T, 1, 1, 1},
                    (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(di_loc / 128u, 24u), s_w1, s_a1);
            if (is_tp) {
                pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w2")), sc_.dense_a1, w.ffn_w2, sc_.upd_a, s_a1, SobHandle{});
                pf->prepare();
                push_plan(std::move(pf));
                split_ar(sc_.upd_a, sc_.ar_recv, size_t(T) * H);

                auto pf_w = make_plan("pf_b" + std::to_string(b) + "_dense_post_ar");
                PlanBuilder pbf_w(*pf_w);
                SobHandle s_ww_in{};
                if (chunk_use_ag) {
                    s_ww_in = pbf_w.alloc_sob();
                    DirectTpcTensor ta[2] = {
                        tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    };
                    pbf_w.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_ww_in);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf_w.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_ww_in, SobHandle{});
                pf_w->prepare();
                push_plan(std::move(pf_w));
            } else {
                const auto s_w2 = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w2")), sc_.dense_a1, w.ffn_w2, sc_.upd_a, s_a1, s_w2);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_w2, SobHandle{});
                pf->prepare();
                push_plan(std::move(pf));
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        } else {
            // Shortcut MXFP4 MoE + Shared Expert (note: sc_.x_sc was written before mixer!)
            auto pf = make_plan("pf_b" + std::to_string(b) + "_moe");
            PlanBuilder pbf(*pf);
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf);
            }
            const auto s_gt = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "moe_gate")), sc_.x_sc, w.moe_gate_bf16, sc_.rlogits_f32, s_rf, s_gt);
            const auto s_dn = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "moe_down")), sc_.x_sc, w.moe_down, sc_.moe_lat, s_gt, s_dn);
            const auto s_rt = pbf.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.rlogits_f32, DType::F32, cfg_.experts, T),
                    tpc_tensor_1d(w.moe_bias, DType::F32, cfg_.experts),
                    tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                };
                pbf.tpc(k_.route512, t, s_routed, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_dn, s_rt);
            }
            const uint32_t ks_moe = (T == 1u) ? 1u : ((T >= 8u) ? 1u : ((tp_world_ == 1) ? 2u : 1u));
            const auto s_md = pbf.alloc_sob();
            if (T == 1u) {
                const auto s_mu = pbf.alloc_sob();
                {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_2d(sc_.moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    };
                    const uint32_t g_up = (mi_loc / 256u) * J * T;
                    pbf.tpc(k_.moe_up_mxfp4, t, s_clamp, {g_up, 1, 1, 1, 1}, 0, std::min(g_up, 24u), s_rt, s_mu);
                }
                {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J, T),
                    };
                    const uint32_t g_dn = (cfg_.moe_latent / 256u) * J * T;
                    pbf.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), s_mu, s_md);
                }
            } else {
                const uint32_t s_e512[1] = {cfg_.experts};
                const auto s_pl = pbf.alloc_sob();
                {
                    DirectTpcTensor t_pl[3] = {
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                        tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                    };
                    pbf.tpc(k_.moe_plan, t_pl, s_e512, {1u, 1, 1, 1, 1}, 0, 1u, s_rt, s_pl);
                }
                const auto s_mu = pbf.alloc_sob();
                {
                    DirectTpcTensor t_vu[6] = {
                        tpc_tensor_2d(sc_.moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                        tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                    };
                    pbf.tpc(k_.moe_vup_mxfp4, t_vu, s_clamp, {24u, 1, 1, 1, 1}, 0, 24u, s_pl, s_mu);
                }
                {
                    DirectTpcTensor t_vd[6] = {
                        tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.moe_grp_i32, DType::I32, 1024u, 4u),
                        tpc_tensor_1d(sc_.moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks_moe, T),
                    };
                    pbf.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_mu, s_md);
                }
            }
            if (is_tp) {
                // Fused 1-AR TP-MoE: run shared expert -> pack [comb_partial(768), sh_partial(3072)] -> ONE AR!
                const auto s_sha = pbf.alloc_sob();
                const auto s_sh1 = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w1_f8")), sc_.x_ffn_f8, w.sh_w1, sc_.sh_h1, s_md, s_sh1);
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                    tpc_tensor_1d(w.sh_w1_sc, DType::BF16, si_loc),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, si_loc, T),
                };
                pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha);
                const auto s_sh2 = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w2")), sc_.sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_sh2);
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks_moe, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.ar_send, DType::BF16, ar_moe_dim, T),
                    };
                    pbf.tpc(k_.moe_pack_ar, t, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, SobHandle{});
                }
                pf->prepare();
                push_plan(std::move(pf));
                split_ar(sc_.ar_send, sc_.ar_recv, size_t(T) * ar_moe_dim);

                auto pf_p = make_plan("pf_b" + std::to_string(b) + "_moe_post_ar");
                PlanBuilder pbf_p(*pf_p);
                SobHandle s_un_in{};
                if (chunk_use_ag) {
                    s_un_in = pbf_p.alloc_sob();
                    DirectTpcTensor ta[2] = {
                        tpc_tensor_3d(sc_.ag_buf, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                    };
                    pbf_p.tpc(k_.tp_ag_reduce, ta, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, std::min(ar_moe_dim / 128u, 24u), SobHandle{}, s_un_in);
                }
                const auto s_un = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_un_in, s_un);
                }
                const auto s_up = pbf_p.alloc_sob();
                pbf_p.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.moe_comb, w.moe_up, sc_.upd_a, s_un, s_up);
                const auto s_add = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf_p.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf_p->prepare();
                push_plan(std::move(pf_p));
            } else {
                const auto s_cb = pbf.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J * ks_moe, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                    };
                    pbf.tpc(k_.moe_combine_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_md, s_cb);
                }
                const auto s_up = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.moe_comb, w.moe_up, sc_.upd_a, s_cb, s_up);

                // Shared expert
                const auto s_sha = pbf.alloc_sob();
                const auto s_sh1 = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_name(T, "sh_w1_f8")), sc_.x_ffn_f8, w.sh_w1, sc_.sh_h1, s_up, s_sh1);
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, cfg_.shared_inter, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                    tpc_tensor_1d(w.sh_w1_sc, DType::BF16, cfg_.shared_inter),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, cfg_.shared_inter, T),
                };
                pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {cfg_.shared_inter / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(cfg_.shared_inter / 128u, 24u), s_sh1, s_sha);
                const auto s_sh2 = pbf.alloc_sob();
                pbf.mme(require_mme(m5_mme_name(T, "sh_w2")), sc_.sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_sh2);

                const auto s_add = pbf.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf->prepare();
                push_plan(std::move(pf));
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        }

        (void)s_mix_done;
        (void)s_rsc;
        flush_and_dump_if_needed(b);
        if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
    }

    // 3. Final Wide Readout + LM Head + Optional Argmax
    if (want_logits || want_argmax || want_all_argmax || want_h_final || dump) {
        auto ph = make_plan("pf_lmhead");
        PlanBuilder pbh(*ph);
        const bool need_head = (want_logits || want_argmax || want_all_argmax || dump);
        const SobHandle s_hn = need_head ? pbh.alloc_sob() : SobHandle{};
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(cur_streams, DType::BF16, S3, T),
                tpc_tensor_1d(readout_logit_, DType::F32, 3),
                tpc_tensor_1d(final_norm_w_, DType::BF16, H),
                tpc_tensor_2d(sc_.h_final, DType::BF16, H, T),
            };
            pbh.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_hn);
        }
        const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;
        if (!need_head) {
            // Only h_final was requested (e.g. non-final prefill chunk for MTP KV sync).
        } else if (want_all_argmax && is_tp) {
            const auto s_l0 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_lmhead(tp_world_, T)), sc_.h_final, lm_head_w_, sc_.logits_lo, s_hn, s_l0);
            SobHandle s_prev = s_l0;
            for (uint32_t row = 0; row < n_real; ++row) {
                const auto s_a0 = pbh.alloc_sob();
                const SobHandle s_a1 = (row + 1u == n_real) ? SobHandle{} : pbh.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_1d(sc_.logits_lo + uint64_t(row) * uint64_t(V_loc) * 4ull, DType::F32, V_loc),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out + uint64_t(row) * 8ull, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_prev, s_a0);
                pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, s_a1);
                s_prev = s_a1;
            }
        } else if (want_all_argmax && !is_tp) {
            const auto s_l0 = pbh.alloc_sob();
            const auto s_l1 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_name(T, "lmhead_h")), sc_.h_final, lm_head_w_, sc_.logits_lo, s_hn, s_l0);
            pbh.mme(require_mme(m5_mme_name(T, "lmhead_h")), sc_.h_final, lm_hi, sc_.logits_hi, s_l0, s_l1);
            SobHandle s_prev = s_l1;
            for (uint32_t row = 0; row < n_real; ++row) {
                const auto s_lo0 = pbh.alloc_sob();
                const auto s_lo1 = pbh.alloc_sob();
                DirectTpcTensor t_lo[4] = {
                    tpc_tensor_1d(sc_.logits_lo + uint64_t(row) * uint64_t(VH) * 4ull, DType::F32, VH),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out + uint64_t(row) * 16ull, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t_lo, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_prev, s_lo0);
                pbh.tpc(k_.argmax_f32, t_lo, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_lo0, s_lo1);

                const auto s_hi0 = pbh.alloc_sob();
                const SobHandle s_hi1 = (row + 1u == n_real) ? SobHandle{} : pbh.alloc_sob();
                DirectTpcTensor t_hi[4] = {
                    tpc_tensor_1d(sc_.logits_hi + uint64_t(row) * uint64_t(VH) * 4ull, DType::F32, VH),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out + uint64_t(row) * 16ull + 8ull, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t_hi, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_lo1, s_hi0);
                pbh.tpc(k_.argmax_f32, t_hi, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_hi0, s_hi1);
                s_prev = s_hi1;
            }
        } else if (is_single_slot) {
            const uint64_t h_last = sc_.h_final + uint64_t(n_real - 1u) * H * 2ull;
            if (is_tp) {
                const auto s_l0 = pbh.alloc_sob();
                pbh.mme(require_mme(m5_mme_lmhead(tp_world_, 1u)), h_last, lm_head_w_, sc_.logits_lo, s_hn, s_l0);
                const auto s_a0 = pbh.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_1d(sc_.logits_lo, DType::F32, V_loc),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l0, s_a0);
                pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
            } else {
                const auto s_l0 = pbh.alloc_sob();
                const SobHandle s_l1 = want_argmax ? pbh.alloc_sob() : SobHandle{};
                pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_head_w_, sc_.logits_full, s_hn, s_l0);
                pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_hi, sc_.logits_full + uint64_t(VH) * 4ull, s_l0, s_l1);
                if (want_argmax) {
                    const auto s_a0 = pbh.alloc_sob();
                    DirectTpcTensor t[4] = {
                        tpc_tensor_1d(sc_.logits_full, DType::F32, V),
                        tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                        tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                        tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
                    };
                    pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l1, s_a0);
                    pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
                }
            }
        } else if (is_tp) {
            const auto s_l0 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_lmhead(tp_world_, T)), sc_.h_final, lm_head_w_, sc_.logits_lo, s_hn, s_l0);
            SobHandle s_prev = s_l0;
            for (uint32_t row = 0; row < T; ++row) {
                const auto s_a0 = pbh.alloc_sob();
                const SobHandle s_a1 = (row + 1u == T) ? SobHandle{} : pbh.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_1d(sc_.logits_lo + uint64_t(row) * uint64_t(V_loc) * 4ull, DType::F32, V_loc),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out + uint64_t(row) * 8ull, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_prev, s_a0);
                pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, s_a1);
                s_prev = s_a1;
            }
        } else {
            const auto s_l0 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_name(T, "lmhead_h")), sc_.h_final, lm_head_w_, sc_.logits_lo, s_hn, s_l0);
            pbh.mme(require_mme(m5_mme_name(T, "lmhead_h")), sc_.h_final, lm_hi, sc_.logits_hi, s_l0, SobHandle{});
        }
        ph->prepare();
        push_plan(std::move(ph));
    }

    // Execute all queued plans (hardware-chained Direct or TP Tier-2 HCL segments)!
    flush_tp_now();
    if (cap_pf_ticks) {
        const auto pf_t1 = std::chrono::steady_clock::now();
        last_pf_tick_chunk_ms_ = std::chrono::duration<double, std::milli>(pf_t1 - pf_t0).count();
        if (!last_pf_tick_events_.empty()) {
            uint32_t base_t = last_pf_tick_events_[0].t_start_min;
            for (const auto& e : last_pf_tick_events_) {
                if (static_cast<int32_t>(e.t_start_min - base_t) < 0) base_t = e.t_start_min;
            }
            std::sort(last_pf_tick_events_.begin(), last_pf_tick_events_.end(),
                      [base_t](const DirectTickEvent& a, const DirectTickEvent& b) {
                          const int32_t da = static_cast<int32_t>(a.t_start_min - base_t);
                          const int32_t db = static_cast<int32_t>(b.t_start_min - base_t);
                          if (da != db) return da < db;
                          return a.slot_index < b.slot_index;
                      });
        }
    }

    // Advance 5-bank GDP ring index & slot positions (unless deferred by MTP-3 verify for O(1) rollback).
    if (!defer_slot_advance) {
        if (is_single_slot) {
            const uint32_t sl = slot_per_tok[0];
            const int b_in = slots_[sl].state_bank;
            int b_out = (b_in + int(n_real)) % M5SlotState::kStateBanks;
            if (T > 1u && n_real == T && b_out == b_in) {
                b_out = (b_in + 1) % M5SlotState::kStateBanks;
            }
            slots_[sl].state_bank = b_out;
            slots_[sl].pos += n_real;
        } else {
            for (uint32_t t = 0; t < n_real; ++t) {
                const uint32_t sl = slot_per_tok[t];
                slots_[sl].state_bank = (slots_[sl].state_bank + 1) % M5SlotState::kStateBanks;
                slots_[sl].pos += 1u;
            }
        }
    }

    // Download requested outputs.
    if (is_tp && (dump || out_logits)) {
        if (is_single_slot || n_real == 1u) {
            comm_->all_gather(sc_.logits_lo, sc_.logits_full, V_loc, hcclFloat32);
            comm_->synchronize();
        } else {
            comm_->all_gather(sc_.logits_lo, sc_.logits_gather, size_t(n_real) * V_loc, hcclFloat32);
            comm_->synchronize();
        }
    }
    if (dump) {
        dump->h_final.resize(H);
        std::vector<uint16_t> hf(H);
        rt_->download_sync(sc_.h_final + uint64_t(n_real - 1u) * H * 2ull, hf.data(), H * 2u);
        for (uint32_t i = 0; i < H; ++i) dump->h_final[i] = bf16_to_f32(hf[i]);
        dump->last_logits.resize(V);
        rt_->download_sync(sc_.logits_full, dump->last_logits.data(), size_t(V) * 4u);
    }
    if (out_logits) {
        if (is_single_slot) {
            out_logits->resize(V);
            rt_->download_sync(sc_.logits_full, out_logits->data(), size_t(V) * 4u);
        } else if (is_tp) {
            std::vector<float> gat(size_t(tp_world_) * size_t(n_real) * V_loc);
            rt_->download_sync(sc_.logits_gather, gat.data(), gat.size() * 4u);
            out_logits->resize(size_t(n_real) * V);
            for (int r = 0; r < tp_world_; ++r) {
                for (uint32_t b = 0; b < n_real; ++b) {
                    const float* src = gat.data() + (size_t(r) * n_real + b) * V_loc;
                    std::memcpy(out_logits->data() + size_t(b) * V + size_t(r) * V_loc, src, size_t(V_loc) * 4u);
                }
            }
        } else {
            out_logits->resize(size_t(n_real) * V);
            std::vector<float> lo(size_t(n_real) * VH), hi(size_t(n_real) * VH);
            rt_->download_sync(sc_.logits_lo, lo.data(), size_t(n_real) * VH * 4u);
            rt_->download_sync(sc_.logits_hi, hi.data(), size_t(n_real) * VH * 4u);
            for (uint32_t b = 0; b < n_real; ++b) {
                std::memcpy(out_logits->data() + size_t(b) * V, lo.data() + size_t(b) * VH, size_t(VH) * 4u);
                std::memcpy(out_logits->data() + size_t(b) * V + VH, hi.data() + size_t(b) * VH, size_t(VH) * 4u);
            }
        }
    }
    if (want_all_argmax && out_all_argmax) {
        if (is_tp) {
            merge_distributed_argmax(n_real, *out_all_argmax);
        } else {
            std::array<uint32_t, kMaxVerifyTokens * 4> res{};
            rt_->download_sync(sc_.arg_out, res.data(), size_t(n_real) * 16u);
            out_all_argmax->resize(n_real);
            for (uint32_t row = 0; row < n_real; ++row) {
                float v_lo = 0.0f, v_hi = 0.0f;
                const uint32_t i_lo = res[row * 4u + 0u];
                std::memcpy(&v_lo, &res[row * 4u + 1u], 4u);
                const uint32_t i_hi = res[row * 4u + 2u];
                std::memcpy(&v_hi, &res[row * 4u + 3u], 4u);
                (*out_all_argmax)[row] = (v_hi > v_lo) ? int32_t(VH + i_hi) : int32_t(i_lo);
            }
        }
    } else if (want_argmax && out_argmax && is_single_slot) {
        if (is_tp) {
            std::vector<int32_t> nx;
            merge_distributed_argmax(1u, nx);
            *out_argmax = nx[0];
        } else {
            rt_->download_sync(sc_.arg_out, out_argmax, 4u);
        }
    }
}


M5CachedPrefillChain& Mistral5Engine::ensure_prefill_chain(uint32_t T) {
    size_t idx = 0u;
    if (T == 128u) idx = 0u;
    else if (T == 512u) idx = 1u;
    else if (T == 2048u) idx = 2u;
    else if (T == 4096u) idx = 3u;
    else throw std::invalid_argument("mistral5: unsupported cached prefill T=" + std::to_string(T));
    ScopedM5PlanPin pin(this, grp_bit_idx(kGrpPrefill0 + uint32_t(idx)));
    if (!prefill_chains_[idx]) {
        prefill_chains_[idx] = build_prefill_chain(T);
    }
    return *prefill_chains_[idx];
}

std::unique_ptr<M5CachedPrefillChain> Mistral5Engine::build_prefill_chain(uint32_t T) {
    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2u;
    const uint32_t V_loc = vocab_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t gout_loc = gdp_out_dim_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t di_loc = dense_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};
    const uint32_t s_arg0[1] = {0u};
    const uint32_t s_arg1[1] = {1u};
    const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;

    // Pick valid representative block weights of each kind for prepare() 128B alignment checks.
    constexpr uint32_t kUnset = ~0u;
    uint32_t b_gdp = kUnset, b_mqa = kUnset, b_dense = kUnset, b_moe = kUnset;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (b_gdp == kUnset && cfg_.mixer_types[b] == M5MixerKind::GDP) b_gdp = b;
        if (b_mqa == kUnset && cfg_.mixer_types[b] == M5MixerKind::SparseMQA) b_mqa = b;
        if (b_dense == kUnset && cfg_.ffn_types[b] == M5FfnKind::Dense) b_dense = b;
        if (b_moe == kUnset && cfg_.ffn_types[b] == M5FfnKind::MoE) b_moe = b;
    }
    if (b_gdp == kUnset) b_gdp = 0u;
    if (b_mqa == kUnset) b_mqa = 0u;
    if (b_dense == kUnset) b_dense = 0u;
    if (b_moe == kUnset) b_moe = 0u;
    const auto& wg = bw_[b_gdp];
    const auto& wmqa = bw_[b_mqa];
    const auto& wd = bw_[b_dense];
    const auto& wm = bw_[b_moe];
    const uint64_t c_dummy0 = conv_slice_addr(dummy_slot_, 0, 0);
    const uint64_t k_dummy0 = k_slice_addr(dummy_slot_, 0);
    const uint64_t v_dummy0 = v_slice_addr(dummy_slot_, 0);
    const uint64_t ik_dummy0 = ik_slice_addr(dummy_slot_, 0);

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_merge(true);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };

    auto pc = std::make_unique<M5CachedPrefillChain>();
    pc->T = T;

    // 1. Embed -> streams_a
    {
        auto pl = make_plan("pf_embed");
        PlanBuilder pb(*pl);
        DirectTpcTensor t[3] = {
            tpc_tensor_2d(embed_w_, DType::BF16, H, V),
            tpc_tensor_1d(sc_.tok_ids, DType::I32, T),
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
        };
        pb.tpc(k_.embed_wide, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        pl->prepare();
        pc->embed = std::move(pl);
    }

    // 2. Layer-shared GDP pre plans [is_moe][ping]
    for (int is_moe = 0; is_moe < 2; ++is_moe) {
        for (int ping = 0; ping < 2; ++ping) {
            auto& g = pc->gdp_pre[is_moe][ping];
            auto pl = make_plan(is_moe ? "pf_gdp_pre_m" : "pf_gdp_pre");
            PlanBuilder pb(*pl);
            g.h_s_in = pb.alloc_addr_patch();
            g.h_attn_rl = pb.alloc_addr_patch();
            g.h_attn_norm = pb.alloc_addr_patch();
            g.h_wqkvg = pb.alloc_addr_patch();
            g.h_wdb = pb.alloc_addr_patch();
            g.h_wqkvg_sc = pb.alloc_addr_patch();
            g.h_conv_in = pb.alloc_addr_patch();
            g.h_conv_w = pb.alloc_addr_patch();
            g.h_conv_out = pb.alloc_addr_patch();
            SobHandle s_rsc{};
            SobHandle s_ra_wait{};
            if (is_moe) {
                g.h_sc_rl = pb.alloc_addr_patch();
                g.h_sc_norm = pb.alloc_addr_patch();
                s_rsc = pb.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                    tpc_tensor_1d(wm.sc_read_logit, DType::F32, 3),
                    tpc_tensor_1d(wm.sc_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
                };
                const AddrPatchHandle hs[4] = {g.h_s_in, g.h_sc_rl, g.h_sc_norm, AddrPatchHandle{}};
                pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rsc, 0xa, hs);
                // Wave M5-P2: hoist moe_gate + route512 here so sc_.rlogits_f32 (Branch-4 overlay) is
                // produced AND fully consumed before any Branch-1 overlay write below (s_ra waits s_rt).
                const auto s_gt = pb.alloc_sob();
                const auto s_rt = pb.alloc_sob();
                g.h_gate = pb.alloc_addr_patch();
                g.h_bias = pb.alloc_addr_patch();
                pb.mme(require_mme(m5_mme_name(T, "moe_gate")),
                       sc_.x_sc, wm.moe_gate_bf16, sc_.rlogits_f32, s_rsc, s_gt,
                       {AddrPatchHandle{}, g.h_gate, AddrPatchHandle{}, AddrPatchHandle{}});
                {
                    DirectTpcTensor tr[4] = {
                        tpc_tensor_2d(sc_.rlogits_f32, DType::F32, cfg_.experts, T),
                        tpc_tensor_1d(wm.moe_bias, DType::F32, cfg_.experts),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    };
                    const AddrPatchHandle bh[4] = {AddrPatchHandle{}, g.h_bias, AddrPatchHandle{}, AddrPatchHandle{}};
                    pb.tpc(k_.route512, tr, s_routed, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_gt, s_rt, 0xa, bh);
                }
                s_ra_wait = s_rt;
            }
            const auto s_ra = pb.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                    tpc_tensor_1d(wg.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(wg.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_attn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                };
                const AddrPatchHandle hr[6] = {g.h_s_in, g.h_attn_rl, g.h_attn_norm,
                                               AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
                pb.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_ra_wait, s_ra, 0xa, hr);
            }
            const auto s_qkvg = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_qkvg_f8")),
                   sc_.x_attn_f8, wg.gdp_wqkvg, sc_.qkvg, s_ra, s_qkvg,
                   {AddrPatchHandle{}, g.h_wqkvg, AddrPatchHandle{}, AddrPatchHandle{}});
            pb.mme(require_mme(m5_mme_name(T, "gdp_db")),
                   sc_.x_attn, wg.gdp_wdb_pad, sc_.db, s_qkvg, SobHandle{},
                   {AddrPatchHandle{}, g.h_wdb, AddrPatchHandle{}, AddrPatchHandle{}});
            {
                DirectTpcTensor tc[7] = {
                    tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                    tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                    tpc_tensor_1d(wg.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                    tpc_tensor_2d(c_dummy0, DType::BF16, gconv_loc, 3u),
                    tpc_tensor_2d(wg.gdp_conv, DType::BF16, gconv_loc, 4u),
                    tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                    tpc_tensor_2d(c_dummy0, DType::BF16, gconv_loc, 3u),
                };
                const AddrPatchHandle ch[7] = {AddrPatchHandle{}, AddrPatchHandle{}, g.h_wqkvg_sc,
                                               g.h_conv_in, g.h_conv_w,
                                               AddrPatchHandle{}, g.h_conv_out};
                const uint32_t conv_tiles = (T >= 512u) ? ((tp_world_ == 4) ? 8u : ((tp_world_ == 2) ? 4u : 2u)) : 1u;
                const uint32_t s_cv_p[2] = {T, conv_tiles};
                g.h_conv_n_valid = pb.alloc_srf_patch();
                const SrfPatchHandle cv_sh[2] = {g.h_conv_n_valid, SrfPatchHandle{}};
                pb.tpc(k_.gdp_conv_silu_f8s, tc, s_cv_p, {(gconv_loc / 128u) * conv_tiles, 1, 1, 1, 1},
                       0, 24u, s_qkvg, SobHandle{}, 0xa, ch, cv_sh);
            }
            pl->prepare();
            g.plan = std::move(pl);
        }
    }

    // 2b. Layer-shared GDP exact F32 wave-pipelined seq1 plans [ping] (TP1 & partial chunks)
    for (int ping = 0; ping < 2; ++ping) {
        auto& gs = pc->gdp_seq1[ping];
        auto pl = make_plan("pf_gdp_seq1");
        PlanBuilder pb(*pl);
        gs.h_ssm_in = pb.alloc_addr_patch();
        gs.h_qkv_c = pb.alloc_addr_patch();
        gs.h_db = pb.alloc_addr_patch();
        gs.h_a_log = pb.alloc_addr_patch();
        gs.h_dt_bias = pb.alloc_addr_patch();
        gs.h_ssm_out = pb.alloc_addr_patch();
        gs.h_y_out = pb.alloc_addr_patch();
        gs.h_n_rows = pb.alloc_srf_patch();
        const uint64_t ssm_dummy0 = ssm_slice_addr(dummy_slot_, 0, 0);
        DirectTpcTensor tr[7] = {
            tpc_tensor_3d(ssm_dummy0, DType::F32, 128u, 64u, gh_loc),
            tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
            tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
            tpc_tensor_1d(wg.gdp_a_log, DType::F32, gh_loc),
            tpc_tensor_1d(wg.gdp_dt_bias, DType::F32, gh_loc),
            tpc_tensor_3d(ssm_dummy0, DType::F32, 128u, 64u, gh_loc),
            tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
        };
        const AddrPatchHandle rh[7] = {gs.h_ssm_in, gs.h_qkv_c, gs.h_db, gs.h_a_log,
                                       gs.h_dt_bias, gs.h_ssm_out, gs.h_y_out};
        const uint32_t s_nr[1] = {T};
        const SrfPatchHandle rsh[1] = {gs.h_n_rows};
        pb.tpc(k_.pf_gdp_seq1, tr, s_nr, {gh_loc, 1u, 1u, 1u, 1u}, 0u, std::min(gh_loc, 24u),
               SobHandle{}, SobHandle{}, 0xa, rh, rsh);
        pl->prepare();
        gs.plan = std::move(pl);
    }

    // 3. Layer-shared GDP post plans [ping]
    for (int ping = 0; ping < 2; ++ping) {
        auto& g = pc->gdp_post[ping];
        auto pl = make_plan("pf_gdp_post");
        PlanBuilder pb(*pl);
        g.h_wqkvg_sc = pb.alloc_addr_patch();
        g.h_onorm = pb.alloc_addr_patch();
        g.h_wo = pb.alloc_addr_patch();
        const auto s_on = pb.alloc_sob();
        {
            DirectTpcTensor to[6] = {
                tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                tpc_tensor_1d(wg.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                tpc_tensor_1d(wg.gdp_o_norm, DType::BF16, gout_loc),
                tpc_tensor_2d(sc_.og_gdp, DType::BF16, gout_loc, T),
            };
            const AddrPatchHandle oh[6] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                                           g.h_wqkvg_sc, g.h_onorm, AddrPatchHandle{}};
            const uint32_t on_sd = (T >= 24u) ? 1u : 0u;
            const uint32_t on_tp = (T >= 24u) ? 24u : std::min(gout_loc / 128u, 12u);
            pb.tpc(k_.gdp_onorm_f8s, to, s_eps, {gout_loc / 128u, T, 1, 1, 1}, on_sd, on_tp, SobHandle{}, s_on, 0xa, oh);
        }
        if (is_tp) {
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")),
                   sc_.og_gdp, wg.gdp_wo, sc_.upd_a, s_on, SobHandle{},
                   {AddrPatchHandle{}, g.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});
        } else {
            g.h_s_in = pb.alloc_addr_patch();
            g.h_attn_wl = pb.alloc_addr_patch();
            g.h_attn_ret = pb.alloc_addr_patch();
            g.h_s_mid = pb.alloc_addr_patch();
            const auto s_wo = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "gdp_wo")),
                   sc_.og_gdp, wg.gdp_wo, sc_.upd_a, s_on, s_wo,
                   {AddrPatchHandle{}, g.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});
            DirectTpcTensor tw[5] = {
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_1d(wg.attn_write_logit, DType::F32, 3),
                tpc_tensor_1d(wg.attn_ret_logit, DType::F32, 3),
                tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
            };
            const AddrPatchHandle wh[5] = {g.h_s_in, AddrPatchHandle{}, g.h_attn_wl, g.h_attn_ret, g.h_s_mid};
            pb.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{}, 0xa, wh);
        }
        pl->prepare();
        g.plan = std::move(pl);
    }

    // 4. Layer-shared MQA pre plans [is_moe]
    for (int is_moe = 0; is_moe < 2; ++is_moe) {
        auto& m = pc->mqa_pre[is_moe];
        auto pl = make_plan(is_moe ? "pf_mqa_pre_m" : "pf_mqa_pre");
        PlanBuilder pb(*pl);
        m.h_s_in = pb.alloc_addr_patch();
        m.h_attn_rl = pb.alloc_addr_patch();
        m.h_attn_norm = pb.alloc_addr_patch();
        m.h_wqkv = pb.alloc_addr_patch();
        m.h_idx_wkw = pb.alloc_addr_patch();
        SobHandle s_rsc{};
        SobHandle s_ra_wait{};
        if (is_moe) {
            m.h_sc_rl = pb.alloc_addr_patch();
            m.h_sc_norm = pb.alloc_addr_patch();
            s_rsc = pb.alloc_sob();
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                tpc_tensor_1d(wm.sc_read_logit, DType::F32, 3),
                tpc_tensor_1d(wm.sc_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
            };
            const AddrPatchHandle hs[4] = {m.h_s_in, m.h_sc_rl, m.h_sc_norm, AddrPatchHandle{}};
            pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rsc, 0xa, hs);
            // Wave M5-P2: hoist moe_gate + route512 here so sc_.rlogits_f32 (Branch-4 overlay) is
            // produced AND fully consumed before any Branch-2 overlay write below (s_ra waits s_rt).
            const auto s_gt = pb.alloc_sob();
            const auto s_rt = pb.alloc_sob();
            m.h_gate = pb.alloc_addr_patch();
            m.h_bias = pb.alloc_addr_patch();
            pb.mme(require_mme(m5_mme_name(T, "moe_gate")),
                   sc_.x_sc, wm.moe_gate_bf16, sc_.rlogits_f32, s_rsc, s_gt,
                   {AddrPatchHandle{}, m.h_gate, AddrPatchHandle{}, AddrPatchHandle{}});
            {
                DirectTpcTensor tr[4] = {
                    tpc_tensor_2d(sc_.rlogits_f32, DType::F32, cfg_.experts, T),
                    tpc_tensor_1d(wm.moe_bias, DType::F32, cfg_.experts),
                    tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                };
                const AddrPatchHandle bh[4] = {AddrPatchHandle{}, m.h_bias, AddrPatchHandle{}, AddrPatchHandle{}};
                pb.tpc(k_.route512, tr, s_routed, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_gt, s_rt, 0xa, bh);
            }
            s_ra_wait = s_rt;
        }
        const auto s_ra = pb.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                tpc_tensor_1d(wmqa.attn_read_logit, DType::F32, 3),
                tpc_tensor_1d(wmqa.attn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
            };
            const AddrPatchHandle hr[4] = {m.h_s_in, m.h_attn_rl, m.h_attn_norm, AddrPatchHandle{}};
            pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_ra_wait, s_ra, 0xa, hr);
        }
        const auto s_qkv = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_qkv")),
               sc_.x_attn, wmqa.mqa_wqkv, sc_.mqa_qkv, s_ra, s_qkv,
               {AddrPatchHandle{}, m.h_wqkv, AddrPatchHandle{}, AddrPatchHandle{}});
        pb.mme(require_mme(m5_mme_name(T, "idx_wkw")),
               sc_.x_attn, wmqa.idx_wkw, sc_.idx_ikw, s_qkv, SobHandle{},
               {AddrPatchHandle{}, m.h_idx_wkw, AddrPatchHandle{}, AddrPatchHandle{}});
        pl->prepare();
        m.plan = std::move(pl);
    }

    // 5. Layer-shared MQA commit plan
    {
        auto& mc = pc->mqa_commit;
        auto cp = make_plan("pf_mqa_commit");
        PlanBuilder pbc(*cp);
        mc.h_k = pbc.alloc_addr_patch();
        mc.h_v = pbc.alloc_addr_patch();
        mc.h_ik_nw = pbc.alloc_addr_patch();
        mc.h_ik_nb = pbc.alloc_addr_patch();
        mc.h_ik_dst = pbc.alloc_addr_patch();
        mc.h_n_valid = pbc.alloc_srf_patch();
        const auto s_cm = pbc.alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv, DType::BF16, mqkv_loc, T),
            tpc_tensor_1d(sc_.pos0, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q, DType::BF16, mq_loc, T),
            tpc_tensor_2d(k_dummy0, DType::BF16, cfg_.head_dim, kv_cap_),
            tpc_tensor_2d(v_dummy0, DType::BF16, cfg_.head_dim, kv_cap_),
        };
        const AddrPatchHandle cm_h[5] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                                         mc.h_k, mc.h_v};
        const uint32_t s_cm_nv[1] = {T};
        const SrfPatchHandle cm_sh[1] = {mc.h_n_valid};
        pbc.tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, s_cm, 0xa, cm_h, cm_sh);
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_strided(sc_.idx_ikw, DType::BF16, 2, {128u, T, 1, 1, 1}, {1u, 132u, 0, 0, 0}),
            tpc_tensor_1d(wmqa.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(wmqa.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_dummy0, DType::BF16, 128u, T),
        };
        const AddrPatchHandle ik_h[4] = {AddrPatchHandle{}, mc.h_ik_nw, mc.h_ik_nb, mc.h_ik_dst};
        pbc.tpc(k_.layernorm, t_ik, s_idx_eps, {T, 1, 1, 1, 1}, 0, 24u, s_cm, SobHandle{}, 0xa, ik_h);
        cp->prepare();
        mc.plan = std::move(cp);
    }

    // 5b. G6-B: Layer-shared hoisted MQA indexer Q-norm + Dual-MME OUTER_LOOP idx_wq in SRAM [16..26 MiB).
    {
        const auto iq_sram = compute_m5_idx_iq_sram(rt_->sram_base(), rt_->sram_usable());
        if (iq_sram.enabled && (T == 128u || ((T % 512u) == 0u && T <= 4096u))) {
            auto& iq_pl = pc->mqa_idx_iq;
            auto pl = make_plan("pf_mqa_idx_iq");
            pl->set_tpc_merge(true);
            pl->set_tpc_lean(true);
            pl->set_mme_merge(true);
            PlanBuilder pb(*pl);
            iq_pl.h_qn_w = pb.alloc_addr_patch();
            iq_pl.h_qn_b = pb.alloc_addr_patch();
            iq_pl.h_wq = pb.alloc_addr_patch();
            const uint32_t iq_dim = cfg_.index_heads * cfg_.index_head_dim;  // 512
            if (T == 128u) {
                const auto s_qin = pb.alloc_sob();
                DirectTpcTensor t_qin[4] = {
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, 128u),
                    tpc_tensor_1d(wmqa.idx_q_norm_w, DType::BF16, H),
                    tpc_tensor_1d(wmqa.idx_q_norm_b, DType::BF16, H),
                    tpc_tensor_2d(iq_sram.qin_pp[0], DType::BF16, H, 128u),
                };
                const AddrPatchHandle qinh[4] = {AddrPatchHandle{}, iq_pl.h_qn_w, iq_pl.h_qn_b, AddrPatchHandle{}};
                pb.tpc(k_.layernorm, t_qin, s_idx_eps, {128u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_qin, 0xa, qinh);
                pb.mme(require_mme("m5_t128_idx_wq"), iq_sram.qin_pp[0], wmqa.idx_wq, iq_sram.iq_all,
                       s_qin, SobHandle{}, {AddrPatchHandle{}, iq_pl.h_wq, AddrPatchHandle{}, AddrPatchHandle{}});
            } else {
                const uint32_t n_strips = T / 512u;
                const MmeTemplate wq_ol4 =
                    require_mme("m5_t128_idx_wq").with_outer_loop(4u, 128u * H, 0u, 128u * iq_dim, /*engine0_only=*/false);
                const std::array<AddrPatchHandle, 4> wqh = {
                    AddrPatchHandle{}, iq_pl.h_wq, AddrPatchHandle{}, AddrPatchHandle{}
                };
                if (n_strips == 1u) {
                    const auto s_qin = pb.alloc_sob();
                    DirectTpcTensor t_qin[4] = {
                        tpc_tensor_2d(sc_.x_attn, DType::BF16, H, 512u),
                        tpc_tensor_1d(wmqa.idx_q_norm_w, DType::BF16, H),
                        tpc_tensor_1d(wmqa.idx_q_norm_b, DType::BF16, H),
                        tpc_tensor_2d(iq_sram.qin_pp[0], DType::BF16, H, 512u),
                    };
                    const AddrPatchHandle qinh[4] = {AddrPatchHandle{}, iq_pl.h_qn_w, iq_pl.h_qn_b, AddrPatchHandle{}};
                    pb.tpc(k_.layernorm, t_qin, s_idx_eps, {512u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_qin, 0xa, qinh);
                    pb.mme(wq_ol4, iq_sram.qin_pp[0], wmqa.idx_wq, iq_sram.iq_all, s_qin, SobHandle{}, wqh);
                } else {
                    // 4-SOB parity-isolated (fence 3 vs 2) TPC layernorm <-> Dual-MME OUTER_LOOP(4) ping-pong over 2x3 MiB SRAM.
                    const SobHandle sob_t[2] = {pb.alloc_sob(), pb.alloc_sob()};
                    const SobHandle sob_m[2] = {
                        (n_strips > 2u) ? pb.alloc_sob() : SobHandle{},
                        (n_strips > 3u) ? pb.alloc_sob() : SobHandle{},
                    };
                    auto emit_ln = [&](uint32_t s_i) {
                        const uint32_t bi = s_i & 1u;
                        const int fb = (bi == 0u) ? 3 : 2;
                        const uint64_t off_t = uint64_t(s_i) * 512ull;
                        DirectTpcTensor t_qin[4] = {
                            tpc_tensor_2d(sc_.x_attn + off_t * H * 2ull, DType::BF16, H, 512u),
                            tpc_tensor_1d(wmqa.idx_q_norm_w, DType::BF16, H),
                            tpc_tensor_1d(wmqa.idx_q_norm_b, DType::BF16, H),
                            tpc_tensor_2d(iq_sram.qin_pp[bi], DType::BF16, H, 512u),
                        };
                        const AddrPatchHandle qinh[4] = {AddrPatchHandle{}, iq_pl.h_qn_w, iq_pl.h_qn_b, AddrPatchHandle{}};
                        pb.tpc(k_.layernorm, t_qin, s_idx_eps, {512u, 1, 1, 1, 1}, 0, 24u,
                               (s_i < 2u) ? SobHandle{} : sob_m[bi], sob_t[bi], 0xa, qinh, {}, fb);
                    };
                    auto emit_wq = [&](uint32_t s_i) {
                        const uint32_t bi = s_i & 1u;
                        const int fb = (bi == 0u) ? 3 : 2;
                        const uint64_t off_t = uint64_t(s_i) * 512ull;
                        const uint64_t c0 = iq_sram.iq_all + off_t * iq_dim * 2ull;
                        pb.mme(wq_ol4, iq_sram.qin_pp[bi], wmqa.idx_wq, c0,
                               sob_t[bi], (s_i + 2u < n_strips) ? sob_m[bi] : SobHandle{}, wqh, 0u, fb);
                    };
                    emit_ln(0u);
                    for (uint32_t s_i = 0u; s_i < n_strips; ++s_i) {
                        if (s_i + 1u < n_strips) emit_ln(s_i + 1u);
                        emit_wq(s_i);
                    }
                }
            }
            pl->prepare();
            iq_pl.plan = std::move(pl);
        }
    }

    // 6. Layer-shared MQA wo plan
    {
        auto& mo = pc->mqa_wo;
        auto pl = make_plan("pf_mqa_wo");
        PlanBuilder pb(*pl);
        mo.h_wo = pb.alloc_addr_patch();
        if (is_tp) {
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")),
                   sc_.mqa_o, wmqa.mqa_wo, sc_.upd_a, SobHandle{}, SobHandle{},
                   {AddrPatchHandle{}, mo.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});
        } else {
            mo.h_s_in = pb.alloc_addr_patch();
            mo.h_attn_wl = pb.alloc_addr_patch();
            mo.h_attn_ret = pb.alloc_addr_patch();
            mo.h_s_mid = pb.alloc_addr_patch();
            const auto s_wo = pb.alloc_sob();
            pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")),
                   sc_.mqa_o, wmqa.mqa_wo, sc_.upd_a, SobHandle{}, s_wo,
                   {AddrPatchHandle{}, mo.h_wo, AddrPatchHandle{}, AddrPatchHandle{}});
            DirectTpcTensor tw[5] = {
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_1d(wmqa.attn_write_logit, DType::F32, 3),
                tpc_tensor_1d(wmqa.attn_ret_logit, DType::F32, 3),
                tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
            };
            const AddrPatchHandle wh[5] = {mo.h_s_in, AddrPatchHandle{}, mo.h_attn_wl, mo.h_attn_ret, mo.h_s_mid};
            pb.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{}, 0xa, wh);
        }
        pl->prepare();
        mo.plan = std::move(pl);
    }

    // 7. Layer-shared wide_write post-AR plans (TP>1)
    auto build_wide_write = [&](M5PfWideWritePlan& ww, const char* tag) {
        auto pl = make_plan(tag);
        PlanBuilder pb(*pl);
        ww.h_s_in = pb.alloc_addr_patch();
        ww.h_wl = pb.alloc_addr_patch();
        ww.h_ret = pb.alloc_addr_patch();
        ww.h_s_out = pb.alloc_addr_patch();
        DirectTpcTensor tw[5] = {
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
            tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
            tpc_tensor_1d(wg.attn_write_logit, DType::F32, 3),
            tpc_tensor_1d(wg.attn_ret_logit, DType::F32, 3),
            tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
        };
        const AddrPatchHandle wh[5] = {ww.h_s_in, AddrPatchHandle{}, ww.h_wl, ww.h_ret, ww.h_s_out};
        pb.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{}, 0xa, wh);
        pl->prepare();
        ww.plan = std::move(pl);
    };
    if (is_tp) {
        for (int ping = 0; ping < 2; ++ping) {
            build_wide_write(pc->mix_post_ar[ping], "pf_mix_post_ar");
            build_wide_write(pc->dense_post_ar[ping], "pf_dense_post_ar");
        }
    }

    // 8. Layer-shared Dense FFN plans [ping]
    for (int ping = 0; ping < 2; ++ping) {
        auto& df = pc->dense_ffn[ping];
        auto pf = make_plan("pf_dense");
        PlanBuilder pbf(*pf);
        df.h_s_mid = pbf.alloc_addr_patch();
        df.h_ffn_rl = pbf.alloc_addr_patch();
        df.h_ffn_norm = pbf.alloc_addr_patch();
        df.h_w1 = pbf.alloc_addr_patch();
        df.h_w1_sc = pbf.alloc_addr_patch();
        df.h_w2 = pbf.alloc_addr_patch();
        const auto s_rf = pbf.alloc_sob();
        {
            DirectTpcTensor t[6] = {
                tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
                tpc_tensor_1d(wd.ffn_read_logit, DType::F32, 3),
                tpc_tensor_1d(wd.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
            };
            const AddrPatchHandle hr[6] = {df.h_s_mid, df.h_ffn_rl, df.h_ffn_norm,
                                           AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
            pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf, 0xa, hr);
        }
        const auto s_w1 = pbf.alloc_sob();
        pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w1_f8")),
                sc_.x_ffn_f8, wd.ffn_w1, sc_.dense_h1, s_rf, s_w1,
                {AddrPatchHandle{}, df.h_w1, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_a1 = pbf.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.dense_h1, DType::BF16, di_loc, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                tpc_tensor_1d(wd.ffn_w1_sc, DType::BF16, di_loc),
                tpc_tensor_2d(sc_.dense_a1, DType::BF16, di_loc, T),
            };
            const AddrPatchHandle ah[4] = {AddrPatchHandle{}, AddrPatchHandle{}, df.h_w1_sc, AddrPatchHandle{}};
            pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {di_loc / 128u, T, 1, 1, 1},
                    (T >= 24u) ? 1u : 0u, 24u, s_w1, s_a1, 0xa, ah);
        }
        if (is_tp) {
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w2")),
                    sc_.dense_a1, wd.ffn_w2, sc_.upd_a, s_a1, SobHandle{},
                    {AddrPatchHandle{}, df.h_w2, AddrPatchHandle{}, AddrPatchHandle{}});
        } else {
            df.h_ffn_wl = pbf.alloc_addr_patch();
            df.h_ffn_ret = pbf.alloc_addr_patch();
            df.h_s_out = pbf.alloc_addr_patch();
            const auto s_w2 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "dense_w2")),
                    sc_.dense_a1, wd.ffn_w2, sc_.upd_a, s_a1, s_w2,
                    {AddrPatchHandle{}, df.h_w2, AddrPatchHandle{}, AddrPatchHandle{}});
            DirectTpcTensor tw[5] = {
                tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_1d(wd.ffn_write_logit, DType::F32, 3),
                tpc_tensor_1d(wd.ffn_ret_logit, DType::F32, 3),
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
            };
            const AddrPatchHandle wh[5] = {df.h_s_mid, AddrPatchHandle{}, df.h_ffn_wl, df.h_ffn_ret, df.h_s_out};
            pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_w2, SobHandle{}, 0xa, wh);
        }
        pf->prepare();
        df.plan = std::move(pf);
    }

    // 9. Layer-shared Rolling-SRAM MoE plans (pre / post / post_ar)
    {
        auto& mp = pc->moe_sram_pre;
        auto pf_pre = make_plan("pf_moe_pre");
        PlanBuilder pbf(*pf_pre);
        mp.h_s_mid = pbf.alloc_addr_patch();
        mp.h_ffn_rl = pbf.alloc_addr_patch();
        mp.h_ffn_norm = pbf.alloc_addr_patch();
        mp.h_down = pbf.alloc_addr_patch();
        const auto s_rf = pbf.alloc_sob();
        {
            DirectTpcTensor t[6] = {
                tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
                tpc_tensor_1d(wm.ffn_read_logit, DType::F32, 3),
                tpc_tensor_1d(wm.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
            };
            const AddrPatchHandle hr[6] = {mp.h_s_mid, mp.h_ffn_rl, mp.h_ffn_norm,
                                           AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
            pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_rf, 0xa, hr);
        }
        // Wave M5-P2: moe_gate + route512 were hoisted into gdp_pre[1] / mqa_pre[1]; moe_sram_pre now
        // only reads sc_.x_sc (persist) -> sc_.moe_lat (Branch-4 overlay) + shared expert (TP>1).
        const SobHandle s_dn = is_tp ? pbf.alloc_sob() : SobHandle{};
        pbf.mme(require_mme(m5_mme_name(T, "moe_down")),
                sc_.x_sc, wm.moe_down, sc_.moe_lat, s_rf, s_dn,
                {AddrPatchHandle{}, mp.h_down, AddrPatchHandle{}, AddrPatchHandle{}});
        if (is_tp) {
            mp.h_sh_w1 = pbf.alloc_addr_patch();
            mp.h_sh_w1_sc = pbf.alloc_addr_patch();
            mp.h_sh_w2 = pbf.alloc_addr_patch();
            const auto s_sh1 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w1_f8")),
                    sc_.x_ffn_f8, wm.sh_w1, sc_.sh_h1, s_dn, s_sh1,
                    {AddrPatchHandle{}, mp.h_sh_w1, AddrPatchHandle{}, AddrPatchHandle{}});
            const auto s_sha = pbf.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                    tpc_tensor_1d(wm.sh_w1_sc, DType::BF16, si_loc),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, si_loc, T),
                };
                const AddrPatchHandle ah[4] = {AddrPatchHandle{}, AddrPatchHandle{}, mp.h_sh_w1_sc, AddrPatchHandle{}};
                pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha, 0xa, ah);
            }
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w2")),
                    sc_.sh_a1, wm.sh_w2, sc_.upd_b, s_sha, SobHandle{},
                    {AddrPatchHandle{}, mp.h_sh_w2, AddrPatchHandle{}, AddrPatchHandle{}});
        }
        pf_pre->prepare();
        mp.plan = std::move(pf_pre);
    }

    if (is_tp) {
        auto& ma = pc->moe_post_ar;
        auto pf_p = make_plan("pf_moe_post_ar");
        PlanBuilder pbf_p(*pf_p);
        ma.h_moe_norm = pbf_p.alloc_addr_patch();
        ma.h_moe_up = pbf_p.alloc_addr_patch();
        ma.h_s_mid = pbf_p.alloc_addr_patch();
        ma.h_ffn_wl = pbf_p.alloc_addr_patch();
        ma.h_ffn_ret = pbf_p.alloc_addr_patch();
        ma.h_s_out = pbf_p.alloc_addr_patch();
        const auto s_un = pbf_p.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                tpc_tensor_1d(wm.moe_norm, DType::BF16, cfg_.moe_latent),
                tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
            };
            const AddrPatchHandle uh[4] = {AddrPatchHandle{}, ma.h_moe_norm, AddrPatchHandle{}, AddrPatchHandle{}};
            pbf_p.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_un, 0xa, uh);
        }
        const auto s_up = pbf_p.alloc_sob();
        pbf_p.mme(require_mme(m5_mme_name(T, "moe_up")),
                  sc_.moe_comb, wm.moe_up, sc_.upd_a, s_un, s_up,
                  {AddrPatchHandle{}, ma.h_moe_up, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_add = pbf_p.alloc_sob();
        {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
        }
        DirectTpcTensor tw[5] = {
            tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
            tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            tpc_tensor_1d(wm.ffn_write_logit, DType::F32, 3),
            tpc_tensor_1d(wm.ffn_ret_logit, DType::F32, 3),
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
        };
        const AddrPatchHandle wh[5] = {ma.h_s_mid, AddrPatchHandle{}, ma.h_ffn_wl, ma.h_ffn_ret, ma.h_s_out};
        pbf_p.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{}, 0xa, wh);
        pf_p->prepare();
        ma.plan = std::move(pf_p);
    } else {
        auto& ms = pc->moe_sram_post;
        auto pf_post = make_plan("pf_moe_post");
        PlanBuilder pbf_p(*pf_post);
        ms.h_moe_up = pbf_p.alloc_addr_patch();
        ms.h_sh_w1 = pbf_p.alloc_addr_patch();
        ms.h_sh_w1_sc = pbf_p.alloc_addr_patch();
        ms.h_sh_w2 = pbf_p.alloc_addr_patch();
        ms.h_s_mid = pbf_p.alloc_addr_patch();
        ms.h_ffn_wl = pbf_p.alloc_addr_patch();
        ms.h_ffn_ret = pbf_p.alloc_addr_patch();
        ms.h_s_out = pbf_p.alloc_addr_patch();
        const auto s_up = pbf_p.alloc_sob();
        pbf_p.mme(require_mme(m5_mme_name(T, "moe_up")),
                  sc_.moe_comb, wm.moe_up, sc_.upd_a, SobHandle{}, s_up,
                  {AddrPatchHandle{}, ms.h_moe_up, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_sh1 = pbf_p.alloc_sob();
        pbf_p.mme(require_mme(m5_mme_name(T, "sh_w1_f8")),
                  sc_.x_ffn_f8, wm.sh_w1, sc_.sh_h1, s_up, s_sh1,
                  {AddrPatchHandle{}, ms.h_sh_w1, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_sha = pbf_p.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.sh_h1, DType::BF16, cfg_.shared_inter, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                tpc_tensor_1d(wm.sh_w1_sc, DType::BF16, cfg_.shared_inter),
                tpc_tensor_2d(sc_.sh_a1, DType::BF16, cfg_.shared_inter, T),
            };
            const AddrPatchHandle ah[4] = {AddrPatchHandle{}, AddrPatchHandle{}, ms.h_sh_w1_sc, AddrPatchHandle{}};
            pbf_p.tpc(k_.clamped_relu2_f8s, t, s_clamp, {cfg_.shared_inter / 128u, T, 1, 1, 1},
                      (T >= 24u) ? 1u : 0u, 24u, s_sh1, s_sha, 0xa, ah);
        }
        const auto s_sh2 = pbf_p.alloc_sob();
        pbf_p.mme(require_mme(m5_mme_name(T, "sh_w2")),
                  sc_.sh_a1, wm.sh_w2, sc_.upd_b, s_sha, s_sh2,
                  {AddrPatchHandle{}, ms.h_sh_w2, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_add = pbf_p.alloc_sob();
        {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, s_add);
        }
        DirectTpcTensor tw[5] = {
            tpc_tensor_2d(sc_.streams_b, DType::BF16, S3, T),
            tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            tpc_tensor_1d(wm.ffn_write_logit, DType::F32, 3),
            tpc_tensor_1d(wm.ffn_ret_logit, DType::F32, 3),
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
        };
        const AddrPatchHandle wh[5] = {ms.h_s_mid, AddrPatchHandle{}, ms.h_ffn_wl, ms.h_ffn_ret, ms.h_s_out};
        pbf_p.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{}, 0xa, wh);
        pf_post->prepare();
        ms.plan = std::move(pf_post);
    }

    // 10. Final h_final wide_read_norm plan (all T rows)
    {
        auto ph = make_plan("pf_h_final");
        PlanBuilder pbh(*ph);
        pc->h_final_plan.h_streams = pbh.alloc_addr_patch();
        DirectTpcTensor t[4] = {
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
            tpc_tensor_1d(readout_logit_, DType::F32, 3),
            tpc_tensor_1d(final_norm_w_, DType::BF16, H),
            tpc_tensor_2d(sc_.h_final, DType::BF16, H, T),
        };
        const AddrPatchHandle hh[4] = {pc->h_final_plan.h_streams, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        pbh.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, SobHandle{}, 0xa, hh);
        ph->prepare();
        pc->h_final_plan.plan = std::move(ph);
    }

    // 11. Final last-token LM head + argmax plan
    {
        auto ph = make_plan("pf_lmhead_last");
        PlanBuilder pbh(*ph);
        pc->lmhead_last_plan.h_streams = pbh.alloc_addr_patch();
        pc->lmhead_last_plan.h_h_last = pbh.alloc_addr_patch();
        const auto s_hn = pbh.alloc_sob();
        const uint64_t h_last = sc_.h_final + uint64_t(T - 1u) * H * 2ull;
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
                tpc_tensor_1d(readout_logit_, DType::F32, 3),
                tpc_tensor_1d(final_norm_w_, DType::BF16, H),
                tpc_tensor_2d(sc_.h_final, DType::BF16, H, T),
            };
            const AddrPatchHandle hh[4] = {pc->lmhead_last_plan.h_streams, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
            pbh.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_hn, 0xa, hh);
        }
        const std::array<AddrPatchHandle, 4> hlh = {pc->lmhead_last_plan.h_h_last, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        if (is_tp) {
            const auto s_l0 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_lmhead(tp_world_, 1u)), h_last, lm_head_w_, sc_.logits_lo, s_hn, s_l0, hlh);
            const auto s_a0 = pbh.alloc_sob();
            DirectTpcTensor t[4] = {
                tpc_tensor_1d(sc_.logits_lo, DType::F32, V_loc),
                tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
            };
            pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l0, s_a0);
            pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
        } else {
            const auto s_l0 = pbh.alloc_sob();
            const auto s_l1 = pbh.alloc_sob();
            pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_head_w_, sc_.logits_full, s_hn, s_l0, hlh);
            pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_hi, sc_.logits_full + uint64_t(VH) * 4ull, s_l0, s_l1, hlh);
            const auto s_a0 = pbh.alloc_sob();
            DirectTpcTensor t[4] = {
                tpc_tensor_1d(sc_.logits_full, DType::F32, V),
                tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
            };
            pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l1, s_a0);
            pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
        }
        ph->prepare();
        pc->lmhead_last_plan.plan = std::move(ph);
    }

    return pc;
}

void Mistral5Engine::run_cached_prefill_chunk(uint32_t sl,
                                              std::span<const int32_t> tokens,
                                              bool want_argmax,
                                              int32_t* out_argmax,
                                              bool want_h_final,
                                              uint32_t T_pad,
                                              bool want_logits,
                                              std::vector<float>* out_logits) {
    const uint32_t T_valid = uint32_t(tokens.size());
    const uint32_t T = (T_pad > 0u) ? T_pad : T_valid;
    const uint32_t H = cfg_.hidden;
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const uint32_t p0_all = slots_[sl].pos;
    const int b_in = slots_[sl].state_bank;
    int b_out = (b_in + int(T_valid)) % M5SlotState::kStateBanks;
    if (b_out == b_in) {
        b_out = (b_in + 1) % M5SlotState::kStateBanks;
    }
    const bool use_seq1 = (tp_world_ == 1) || (T_valid < T);

    std::vector<uint32_t> pos_buf(size_t(T) * 64u, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        pos_buf[size_t(t) * 64u] = (t < T_valid) ? (p0_all + t) : (p0_all + T_valid - 1u);
    }
    if (T_valid < T) {
        std::vector<int32_t> tok_pad(T, tokens[0]);
        std::memcpy(tok_pad.data(), tokens.data(), size_t(T_valid) * 4u);
        rt_->pdma_h2d_sync(tok_pad.data(), sc_.tok_ids, size_t(T) * 4u);
    } else {
        rt_->pdma_h2d_sync(tokens.data(), sc_.tok_ids, size_t(T) * 4u);
    }
    rt_->pdma_h2d_sync(pos_buf.data(), sc_.pos0, pos_buf.size() * 4u);

    const bool cap_pf_ticks = pf_tick_capture_armed_ && rt_->device_tick_enabled();
    std::chrono::steady_clock::time_point pf_t0{};
    if (cap_pf_ticks) {
        last_pf_tick_events_.clear();
        last_pf_tick_chunk_T_ = T;
        last_pf_tick_chunk_pos0_ = p0_all;
        last_pf_tick_chunk_ms_ = 0.0;
        if (coord_) coord_->barrier();
        rt_->reset_device_tick_buffer();
        if (coord_) coord_->barrier();
        pf_t0 = std::chrono::steady_clock::now();
    }

    const uint32_t pf_ti = (T == 128u) ? 0u : ((T == 512u) ? 1u : ((T == 2048u) ? 2u : 3u));
    const uint32_t wy_ti = (T == 128u) ? 0u : 1u;
    const uint32_t wy_T = (T == 128u) ? 128u : 512u;
    const uint32_t n_wy = T / wy_T;
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    ScopedM5PlanPin pf_pin(this, grp_bit_idx(kGrpPrefill0 + pf_ti) | grp_bit_idx(kGrpGdpWy0 + wy_ti) | grp_bit(kGrpMqaDense32) | grp_bit(kGrpMqaDsa32));
    auto& pc = ensure_prefill_chain(T);
    ensure_sram_moe_plans();
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const float idx_ws_f = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};
    const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };

    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> tp_segs;
    cur_seg.reserve(cfg_.blocks * 6u + 16u);
    std::array<bool, kGdpWySlots> wy_in_flight{};
    std::array<std::array<bool, 2>, 2> gdp_pre_inf{};
    std::array<bool, 2> gdp_seq1_inf{};
    std::array<bool, 2> gdp_post_inf{};
    std::array<bool, 2> mqa_pre_inf{};
    bool mqa_commit_inf = false;
    bool mqa_wo_inf = false;
    std::array<bool, 2> mix_ar_inf{};
    std::array<bool, 2> dense_inf{};
    std::array<bool, 2> dense_ar_inf{};
    bool moe_pre_inf = false;
    bool moe_post_inf = false;

    uint32_t wy_slot = 0u;
    int gdp_pre_ping[2] = {0, 0};
    int gdp_seq1_ping = 0;
    int gdp_post_ping = 0;
    int mix_ar_ping = 0;
    int dense_ping = 0;
    int dense_ar_ping = 0;

    auto clear_all_inflight = [&]() {
        wy_in_flight.fill(false);
        gdp_pre_inf = {};
        gdp_seq1_inf.fill(false);
        gdp_post_inf.fill(false);
        mqa_pre_inf.fill(false);
        mqa_commit_inf = false;
        mqa_wo_inf = false;
        mix_ar_inf.fill(false);
        dense_inf.fill(false);
        dense_ar_inf.fill(false);
        moe_pre_inf = false;
        moe_post_inf = false;
    };
    auto flush_all = [&]() {
        if (cur_seg.empty() && tp_segs.empty()) return;
        if (is_tp) {
            if (!cur_seg.empty()) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
                cur_seg.clear();
            }
            run_tp_segments(tp_segs);
            tp_segs.clear();
        } else {
            rt_->run_chain(cur_seg);
            cur_seg.clear();
        }
        clear_all_inflight();
    };
    const uint32_t moe_J = cfg_.topk;
    const uint32_t moe_t_eff = (T_valid > 0u && T_valid < T) ? T_valid : T;
    auto drain_and_d2h_top_idx = [&]() {
        sram_host_.top_idx_host.resize(size_t(moe_t_eff) * moe_J);
        const size_t rx_bytes = sram_host_.top_idx_host.size() * 4u;
        if (tp_segs.empty() && !cur_seg.empty() && rt_->chain_enabled()) {
            rt_->run_chain_then_pdma_rx_sync(cur_seg, sc_.top_idx_i32,
                                             sram_host_.top_idx_host.data(), uint32_t(rx_bytes));
            cur_seg.clear();
            clear_all_inflight();
        } else {
            flush_all();
            rt_->pdma_d2h_sync(sc_.top_idx_i32, sram_host_.top_idx_host.data(), rx_bytes);
        }
    };

    uint64_t cur_streams = sc_.streams_a;
    uint64_t alt_streams = sc_.streams_b;
    cur_seg.push_back(pc.embed.get());
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const auto& w = bw_[b];
        const uint64_t s_in = cur_streams;
        const uint64_t s_mid = alt_streams;
        const bool is_moe_b = (cfg_.ffn_types[b] == M5FfnKind::MoE);
        const int m_idx_b = is_moe_b ? 1 : 0;
        // Wave M5-P2: per-layer overlapped MoE host schedule state (populated when is_moe_b == true).
        bool moe_host_prepared = false;
        bool moe_pre_already_queued = false;
        bool moe_ok = false;
        SramMoePrepared moe_prep{};

        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            const uint32_t gi = uint32_t(gdp_idx_[b]);
            const int pg = gdp_pre_ping[m_idx_b] & 1;
            gdp_pre_ping[m_idx_b] = pg ^ 1;
            if (gdp_pre_inf[m_idx_b][pg]) flush_all();
            auto& gp = pc.gdp_pre[m_idx_b][pg];
            if (cap_pf_ticks) gp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_gdp_pre");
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
            patch_addr(*gp.plan, gp.h_conv_in, conv_slice_addr(sl, b_in, gi));
            patch_addr(*gp.plan, gp.h_conv_w, w.gdp_conv);
            patch_addr(*gp.plan, gp.h_conv_out, conv_slice_addr(sl, b_out, gi));
            patch_srf(*gp.plan, gp.h_conv_n_valid, T_valid);
            cur_seg.push_back(gp.plan.get());
            gdp_pre_inf[m_idx_b][pg] = true;

            // Wave M5-P2 r2: when the upcoming GDP body (wy[0..7]/seq1 + post + mix_post_ar [+ moe_pre])
            // is completely idle, flush [prev_moe + gdp_pre] immediately and patch the body on CPU in parallel!
            // Eliminates both the conv->wy0 drain bubble (is_moe_b) and the sh_w2->gather tail spike (moe_post_inf).
            const bool any_wy_inf = std::any_of(wy_in_flight.begin(), wy_in_flight.end(), [](bool v) { return v; });
            const int sq_cand = gdp_seq1_ping & 1;
            const int po_cand = gdp_post_ping & 1;
            const int ap_cand = mix_ar_ping & 1;
            const bool body_idle = (use_seq1 ? !gdp_seq1_inf[sq_cand] : !any_wy_inf) &&
                                   !gdp_post_inf[po_cand] &&
                                   (!is_tp || !mix_ar_inf[ap_cand]) &&
                                   (!is_moe_b || !moe_pre_inf);
            const bool overlap_gdp_body = body_idle && (is_moe_b || moe_post_inf) && rt_->chain_enabled();

            if (overlap_gdp_body) {
                if (!use_seq1) {
                    // Ensure all target WY slots are already built/prepared before entering host_work().
                    for (uint32_t wi = 0; wi < n_wy; ++wi) {
                        (void)ensure_gdp_wy_slot(wy_T, (wy_slot + wi) % kGdpWySlots);
                    }
                }
                const uint32_t wy_slot0 = wy_slot;
                std::vector<DirectPlan*> next_cur;
                std::vector<TpSegment> next_tp;
                next_cur.reserve(n_wy * 4u + 8u);
                if (!cur_seg.empty()) {
                    tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
                    cur_seg.clear();
                }
                run_tp_segments_with_host_work(tp_segs, [&]() {
                    // Pure-CPU patching of idle plans ONLY (zero SCAL/PDMA/flush calls, zero shared-flag mutation).
                    if (use_seq1) {
                        auto& gs = pc.gdp_seq1[sq_cand];
                        if (cap_pf_ticks) gs.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_gdp_seq1");
                        patch_addr(*gs.plan, gs.h_ssm_in, ssm_slice_addr(sl, b_in, gi));
                        patch_addr(*gs.plan, gs.h_qkv_c, sc_.qkv_c);
                        patch_addr(*gs.plan, gs.h_db, sc_.db);
                        patch_addr(*gs.plan, gs.h_a_log, w.gdp_a_log);
                        patch_addr(*gs.plan, gs.h_dt_bias, w.gdp_dt_bias);
                        patch_addr(*gs.plan, gs.h_ssm_out, ssm_slice_addr(sl, b_out, gi));
                        patch_addr(*gs.plan, gs.h_y_out, sc_.y_gdp);
                        patch_srf(*gs.plan, gs.h_n_rows, T_valid);
                        next_cur.push_back(gs.plan.get());
                    } else {
                        for (uint32_t wi = 0; wi < n_wy; ++wi) {
                            const uint32_t ws = (wy_slot0 + wi) % kGdpWySlots;
                            auto& wy = *gdp_wy_shared_[wy_ti][ws];
                            if (cap_pf_ticks) {
                                const std::string tag = "pf_b" + std::to_string(b) + "_gdp_wy" +
                                                        ((n_wy > 1u) ? ("_" + std::to_string(wi)) : "");
                                wy.s1_plan->rebind_tick_slots(tag);
                                for (auto& sp : wy.s2_plans) sp->rebind_tick_slots(tag);
                                wy.post_plan->rebind_tick_slots(tag);
                            }
                            const uint64_t wy_ssm_in = (wi == 0u) ? ssm_slice_addr(sl, b_in, gi)
                                                                  : sc_.gdp_ssm_tmp[(wi - 1u) & 1u];
                            const uint64_t wy_ssm_out = (wi + 1u == n_wy) ? ssm_slice_addr(sl, b_out, gi)
                                                                          : sc_.gdp_ssm_tmp[wi & 1u];
                            const uint64_t wy_db = sc_.db + uint64_t(wi) * uint64_t(wy_T) * 128ull * 2ull;
                            const uint64_t wy_qkvc = sc_.qkv_c + uint64_t(wi) * uint64_t(wy_T) * uint64_t(gconv_loc) * 2ull;
                            const uint64_t wy_y = sc_.y_gdp + uint64_t(wi) * uint64_t(wy_T) * 64ull * uint64_t(gh_loc) * 4ull;
                            patch_addr(*wy.s1_plan, wy.h_db, wy_db);
                            patch_addr(*wy.s1_plan, wy.h_qkv_c, wy_qkvc);
                            patch_addr(*wy.s1_plan, wy.h_a_log, w.gdp_a_log);
                            patch_addr(*wy.s1_plan, wy.h_dt_bias, w.gdp_dt_bias);
                            patch_addr(*wy.s2_plans.front(), wy.h_ssm_in, wy_ssm_in);
                            patch_addr(*wy.s2_plans.back(), wy.h_ssm_out, wy_ssm_out);
                            patch_addr(*wy.post_plan, wy.h_y_out, wy_y);
                            next_cur.push_back(wy.s1_plan.get());
                            for (auto& sp : wy.s2_plans) next_cur.push_back(sp.get());
                            next_cur.push_back(wy.post_plan.get());
                        }
                    }
                    auto& gpo = pc.gdp_post[po_cand];
                    if (cap_pf_ticks) gpo.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_gdp_post");
                    patch_addr(*gpo.plan, gpo.h_wqkvg_sc, w.gdp_wqkvg_sc);
                    patch_addr(*gpo.plan, gpo.h_onorm, w.gdp_o_norm);
                    patch_addr(*gpo.plan, gpo.h_wo, w.gdp_wo);
                    if (!is_tp) {
                        patch_addr(*gpo.plan, gpo.h_s_in, s_in);
                        patch_addr(*gpo.plan, gpo.h_attn_wl, w.attn_write_logit);
                        patch_addr(*gpo.plan, gpo.h_attn_ret, w.attn_ret_logit);
                        patch_addr(*gpo.plan, gpo.h_s_mid, s_mid);
                    }
                    next_cur.push_back(gpo.plan.get());
                    if (is_tp) {
                        next_tp.push_back(TpSegment{std::move(next_cur), sc_.upd_a, sc_.ar_recv, size_t(T) * H, false, 0ull});
                        next_cur.clear();
                        auto& wp = pc.mix_post_ar[ap_cand];
                        if (cap_pf_ticks) wp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mix_post_ar");
                        patch_addr(*wp.plan, wp.h_s_in, s_in);
                        patch_addr(*wp.plan, wp.h_wl, w.attn_write_logit);
                        patch_addr(*wp.plan, wp.h_ret, w.attn_ret_logit);
                        patch_addr(*wp.plan, wp.h_s_out, s_mid);
                        next_cur.push_back(wp.plan.get());
                    }
                    if (is_moe_b) {
                        auto& mp = pc.moe_sram_pre;
                        if (cap_pf_ticks) mp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_moe_pre");
                        patch_addr(*mp.plan, mp.h_s_mid, s_mid);
                        patch_addr(*mp.plan, mp.h_ffn_rl, w.ffn_read_logit);
                        patch_addr(*mp.plan, mp.h_ffn_norm, w.ffn_norm);
                        patch_addr(*mp.plan, mp.h_down, w.moe_down);
                        if (is_tp) {
                            patch_addr(*mp.plan, mp.h_sh_w1, w.sh_w1);
                            patch_addr(*mp.plan, mp.h_sh_w1_sc, w.sh_w1_sc);
                            patch_addr(*mp.plan, mp.h_sh_w2, w.sh_w2);
                        }
                        next_cur.push_back(mp.plan.get());
                    }
                });
                tp_segs.clear();
                cur_seg.clear();
                clear_all_inflight();
                if (is_moe_b) {
                    sram_host_.top_idx_host.resize(size_t(moe_t_eff) * moe_J);
                    const size_t rx_b = sram_host_.top_idx_host.size() * 4u;
                    const bool hs_en = sram_host_stats_.enabled;
                    const auto t_d0 = hs_en ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    rt_->pdma_d2h_sync(sc_.top_idx_i32, sram_host_.top_idx_host.data(), rx_b);
                    if (hs_en) {
                        sram_host_stats_.d2h_calls += 1u;
                        sram_host_stats_.d2h_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_d0).count());
                        sram_host_stats_.d2h_bytes += rx_b;
                    }
                }
                cur_seg = std::move(next_cur);
                tp_segs = std::move(next_tp);
                if (use_seq1) {
                    gdp_seq1_ping = sq_cand ^ 1;
                    gdp_seq1_inf[sq_cand] = true;
                } else {
                    for (uint32_t wi = 0; wi < n_wy; ++wi) {
                        wy_in_flight[(wy_slot0 + wi) % kGdpWySlots] = true;
                    }
                    wy_slot = (wy_slot0 + n_wy) % kGdpWySlots;
                }
                gdp_post_ping = po_cand ^ 1;
                gdp_post_inf[po_cand] = true;
                if (is_tp) {
                    mix_ar_ping = ap_cand ^ 1;
                    mix_ar_inf[ap_cand] = true;
                }
                if (is_moe_b) {
                    moe_pre_inf = true;
                    moe_pre_already_queued = true;
                }
            } else {
                if (is_moe_b) {
                    // Wave M5-P2: drain through hoisted route512 and fetch top_idx_i32 now so CPU can
                    // run CSR/LPT/DirectDynMmeSet in parallel with the rest of GDP + AR + moe_sram_pre.
                    drain_and_d2h_top_idx();
                }

                if (use_seq1) {
                    const int sq = gdp_seq1_ping & 1;
                    gdp_seq1_ping = sq ^ 1;
                    if (gdp_seq1_inf[sq]) flush_all();
                    auto& gs = pc.gdp_seq1[sq];
                    if (cap_pf_ticks) gs.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_gdp_seq1");
                    patch_addr(*gs.plan, gs.h_ssm_in, ssm_slice_addr(sl, b_in, gi));
                    patch_addr(*gs.plan, gs.h_qkv_c, sc_.qkv_c);
                    patch_addr(*gs.plan, gs.h_db, sc_.db);
                    patch_addr(*gs.plan, gs.h_a_log, w.gdp_a_log);
                    patch_addr(*gs.plan, gs.h_dt_bias, w.gdp_dt_bias);
                    patch_addr(*gs.plan, gs.h_ssm_out, ssm_slice_addr(sl, b_out, gi));
                    patch_addr(*gs.plan, gs.h_y_out, sc_.y_gdp);
                    patch_srf(*gs.plan, gs.h_n_rows, T_valid);
                    cur_seg.push_back(gs.plan.get());
                    gdp_seq1_inf[sq] = true;
                } else {
                    for (uint32_t wi = 0; wi < n_wy; ++wi) {
                        const uint32_t ws = wy_slot % kGdpWySlots;
                        if (wy_in_flight[ws]) flush_all();
                        auto& wy = ensure_gdp_wy_slot(wy_T, ws);
                        if (cap_pf_ticks) {
                            const std::string tag = "pf_b" + std::to_string(b) + "_gdp_wy" +
                                                    ((n_wy > 1u) ? ("_" + std::to_string(wi)) : "");
                            wy.s1_plan->rebind_tick_slots(tag);
                            for (auto& sp : wy.s2_plans) sp->rebind_tick_slots(tag);
                            wy.post_plan->rebind_tick_slots(tag);
                        }
                        const uint64_t wy_ssm_in = (wi == 0u) ? ssm_slice_addr(sl, b_in, gi)
                                                              : sc_.gdp_ssm_tmp[(wi - 1u) & 1u];
                        const uint64_t wy_ssm_out = (wi + 1u == n_wy) ? ssm_slice_addr(sl, b_out, gi)
                                                                      : sc_.gdp_ssm_tmp[wi & 1u];
                        const uint64_t wy_db = sc_.db + uint64_t(wi) * uint64_t(wy_T) * 128ull * 2ull;
                        const uint64_t wy_qkvc = sc_.qkv_c + uint64_t(wi) * uint64_t(wy_T) * uint64_t(gconv_loc) * 2ull;
                        const uint64_t wy_y = sc_.y_gdp + uint64_t(wi) * uint64_t(wy_T) * 64ull * uint64_t(gh_loc) * 4ull;
                        patch_addr(*wy.s1_plan, wy.h_db, wy_db);
                        patch_addr(*wy.s1_plan, wy.h_qkv_c, wy_qkvc);
                        patch_addr(*wy.s1_plan, wy.h_a_log, w.gdp_a_log);
                        patch_addr(*wy.s1_plan, wy.h_dt_bias, w.gdp_dt_bias);
                        patch_addr(*wy.s2_plans.front(), wy.h_ssm_in, wy_ssm_in);
                        patch_addr(*wy.s2_plans.back(), wy.h_ssm_out, wy_ssm_out);
                        patch_addr(*wy.post_plan, wy.h_y_out, wy_y);
                        cur_seg.push_back(wy.s1_plan.get());
                        for (auto& sp : wy.s2_plans) cur_seg.push_back(sp.get());
                        cur_seg.push_back(wy.post_plan.get());
                        wy_in_flight[ws] = true;
                        wy_slot = (wy_slot + 1u) % kGdpWySlots;
                    }
                }

                const int po = gdp_post_ping & 1;
                gdp_post_ping = po ^ 1;
                if (gdp_post_inf[po]) flush_all();
                auto& gpo = pc.gdp_post[po];
                if (cap_pf_ticks) gpo.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_gdp_post");
                patch_addr(*gpo.plan, gpo.h_wqkvg_sc, w.gdp_wqkvg_sc);
                patch_addr(*gpo.plan, gpo.h_onorm, w.gdp_o_norm);
                patch_addr(*gpo.plan, gpo.h_wo, w.gdp_wo);
                if (!is_tp) {
                    patch_addr(*gpo.plan, gpo.h_s_in, s_in);
                    patch_addr(*gpo.plan, gpo.h_attn_wl, w.attn_write_logit);
                    patch_addr(*gpo.plan, gpo.h_attn_ret, w.attn_ret_logit);
                    patch_addr(*gpo.plan, gpo.h_s_mid, s_mid);
                }
                cur_seg.push_back(gpo.plan.get());
                gdp_post_inf[po] = true;

                if (is_tp) {
                    tp_segs.push_back(TpSegment{std::move(cur_seg), sc_.upd_a, sc_.ar_recv, size_t(T) * H, false, 0ull});
                    cur_seg.clear();
                    const int ap = mix_ar_ping & 1;
                    mix_ar_ping = ap ^ 1;
                    if (mix_ar_inf[ap]) flush_all();
                    auto& wp = pc.mix_post_ar[ap];
                    if (cap_pf_ticks) wp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mix_post_ar");
                    patch_addr(*wp.plan, wp.h_s_in, s_in);
                    patch_addr(*wp.plan, wp.h_wl, w.attn_write_logit);
                    patch_addr(*wp.plan, wp.h_ret, w.attn_ret_logit);
                    patch_addr(*wp.plan, wp.h_s_out, s_mid);
                    cur_seg.push_back(wp.plan.get());
                    mix_ar_inf[ap] = true;
                }
            }
        } else {
            if (mqa_pre_inf[m_idx_b]) flush_all();
            auto& mp = pc.mqa_pre[m_idx_b];
            if (cap_pf_ticks) mp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_pre");
            patch_addr(*mp.plan, mp.h_s_in, s_in);
            if (is_moe_b) {
                patch_addr(*mp.plan, mp.h_sc_rl, w.sc_read_logit);
                patch_addr(*mp.plan, mp.h_sc_norm, w.sc_norm);
                patch_addr(*mp.plan, mp.h_gate, w.moe_gate_bf16);
                patch_addr(*mp.plan, mp.h_bias, w.moe_bias);
            }
            patch_addr(*mp.plan, mp.h_attn_rl, w.attn_read_logit);
            patch_addr(*mp.plan, mp.h_attn_norm, w.attn_norm);
            patch_addr(*mp.plan, mp.h_wqkv, w.mqa_wqkv);
            patch_addr(*mp.plan, mp.h_idx_wkw, w.idx_wkw);
            cur_seg.push_back(mp.plan.get());
            mqa_pre_inf[m_idx_b] = true;

            const uint32_t mi = uint32_t(mqa_idx_[b]);
            const uint64_t k_addr = k_slice_addr(sl, mi);
            const uint64_t v_addr = v_slice_addr(sl, mi);
            const uint64_t ik_addr = ik_slice_addr(sl, mi);
            if (mqa_commit_inf) flush_all();
            auto& mc = pc.mqa_commit;
            if (cap_pf_ticks) mc.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_commit");
            patch_addr(*mc.plan, mc.h_k, k_addr);
            patch_addr(*mc.plan, mc.h_v, v_addr);
            patch_addr(*mc.plan, mc.h_ik_nw, w.idx_k_norm_w);
            patch_addr(*mc.plan, mc.h_ik_nb, w.idx_k_norm_b);
            patch_addr(*mc.plan, mc.h_ik_dst, ik_addr + uint64_t(p0_all) * 128ull * 2ull);
            patch_srf(*mc.plan, mc.h_n_valid, T_valid);
            cur_seg.push_back(mc.plan.get());
            mqa_commit_inf = true;
            if (is_moe_b) {
                // Wave M5-P2: drain through mqa_pre[1] (incl. hoisted route512) + mqa_commit and fetch
                // top_idx_i32 now so MoE host build hides completely behind DSA32 half 0 (or mqa_wo+moe_pre).
                drain_and_d2h_top_idx();
            }

            bool used_dense32 = false;
            uint32_t dsa_q_cnt = 0u;
            bool dsa_loop_active = false;
            // Wave M5-P2 (P2-C): 2 x 4-slot ping-pong async double-buffering over mqa_dsa32_shared_[8].
            std::vector<DirectPlan*> dsa_half_plans[2];
            std::pair<uint32_t, uint32_t> dsa_fifo[2] = {};
            uint32_t dsa_fifo_head = 0u, dsa_fifo_len = 0u;
            bool dsa_half_inflight[2] = {false, false};
            auto wait_oldest_dsa_half = [&]() {
                if (dsa_fifo_len == 0u) return;
                const auto [h, cr] = dsa_fifo[dsa_fifo_head];
                dsa_fifo_head = (dsa_fifo_head + 1u) & 1u;
                --dsa_fifo_len;
                rt_->wait_chain(cr);
                dsa_half_inflight[h] = false;
            };
            auto wait_all_dsa_halves = [&]() {
                while (dsa_fifo_len > 0u) wait_oldest_dsa_half();
            };
            auto submit_dsa_half = [&](uint32_t h) {
                if (dsa_half_plans[h].empty()) return;
                // CRITICAL: also_fence63 = true ensures (a) flush_patches_fence63 (no host wait) and
                // (b) fence_wait(63, 1) serializes half^1 behind half on device (zero shared-scratch race).
                const uint32_t cr = rt_->submit_chain(dsa_half_plans[h], /*also_fence63=*/true);
                dsa_half_plans[h].clear();
                if (cr > 0u) {
                    const uint32_t tail = (dsa_fifo_head + dsa_fifo_len) & 1u;
                    dsa_fifo[tail] = {h, cr};
                    ++dsa_fifo_len;
                    dsa_half_inflight[h] = true;
                    if (is_moe_b && !moe_host_prepared) {
                        moe_ok = prepare_sram_moe_host(b, T, sram_host_.top_idx_host.data(), T_valid, moe_prep);
                        moe_host_prepared = true;
                        if (sram_host_stats_.enabled) sram_host_stats_.prep_overlapped_calls += 1u;
                    }
                }
            };
            auto flush_dsa_pending = [&]() {
                submit_dsa_half(0u);
                submit_dsa_half(1u);
                wait_all_dsa_halves();
            };
            for (uint32_t off_t = 0; off_t < T_valid; off_t += 32u) {
                const uint32_t sub = (off_t / 32u) & 3u;
                const uint32_t p0_sub = p0_all + off_t;
                const uint32_t avail_last = p0_sub + std::min(32u, T_valid - off_t);
                const uint64_t p_sub_addr = sc_.pos0 + uint64_t(off_t) * 256ull;

                if (avail_last <= cfg_.index_topk) {
                    flush_dsa_pending();
                    const uint32_t Sb = mqa_kv_bucket(avail_last);
                    const uint32_t bkt = mqa_bkt_idx(Sb);
                    auto& dp = mqa_dense32_plans_[sub][bkt];
                    used_dense32 = true;
                    if (!dp) {
                        dp = std::make_unique<M5CachedDensePf32>();
                        dp->plan = make_plan("pf_b" + std::to_string(b) + "_mqa_dense32");
                        dp->plan->set_tpc_merge(true);
                        dp->plan->set_tpc_lean(true);
                        dp->plan->set_mme_merge(true);
                        PlanBuilder pb(*dp->plan);
                        dp->h_q = pb.alloc_addr_patch();
                        dp->h_k = pb.alloc_addr_patch();
                        dp->h_pos = pb.alloc_addr_patch();
                        dp->h_v = pb.alloc_addr_patch();
                        dp->h_o = pb.alloc_addr_patch();
                        const auto s_qk = pb.alloc_sob();
                        const std::array<AddrPatchHandle, 4> qkh = {dp->h_q, dp->h_k, AddrPatchHandle{}, AddrPatchHandle{}};
                        pb.mme(require_mme(m5_mme_mqa_pf_attn(tp_world_, "qk", Sb)),
                               sc_.mqa_q + uint64_t(off_t) * uint64_t(mq_loc) * 2ull,
                               k_addr, sc_.mqa_scores_f32, SobHandle{}, s_qk, qkh);
                        const auto s_sm = pb.alloc_sob();
                        DirectTpcTensor t_sm[3] = {
                            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 32u),
                            tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 32u),
                        };
                        const AddrPatchHandle smh[3] = {AddrPatchHandle{}, dp->h_pos, AddrPatchHandle{}};
                        pb.tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 32u, 1, 1, 1}, 1u, 24u, s_qk, s_sm, 0xa, smh);
                        const std::array<AddrPatchHandle, 4> pvh = {AddrPatchHandle{}, dp->h_v, dp->h_o, AddrPatchHandle{}};
                        pb.mme(require_mme(m5_mme_mqa_pf_attn(tp_world_, "pv", Sb)),
                               sc_.mqa_probs_bf16, v_addr,
                               sc_.mqa_o + uint64_t(off_t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{}, pvh);
                        dp->plan->prepare();
                    }
                    if (cap_pf_ticks) {
                        dp->plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_dense32");
                    }
                    patch_addr(*dp->plan, dp->h_q, sc_.mqa_q + uint64_t(off_t) * uint64_t(mq_loc) * 2ull);
                    patch_addr(*dp->plan, dp->h_k, k_addr);
                    patch_addr(*dp->plan, dp->h_pos, p_sub_addr);
                    patch_addr(*dp->plan, dp->h_v, v_addr);
                    patch_addr(*dp->plan, dp->h_o, sc_.mqa_o + uint64_t(off_t) * uint64_t(mq_loc) * 2ull);
                    cur_seg.push_back(dp->plan.get());
                } else {
                    const auto& w = bw_[b];
                    const auto iq_sram = compute_m5_idx_iq_sram(rt_->sram_base(), rt_->sram_usable());
                    const bool use_hoisted_iq = (pc.mqa_idx_iq.plan != nullptr) && iq_sram.enabled;
                    if (!dsa_loop_active) {
                        if (use_hoisted_iq) {
                            auto& iq_pl = pc.mqa_idx_iq;
                            if (cap_pf_ticks) iq_pl.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_idx_iq");
                            patch_addr(*iq_pl.plan, iq_pl.h_qn_w, w.idx_q_norm_w);
                            patch_addr(*iq_pl.plan, iq_pl.h_qn_b, w.idx_q_norm_b);
                            patch_addr(*iq_pl.plan, iq_pl.h_wq, w.idx_wq);
                            cur_seg.push_back(iq_pl.plan.get());
                        }
                        flush_all();
                        dsa_loop_active = true;
                    }
                    const auto pp32 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32, 16384u);
                    const std::vector<uint32_t> chunks = m5_idx_chunks_capped(avail_last, pp32.max_pf32_chunk);
                    std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
                    uint32_t S_total = 0;
                    for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = S_total; S_total += chunks[ci]; }

                    const uint32_t dsa_slot = dsa_q_cnt % kMqaDsa32Slots;
                    const uint32_t dsa_half = dsa_slot / 4u;
                    // CRITICAL: wait in FIFO order until this half is idle before patching or rebuilding any slot in it.
                    while (dsa_half_inflight[dsa_half]) wait_oldest_dsa_half();
                    if (!mqa_dsa32_shared_[dsa_slot]) {
                        mqa_dsa32_shared_[dsa_slot] = std::make_unique<M5CachedDsaPf32>();
                    }
                    auto& entry = *mqa_dsa32_shared_[dsa_slot];
                    if (entry.s_total != S_total || entry.hoisted_iq != use_hoisted_iq || !entry.g_plans[0]) {
                        // Drain any in-flight DSA32 half before DirectPlan::prepare() touches SCAL monitors/ring.
                        wait_all_dsa_halves();
                    }
                    if (entry.s_total != S_total || entry.hoisted_iq != use_hoisted_iq) {
                        entry.score_plans.clear();
                        entry.h_iq_plan.clear();
                        entry.h_ikw_plan.clear();
                        entry.h_pos_plan.clear();
                        entry.h_ik_chunks.clear();
                        entry.h_ik_plan_idx.clear();
                        entry.s_total = S_total;
                        entry.hoisted_iq = use_hoisted_iq;

                        auto sp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32");
                        sp->set_tpc_merge(true);
                        sp->set_tpc_lean(true);
                        sp->set_mme_merge(true);
                        auto pbs = std::make_unique<PlanBuilder>(*sp);
                        const auto h_ikw0 = pbs->alloc_addr_patch();
                        const auto h_pos0 = pbs->alloc_addr_patch();
                        entry.h_ikw_plan.push_back(h_ikw0);
                        entry.h_pos_plan.push_back(h_pos0);

                        SobHandle s_cur{};
                        AddrPatchHandle cur_h_iq{};
                        if (use_hoisted_iq) {
                            cur_h_iq = pbs->alloc_addr_patch();
                            entry.h_iq_plan.push_back(cur_h_iq);
                        } else {
                            entry.h_x_attn = pbs->alloc_addr_patch();
                            entry.h_qn_w = pbs->alloc_addr_patch();
                            entry.h_qn_b = pbs->alloc_addr_patch();
                            entry.h_wq = pbs->alloc_addr_patch();
                            const auto s_qin = pbs->alloc_sob();
                            DirectTpcTensor t_qin[4] = {
                                tpc_tensor_2d(sc_.x_attn + uint64_t(off_t) * H * 2ull, DType::BF16, H, 32u),
                                tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
                                tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
                                tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 32u),
                            };
                            const AddrPatchHandle qinh[4] = {entry.h_x_attn, entry.h_qn_w, entry.h_qn_b, AddrPatchHandle{}};
                            pbs->tpc(k_.layernorm, t_qin, s_idx_eps, {32u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_qin, 0xa, qinh);
                            const auto s_iq = pbs->alloc_sob();
                            const std::array<AddrPatchHandle, 4> wqh = {AddrPatchHandle{}, entry.h_wq, AddrPatchHandle{}, AddrPatchHandle{}};
                            pbs->mme(require_mme("m5_t32_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq, wqh);
                            s_cur = s_iq;
                        }
                        const uint64_t iq_def_addr = use_hoisted_iq ? (iq_sram.iq_all + uint64_t(off_t) * 512ull * 2ull) : sc_.idx_iq;

                        const uint32_t kMaxPf32PpChunks = pp32.enabled ? 32u : 15u;
                        AddrPatchHandle cur_h_ikw = h_ikw0;
                        AddrPatchHandle cur_h_pos = h_pos0;
                        for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxPf32PpChunks) {
                            const uint32_t m = uint32_t(std::min<size_t>(kMaxPf32PpChunks, chunks.size() - c_begin));
                            const bool is_first = (c_begin == 0u);
                            const bool is_last = (c_begin + m == chunks.size());
                            const SobHandle s_init = is_first ? s_cur : SobHandle{};
                            if (!is_first) {
                                pbs.reset();
                                sp->prepare();
                                entry.score_plans.push_back(std::move(sp));
                                sp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32_sc");
                                sp->set_tpc_merge(true);
                                sp->set_tpc_lean(true);
                                sp->set_mme_merge(true);
                                pbs = std::make_unique<PlanBuilder>(*sp);
                                cur_h_ikw = pbs->alloc_addr_patch();
                                cur_h_pos = pbs->alloc_addr_patch();
                                entry.h_ikw_plan.push_back(cur_h_ikw);
                                entry.h_pos_plan.push_back(cur_h_pos);
                                if (use_hoisted_iq) {
                                    cur_h_iq = pbs->alloc_addr_patch();
                                    entry.h_iq_plan.push_back(cur_h_iq);
                                }
                            }
                            if (pp32.enabled && m >= 2u) {
                                // M5-P1.3: Certified 4-SOB parity-isolated (fence 3 vs 2) SRAM ping-pong.
                                const SobHandle sob_m[2] = {pbs->alloc_sob(), pbs->alloc_sob()};
                                const SobHandle sob_r[2] = {
                                    (m > 2u) ? pbs->alloc_sob() : SobHandle{},
                                    (m > 3u) ? pbs->alloc_sob() : SobHandle{},
                                };
                                const SobHandle s_done = is_last ? pbs->alloc_sob() : SobHandle{};
                                auto emit_m = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const auto h_c = pbs->alloc_addr_patch();
                                    entry.h_ik_chunks.push_back(h_c);
                                    entry.h_ik_plan_idx.push_back(entry.score_plans.size());
                                    const std::array<AddrPatchHandle, 4> sch = {cur_h_iq, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                                    pbs->mme(require_mme("m5_pf32_idx_sc_" + std::to_string(csz)),
                                             iq_def_addr, ik_addr + uint64_t(ok) * 128ull * 2ull,
                                             pp32.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], sch, 0u, fb);
                                };
                                auto emit_t = [&](uint32_t w_i) {
                                    const uint32_t bi = w_i & 1u;
                                    const int fb = (bi == 0u) ? 3 : 2;
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(pp32.buf[bi], DType::F32, csz, cfg_.index_heads, 32u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(off_t) * 132ull * 2ull, DType::BF16, 132u, 32u),
                                        tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                                           {csz, 32u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                                           {csz / 128u, 32u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                                    };
                                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                                    pbs->tpc(k_.idx_score, t_is, s_idx_p, {(csz / 256u) * 32u, 1, 1, 1, 1}, 0, 24u,
                                             sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, ish, {}, fb);
                                };
                                emit_m(0u);
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    if (w_i + 1u < m) emit_m(w_i + 1u);
                                    emit_t(w_i);
                                }
                                s_cur = s_done;
                            } else {
                                SobHandle sc_l = s_init;
                                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                                    const uint32_t csz = chunks[c_begin + w_i];
                                    const uint32_t ok = chunk_offs[c_begin + w_i];
                                    const uint64_t raw_buf = pp32.enabled ? pp32.buf[0] : sc_.idx_raw_f32;
                                    const auto h_c = pbs->alloc_addr_patch();
                                    entry.h_ik_chunks.push_back(h_c);
                                    entry.h_ik_plan_idx.push_back(entry.score_plans.size());
                                    const auto s_raw = pbs->alloc_sob();
                                    const std::array<AddrPatchHandle, 4> sch = {cur_h_iq, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                                    pbs->mme(require_mme("m5_pf32_idx_sc_" + std::to_string(csz)),
                                             iq_def_addr, ik_addr + uint64_t(ok) * 128ull * 2ull,
                                             raw_buf, sc_l, s_raw, sch);
                                    const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbs->alloc_sob() : SobHandle{};
                                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                                    DirectTpcTensor t_is[5] = {
                                        tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 32u),
                                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(off_t) * 132ull * 2ull, DType::BF16, 132u, 32u),
                                        tpc_tensor_1d(p_sub_addr, DType::I32, 1u),
                                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                                           {csz, 32u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                                           {csz / 128u, 32u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                                    };
                                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                                    pbs->tpc(k_.idx_score, t_is, s_idx_p, {(csz / 256u) * 32u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc, 0xa, ish);
                                    sc_l = s_sc;
                                }
                                s_cur = sc_l;
                            }
                        }
                        {
                            DirectTpcTensor t_sqz[2] = {
                                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 32u),
                                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 32u),
                            };
                            pbs->tpc(k_.idx_topk2048_pf_sqz, t_sqz, {}, {32u, 1, 1, 1, 1}, 0, 24u, s_cur, SobHandle{});
                        }
                        pbs.reset();
                        sp->prepare();
                        entry.score_plans.push_back(std::move(sp));
                    }
                    if (!entry.g_plans[0]) {
                        const uint64_t bank_stride = 256ull * 2048ull * 8ull * 2ull;
                        for (uint32_t g_pair = 0; g_pair < 2u; ++g_pair) {
                            auto gp = make_plan("pf_b" + std::to_string(b) + "_mqa_dsa32_g");
                            gp->set_tpc_lean(true);
                            PlanBuilder pbg(*gp);
                            SobHandle s_sm0{};
                            for (uint32_t gi = 0; gi < 2u; ++gi) {
                                const uint32_t g = g_pair * 2u + gi;
                                const uint32_t tg = g * 8u;
                                const uint64_t k_bank = sc_.mqa_k_sel + uint64_t(gi) * bank_stride;
                                const uint64_t v_bank = sc_.mqa_v_sel + uint64_t(gi) * bank_stride;
                                entry.h_k[g_pair][gi] = pbg.alloc_addr_patch();
                                entry.h_v[g_pair][gi] = pbg.alloc_addr_patch();
                                entry.h_pos_sm[g_pair][gi] = pbg.alloc_addr_patch();
                                const auto s_gt = pbg.alloc_sob();
                                DirectTpcTensor t_gt[5] = {
                                    tpc_tensor_2d(k_addr, DType::BF16, D, kv_cap_),
                                    tpc_tensor_2d(v_addr, DType::BF16, D, kv_cap_),
                                    tpc_tensor_2d(sc_.idx_sel_i32 + uint64_t(tg) * 2048ull * 4ull, DType::I32, 2048u, 8u),
                                    tpc_tensor_3d(k_bank, DType::BF16, D, 2048u, 8u),
                                    tpc_tensor_3d(v_bank, DType::BF16, D, 2048u, 8u),
                                };
                                const AddrPatchHandle gth[5] = {entry.h_k[g_pair][gi], entry.h_v[g_pair][gi],
                                                                AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
                                // gi==0: gather(0) starts immediately. gi==1: gather(1) waits softmax(0) so it
                                // overlaps PV(0) (bank 1 is disjoint from bank 0).
                                pbg.tpc(k_.mqa_gather_kv, t_gt, {}, {128u * 8u, 1, 1, 1, 1}, 0, 24u,
                                        gi == 0u ? SobHandle{} : s_sm0, s_gt, 0xa, gth);
                                // Wave V2.1b: one 3D batched QK (B=8 tokens) replaces the 8 per-token MMEs.
                                entry.h_q[g_pair][gi] = pbg.alloc_addr_patch();
                                const auto s_qk = pbg.alloc_sob();
                                pbg.mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 8u, "qk", 2048u)),
                                        sc_.mqa_q + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull,
                                        k_bank, sc_.mqa_scores_f32, s_gt, s_qk,
                                        {entry.h_q[g_pair][gi], AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}},
                                        0u, (gi == 1u) ? 2 : -1);
                                const auto s_sm = pbg.alloc_sob();
                                DirectTpcTensor t_sm[3] = {
                                    tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc * 8u, 1u),
                                    tpc_tensor_1d(p_sub_addr + uint64_t(tg) * 256ull, DType::I32, 1u),
                                    tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc * 8u, 1u),
                                };
                                const AddrPatchHandle smh[3] = {AddrPatchHandle{}, entry.h_pos_sm[g_pair][gi], AddrPatchHandle{}};
                                pbg.tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc * 8u, 1, 1, 1, 1}, 0, 24u, s_qk, s_sm, 0xa, smh);
                                if (gi == 0u) s_sm0 = s_sm;
                                // Wave V2.1b: one 3D batched PV (B=8 tokens) replaces the 8 per-token MMEs.
                                entry.h_o[g_pair][gi] = pbg.alloc_addr_patch();
                                pbg.mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 8u, "pv", 2048u)),
                                        sc_.mqa_probs_bf16, v_bank,
                                        sc_.mqa_o + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull,
                                        s_sm, SobHandle{},
                                        {AddrPatchHandle{}, AddrPatchHandle{}, entry.h_o[g_pair][gi], AddrPatchHandle{}});
                            }
                            gp->prepare();
                            entry.g_plans[g_pair] = std::move(gp);
                        }
                    }
                    if (cap_pf_ticks) {
                        for (size_t si = 0; si < entry.score_plans.size(); ++si) {
                            entry.score_plans[si]->rebind_tick_slots(
                                "pf_b" + std::to_string(b) + (si == 0u ? "_mqa_dsa32" : "_mqa_dsa32_sc"));
                        }
                        for (uint32_t g_pair = 0; g_pair < 2u; ++g_pair) {
                            entry.g_plans[g_pair]->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_dsa32_g");
                        }
                    }
                    if (use_hoisted_iq) {
                        const uint64_t iq_sub = iq_sram.iq_all + uint64_t(off_t) * 512ull * 2ull;
                        for (size_t si = 0; si < entry.score_plans.size(); ++si) {
                            patch_addr(*entry.score_plans[si], entry.h_iq_plan[si], iq_sub);
                        }
                    } else {
                        patch_addr(*entry.score_plans[0], entry.h_x_attn, sc_.x_attn + uint64_t(off_t) * H * 2ull);
                        patch_addr(*entry.score_plans[0], entry.h_qn_w, w.idx_q_norm_w);
                        patch_addr(*entry.score_plans[0], entry.h_qn_b, w.idx_q_norm_b);
                        patch_addr(*entry.score_plans[0], entry.h_wq, w.idx_wq);
                    }
                    for (size_t si = 0; si < entry.score_plans.size(); ++si) {
                        patch_addr(*entry.score_plans[si], entry.h_ikw_plan[si], sc_.idx_ikw + uint64_t(off_t) * 132ull * 2ull);
                        patch_addr(*entry.score_plans[si], entry.h_pos_plan[si], p_sub_addr);
                    }
                    uint32_t off_k = 0;
                    for (size_t ci = 0; ci < chunks.size(); ++ci) {
                        patch_addr(*entry.score_plans[entry.h_ik_plan_idx[ci]], entry.h_ik_chunks[ci],
                                   ik_addr + uint64_t(off_k) * 128ull * 2ull);
                        off_k += chunks[ci];
                    }
                    for (const auto& sp : entry.score_plans) dsa_half_plans[dsa_half].push_back(sp.get());
                    for (uint32_t g_pair = 0; g_pair < 2u; ++g_pair) {
                        for (uint32_t gi = 0; gi < 2u; ++gi) {
                            const uint32_t tg = (g_pair * 2u + gi) * 8u;
                            patch_addr(*entry.g_plans[g_pair], entry.h_k[g_pair][gi], k_addr);
                            patch_addr(*entry.g_plans[g_pair], entry.h_v[g_pair][gi], v_addr);
                            patch_addr(*entry.g_plans[g_pair], entry.h_pos_sm[g_pair][gi], p_sub_addr + uint64_t(tg) * 256ull);
                            patch_addr(*entry.g_plans[g_pair], entry.h_q[g_pair][gi],
                                       sc_.mqa_q + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull);
                            patch_addr(*entry.g_plans[g_pair], entry.h_o[g_pair][gi],
                                       sc_.mqa_o + uint64_t(off_t + tg) * uint64_t(mq_loc) * 2ull);
                        }
                        dsa_half_plans[dsa_half].push_back(entry.g_plans[g_pair].get());
                    }
                    // 2x4-slot ping-pong over mqa_dsa32_shared_[8]: submit completed half async while patching the other.
                    ++dsa_q_cnt;
                    if ((dsa_slot & 3u) == 3u || off_t + 32u >= T_valid) {
                        submit_dsa_half(dsa_half);
                    }
                }
                // Flush every 4 sub-slots on T>128 for Dense32 only (DSA32 ring-buffers 8 sub-slots).
                if (avail_last <= cfg_.index_topk && T > 128u && sub == 3u && (off_t + 32u < T_valid)) {
                    flush_all();
                }
            }
            flush_dsa_pending();

            if (mqa_wo_inf) flush_all();
            auto& mo = pc.mqa_wo;
            if (cap_pf_ticks) mo.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mqa_wo");
            patch_addr(*mo.plan, mo.h_wo, w.mqa_wo);
            if (!is_tp) {
                patch_addr(*mo.plan, mo.h_s_in, s_in);
                patch_addr(*mo.plan, mo.h_attn_wl, w.attn_write_logit);
                patch_addr(*mo.plan, mo.h_attn_ret, w.attn_ret_logit);
                patch_addr(*mo.plan, mo.h_s_mid, s_mid);
            }
            cur_seg.push_back(mo.plan.get());
            mqa_wo_inf = true;

            if (is_tp) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), sc_.upd_a, sc_.ar_recv, size_t(T) * H, false, 0ull});
                cur_seg.clear();
                const int ap = mix_ar_ping & 1;
                mix_ar_ping = ap ^ 1;
                if (mix_ar_inf[ap]) flush_all();
                auto& wp = pc.mix_post_ar[ap];
                if (cap_pf_ticks) wp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_mix_post_ar");
                patch_addr(*wp.plan, wp.h_s_in, s_in);
                patch_addr(*wp.plan, wp.h_wl, w.attn_write_logit);
                patch_addr(*wp.plan, wp.h_ret, w.attn_ret_logit);
                patch_addr(*wp.plan, wp.h_s_out, s_mid);
                cur_seg.push_back(wp.plan.get());
                mix_ar_inf[ap] = true;
                if (used_dense32) flush_all();
            } else if (used_dense32) {
                flush_all();
            }
        }

        if (cfg_.ffn_types[b] == M5FfnKind::None) {
            cur_streams = s_mid;
            alt_streams = s_in;
        } else if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            const int dp = dense_ping & 1;
            dense_ping = dp ^ 1;
            if (dense_inf[dp]) flush_all();
            auto& df = pc.dense_ffn[dp];
            if (cap_pf_ticks) df.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_dense");
            patch_addr(*df.plan, df.h_s_mid, s_mid);
            patch_addr(*df.plan, df.h_ffn_rl, w.ffn_read_logit);
            patch_addr(*df.plan, df.h_ffn_norm, w.ffn_norm);
            patch_addr(*df.plan, df.h_w1, w.ffn_w1);
            patch_addr(*df.plan, df.h_w1_sc, w.ffn_w1_sc);
            patch_addr(*df.plan, df.h_w2, w.ffn_w2);
            if (!is_tp) {
                patch_addr(*df.plan, df.h_ffn_wl, w.ffn_write_logit);
                patch_addr(*df.plan, df.h_ffn_ret, w.ffn_ret_logit);
                patch_addr(*df.plan, df.h_s_out, s_in);
            }
            cur_seg.push_back(df.plan.get());
            dense_inf[dp] = true;

            if (is_tp) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), sc_.upd_a, sc_.ar_recv, size_t(T) * H, false, 0ull});
                cur_seg.clear();
                const int dap = dense_ar_ping & 1;
                dense_ar_ping = dap ^ 1;
                if (dense_ar_inf[dap]) flush_all();
                auto& wp = pc.dense_post_ar[dap];
                if (cap_pf_ticks) wp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_dense_post_ar");
                patch_addr(*wp.plan, wp.h_s_in, s_mid);
                patch_addr(*wp.plan, wp.h_wl, w.ffn_write_logit);
                patch_addr(*wp.plan, wp.h_ret, w.ffn_ret_logit);
                patch_addr(*wp.plan, wp.h_s_out, s_in);
                cur_seg.push_back(wp.plan.get());
                dense_ar_inf[dap] = true;
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        } else {
            if (!moe_pre_already_queued) {
                if (moe_pre_inf) flush_all();
                auto& mp = pc.moe_sram_pre;
                if (cap_pf_ticks) mp.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_moe_pre");
                patch_addr(*mp.plan, mp.h_s_mid, s_mid);
                patch_addr(*mp.plan, mp.h_ffn_rl, w.ffn_read_logit);
                patch_addr(*mp.plan, mp.h_ffn_norm, w.ffn_norm);
                patch_addr(*mp.plan, mp.h_down, w.moe_down);
                if (is_tp) {
                    patch_addr(*mp.plan, mp.h_sh_w1, w.sh_w1);
                    patch_addr(*mp.plan, mp.h_sh_w1_sc, w.sh_w1_sc);
                    patch_addr(*mp.plan, mp.h_sh_w2, w.sh_w2);
                }
                cur_seg.push_back(mp.plan.get());
                moe_pre_inf = true;
            }

            if (!cur_seg.empty()) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
                cur_seg.clear();
            }
            if (!moe_host_prepared) {
                run_tp_segments_with_host_work(tp_segs, [&]() {
                    moe_ok = prepare_sram_moe_host(b, T, sram_host_.top_idx_host.data(), T_valid, moe_prep);
                    moe_host_prepared = true;
                });
            } else {
                run_tp_segments(tp_segs);
            }
            tp_segs.clear();
            clear_all_inflight();
            if (moe_ok) {
                commit_sram_moe_device(moe_prep, cur_seg);
            }
            if (is_tp) {
                tp_segs.push_back(TpSegment{std::move(cur_seg), sc_.ar_send, sc_.ar_recv, size_t(T) * ar_moe_dim, false, 0ull});
                cur_seg.clear();
                auto& ma = pc.moe_post_ar;
                if (cap_pf_ticks) ma.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_moe_post_ar");
                patch_addr(*ma.plan, ma.h_moe_norm, w.moe_norm);
                patch_addr(*ma.plan, ma.h_moe_up, w.moe_up);
                patch_addr(*ma.plan, ma.h_s_mid, s_mid);
                patch_addr(*ma.plan, ma.h_ffn_wl, w.ffn_write_logit);
                patch_addr(*ma.plan, ma.h_ffn_ret, w.ffn_ret_logit);
                patch_addr(*ma.plan, ma.h_s_out, s_in);
                cur_seg.push_back(ma.plan.get());
                moe_post_inf = true;
            } else {
                auto& ms = pc.moe_sram_post;
                if (cap_pf_ticks) ms.plan->rebind_tick_slots("pf_b" + std::to_string(b) + "_moe_post");
                patch_addr(*ms.plan, ms.h_moe_up, w.moe_up);
                patch_addr(*ms.plan, ms.h_sh_w1, w.sh_w1);
                patch_addr(*ms.plan, ms.h_sh_w1_sc, w.sh_w1_sc);
                patch_addr(*ms.plan, ms.h_sh_w2, w.sh_w2);
                patch_addr(*ms.plan, ms.h_s_mid, s_mid);
                patch_addr(*ms.plan, ms.h_ffn_wl, w.ffn_write_logit);
                patch_addr(*ms.plan, ms.h_ffn_ret, w.ffn_ret_logit);
                patch_addr(*ms.plan, ms.h_s_out, s_in);
                cur_seg.push_back(ms.plan.get());
                moe_post_inf = true;
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        }
    }
    const bool do_lmhead = want_argmax || (want_logits && out_logits != nullptr);
    if (do_lmhead) {
        patch_addr(*pc.lmhead_last_plan.plan, pc.lmhead_last_plan.h_streams, cur_streams);
        patch_addr(*pc.lmhead_last_plan.plan, pc.lmhead_last_plan.h_h_last,
                   sc_.h_final + uint64_t(T_valid - 1u) * H * 2ull);
        cur_seg.push_back(pc.lmhead_last_plan.plan.get());
    } else if (want_h_final) {
        patch_addr(*pc.h_final_plan.plan, pc.h_final_plan.h_streams, cur_streams);
        cur_seg.push_back(pc.h_final_plan.plan.get());
    }

    flush_all();

    if (cap_pf_ticks) {
        const auto pf_t1 = std::chrono::steady_clock::now();
        last_pf_tick_chunk_ms_ = std::chrono::duration<double, std::milli>(pf_t1 - pf_t0).count();
        auto evs = rt_->collect_device_ticks();
        for (auto& e : evs) {
            if (e.plan_tag.rfind("pf_", 0) == 0) last_pf_tick_events_.push_back(std::move(e));
        }
        if (!last_pf_tick_events_.empty()) {
            uint32_t base_t = last_pf_tick_events_[0].t_start_min;
            for (const auto& e : last_pf_tick_events_) {
                if (static_cast<int32_t>(e.t_start_min - base_t) < 0) base_t = e.t_start_min;
            }
            std::sort(last_pf_tick_events_.begin(), last_pf_tick_events_.end(),
                      [base_t](const DirectTickEvent& a, const DirectTickEvent& b) {
                          const int32_t da = static_cast<int32_t>(a.t_start_min - base_t);
                          const int32_t db = static_cast<int32_t>(b.t_start_min - base_t);
                          if (da != db) return da < db;
                          return a.slot_index < b.slot_index;
                      });
        }
    }

    slots_[sl].state_bank = b_out;
    slots_[sl].pos += T_valid;

    if (want_logits && out_logits) {
        if (is_tp) {
            comm_->all_gather(sc_.logits_lo, sc_.logits_full, vocab_loc(), hcclFloat32);
            comm_->synchronize();
        }
        out_logits->resize(cfg_.vocab);
        rt_->download_sync(sc_.logits_full, out_logits->data(), size_t(cfg_.vocab) * 4u);
    }
    if (want_argmax && out_argmax) {
        if (is_tp) {
            std::vector<int32_t> nx;
            merge_distributed_argmax(1u, nx);
            *out_argmax = nx[0];
        } else {
            rt_->download_sync(sc_.arg_out, out_argmax, 4u);
        }
    }
}

M5CachedGdpWy& Mistral5Engine::ensure_gdp_wy_slot(uint32_t T, uint32_t slot) {
    if (T != 128u && T != 512u) {
        throw std::invalid_argument("mistral5: gdp_wy only supports T in {128, 512}");
    }
    const size_t ti = (T == 128u) ? 0u : 1u;
    const size_t sl = size_t(slot % kGdpWySlots);
    ScopedM5PlanPin pin(this, grp_bit_idx(kGrpGdpWy0 + uint32_t(ti)));
    if (gdp_wy_shared_[ti][sl]) return *gdp_wy_shared_[ti][sl];

    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    const uint32_t N_c = T / 16u;
    const uint32_t B_tot = N_c * gh_loc;
    const uint64_t btot64 = uint64_t(B_tot);

    const auto lay = compute_m5_gdp_wy_sram(gh_loc, T, rt_->sram_base(), rt_->sram_usable());

    const uint64_t qk_cap = 512ull * uint64_t(gh_loc) * 512ull * 4ull;
    const uint64_t db_cap = 256ull * uint64_t(gh_loc) * 512ull * 4ull;
    if (btot64 * 30720ull > qk_cap || btot64 * 16384ull > db_cap) {
        throw std::runtime_error("mistral5: gdp_wy HBM scratch exceeds gdp_prep_qk/db capacity");
    }
    const uint64_t k_bf16    = sc_.gdp_prep_qk;
    const uint64_t k_bg_bf16 = sc_.gdp_prep_qk + btot64 * 12288ull;
    const uint64_t v_b_bf16  = sc_.gdp_prep_qk + btot64 * 24576ull;
    const uint64_t g_kk_f32  = sc_.gdp_prep_db;
    const uint64_t g_qk_f32  = sc_.gdp_prep_db + btot64 * 9216ull;
    const uint64_t q_bf16    = sc_.gdp_prep_db + btot64 * 12288ull;

    uint32_t b0 = 0u;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) { b0 = b; break; }
    }
    const uint64_t s_dummy0 = ssm_slice_addr(dummy_slot_, 0, 0);

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_merge(true);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };

    auto wy = std::make_unique<M5CachedGdpWy>();
    wy->T = T;

    // Stage 1: db_prep -> prep -> G_KK -> G_QK -> solve_init -> Variant S (3->6->12->24->48) -> W -> U0
    {
        auto pl = make_plan("pf_gdp_wy_s1");
        PlanBuilder pb(*pl);
        wy->h_db = pb.alloc_addr_patch();
        wy->h_qkv_c = pb.alloc_addr_patch();
        wy->h_a_log = pb.alloc_addr_patch();
        wy->h_dt_bias = pb.alloc_addr_patch();
        const auto s_db = pb.alloc_sob();
        {
            DirectTpcTensor tdb[4] = {
                tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                tpc_tensor_1d(bw_[b0].gdp_a_log, DType::F32, gh_loc),
                tpc_tensor_1d(bw_[b0].gdp_dt_bias, DType::F32, gh_loc),
                tpc_tensor_3d(lay.db_act_f32, DType::F32, 128u, 16u, N_c),
            };
            const AddrPatchHandle dbph[4] = {
                wy->h_db, wy->h_a_log, wy->h_dt_bias, AddrPatchHandle{}
            };
            pb.tpc(k_.gdp_wy_db_prep, tdb, {}, {N_c, 1u, 1u, 1u, 1u}, 0u, std::min(N_c, 24u), SobHandle{}, s_db, 0xa, dbph);
        }
        const auto s_prep = pb.alloc_sob();
        {
            DirectTpcTensor tp[9] = {
                tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                tpc_tensor_3d(lay.db_act_f32, DType::F32, 128u, 16u, N_c),
                tpc_tensor_3d(k_bf16, DType::BF16, 128u, 48u, B_tot),
                tpc_tensor_3d(q_bf16, DType::BF16, 128u, 16u, B_tot),
                tpc_tensor_3d(k_bg_bf16, DType::BF16, 128u, 48u, B_tot),
                tpc_tensor_3d(v_b_bf16, DType::BF16, 128u, 24u, B_tot),
                tpc_tensor_3d(lay.g_beta_f32, DType::F32, 64u, 3u, B_tot),
                tpc_tensor_3d(lay.q_gam_bf16, DType::BF16, 128u, 16u, B_tot),
                tpc_tensor_3d(lay.k_end_bf16, DType::BF16, 128u, 48u, B_tot),
            };
            const AddrPatchHandle pph[9] = {
                wy->h_qkv_c, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                AddrPatchHandle{}
            };
            const uint32_t s_hl[1] = {gh_loc};
            pb.tpc(k_.gdp_wy_prep, tp, s_hl, {B_tot, 1u, 1u, 1u, 1u}, 0u, 24u, s_db, s_prep, 0xa, pph);
        }
        const auto s_gkk = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_wy(B_tot, "gkk")), k_bf16, k_bf16, g_kk_f32, s_prep, s_gkk);
        const auto s_gqk = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_wy(B_tot, "gqk")), q_bf16, k_bf16, g_qk_f32, s_gkk, s_gqk);

        SobHandle s_cur = pb.alloc_sob();
        {
            DirectTpcTensor ti[7] = {
                tpc_tensor_3d(g_kk_f32, DType::F32, 48u, 48u, B_tot),
                tpc_tensor_3d(g_qk_f32, DType::F32, 48u, 16u, B_tot),
                tpc_tensor_3d(lay.db_act_f32, DType::F32, 128u, 16u, N_c),
                tpc_tensor_3d(lay.m_qk_bf16, DType::BF16, 48u, 16u, B_tot),
                tpc_tensor_3d(lay.wy_mat_a, DType::BF16, 48u, 48u, B_tot),
                tpc_tensor_3d(lay.wy_t_a, DType::BF16, 48u, 48u, B_tot),
                tpc_tensor_3d(lay.wy_mat_o, DType::BF16, 48u, 48u, B_tot),
            };
            const uint32_t s_hl[1] = {gh_loc};
            pb.tpc(k_.gdp_wy_solve_init, ti, s_hl, {B_tot, 1u, 1u, 1u, 1u}, 0u, 24u, s_gqk, s_cur);
        }

        const uint32_t cur_ks[4] = {3u, 6u, 12u, 24u};
        const auto& tmpl_mm48 = require_mme(m5_mme_wy(B_tot, "mm48"));
        for (int lvl = 0; lvl < 4; ++lvl) {
            const uint64_t t_in = (lvl & 1) ? lay.wy_t_b : lay.wy_t_a;
            const uint64_t t_out = (lvl & 1) ? lay.wy_t_a : lay.wy_t_b;
            const auto s_z = pb.alloc_sob();
            pb.mme(tmpl_mm48, lay.wy_mat_o, t_in, lay.wy_mat_z, s_cur, s_z);
            const auto s_r = pb.alloc_sob();
            {
                DirectTpcTensor td[4] = {
                    tpc_tensor_3d(lay.wy_mat_z, DType::BF16, 48u, 48u, B_tot),
                    tpc_tensor_3d(lay.wy_mat_a, DType::BF16, 48u, 48u, B_tot),
                    tpc_tensor_3d(lay.wy_mat_r, DType::BF16, 48u, 48u, B_tot),
                    tpc_tensor_3d(lay.wy_mat_o, DType::BF16, 48u, 48u, B_tot),
                };
                const uint32_t s_ck[1] = {cur_ks[lvl]};
                pb.tpc(k_.gdp_wy_dbl_step, td, s_ck, {48u, B_tot, 1u, 1u, 1u}, 1u, 24u, s_z, s_r);
            }
            const auto s_next = pb.alloc_sob();
            pb.mme(tmpl_mm48, t_in, lay.wy_mat_r, t_out, s_r, s_next);
            s_cur = s_next;
        }
        const auto s_w = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_wy(B_tot, "w")), lay.wy_t_a, k_bg_bf16, lay.w_bf16, s_cur, s_w);
        pb.mme(require_mme(m5_mme_wy(B_tot, "u0")), lay.wy_t_a, v_b_bf16, lay.u0_f32, s_w, SobHandle{});
        pl->prepare();
        wy->s1_plan = std::move(pl);
    }

    // Stage 2: sequential chunk loop in 48 MiB SRAM (T=128: 1 plan x 8 chunks; T=512: 2 plans x 16 chunks)
    const uint32_t chunks_per_plan = (T == 128u) ? 8u : 16u;
    const auto& tmpl_p = require_mme(m5_mme_wy(gh_loc, "p"));
    const auto& tmpl_yi_inter = require_mme(m5_mme_wy(gh_loc, "yinter"));
    const auto& tmpl_ds = require_mme(m5_mme_wy(gh_loc, "ds_ta"));

    for (uint32_t c_beg = 0u; c_beg < N_c; c_beg += chunks_per_plan) {
        const uint32_t c_end = std::min(N_c, c_beg + chunks_per_plan);
        auto pl = make_plan("pf_gdp_wy_s2");
        PlanBuilder pb(*pl);
        SobHandle s_prev{};
        if (c_beg == 0u) {
            wy->h_ssm_in = pb.alloc_addr_patch();
            s_prev = pb.alloc_sob();
            DirectTpcTensor tl[5] = {
                tpc_tensor_3d(s_dummy0, DType::F32, 128u, 64u, gh_loc),
                tpc_tensor_3d(lay.ds_f32, DType::F32, 128u, 64u, gh_loc),
                tpc_tensor_3d(lay.g_beta_f32, DType::F32, 64u, 3u, gh_loc),
                tpc_tensor_3d(lay.s_f32[0], DType::F32, 128u, 64u, gh_loc),
                tpc_tensor_3d(lay.s_bf16, DType::BF16, 128u, 64u, gh_loc),
            };
            const uint32_t m0[1] = {0u};
            const AddrPatchHandle lh[5] = {wy->h_ssm_in, AddrPatchHandle{}, AddrPatchHandle{},
                                           AddrPatchHandle{}, AddrPatchHandle{}};
            pb.tpc(k_.gdp_wy_s2_upd, tl, m0, {64u * gh_loc, 1u, 1u, 1u, 1u}, 0u, 24u, SobHandle{}, s_prev, 0xa, lh);
        }
        for (uint32_t c = c_beg; c < c_end; ++c) {
            const uint64_t ch = uint64_t(c) * uint64_t(gh_loc);
            const uint64_t w_c       = lay.w_bf16      + ch * 12288ull;
            const uint64_t q_gam_c   = lay.q_gam_bf16  + ch * 4096ull;
            const uint64_t u0_c      = lay.u0_f32      + ch * 12288ull;
            const uint64_t u_t_c     = lay.u_t_bf16    + ch * 6144ull;
            const uint64_t y_inter_c = lay.y_inter_f32 + ch * 4096ull;
            const uint64_t k_end_c   = lay.k_end_bf16  + ch * 12288ull;
            const uint64_t g_beta_c  = lay.g_beta_f32  + ch * 768ull;
            const bool is_last_plan = (c + 1u == c_end);
            const bool is_last_all  = (c + 1u == N_c);

            const auto s_p = pb.alloc_sob();
            const auto s_u = pb.alloc_sob();
            const auto s_ds = pb.alloc_sob();
            const SobHandle s_upd = is_last_plan ? SobHandle{} : pb.alloc_sob();

            // MME_A (waits s_prev, signals s_p) + MME_B (appended in-order, signals s_ds).
            pb.mme(tmpl_p, w_c, lay.s_bf16, lay.p_f32, s_prev, s_p);
            pb.mme(tmpl_yi_inter, q_gam_c, lay.s_bf16, y_inter_c, SobHandle{}, s_ds);

            // TPC_1 runs in parallel with MME_B.
            {
                DirectTpcTensor tu[3] = {
                    tpc_tensor_3d(u0_c, DType::F32, 64u, 48u, gh_loc),
                    tpc_tensor_3d(lay.p_f32, DType::F32, 64u, 48u, gh_loc),
                    tpc_tensor_3d(u_t_c, DType::BF16, 128u, 24u, gh_loc),
                };
                pb.tpc(k_.gdp_wy_s2_u, tu, {}, {24u * gh_loc, 1u, 1u, 1u, 1u}, 0u, 24u, s_p, s_u);
            }

            // MME_C runs after MME_B finishes reading s_bf16 and TPC_1 finishes writing u_t_c.
            pb.mme(tmpl_ds, u_t_c, k_end_c, lay.ds_f32, s_u, s_ds);

            // TPC_2 waits for BOTH MME_B (2) and MME_C (2) -> total 4 credits on s_ds.
            {
                if (is_last_all) wy->h_ssm_out = pb.alloc_addr_patch();
                const uint64_t s_in_addr = lay.s_f32[c & 1u];
                const uint64_t s_out_addr = is_last_all ? s_dummy0 : lay.s_f32[(c + 1u) & 1u];
                DirectTpcTensor td[5] = {
                    tpc_tensor_3d(s_in_addr, DType::F32, 128u, 64u, gh_loc),
                    tpc_tensor_3d(lay.ds_f32, DType::F32, 128u, 64u, gh_loc),
                    tpc_tensor_3d(g_beta_c, DType::F32, 64u, 3u, gh_loc),
                    tpc_tensor_3d(s_out_addr, DType::F32, 128u, 64u, gh_loc),
                    tpc_tensor_3d(lay.s_bf16, DType::BF16, 128u, 64u, gh_loc),
                };
                const uint32_t m1[1] = {1u};
                const AddrPatchHandle dh[5] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{},
                                               is_last_all ? wy->h_ssm_out : AddrPatchHandle{},
                                               AddrPatchHandle{}};
                pb.tpc(k_.gdp_wy_s2_upd, td, m1, {64u * gh_loc, 1u, 1u, 1u, 1u}, 0u, 24u, s_ds, s_upd, 0xa, dh);
            }
            s_prev = s_upd;
        }
        pl->prepare();
        wy->s2_plans.push_back(std::move(pl));
    }

    // Post-loop: Y_intra = M_QK @ U -> y_out = y_inter + y_intra directly into sc_.y_gdp
    {
        auto pl = make_plan("pf_gdp_wy_post");
        PlanBuilder pb(*pl);
        wy->h_y_out = pb.alloc_addr_patch();
        const auto s_yi = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_wy(B_tot, "yi_nt")), lay.m_qk_bf16, lay.u_t_bf16, lay.y_intra_f32, SobHandle{}, s_yi);
        DirectTpcTensor to[3] = {
            tpc_tensor_3d(lay.y_inter_f32, DType::F32, 64u, 16u, B_tot),
            tpc_tensor_3d(lay.y_intra_f32, DType::F32, 64u, 16u, B_tot),
            tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
        };
        const AddrPatchHandle oh[3] = {AddrPatchHandle{}, AddrPatchHandle{}, wy->h_y_out};
        pb.tpc(k_.gdp_wy_y_out, to, {}, {gh_loc * T, 1u, 1u, 1u, 1u}, 0u, 24u, s_yi, SobHandle{}, 0xa, oh);
        pl->prepare();
        wy->post_plan = std::move(pl);
    }

    gdp_wy_shared_[ti][sl] = std::move(wy);
    return *gdp_wy_shared_[ti][sl];
}

bool Mistral5Engine::test_gdp_wy() {
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    std::mt19937 rng(20261220u);
    std::normal_distribution<float> dist_q(0.0f, 0.5f);
    std::normal_distribution<float> dist_d(0.0f, 1.0f);
    std::normal_distribution<float> dist_s(0.0f, 0.1f);

    bool all_ok = true;
    const uint32_t test_Ts[2] = {128u, 512u};
    for (uint32_t T : test_Ts) {
        const uint32_t T_pad64 = (T + 63u) & ~63u;
        const size_t qkv_n = size_t(gconv_loc) * size_t(T);
        const size_t db_n = 128u * size_t(T);
        const size_t ssm_n = 128u * 64u * size_t(gh_loc);
        const size_t y_n = 64u * size_t(gh_loc) * size_t(T);

        std::vector<uint16_t> qkv_h(qkv_n), db_h(db_n);
        std::vector<float> ssm_in_h(ssm_n);
        auto to_bf16 = [](float x) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
            return uint16_t(r >> 16);
        };
        for (size_t i = 0; i < qkv_n; ++i) qkv_h[i] = to_bf16(dist_q(rng));
        for (size_t i = 0; i < db_n; ++i) db_h[i] = to_bf16(dist_d(rng));
        for (size_t i = 0; i < ssm_n; ++i) ssm_in_h[i] = dist_s(rng);

        rt_->pdma_h2d_sync(qkv_h.data(), sc_.qkv_c, qkv_n * 2u);
        rt_->pdma_h2d_sync(db_h.data(), sc_.db, db_n * 2u);

        for (uint32_t b = 0; b < 2u; ++b) {
            if (cfg_.mixer_types[b] != M5MixerKind::GDP) continue;
            const uint32_t gi = uint32_t(gdp_idx_[b]);
            const uint64_t s_in = ssm_slice_addr(dummy_slot_, 0, gi);
            const uint64_t s_ref = ssm_slice_addr(dummy_slot_, 1, gi);
            const uint64_t s_wy = ssm_slice_addr(dummy_slot_, 2, gi);
            rt_->pdma_h2d_sync(ssm_in_h.data(), s_in, ssm_n * 4u);

            // Reference: gdp_prep_qkv -> gdp_recur_pf_f32 -> gdp_y_transpose
            DirectPlan pl_ref(*rt_);
            {
                PlanBuilder pb(pl_ref);
                const auto s_pr = pb.alloc_sob();
                DirectTpcTensor tp[6] = {
                    tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                    tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                    tpc_tensor_1d(bw_[b].gdp_a_log, DType::F32, gh_loc),
                    tpc_tensor_1d(bw_[b].gdp_dt_bias, DType::F32, gh_loc),
                    tpc_tensor_3d(sc_.gdp_prep_qk, DType::F32, 512u, T, gh_loc),
                    tpc_tensor_3d(sc_.gdp_prep_db, DType::F32, 256u, T, gh_loc),
                };
                pb.tpc(k_.gdp_prep_qkv, tp, {}, {gh_loc * T, 1u, 1u, 1u, 1u}, 0u, 24u, SobHandle{}, s_pr);
                const auto s_rc = pb.alloc_sob();
                DirectTpcTensor tr[5] = {
                    tpc_tensor_3d(s_in, DType::F32, 128u, 64u, gh_loc),
                    tpc_tensor_3d(sc_.gdp_prep_qk, DType::F32, 512u, T, gh_loc),
                    tpc_tensor_3d(sc_.gdp_prep_db, DType::F32, 256u, T, gh_loc),
                    tpc_tensor_3d(s_ref, DType::F32, 128u, 64u, gh_loc),
                    tpc_tensor_3d(sc_.gdp_y_t, DType::F32, T_pad64, 64u, gh_loc),
                };
                pb.tpc(k_.gdp_recur_pf_f32, tr, {}, {16u * gh_loc, 1u, 1u, 1u, 1u}, 0u, 24u, s_pr, s_rc);
                const uint32_t yt_grid = ((T + 3u) >> 2) * gh_loc;
                DirectTpcTensor ty[2] = {
                    tpc_tensor_3d(sc_.gdp_y_t, DType::F32, T_pad64, 64u, gh_loc),
                    tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                };
                pb.tpc(k_.gdp_y_transpose, ty, {}, {yt_grid, 1u, 1u, 1u, 1u}, 0u, std::min(yt_grid, 24u), s_rc, SobHandle{});
                pl_ref.prepare();
            }
            DirectPlan* ref_list[1] = {&pl_ref};
            rt_->run_chain(ref_list);  // warmup
            const auto tr0 = std::chrono::steady_clock::now();
            rt_->run_chain(ref_list);
            const auto tr1 = std::chrono::steady_clock::now();
            const double ref_us = std::chrono::duration<double, std::micro>(tr1 - tr0).count();

            std::vector<float> y_ref(y_n), ssm_ref(ssm_n);
            rt_->download_sync(sc_.y_gdp, y_ref.data(), y_n * 4u);
            rt_->download_sync(s_ref, ssm_ref.data(), ssm_n * 4u);

            // WY MME path
            ScopedM5PlanPin wy_pin(this, grp_bit_idx(kGrpGdpWy0 + ((T == 128u) ? 0u : 1u)));
            auto& wy = ensure_gdp_wy_slot(T, 0u);
            patch_addr(*wy.s1_plan, wy.h_db, sc_.db);
            patch_addr(*wy.s1_plan, wy.h_qkv_c, sc_.qkv_c);
            patch_addr(*wy.s1_plan, wy.h_a_log, bw_[b].gdp_a_log);
            patch_addr(*wy.s1_plan, wy.h_dt_bias, bw_[b].gdp_dt_bias);
            patch_addr(*wy.s2_plans.front(), wy.h_ssm_in, s_in);
            patch_addr(*wy.s2_plans.back(), wy.h_ssm_out, s_wy);
            patch_addr(*wy.post_plan, wy.h_y_out, sc_.y_gdp);
            std::vector<DirectPlan*> wy_list;
            wy_list.push_back(wy.s1_plan.get());
            for (auto& sp : wy.s2_plans) wy_list.push_back(sp.get());
            wy_list.push_back(wy.post_plan.get());
            rt_->run_chain(wy_list);  // warmup
            const auto tw0 = std::chrono::steady_clock::now();
            rt_->run_chain(wy_list);
            const auto tw1 = std::chrono::steady_clock::now();
            const double wy_us = std::chrono::duration<double, std::micro>(tw1 - tw0).count();

            std::vector<float> y_wy(y_n), ssm_wy(ssm_n);
            rt_->download_sync(sc_.y_gdp, y_wy.data(), y_n * 4u);
            rt_->download_sync(s_wy, ssm_wy.data(), ssm_n * 4u);

            auto check_vec = [](const std::vector<float>& a, const std::vector<float>& c, double& cos_out, double& max_d, uint64_t& bad_n) {
                double dot = 0.0, na = 0.0, nc = 0.0;
                max_d = 0.0;
                bad_n = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (!std::isfinite(a[i]) || !std::isfinite(c[i])) { ++bad_n; continue; }
                    const double av = double(a[i]), cv = double(c[i]);
                    dot += av * cv;
                    na += av * av;
                    nc += cv * cv;
                    const double d = std::abs(av - cv);
                    if (d > max_d) max_d = d;
                }
                cos_out = (na > 0.0 && nc > 0.0) ? (dot / std::sqrt(na * nc)) : 0.0;
            };

            double cos_y = 0.0, max_dy = 0.0, cos_s = 0.0, max_ds = 0.0;
            uint64_t bad_y = 0, bad_s = 0;
            check_vec(y_ref, y_wy, cos_y, max_dy, bad_y);
            check_vec(ssm_ref, ssm_wy, cos_s, max_ds, bad_s);
            const bool ok = (bad_y == 0 && bad_s == 0 && cos_y >= 0.9999 && cos_s >= 0.9999);
            if (!ok) all_ok = false;

            // Wave M5-P1: verify m5_pf_gdp_seq1 (full T + partial n_rows) vs reference gdp_recur_pf_f32
            const uint64_t s_sq = ssm_slice_addr(dummy_slot_, 3, gi);
            auto run_seq1_case = [&](uint32_t n_rows) -> bool {
                DirectPlan pl_sq(*rt_);
                {
                    PlanBuilder pb(pl_sq);
                    DirectTpcTensor ts[7] = {
                        tpc_tensor_3d(s_in, DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                        tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                        tpc_tensor_1d(bw_[b].gdp_a_log, DType::F32, gh_loc),
                        tpc_tensor_1d(bw_[b].gdp_dt_bias, DType::F32, gh_loc),
                        tpc_tensor_3d(s_sq, DType::F32, 128u, 64u, gh_loc),
                        tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                    };
                    const uint32_t s_nr[1] = {n_rows};
                    pb.tpc(k_.pf_gdp_seq1, ts, s_nr, {gh_loc, 1u, 1u, 1u, 1u}, 0u, std::min(gh_loc, 24u), SobHandle{}, SobHandle{});
                    pl_sq.prepare();
                }
                DirectPlan* sq_list[1] = {&pl_sq};
                rt_->run_chain(sq_list);  // warmup
                const auto ts0 = std::chrono::steady_clock::now();
                rt_->run_chain(sq_list);
                const auto ts1 = std::chrono::steady_clock::now();
                const double sq_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count();

                std::vector<float> y_sq(y_n), ssm_sq(ssm_n);
                rt_->download_sync(sc_.y_gdp, y_sq.data(), y_n * 4u);
                rt_->download_sync(s_sq, ssm_sq.data(), ssm_n * 4u);

                double cy = 0.0, mdy = 0.0, cs = 0.0, mds = 0.0;
                uint64_t by = 0, bs = 0;
                const size_t y_chk_n = size_t(n_rows) * 64u * gh_loc;
                std::vector<float> yr_sub(y_ref.begin(), y_ref.begin() + ptrdiff_t(y_chk_n));
                std::vector<float> ys_sub(y_sq.begin(), y_sq.begin() + ptrdiff_t(y_chk_n));
                check_vec(yr_sub, ys_sub, cy, mdy, by);
                bool sq_ok = (by == 0 && cy >= 0.99998);
                bool tail_zero = true;
                for (size_t i = y_chk_n; i < y_n; ++i) {
                    if (y_sq[i] != 0.0f) { tail_zero = false; break; }
                }
                if (n_rows == T) {
                    check_vec(ssm_ref, ssm_sq, cs, mds, bs);
                    sq_ok = sq_ok && (bs == 0 && cs >= 0.99998);
                } else {
                    sq_ok = sq_ok && tail_zero;
                }
                if (tp_rank_ == 0) {
                    std::printf("[test_gdp_seq1] tp=%d T=%u n_rows=%u b=%u: cos_y=%.7f max|dy|=%.6f bad_y=%llu | "
                                "cos_s=%.7f tail0=%d | seq1=%.1f us wy=%.1f us -> %s\n",
                                tp_world_, T, n_rows, b, cy, mdy, static_cast<unsigned long long>(by),
                                cs, tail_zero ? 1 : 0, sq_us, wy_us, sq_ok ? "PASS" : "FAIL");
                }
                return sq_ok;
            };
            const bool sq_full_ok = run_seq1_case(T);
            const uint32_t part_n = (T == 128u) ? 97u : 391u;
            const bool sq_part_ok = run_seq1_case(part_n);
            if (!sq_full_ok || !sq_part_ok) all_ok = false;

            if (tp_rank_ == 0) {
                std::printf("[test_gdp_wy] tp=%d T=%u b=%u: cos_y=%.7f max|dy|=%.6f bad_y=%llu | "
                            "cos_s=%.7f max|ds|=%.6f bad_s=%llu | ref=%.1f us wy=%.1f us (%.2fx) -> %s\n",
                            tp_world_, T, b, cos_y, max_dy, static_cast<unsigned long long>(bad_y),
                            cos_s, max_ds, static_cast<unsigned long long>(bad_s),
                            ref_us, wy_us, (wy_us > 0.0) ? (ref_us / wy_us) : 0.0,
                            ok ? "PASS" : "FAIL");
            }
        }
    }
    if (tp_rank_ == 0) {
        std::printf("[test_gdp_wy] OVERALL=%s code_pool=%.2f MiB\n",
                    all_ok ? "PASS" : "FAIL",
                    double(rt_->code_pool_used_bytes()) / (1024.0 * 1024.0));
    }
    return all_ok;
}

}  // namespace g2m
