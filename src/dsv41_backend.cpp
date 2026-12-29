// SPDX-License-Identifier: Apache-2.0
#include "g2m/dsv41_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace g2m {

Dsv41ModelBackend::Dsv41ModelBackend(Dsv41Engine& engine,
                                     int rank,
                                     int world_size,
                                     int max_slots_per_rank,
                                     int vocab_size,
                                     PrefixShmPool* prefix_pool,
                                     VisionSidecarClient* vision_client)
    : engine_(engine),
      rank_(rank),
      prefix_pool_(prefix_pool),
      vision_client_(vision_client) {
    caps_.model_family = "deepseek-v4.1-flash";
    caps_.architecture_tag = engine_.is_dp2_tp4()
                                 ? "DP2xTP4xEP8"
                                 : (engine_.tp4_dense_enabled()
                                        ? ("TP" + std::to_string(engine_.tp_size()) + "xEP" + std::to_string(world_size))
                                        : ("DP" + std::to_string(world_size) + "xEP" + std::to_string(world_size)));
    caps_.world_size = world_size;
    caps_.tp_size = engine_.tp_size();
    caps_.dp_groups = engine_.dp_groups();
    caps_.ep_size = world_size;
    caps_.max_seq_len = engine_.kv_max_pos();
    caps_.max_slots_per_rank = max_slots_per_rank;
    caps_.vocab_size = vocab_size;
    caps_.supports_paged_kv = engine_.kv_paged_enabled();
    caps_.supports_speculative_decode = engine_.dspark_enabled();
    caps_.supports_vision = engine_.bias_vl_loaded() || (vision_client_ != nullptr && vision_client_->enabled());
    caps_.supports_nvme_prefix_l2 = true;
    caps_.supports_guided_decoding = true;
}

HbmBudgetSnapshot Dsv41ModelBackend::hbm_budget_snapshot() const {
    const auto hb = engine_.hbm_breakdown();
    const auto kb = engine_.kv_budget();
    HbmBudgetSnapshot out;
    out.rank = rank_;
    out.synapse_total_bytes = hb.synapse_total_bytes;
    out.synapse_free_bytes = hb.synapse_free_bytes;
    out.weights_bytes = hb.weights_bytes;
    out.kv_fix_bytes = hb.kv_fix_bytes;
    out.kv_pool_bytes = hb.kv_pool_bytes;
    out.scratch_bytes = hb.scratch_bytes;
    out.code_pool_used_bytes = hb.code_pool_used_bytes;
    out.code_pool_cap_bytes = hb.code_pool_cap_bytes;
    out.code_pool_evictions = engine_.code_pool_eviction_count();
    out.kv_pages_total = uint64_t(std::max(0, kb.total_frames));
    out.kv_pages_used = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    out.host_kv_bytes = kb.host_private_bytes;
    return out;
}

size_t Dsv41ModelBackend::slot_position(int slot) const noexcept {
    (void)slot;
    return 0u;
}

bool Dsv41ModelBackend::can_admit_slot_tokens(size_t est_tokens) const noexcept {
    if (!engine_.kv_paged_enabled()) return true;
    const auto kb = engine_.kv_budget();
    if (kb.total_frames <= 0) return true;
    const int64_t est_pages = int64_t((est_tokens + 255u) / 256u);
    return int64_t(kb.admission_free_pages) >= est_pages;
}

void Dsv41ModelBackend::prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) {
    const auto t0 = std::chrono::steady_clock::now();
    out = PrefillChunkResult{};
    if (!req.tokens || req.n_tokens == 0u) return;
    if (req.reset_slot_first) engine_.reset_slot(req.slot);

    std::vector<VlSpan> vl_spans;
    if (req.vl_spans && req.n_vl_spans > 0u) {
        vl_spans.reserve(req.n_vl_spans);
        for (size_t i = 0; i < req.n_vl_spans; ++i) {
            VlSpan vs{};
            vs.start_pos = req.vl_spans[i].start_pos;
            vs.n_tokens = req.vl_spans[i].n_tokens;
            vs.bf16_data = req.vl_spans[i].bf16_data;
            std::memcpy(vs.sha256.data(), req.vl_spans[i].sha256, 32u);
            vl_spans.push_back(vs);
        }
        engine_.set_active_vl_spans(&vl_spans);
    }

    const std::vector<int32_t> toks(req.tokens, req.tokens + req.n_tokens);
    Dsv41StepResult step{};
    try {
        step = engine_.prefill_slot(req.slot, toks, /*dp_mode=*/false, req.want_logits, nullptr,
                                    req.want_prompt_logprobs ? &out.prompt_lps : nullptr, false);
    } catch (...) {
        if (!vl_spans.empty()) engine_.set_active_vl_spans(nullptr);
        throw;
    }
    if (!vl_spans.empty()) engine_.set_active_vl_spans(nullptr);

    out.next_token = step.next_token;
    if (req.want_logits) out.logits = std::move(step.logits);
    out.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

DecodeStepResult Dsv41ModelBackend::decode_step(const DecodeStepRequest& req) {
    const auto t0 = std::chrono::steady_clock::now();
    const Dsv41StepResult step = engine_.decode_step(req.token_id, req.position, req.copy_logits, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    DecodeStepResult out;
    out.accepted_count = 1;
    out.tokens[0] = step.next_token;
    out.logprobs[0] = 0.0f;
    out.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

int Dsv41ModelBackend::spec_depth() const noexcept {
    return engine_.dspark_enabled() ? 5 : 0;
}

bool Dsv41ModelBackend::supports_hybrid_step() const noexcept {
    return engine_.supports_hybrid_step();
}

void Dsv41ModelBackend::hybrid_step(const HybridBatchDesc& desc, HybridBatchResult& out) {
    out = HybridBatchResult{};
    if (!engine_.supports_hybrid_step()) {
        out.err = "Dsv41ModelBackend: hybrid_step unsupported on current topology/config";
        return;
    }
    if (desc.t_budget != 128 && desc.t_budget != 256) {
        out.err = "Dsv41ModelBackend: hybrid_step requires t_budget in {128, 256}";
        return;
    }
    if (desc.dec_slots.empty() || desc.dec_positions.size() != desc.dec_slots.size()) {
        out.err = "Dsv41ModelBackend: invalid decode slots/positions in HybridBatchDesc";
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = int(desc.dec_slots.size());
    const int k_ver = (B > 0 && desc.n_dec_tokens >= B) ? (desc.n_dec_tokens / B) : 1;
    Dsv41Engine::Dsv41HybridStepRequest req{};
    req.t_budget = desc.t_budget;
    req.dec_toks = desc.dec_tokens.data();
    req.dec_start_pos = desc.dec_positions.data();
    req.B_local = B;
    req.dec_slot_base = desc.dec_slots[0];
    req.k_ver_override = k_ver;
    if (!desc.pf_slots.empty() && !desc.pf_token_ptrs.empty() && !desc.pf_token_lens.empty() &&
        !desc.pf_start_offsets.empty()) {
        req.pf_slot = desc.pf_slots[0];
        req.pf_tokens = desc.pf_token_ptrs[0];
        req.pf_start_off = desc.pf_start_offsets[0];
        req.pf_n_tokens = desc.n_pf_tokens;
        req.pf_total_len = int(desc.pf_token_lens[0]);
        req.pf_reset_slot = desc.pf_reset_slot;
        req.any_rank_yoco_tail = desc.pf_is_final || ((desc.opt_mask & (1ull << 36)) != 0ull);
    }
    const auto vr = engine_.dspark_hybrid_verify_prefill_step(req);
    out.dec_next_tokens = vr.target_tokens;
    out.n_dec_out = int(out.dec_next_tokens.size());
    if (req.pf_slot >= 0 && req.pf_n_tokens > 0 && req.any_rank_yoco_tail) {
        if (desc.pf_is_final) {
            const auto pf_res = engine_.dspark_hybrid_finalize_pf_head(req.pf_slot, req.t_budget, /*copy_logits=*/false);
            out.pf_next_tokens.push_back(pf_res.next_token);
            out.n_pf_out = 1;
        }
        engine_.dspark_hybrid_seed_prefill_context(req.pf_slot, req.t_budget, req.pf_n_tokens, req.pf_start_off,
                                                   /*release_stage=*/desc.pf_is_final);
    }
    out.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.ok = true;
}

void Dsv41ModelBackend::prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) {
    (void)req;
    out = PrefixTransferResult{};
    if (!prefix_pool_ || !prefix_pool_->active()) return;
    // Full Track C radix + DevVA slab restore runs via Dsv41Engine::restore_kv_radix in the dedicated RPC path.
}

bool Dsv41ModelBackend::encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) {
    out = VisionEncodeResult{};
    if (!vision_client_ || !vision_client_->enabled() || !req.specs) {
        out.err = "Vision sidecar is not configured";
        out.http_status = 400;
        return false;
    }
    std::vector<VisionImageReqSpec> specs(req.specs, req.specs + req.n_specs);
    out.ok = vision_client_->encode_images(specs, out.spans, out.err, out.http_status, out.used_endpoint);
    return out.ok;
}

void Dsv41ModelBackend::release_slot(int slot) {
    engine_.kv_release(slot);
    engine_.reset_slot(slot);
}

void Dsv41ModelBackend::shutdown() {
    engine_.flush_kv_trace();
}

}  // namespace g2m
