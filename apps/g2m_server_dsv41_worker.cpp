// SPDX-License-Identifier: Apache-2.0
// Thin DeepSeek-V4.1-Flash worker lifecycle, chat codec, and Route 2A Dsv41ClusterBackend
// adapter plugged directly into Layer-2 g2m::ServingEngine.
#include "g2m_server_internal.hpp"
#include "g2m/host_table_residency.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/serving_supervisor.hpp"

#include "httplib/httplib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace g2m {
namespace srv_detail {

std::string format_deepseek_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                                 const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                 const std::string& tool_choice_mode, const std::string& forced_tool_name,
                                 bool parallel_tool_calls) {
    dsv41_codec::ChatEncodeOptions opt;
    opt.enable_thinking = enable_thinking;
    opt.reasoning_effort = reasoning_effort;
    opt.drop_thinking = true;
    opt.add_bos = (tok.token_id("<｜begin▁of▁sentence｜>") >= 0);
    opt.has_ds_user = (tok.token_id("<｜User｜>") >= 0);
    opt.has_ds_sys = (tok.token_id("<｜System｜>") >= 0);
    opt.has_think = (opt.has_ds_user && tok.token_id("</think>") >= 0);
    opt.tool_choice_mode = tool_choice_mode;
    opt.forced_tool_name = forced_tool_name;
    opt.parallel_tool_calls = parallel_tool_calls;
    return dsv41_codec::encode_dsv41_chat(messages, tools, response_format, opt);
}

dsv41_codec::VlEncodedChat format_deepseek_chat_vl(const ojson& messages, const ojson* tools,
                                                   const ojson* response_format, const Tokenizer& tok,
                                                   bool enable_thinking, int reasoning_effort,
                                                   const std::string& tool_choice_mode,
                                                   const std::string& forced_tool_name, bool parallel_tool_calls) {
    dsv41_codec::ChatEncodeOptions opt;
    opt.enable_thinking = enable_thinking;
    opt.reasoning_effort = reasoning_effort;
    opt.drop_thinking = true;
    opt.add_bos = (tok.token_id("<｜begin▁of▁sentence｜>") >= 0);
    opt.has_ds_user = (tok.token_id("<｜User｜>") >= 0);
    opt.has_ds_sys = (tok.token_id("<｜System｜>") >= 0);
    opt.has_think = (opt.has_ds_user && tok.token_id("</think>") >= 0);
    opt.tool_choice_mode = tool_choice_mode;
    opt.forced_tool_name = forced_tool_name;
    opt.parallel_tool_calls = parallel_tool_calls;
    return dsv41_codec::encode_dsv41_chat_vl(messages, tools, response_format, opt);
}

void publish_rank_telemetry(const Dsv41Engine& engine, int rank, ServerRpcBoard* rpc) {
    if (!rpc || rank < 0 || rank >= kMaxRanks) return;
    const auto hb = engine.hbm_breakdown();
    const KvBudgetInfo kb = engine.kv_budget();
    if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
        rpc->telemetry.rank_admit_free[rank] = kb.admission_free_pages;
        rpc->telemetry.rank_host_priv[rank] = kb.host_private_bytes;
    }
    rpc->telemetry.rank_synapse_total_bytes[rank] = hb.synapse_total_bytes;
    rpc->telemetry.rank_synapse_free_bytes[rank] = hb.synapse_free_bytes;
    rpc->telemetry.rank_code_pool_used[rank] = hb.code_pool_used_bytes;
    rpc->telemetry.rank_code_pool_cap[rank] = hb.code_pool_cap_bytes;
    rpc->telemetry.rank_code_pool_evictions[rank] = engine.code_pool_eviction_count();
    rpc->telemetry.rank_kv_pool_total_frames[rank] = uint64_t(std::max(0, kb.total_frames));
    rpc->telemetry.rank_kv_pool_used_frames[rank] = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    rpc->telemetry.rank_dp_residency_mask[rank] = engine.dp_plan_residency_mask();
    const auto pc = engine.path_coverage();
    rpc->telemetry.rank_cov_verify_b6[rank] = pc.verify_b6_steps;
    rpc->telemetry.rank_cov_verify_b12[rank] = pc.verify_b12_steps;
    rpc->telemetry.rank_cov_verify_t6[rank] = pc.verify_t6_steps;
    rpc->telemetry.rank_cov_verify_t12[rank] = pc.verify_t12_steps;
    rpc->telemetry.rank_cov_verify_t24p[rank] = pc.verify_t24p_steps;
    rpc->telemetry.rank_cov_pf_attn_fp8_sp[rank] = pc.pf_attn_fp8_sp_calls;
    rpc->telemetry.rank_cov_two_stage_lmhead[rank] = pc.two_stage_lmhead_calls;
    rpc->telemetry.rank_cov_bf16_full_lmhead[rank] = pc.bf16_full_lmhead_calls;
    rpc->telemetry.rank_telemetry_valid[rank] = 1;
}

class Dsv41ChatStreamParserAdapter final : public ChatStreamParser {
public:
    Dsv41ChatStreamParserAdapter(bool enable_thinking, bool parse_tools, uint64_t req_id,
                                 ChatStreamCallbacks cb, size_t max_tc)
        : inner_(enable_thinking, parse_tools, req_id,
                 {
                     std::move(cb.on_reasoning),
                     std::move(cb.on_content),
                     nullptr,
                     std::move(cb.on_tool_call_start),
                     std::move(cb.on_tool_call_args),
                 },
                 max_tc) {}

    void push(std::string_view chunk) override { inner_.push(chunk); }
    void finish() override { inner_.finish(); }
    bool alive() const noexcept override { return inner_.alive(); }
    bool calls_closed() const noexcept override { return inner_.calls_closed(); }
    bool saw_tool_calls() const noexcept override { return inner_.saw_tool_calls(); }

private:
    dsv41_codec::Dsv41StreamParser inner_;
};

class Dsv41ChatCodec final : public ChatCodec {
public:
    explicit Dsv41ChatCodec(int32_t think_end_id) : think_end_id_(think_end_id) {}

    std::string format_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                            const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                            const std::string& tool_choice_mode, const std::string& forced_tool_name,
                            bool parallel_tool_calls) const override {
        return format_deepseek_chat(messages, tools, response_format, tok, enable_thinking, reasoning_effort,
                                    tool_choice_mode, forced_tool_name, parallel_tool_calls);
    }

    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* response_format,
                                         const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                         const std::string& tool_choice_mode, const std::string& forced_tool_name,
                                         bool parallel_tool_calls) const override {
        auto src = format_deepseek_chat_vl(messages, tools, response_format, tok, enable_thinking, reasoning_effort,
                                           tool_choice_mode, forced_tool_name, parallel_tool_calls);
        FrontendVlEncodedChat dst;
        dst.text_parts = std::move(src.text_parts);
        dst.error = std::move(src.error);
        dst.msg_start_anchors.reserve(src.msg_start_anchors.size());
        for (const auto& a : src.msg_start_anchors) {
            dst.msg_start_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
        }
        dst.msg_end_anchors.reserve(src.msg_end_anchors.size());
        for (const auto& a : src.msg_end_anchors) {
            dst.msg_end_anchors.push_back(FrontendVlMsgAnchor{a.part_idx, a.byte_off});
        }
        dst.media_items.reserve(src.media_items.size());
        for (const auto& m : src.media_items) {
            FrontendVlMediaItem item;
            item.kind = (m.kind == dsv41_codec::VlMediaItem::Kind::Video)
                            ? FrontendVlMediaItem::Kind::Video
                            : FrontendVlMediaItem::Kind::Image;
            item.url = m.url;
            item.max_n_token = m.max_n_token;
            item.max_frames = m.max_frames;
            item.target_total_tokens = m.target_total_tokens;
            dst.media_items.push_back(std::move(item));
        }
        return dst;
    }

    bool messages_have_tool_history(const ojson& messages) const override {
        return dsv41_codec::messages_have_tool_history(messages);
    }

    bool supports_dsml_guided_tools() const noexcept override { return true; }
    bool has_calls_close_marker(std::string_view text) const override {
        return text.find(dsv41_codec::kCallsClose) != std::string_view::npos;
    }

    int32_t image_token_id() const noexcept override { return EngramTable::kImageTokenId; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return think_end_id_; }

    ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool parse_tools,
                                          uint64_t req_id, size_t max_tool_calls) const override {
        const auto p = dsv41_codec::parse_dsv41_completion(text, enable_thinking, parse_tools, req_id, max_tool_calls);
        ParsedChatCompletion out;
        out.reasoning_content = p.reasoning_content;
        out.content = p.content;
        out.calls_closed = p.calls_closed;
        out.tool_calls.reserve(p.tool_calls.size());
        for (const auto& tc : p.tool_calls) {
            out.tool_calls.push_back({tc.id, tc.name, tc.arguments_json});
        }
        return out;
    }

    std::unique_ptr<ChatStreamParser> make_stream_parser(bool enable_thinking, bool parse_tools, uint64_t req_id,
                                                         ChatStreamCallbacks cb,
                                                         size_t max_tool_calls) const override {
        return std::make_unique<Dsv41ChatStreamParserAdapter>(enable_thinking, parse_tools, req_id, std::move(cb),
                                                              max_tool_calls);
    }

private:
    int32_t think_end_id_ = -1;
};

namespace {

double load_atomic_double(const std::atomic<uint64_t>& a) noexcept {
    const uint64_t bits = a.load(std::memory_order_relaxed);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

// Route 2A thin Layer-3 adapter: exposes Dsv41Engine + forked RPC worker board via ModelBackend's
// 4 cluster primitives so Layer-2 ServingEngine runs the unified multi-rank scheduler with zero
// DSV4.1/Engram symbols leaking into libg2m_serving.a.
class Dsv41ClusterBackend final : public Dsv41ModelBackend {
public:
    Dsv41ClusterBackend(const ServerArgs& args,
                        Dsv41Engine& engine,
                        ShmCoord& coord,
                        ServerRpcBoard* rpc,
                        std::vector<float>& logits_tmp,
                        SlotHistory* slot_hist,
                        LocalPrefixStore& pfx_store,
                        PrefixShmPool& pfx_pool,
                        GuidedRuntimeCtx& guided_ctx,
                        int world_size,
                        int slots_per_rank)
        : Dsv41ModelBackend(engine, /*rank=*/0, world_size, slots_per_rank),
          args_(args),
          coord_(coord),
          rpc_(rpc),
          logits_tmp_(logits_tmp),
          slot_hist_(slot_hist),
          pfx_store_(pfx_store),
          pfx_pool_(pfx_pool),
          guided_ctx_(guided_ctx),
          world_size_(world_size),
          slots_per_rank_(slots_per_rank) {
        ccaps_.kv_paged = engine.kv_paged_enabled();
        ccaps_.host_kv_offload = engine.host_kv_offload_enabled();
        ccaps_.is_dp2_tp4 = engine.is_dp2_tp4();
        ccaps_.tp4_dense = engine.tp4_dense_enabled();
        ccaps_.use_tp4_moe = engine.use_tp4_moe();
        ccaps_.supports_hybrid_step = engine.supports_hybrid_step();
        ccaps_.batch_tree_supported = engine.batch_tree_supported(2);
        ccaps_.c1_wide_supported = engine.c1_wide_supported(8) || engine.c1_wide_supported(12);
        ccaps_.c1_t12_supported = engine.c1_t12_supported();
        ccaps_.c1_t12_max_pos = engine.c1_t12_max_pos();
        ccaps_.mtp_varlen_enabled = engine.mtp_varlen_enabled();
        ccaps_.alt_drafter_enabled = engine.dfly2_enabled();
        ccaps_.verify_block_k = Dsv41Engine::kVerifyBlockK;
        ccaps_.decode_linear_token_cap = engine.decode_linear_token_cap();
        ccaps_.host_kv_hbm_rows = engine.host_kv_hbm_rows();
        ccaps_.drafter_name = engine.drafter_name();
        ccaps_.prefix_kv_layout = engine.prefix_kv_layout();
    }

    bool supports_cluster_frames() const noexcept override { return true; }
    const ClusterCapabilities& cluster_capabilities() const noexcept override { return ccaps_; }
    StepFrameDataArena* cluster_data_arena() noexcept override { return rpc_ ? &rpc_->arena : nullptr; }

    void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
        auto _llm_step_guard = engine().scoped_llm_step_guard();
        rpc_->ctrl = ctrl;
        rpc_->res.reset();
        rpc_->res.c1_guided_fix_slot = -1;
        rpc_->seq.fetch_add(1, std::memory_order_release);
        execute_rpc_command(engine(), coord_, /*rank=*/0, rpc_, logits_tmp_, slot_hist_,
                            pfx_store_, pfx_pool_, slots_per_rank_, &guided_ctx_);
        coord_.barrier();
        publish_rank_telemetry(engine(), /*rank=*/0, rpc_);
        if (engine().host_kv_offload_enabled()) {
            const auto hk = engine().host_kv_stats_v2();
            std::lock_guard lk(hk_mu_);
            hk_snap_ = hk;
        }
        if (res != nullptr) {
            *res = rpc_->res;
        }
    }

    ClusterTelemetrySnapshot cluster_telemetry() const override {
        ClusterTelemetrySnapshot tm{};
        const auto& eng = engine();
        tm.kv_budget = eng.kv_budget();
        tm.shared_idx = eng.shared_idx_stats();
        tm.hbm_r0 = eng.hbm_breakdown();
        if (eng.host_kv_offload_enabled()) {
            const auto hk = eng.host_kv_stats_v2();
            uint64_t h = 0, m = 0;
            for (int s = 0; s < 4; ++s) {
                h += hk.by_src[s].unique_hits;
                m += hk.by_src[s].unique_misses;
            }
            tm.host_kv_unique_hits = h;
            tm.host_kv_unique_misses = m;
            tm.host_kv_pdma_h2d_us = hk.pdma_h2d_kv_us;
        }
        tm.code_pool_used_bytes = tm.hbm_r0.code_pool_used_bytes;
        tm.code_pool_cap_bytes = tm.hbm_r0.code_pool_cap_bytes;
        tm.code_pool_evictions = eng.code_pool_eviction_count();
        tm.dp_plan_residency_mask = eng.dp_plan_residency_mask();
        tm.fb128_degraded_to_f2 = eng.fb128_degraded_to_f2();

        const int w = std::clamp(world_size_, 1, kMaxRanks);
        tm.per_rank_hbm.resize(size_t(w));
        for (int r = 0; r < w; ++r) {
            PerRankHbmTelemetry& pr = tm.per_rank_hbm[size_t(r)];
            pr.rank = r;
            if (r == 0) {
                pr.valid = true;
                pr.synapse_total_bytes = tm.hbm_r0.synapse_total_bytes;
                pr.synapse_free_bytes = tm.hbm_r0.synapse_free_bytes;
                pr.code_pool_used_bytes = tm.hbm_r0.code_pool_used_bytes;
                pr.code_pool_cap_bytes = tm.hbm_r0.code_pool_cap_bytes;
                pr.code_pool_evictions = tm.code_pool_evictions;
                pr.kv_pool_total_frames = uint64_t(std::max(0, tm.kv_budget.total_frames));
                pr.kv_pool_used_frames =
                    uint64_t(std::max(0, tm.kv_budget.total_frames - tm.kv_budget.free_frames));
            } else if (rpc_) {
                pr.valid = (rpc_->telemetry.rank_telemetry_valid[r] != 0);
                pr.synapse_total_bytes = rpc_->telemetry.rank_synapse_total_bytes[r];
                pr.synapse_free_bytes = rpc_->telemetry.rank_synapse_free_bytes[r];
                pr.code_pool_used_bytes = rpc_->telemetry.rank_code_pool_used[r];
                pr.code_pool_cap_bytes = rpc_->telemetry.rank_code_pool_cap[r];
                pr.code_pool_evictions = rpc_->telemetry.rank_code_pool_evictions[r];
                pr.kv_pool_total_frames = rpc_->telemetry.rank_kv_pool_total_frames[r];
                pr.kv_pool_used_frames = rpc_->telemetry.rank_kv_pool_used_frames[r];
            }
        }
        if (rpc_) {
            for (int r = 0; r < w; ++r) {
                tm.rank_admit_free[r] = rpc_->telemetry.rank_admit_free[r];
                tm.rank_host_priv[r] = rpc_->telemetry.rank_host_priv[r];
                tm.rank_code_pool_used[r] = rpc_->telemetry.rank_code_pool_used[r];
                tm.rank_dp_residency_mask[r] = rpc_->telemetry.rank_dp_residency_mask[r];
                std::memcpy(tm.out_guided_constrained[r], rpc_->telemetry.out_guided_constrained[r],
                            sizeof(tm.out_guided_constrained[r]));
            }
            tm.guided.requests_total = rpc_->telemetry.guided_requests_total.load(std::memory_order_relaxed);
            tm.guided.steps_total = rpc_->telemetry.guided_steps_total.load(std::memory_order_relaxed);
            tm.guided.fast_accepts_total =
                rpc_->telemetry.guided_fast_accepts_total.load(std::memory_order_relaxed);
            tm.guided.mask_interventions_total =
                rpc_->telemetry.guided_mask_interventions_total.load(std::memory_order_relaxed);
            tm.guided.mask_cache_hits =
                rpc_->telemetry.guided_mask_cache_hits.load(std::memory_order_relaxed);
            tm.guided.mask_cache_misses =
                rpc_->telemetry.guided_mask_cache_misses.load(std::memory_order_relaxed);
            tm.guided.mask_total_ns =
                rpc_->telemetry.guided_mask_total_ns.load(std::memory_order_relaxed);
        }
        return tm;
    }

    uint64_t cluster_code_pool_used_bytes() const noexcept override {
        return engine().hbm_breakdown().code_pool_used_bytes;
    }
    uint64_t cluster_code_pool_evictions() const noexcept override {
        return engine().code_pool_eviction_count();
    }
    bool hybrid_step_code_pool_ready(int t_budget) const noexcept override {
        return engine().hybrid_step_code_pool_ready(t_budget);
    }
    bool batch_tree_supported(int B) const noexcept override {
        return engine().batch_tree_supported(B);
    }
    bool c1_tree_supported_for(int slot, int pos, int n) const noexcept override {
        return engine().c1_tree_supported_for(slot, pos, n);
    }
    bool c1_wide_supported(int n) const noexcept override {
        return engine().c1_wide_supported(n);
    }
    bool c1_wide_built(int n) const noexcept override {
        return engine().c1_wide_built(n);
    }
    uint64_t c1_wide_est_code_bytes(int n) const noexcept override {
        return engine().c1_wide_est_code_bytes(n);
    }
    void slot_aux_prev3(int slot, int pos, int32_t out[3]) const noexcept override {
        engine().get_engram_prev3(slot, pos, out);
    }
    std::vector<InteriorSwaCapture> take_interior_swa_captures() override {
        return engine().take_interior_swa_captures();
    }
    void clear_local_guided_slot(int slot) override {
        if (slot >= 0 && slot < kMaxSlotsPerRank) guided_ctx_.slot_guided[slot].reset();
    }

    void populate_cluster_slowpath_inputs(SlowPathHealthInputs& spi,
                                          SlowPathAlertLabels& labels) const override {
        labels.host_table_mlock_pread_fallback = "engram_mlock_pread_fallback";
        if (rpc_) {
            const auto amode = static_cast<g2m::ResidencyMode>(
                rpc_->telemetry.engram_active_residency_mode.load(std::memory_order_relaxed));
            const bool keeper = (rpc_->telemetry.engram_keeper_detected.load(std::memory_order_relaxed) != 0);
            const bool rready = (rpc_->telemetry.engram_residency_ready.load(std::memory_order_relaxed) != 0);
            const auto est = engine().engram().runtime_stats();
            const bool all_res = (est.shard_resident[0] && est.shard_resident[1]);
            const bool using_pread = est.using_tinylfu ? !est.using_uring : !all_res;
            spi.host_table_present = (rpc_->telemetry.engram_total_bytes.load(std::memory_order_relaxed) > 0);
            spi.host_table_locked_residency =
                rready && (keeper || amode == g2m::ResidencyMode::kMlock || amode == g2m::ResidencyMode::kMlockStrict);
            spi.host_table_resident_ratio = load_atomic_double(rpc_->telemetry.engram_resident_ratio_bits);
            spi.host_table_using_pread = using_pread;
            spi.host_table_all_shards_resident = all_res;
            spi.host_table_io_reads = est.io_reads;
        }
        const CommStats cs = engine().comm_stats();
        spi.comm_native_active = engine().comm_is_native();
        spi.comm_fast_calls = cs.total_fast_calls();
        spi.comm_va_oob_fallback_calls = cs.va_oob_fallback_calls;
        spi.comm_host_credit_stalls = cs.host_credit_stalls;
    }

    void populate_backend_health(ojson& j) const override {
        j["comm_backend"] = engine().comm_backend_name();
        {
            const auto em = engine().effective_manifest();
            ojson mj;
            mj["git_commit"] = em.git_commit;
            mj["topology"] = em.topology;
            mj["comm_backend"] = em.comm_backend;
            mj["world_size"] = em.world_size;
            mj["tp_size"] = em.tp_size;
            mj["dp_size"] = em.dp_size;
            mj["dense_weight_dtype"] = em.dense_weight_dtype;
            mj["dense_act_prefill"] = em.dense_act_prefill;
            mj["dense_act_decode"] = em.dense_act_decode;
            mj["moe_weight_dtype"] = em.moe_weight_dtype;
            mj["moe_act_dtype"] = em.moe_act_dtype;
            mj["kv_dtype"] = em.kv_dtype;
            mj["lm_head_dtype"] = em.lm_head_dtype;
            mj["collective_dtype"] = em.collective_dtype;
            mj["pf_hilo_mask"] = em.pf_hilo_mask;
            mj["pf_attn_fp8"] = em.pf_attn_fp8;
            mj["pf_w2_1pass"] = em.pf_w2_1pass;
            mj["use_two_stage_lmhead"] = em.use_two_stage_lmhead;
            mj["use_hcl_fp32"] = em.use_hcl_fp32;
            mj["comm_rs_fp32"] = em.comm_rs_fp32;
            mj["pf_1cat_moe"] = em.pf_1cat_moe;
            mj["pf_tbo"] = em.pf_tbo;
            mj["comm_max_lanes"] = em.comm_max_lanes;
            mj["use_moe_fp8_143"] = em.use_moe_fp8_143;
            mj["use_moe_w2_hilo"] = em.use_moe_w2_hilo;
            mj["use_hbm_bf16_dense"] = em.use_hbm_bf16_dense;
            mj["use_hbm_fp8_dense"] = em.use_hbm_fp8_dense;
            mj["hbm_fp8_layers"] = em.hbm_fp8_layers;
            mj["tp4_flat_min_rows"] = em.tp4_flat_min_rows;
            mj["ep8_dyn_replicas"] = em.ep8_dyn_replicas;
            mj["eplb_trickle"] = em.eplb_trickle;
            mj["kv_paged"] = em.kv_paged;
            mj["host_kv_offload"] = em.host_kv_offload;
            mj["dspark_enabled"] = em.dspark_enabled;
            mj["dp_mme_idx_enabled"] = em.dp_mme_idx_enabled;
            mj["route3b"] = em.route3b;
            mj["route3b_l20_only"] = em.route3b_l20_only;
            mj["route1c"] = em.route1c;
            mj["pf_idx_fp8"] = em.pf_idx_fp8;
            mj["pf_att_sp_dedup"] = em.pf_att_sp_dedup;
            mj["dsv41_mme_merge"] = em.dsv41_mme_merge;
            mj["dyn_ovf_batch"] = em.dyn_ovf_batch;
            mj["mme_splitk"] = em.mme_splitk;
            mj["moe_w2_wht_rot"] = em.moe_w2_wht_rot;
            mj["moe_w2_wht64"] = em.moe_w2_wht64;
            mj["moe_w2_wht32"] = em.moe_w2_wht32;
            mj["moe_w2_wht32_layers"] = em.moe_w2_wht32_layers;
            mj["moe_w2_wht64_scope"] = em.moe_w2_wht64_scope;
            mj["layer_wht64_mask_hex"] = em.layer_wht64_mask_hex;
            mj["layer_wht_mask_hex"] = em.layer_wht_mask_hex;
            mj["wht64_layer_count"] = em.wht64_layer_count;
            mj["pf_idx_zero_survivor"] = em.pf_idx_zero_survivor;
            mj["dense_hilo_summary"] = em.dense_hilo_summary;
            mj["sq_calib_sha256"] = em.sq_calib_sha256;
            mj["epilogue_f8_fuse"] = em.epilogue_f8_fuse;
            mj["host_kv_hbm_rows"] = em.host_kv_hbm_rows;
            mj["stream_idx_mirror"] = em.stream_idx_mirror;
            mj["rdec_surplus"] = em.rdec_surplus;
            mj["rdec_surplus_applied"] = em.rdec_surplus_applied;
            mj["stream_mir_unbound"] = em.stream_mir_unbound;
            mj["c1_route3b"] = em.c1_route3b;
            mj["c1_attn_short_4k"] = em.c1_attn_short_4k;
            mj["c1_attn_short_4k_active"] = em.c1_attn_short_4k_active;
            mj["engram_l1_prelaunch"] = em.engram_l1_prelaunch;
            mj["draft_tp_moe"] = em.draft_tp_moe;
            mj["draft_tp_moe_f_loc"] = em.draft_tp_moe_f_loc;
            mj["draft_tp_moe_reason"] = em.draft_tp_moe_reason;
            mj["dp_length_aware"] = args_.dp_length_aware;
            mj["weight_dir"] = em.weight_dir;
            mj["ckpt_dir"] = em.ckpt_dir;
            mj["weight_fingerprint"] = em.weight_fingerprint;
            j["effective_manifest"] = std::move(mj);
        }
        {
            const auto pc0 = engine().path_coverage();
            uint64_t b6 = pc0.verify_b6_steps;
            uint64_t b12 = pc0.verify_b12_steps;
            uint64_t t6 = pc0.verify_t6_steps;
            uint64_t t12 = pc0.verify_t12_steps;
            uint64_t t24p = pc0.verify_t24p_steps;
            uint64_t sp_fp8 = pc0.pf_attn_fp8_sp_calls;
            uint64_t lm2 = pc0.two_stage_lmhead_calls;
            uint64_t lmb = pc0.bf16_full_lmhead_calls;
            if (rpc_) {
                const int w = std::clamp(world_size_, 1, kMaxRanks);
                for (int r = 1; r < w; ++r) {
                    if (rpc_->telemetry.rank_telemetry_valid[r] == 0) continue;
                    b6 += rpc_->telemetry.rank_cov_verify_b6[r];
                    b12 += rpc_->telemetry.rank_cov_verify_b12[r];
                    t6 += rpc_->telemetry.rank_cov_verify_t6[r];
                    t12 += rpc_->telemetry.rank_cov_verify_t12[r];
                    t24p += rpc_->telemetry.rank_cov_verify_t24p[r];
                    sp_fp8 += rpc_->telemetry.rank_cov_pf_attn_fp8_sp[r];
                    lm2 += rpc_->telemetry.rank_cov_two_stage_lmhead[r];
                    lmb += rpc_->telemetry.rank_cov_bf16_full_lmhead[r];
                }
            }
            ojson cov;
            cov["verify_b6_steps"] = b6;
            cov["verify_b12_steps"] = b12;
            cov["verify_t6_steps"] = t6;
            cov["verify_t12_steps"] = t12;
            cov["verify_t24p_steps"] = t24p;
            cov["pf_attn_fp8_sp_calls"] = sp_fp8;
            cov["two_stage_lmhead_calls"] = lm2;
            cov["bf16_full_lmhead_calls"] = lmb;
            ojson app;
            app["verify_b6"] = pc0.verify_b6_applicable;
            app["verify_b12"] = pc0.verify_b12_applicable;
            app["verify_t6"] = pc0.verify_t6_applicable;
            app["verify_t12"] = pc0.verify_t12_applicable;
            app["pf_attn_fp8_sp"] = pc0.pf_attn_fp8_sp_applicable;
            app["two_stage_lmhead"] = pc0.two_stage_lmhead_applicable;
            cov["applicable"] = std::move(app);
            j["path_coverage"] = std::move(cov);
        }
        {
            const CommStats cs = engine().comm_stats();
            ojson cj;
            cj["ag_inbox_fast_calls"] = cs.ag_inbox_fast_calls;
            cj["ag_direct_rtr_elided"] = cs.ag_direct_rtr_elided;
            cj["ag_direct_rtr_calls"] = cs.ag_direct_rtr_calls;
            cj["ar_inbox_tpc_fast_calls"] = cs.ar_inbox_tpc_fast_calls;
            cj["ar_inbox_edma_fast_calls"] = cs.ar_inbox_edma_fast_calls;
            cj["ar_sibo_fp32_calls"] = cs.ar_sibo_fp32_calls;
            cj["ar_tpc_pipelined_calls"] = cs.ar_tpc_pipelined_calls;
            cj["ar_edma_pipelined_calls"] = cs.ar_edma_pipelined_calls;
            cj["ar_edma_single_slice_calls"] = cs.ar_edma_single_slice_calls;
            cj["rs_inbox_tpc_fast_calls"] = cs.rs_inbox_tpc_fast_calls;
            cj["rs_inbox_edma_fast_calls"] = cs.rs_inbox_edma_fast_calls;
            cj["rs_sibo_fp32_calls"] = cs.rs_sibo_fp32_calls;
            cj["rs_tpc_pipelined_calls"] = cs.rs_tpc_pipelined_calls;
            cj["rs_edma_pipelined_calls"] = cs.rs_edma_pipelined_calls;
            cj["rs_edma_single_slice_calls"] = cs.rs_edma_single_slice_calls;
            cj["va_reg_cache_hits"] = cs.va_reg_cache_hits;
            cj["va_oob_fallback_calls"] = cs.va_oob_fallback_calls;
            cj["host_credit_stalls"] = cs.host_credit_stalls;
            cj["pdma_inbox_flushes"] = cs.pdma_inbox_flushes;
            j["comm_stats"] = std::move(cj);
        }
        {
            const HostPcieMapStats pm = engine().host_pcie_map_stats();
            ojson pj;
            pj["calls"] = pm.calls;
            pj["hits_2m"] = pm.hits_2m;
            pj["fallbacks_4k"] = pm.fallbacks_4k;
            pj["fallbacks_4k_large"] = pm.fallbacks_4k_large;
            pj["other_va"] = pm.other_va;
            pj["map_failures"] = pm.map_failures;
            pj["bytes_2m"] = pm.bytes_2m;
            pj["bytes_4k"] = pm.bytes_4k;
            pj["bytes_4k_large"] = pm.bytes_4k_large;
            pj["thp_collapse_retries"] = pm.thp_collapse_retries;
            pj["thp_collapse_recovered"] = pm.thp_collapse_recovered;
            j["host_pcie_maps"] = std::move(pj);
        }
        {
            const SramCodePoolStats sp = engine().sram_code_pool_stats();
            ojson sj;
            sj["enabled"] = sp.enabled;
            sj["code_base"] = sp.code_base;
            sj["capacity_bytes"] = sp.capacity_bytes;
            sj["used_bytes"] = sp.used_bytes;
            sj["data_sram_usable_bytes"] = sp.data_sram_usable_bytes;
            sj["sram_kernels"] = sp.sram_kernels;
            sj["dedup_hits"] = sp.dedup_hits;
            sj["hbm_spill_count"] = sp.hbm_spill_count;
            sj["hbm_spill_bytes"] = sp.hbm_spill_bytes;
            sj["evictions"] = sp.evictions;
            j["sram_code_pool"] = std::move(sj);
        }
        j["bias_vl_loaded"] = engine().bias_vl_loaded();
        if (rpc_) {
            const auto amode = static_cast<g2m::ResidencyMode>(
                rpc_->telemetry.engram_active_residency_mode.load(std::memory_order_relaxed));
            ojson ej;
            ej["format"] = args_.table_cache.pack_path.empty() ? "safetensors" : "g2ep0001";
            ej["residency_mode"] = g2m::residency_mode_name(amode);
            ej["residency_ready"] = (rpc_->telemetry.engram_residency_ready.load(std::memory_order_relaxed) != 0);
            ej["keeper_detected"] = (rpc_->telemetry.engram_keeper_detected.load(std::memory_order_relaxed) != 0);
            ej["table_bytes"] = rpc_->telemetry.engram_total_bytes.load(std::memory_order_relaxed);
            ej["locked_bytes"] = rpc_->telemetry.engram_locked_bytes.load(std::memory_order_relaxed);
            ej["reused_locked_bytes"] = rpc_->telemetry.engram_reused_locked_bytes.load(std::memory_order_relaxed);
            ej["prewarmed_bytes"] = rpc_->telemetry.engram_prewarmed_bytes.load(std::memory_order_relaxed);
            ej["rewarm_count"] = rpc_->telemetry.engram_rewarm_count.load(std::memory_order_relaxed);
            ej["mlock_failures"] = rpc_->telemetry.engram_mlock_failures.load(std::memory_order_relaxed);
            ej["resident_ratio"] = load_atomic_double(rpc_->telemetry.engram_resident_ratio_bits);
            ej["resident_ratio_l1"] = load_atomic_double(rpc_->telemetry.engram_l1_ratio_bits);
            ej["resident_ratio_l14"] = load_atomic_double(rpc_->telemetry.engram_l14_ratio_bits);
            ej["prewarm_seconds"] = load_atomic_double(rpc_->telemetry.engram_prewarm_sec_bits);
            ej["other_claim_bytes"] = rpc_->telemetry.engram_other_claim_bytes.load(std::memory_order_relaxed);
            ej["headroom_insufficient"] =
                (rpc_->telemetry.engram_headroom_insufficient.load(std::memory_order_relaxed) != 0);
            const auto est = engine().engram().runtime_stats();
            const bool all_resident_mmap = (!est.using_tinylfu && est.shard_resident[0] && est.shard_resident[1]);
            ej["cache_mode"] = est.using_tinylfu ? "tinylfu" : (all_resident_mmap ? "resident_mmap" : "legacy_32m");
            ej["cache_budget_bytes"] = uint64_t(args_.table_cache.cache_gb * double(1ull << 30));
            ej["cache_share"] = args_.table_cache.cache_share;
            ej["cache_slots"] = est.cache_slots;
            ej["cache_bytes"] = est.cache_bytes;
            ej["cache_hits"] = est.cache_hits;
            ej["cache_misses"] = est.cache_misses;
            const uint64_t tot_lk = est.cache_hits + est.cache_misses;
            ej["cache_hit_rate"] = tot_lk > 0 ? double(est.cache_hits) / double(tot_lk) : 0.0;
            ej["cache_cold_skips"] = est.cache_cold_skips;
            ej["cache_admissions"] = est.cache_admissions;
            ej["cache_evictions"] = est.cache_evictions;
            ej["cache_rejections"] = est.cache_rejections;
            ej["sf_coalesced"] = est.sf_coalesced;
            ej["sf_timeouts"] = est.sf_timeouts;
            ej["async_admit_batches"] = est.async_admit_batches;
            ej["shard_resident_l1"] = est.shard_resident[0];
            ej["shard_resident_l14"] = est.shard_resident[1];
            ej["promoted_bytes"] = est.promoted_bytes;
            ej["dedup_saved_rows"] = est.dedup_saved_rows;
            ej["io_engine"] = est.using_tinylfu ? (est.using_uring ? "uring" : "pread")
                                                : (all_resident_mmap ? "mmap" : "pread");
            ej["fixed_buffers"] = est.using_fixed_buffers;
            ej["fixed_files"] = est.using_fixed_files;
            ej["io_coalesced_reqs"] = est.io_coalesced_reqs;
            ej["direct_io"] = est.direct_io;
            ej["direct_align"] = est.direct_align;
            ej["io_reads"] = est.io_reads;
            ej["io_bytes"] = est.io_bytes;
            ej["io_errors"] = est.io_errors;
            ej["avx512_dequant"] = est.using_avx512;
            ej["gather_p50_us"] = est.gather_p50_us;
            ej["gather_p99_us"] = est.gather_p99_us;
            ej["io_qd"] = args_.table_cache.io_qd;
            ej["effective_io_qd"] = est.effective_io_qd;
            ej["effective_io_threads"] = est.effective_io_threads;
            j["engram"] = std::move(ej);
        }
    }

    void append_backend_metrics(std::string& m) const override {
        PrometheusTextWriter pw(m);
        auto add_u64 = [&](const char* name, const char* type, uint64_t val) { pw.add_u64(name, type, val); };
        auto add_f64 = [&](const char* name, const char* type, double val) { pw.add_f64(name, type, val); };
        add_u64("g2m_comm_backend_native", "gauge",
                engine().comm_is_native() ? 1ull : 0ull);
        {
            const CommStats cs = engine().comm_stats();
            add_u64("g2m_comm_fast_calls_total", "counter", cs.total_fast_calls());
            add_u64("g2m_comm_va_reg_hits_total", "counter", cs.va_reg_cache_hits);
            add_u64("g2m_comm_va_oob_fallbacks_total", "counter", cs.va_oob_fallback_calls);
            add_u64("g2m_comm_host_credit_stalls_total", "counter", cs.host_credit_stalls);
        }
        const bool hk_en = engine().host_kv_offload_enabled();
        add_u64("g2m_host_kv_enabled", "gauge", hk_en ? 1ull : 0ull);
        if (hk_en) {
            HostKvStatsV2 hk{};
            {
                std::lock_guard lk(hk_mu_);
                hk = hk_snap_;
            }
            uint64_t tot_calls = 0, tot_h2d_bytes = 0;
            for (int s = 0; s < 4; ++s) {
                tot_calls += hk.by_src[s].remap_calls;
                tot_h2d_bytes += hk.by_src[s].h2d_kv_bytes;
            }
            add_u64("g2m_host_kv_remap_calls_total", "counter", tot_calls);
            add_u64("g2m_host_kv_h2d_kv_bytes_total", "counter", tot_h2d_bytes);
            add_u64("g2m_host_kv_subbatch_overflow_total", "counter", hk.subbatch_overflow_count);
            auto add_stage_us = [&](const char* stage, uint64_t us) {
                m += "g2m_host_kv_stage_us_total{stage=\""; m += stage; m += "\"} ";
                m += std::to_string(us); m += "\n";
            };
            m += "# TYPE g2m_host_kv_stage_us_total counter\n";
            add_stage_us("d2h_cidx", hk.d2h_cidx_us);
            add_stage_us("cpu_lookup_evict", hk.cpu_lookup_evict_us);
            add_stage_us("cpu_gather", hk.cpu_gather_us);
            add_stage_us("pdma_h2d_kv", hk.pdma_h2d_kv_us);
            add_stage_us("h2d_cidx_remap", hk.h2d_cidx_remap_us);
            add_stage_us("ingest_d2h", hk.ingest_d2h_us);
            m += "# TYPE g2m_host_kv_unique_hits_total counter\n";
            for (int s = 0; s < 4; ++s) {
                m += "g2m_host_kv_unique_hits_total{src=\"" + std::to_string(s) + "\"} " +
                     std::to_string(hk.by_src[s].unique_hits) + "\n";
            }
            m += "# TYPE g2m_host_kv_unique_misses_total counter\n";
            for (int s = 0; s < 4; ++s) {
                m += "g2m_host_kv_unique_misses_total{src=\"" + std::to_string(s) + "\"} " +
                     std::to_string(hk.by_src[s].unique_misses) + "\n";
            }
            m += "# TYPE g2m_host_kv_unique_hit_rate gauge\n";
            for (int s = 0; s < 4; ++s) {
                char rbuf[64];
                std::snprintf(rbuf, sizeof(rbuf), "%.6f", hk.by_src[s].unique_hit_rate());
                m += "g2m_host_kv_unique_hit_rate{src=\"" + std::to_string(s) + "\"} " + rbuf + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_hits_total counter\n";
            for (int g = 0; g < 8; ++g) {
                m += "g2m_host_kv_layer_unique_hits_total{layer_group=\"" + std::to_string(g) + "\"} " +
                     std::to_string(hk.by_layer[g].unique_hits) + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_misses_total counter\n";
            for (int g = 0; g < 8; ++g) {
                m += "g2m_host_kv_layer_unique_misses_total{layer_group=\"" + std::to_string(g) + "\"} " +
                     std::to_string(hk.by_layer[g].unique_misses) + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_hit_rate gauge\n";
            for (int g = 0; g < 8; ++g) {
                char rbuf[64];
                std::snprintf(rbuf, sizeof(rbuf), "%.6f", hk.by_layer[g].unique_hit_rate());
                m += "g2m_host_kv_layer_unique_hit_rate{layer_group=\"" + std::to_string(g) + "\"} " + rbuf + "\n";
            }
        }
        if (rpc_) {
            add_u64("g2m_engram_table_bytes", "gauge", rpc_->telemetry.engram_total_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_locked_bytes", "gauge", rpc_->telemetry.engram_locked_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_reused_locked_bytes", "gauge",
                    rpc_->telemetry.engram_reused_locked_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_keeper_detected", "gauge",
                    uint64_t(rpc_->telemetry.engram_keeper_detected.load(std::memory_order_relaxed)));
            add_u64("g2m_engram_rewarms_total", "counter",
                    rpc_->telemetry.engram_rewarm_count.load(std::memory_order_relaxed));
            add_u64("g2m_engram_mlock_failures_total", "counter",
                    rpc_->telemetry.engram_mlock_failures.load(std::memory_order_relaxed));
            add_f64("g2m_engram_resident_ratio", "gauge",
                    load_atomic_double(rpc_->telemetry.engram_resident_ratio_bits));
            add_u64("g2m_engram_other_claim_bytes", "gauge",
                    rpc_->telemetry.engram_other_claim_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_headroom_insufficient", "gauge",
                    uint64_t(rpc_->telemetry.engram_headroom_insufficient.load(std::memory_order_relaxed)));
            char rbuf[64];
            std::snprintf(rbuf, sizeof(rbuf), "%.6f", load_atomic_double(rpc_->telemetry.engram_l1_ratio_bits));
            m += "g2m_engram_layer_resident_ratio{layer=\"l1\"} " + std::string(rbuf) + "\n";
            std::snprintf(rbuf, sizeof(rbuf), "%.6f", load_atomic_double(rpc_->telemetry.engram_l14_ratio_bits));
            m += "g2m_engram_layer_resident_ratio{layer=\"l14\"} " + std::string(rbuf) + "\n";
            const auto est = engine().engram().runtime_stats();
            add_u64("g2m_engram_cache_hits_total", "counter", est.cache_hits);
            add_u64("g2m_engram_cache_misses_total", "counter", est.cache_misses);
            add_u64("g2m_engram_cache_cold_skips_total", "counter", est.cache_cold_skips);
            add_u64("g2m_engram_cache_admissions_total", "counter", est.cache_admissions);
            add_u64("g2m_engram_cache_evictions_total", "counter", est.cache_evictions);
            add_u64("g2m_engram_dedup_saved_rows_total", "counter", est.dedup_saved_rows);
            add_u64("g2m_engram_io_reads_total", "counter", est.io_reads);
            add_u64("g2m_engram_io_bytes_total", "counter", est.io_bytes);
            add_u64("g2m_engram_io_errors_total", "counter", est.io_errors);
            std::snprintf(rbuf, sizeof(rbuf), "%.3f", est.gather_p50_us);
            m += "g2m_engram_gather_us{quantile=\"0.5\"} " + std::string(rbuf) + "\n";
            std::snprintf(rbuf, sizeof(rbuf), "%.3f", est.gather_p99_us);
            m += "g2m_engram_gather_us{quantile=\"0.99\"} " + std::string(rbuf) + "\n";
        }
    }

    void shutdown() override {
        guided_ctx_.stop_prefetcher();
        if (engine().host_kv_offload_enabled()) engine().print_host_kv_stats_v2("server_r0");
        Dsv41ModelBackend::shutdown();
    }

    void cluster_shutdown_workers() override {
        if (workers_shutdown_.exchange(true, std::memory_order_acq_rel)) return;
        if (!rpc_) return;
        rpc_->telemetry.shutdown_requested.store(1u, std::memory_order_release);
        rpc_->ctrl.reset_for(g2m::StepFrameKind::Quit, rpc_->seq.load(std::memory_order_relaxed) + 1u);
        rpc_->seq.fetch_add(1, std::memory_order_release);
        if (world_size_ > 1) {
            const uint32_t expected_mask = ((1u << uint32_t(world_size_)) - 1u) & ~1u;
            const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
            while ((rpc_->telemetry.quit_acked_mask.load(std::memory_order_acquire) & expected_mask) != expected_mask &&
                   std::chrono::steady_clock::now() < ack_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    }

private:
    const ServerArgs& args_;
    ShmCoord& coord_;
    ServerRpcBoard* rpc_ = nullptr;
    std::vector<float>& logits_tmp_;
    SlotHistory* slot_hist_ = nullptr;
    LocalPrefixStore& pfx_store_;
    PrefixShmPool& pfx_pool_;
    GuidedRuntimeCtx& guided_ctx_;
    int world_size_ = 1;
    int slots_per_rank_ = 1;
    ClusterCapabilities ccaps_{};
    mutable std::mutex hk_mu_;
    HostKvStatsV2 hk_snap_{};
    std::atomic<bool> workers_shutdown_{false};
};

// Async-signal-safe self-pipe notification (POSIX write(2) on non-blocking pipe).
int g_rank0_sig_pipe[2] = {-1, -1};
volatile sig_atomic_t g_rank0_sig_num = 0;

void handle_rank0_sig(int sig) {
    g_rank0_sig_num = sig;
    if (g_rank0_sig_pipe[1] >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(g_rank0_sig_pipe[1], &b, 1);
        (void)ignored;
    }
}

volatile sig_atomic_t g_worker_sig_num = 0;
void handle_worker_sig(int sig) { g_worker_sig_num = sig; }

void install_signal_handler(int sig, void (*handler)(int), int flags = 0) {
    struct sigaction sa{};
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = flags;
    ::sigaction(sig, &sa, nullptr);
}

int run_worker(const ServerArgs& args, int rank, int world_size, int module_id,
               const std::string& shm_name, const std::string& pfx_shm_name, ServerRpcBoard* rpc,
               const Tokenizer* shared_tok, const GuidedVocabIndex* guided_vocab,
               TinyLfuRowCache* const shared_engram_caches[2]) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (rank > 0) {
        g_worker_sig_num = 0;
        install_signal_handler(SIGINT, handle_worker_sig, SA_RESTART);
        install_signal_handler(SIGTERM, handle_worker_sig, SA_RESTART);
    }

    if (!DirectRuntime::ensure_scal_config(args.scal_cfg)) {
        throw std::runtime_error("scal-g2m.json not found");
    }

    ShmCoord coord(shm_name, world_size, /*owner=*/false);
    try {
    const CommBackendKind comm_kind =
        resolve_dsv41_comm_backend_is_native(args.comm_backend, world_size) ? CommBackendKind::Native : CommBackendKind::Hcl;
    const bool init_hccl = (world_size <= 1) || (comm_kind != CommBackendKind::Native);
    const CommOptions comm_opts = make_comm_options(comm_kind, args.modules,
                                                    resolve_native_transport_kind(args.comm_backend));
    Device dev(module_id, init_hccl);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);

    std::string serving_profile = !args.profile.empty() ? args.profile : server_env_str("G2M_SERVING_PROFILE", "interactive");
    for (char& c : serving_profile) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (serving_profile != "interactive" && serving_profile != "throughput") {
        throw std::invalid_argument("invalid serving profile '" + serving_profile + "' (expected interactive or throughput)");
    }
    const bool throughput_profile = (serving_profile == "throughput");
    const bool allow_dp2_tp4 = (world_size == 8) && !throughput_profile && args.dfly2_dir.empty();
    const int auto_tp_size = (world_size == 4) ? 4 : (allow_dp2_tp4 ? 4 : 1);
    const int req_tp_size = (args.tp_size > 0) ? args.tp_size : auto_tp_size;

    DirectRuntime rt(dev, uint64_t(std::max(0, args.sram_code_pool_kb)) << 10);
    std::unique_ptr<EpCommunicator> comm, tp_comm, dp_comm;
    if (world_size > 1) {
        comm = std::make_unique<EpCommunicator>(dev, coord, rank, world_size, /*requested_tier=*/2,
                                                /*group_id=*/-1, comm_opts);
    }
    coord.barrier();
    if (world_size == 8 && req_tp_size == 4) {
        tp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank % 4, 4, /*requested_tier=*/2, /*group_id=*/rank / 4, comm_opts);
        coord.barrier();
        dp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank / 4, 2, /*requested_tier=*/2, /*group_id=*/rank % 4, comm_opts);
        coord.barrier();
    }
    if (rank == 0) {
        const char* eff_comm_name =
            (world_size <= 1) ? "single" : ((comm_kind == CommBackendKind::Native) ? "native" : "hcl");
        std::printf("[g2m_server] comm_backend=%s init_hccl=%d world=%d tp=%d dp=%d\n",
                    eff_comm_name,
                    init_hccl ? 1 : 0, world_size, req_tp_size, world_size / std::max(1, req_tp_size));
        std::fflush(stdout);
    }

    const int slots_per_rank = std::clamp(args.max_slots, 1, kMaxSlotsPerRank);
    const int dummy_slot = slots_per_rank;

    Dsv41Config cfg;
    cfg.weight_dir = args.weight_dir;
    cfg.ckpt_dir = args.ckpt_dir;
    cfg.engram_meta_path = args.engram_meta;
    cfg.engram_pack_path = args.table_cache.pack_path;
    cfg.engram_cache_gb = args.table_cache.cache_gb;
    cfg.engram_cache_share = args.table_cache.cache_share;
    cfg.engram_io_engine = args.table_cache.io_engine;
    cfg.engram_direct_io = args.table_cache.direct_io;
    cfg.engram_io_qd = args.table_cache.io_qd;
    if (rpc && rpc->telemetry.engram_residency_ready.load(std::memory_order_acquire) != 0) {
        const auto rmode = static_cast<g2m::ResidencyMode>(
            rpc->telemetry.engram_active_residency_mode.load(std::memory_order_relaxed));
        const bool keeper = (rpc->telemetry.engram_keeper_detected.load(std::memory_order_relaxed) != 0);
        const bool locked_mode = keeper || (rmode == g2m::ResidencyMode::kMlock) ||
                                 (rmode == g2m::ResidencyMode::kMlockStrict);
        const double tot_r = load_atomic_double(rpc->telemetry.engram_resident_ratio_bits);
        const double l1_r  = load_atomic_double(rpc->telemetry.engram_l1_ratio_bits);
        const double l14_r = load_atomic_double(rpc->telemetry.engram_l14_ratio_bits);
        if (locked_mode && tot_r >= 0.99) {
            cfg.engram_residency_locked[0] = (l1_r >= 0.99);
            cfg.engram_residency_locked[1] = (l14_r >= 0.99);
        }
    }
    cfg.engram_shared_caches[0] = shared_engram_caches[0];
    cfg.engram_shared_caches[1] = shared_engram_caches[1];
    cfg.mme_desc_dir = args.mme_desc_dir;
    cfg.tpc_obj_dir = args.tpc_obj_dir;
    cfg.world_size = world_size;
    cfg.rank = rank;
    cfg.tp_size = req_tp_size;
    cfg.max_seq_len = args.max_seq_len;
    cfg.max_prefill_tokens = args.max_prefill;
    cfg.max_slots = slots_per_rank + 1;
    cfg.max_live_slots = slots_per_rank;
    cfg.enable_dspark = args.dspark;
    cfg.dfly2_dir = args.dspark ? args.dfly2_dir : std::string{};
    cfg.dfly2_top_k = args.dfly2_topk;
    cfg.kv_trace_path = args.kv_trace_path;
    cfg.host_kv_hbm_rows = args.host_kv_hbm_rows;
    cfg.host_kv_private_budget_bytes = rpc->arena.host_kv_private_budget_bytes;
    cfg.kv_paged = args.kv_paged;
    cfg.kv_pool_max_frames = args.kv_pool_max_frames;
    cfg.fb128_force_f2 = args.fb128_force_f2;
    cfg.hcl_fp32 = args.hcl_fp32;
    cfg.comm_rs_fp32 = args.comm_rs_fp32;
    cfg.pf_tbo = args.pf_tbo;
    cfg.ep8_dyn_replicas = args.ep8_dyn_replicas;
    cfg.eplb_trickle = args.eplb_trickle;
    cfg.pf_hilo_mask = args.pf_hilo_mask;
    cfg.pf_hilo_mask_set = args.pf_hilo_mask_set;
    cfg.pf_w2_1pass = args.pf_w2_1pass;
    cfg.pf_attn_fp8 = args.pf_attn_fp8;
    cfg.moe_fp8_143 = args.moe_fp8_143;
    cfg.route3b = args.route3b;
    cfg.route3b_l20_only = args.route3b_l20_only;
    cfg.route1c = args.route1c;
    cfg.pf_idx_fp8 = args.pf_idx_fp8;
    cfg.pf_att_sp_dedup = args.pf_att_sp_dedup;
    cfg.dsv41_mme_merge = args.dsv41_mme_merge;
    cfg.dyn_ovf_batch = args.dyn_ovf_batch;
    cfg.mme_splitk = args.mme_splitk;
    cfg.moe_w2_wht64 = args.moe_w2_wht64;
    cfg.moe_w2_wht64_set = args.moe_w2_wht64_set;
    cfg.moe_w2_wht32 = args.moe_w2_wht32;
    cfg.moe_w2_wht64_scope = args.moe_w2_wht64_scope;
    cfg.moe_w2_wht64_scope_set = args.moe_w2_wht64_scope_set;
    cfg.moe_w2_wht64_hilo_keep = args.moe_w2_wht64_hilo_keep;
    cfg.moe_w2_wht64_hilo_keep_set = args.moe_w2_wht64_hilo_keep_set;
    cfg.pf_idx_zero_survivor = args.pf_idx_zero_survivor;
    cfg.dense_hilo_layers = args.dense_hilo_layers;
    cfg.sq_calib_path = args.sq_calib_path;
    cfg.epilogue_f8_fuse = args.epilogue_f8_fuse;
    cfg.rdec_surplus = args.rdec_surplus;
    cfg.c1_attn_short_4k = args.c1_attn_short_4k;
    cfg.engram_l1_prelaunch = args.engram_l1_prelaunch;
    cfg.draft_tp_moe = args.draft_tp_moe;
    cfg.lmhead_bounded_cert = args.lmhead_bounded_cert;
    if (!args.bias_vl_path.empty()) {
        cfg.bias_vl_path = args.bias_vl_path;
    } else if (!args.vision_endpoint.empty()) {
        constexpr const char* kDefaultBiasVl = "/dev/shm/g2m/vision/bias_vl.bin";
        if (::access(kDefaultBiasVl, R_OK) == 0) cfg.bias_vl_path = kDefaultBiasVl;
    }

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    const bool use_dspark = args.dspark && engine.dspark_enabled();
    g2m::DynKMode smart_dyn_k_mode = g2m::DynKMode::Auto;
    (void)g2m::parse_dyn_k_mode(args.smart_dyn_k_mode, smart_dyn_k_mode);
    if (use_dspark && smart_dyn_k_mode == g2m::DynKMode::Auto) {
        engine.set_smart_dyn_k_conf(true);
    }
    if (!g2m::allow_big_slots_for_engine(use_dspark, engine.tp4_dense_enabled(), engine.dfly2_enabled(),
                                         slots_per_rank)) {
        throw std::invalid_argument(
            "g2m_server: --max-slots > 16 exceeds supported DSpark cap (TP4-Dense <= 64, DP4/DP8 <= 32; requires DSpark without dfly2)");
    }
    const int gen_seq_cap = std::min<int>(int(kMaxRpcTokens), std::max(args.max_seq_len, engine.kv_max_pos()));
    const int seq_guard_cfg = use_dspark ? 8 : 1;

    if (use_dspark) {
        engine.prepare_dspark_c1();
        if (throughput_profile) {
            if (slots_per_rank >= 16) engine.prepare_dspark_dp(16);
            else if (slots_per_rank >= 2) engine.prepare_dspark_dp(2);
        } else {
            if (engine.is_dp2_tp4()) {
                engine.prepare_dspark_dp(1);
                engine.ensure_dspark_dp_ctx(1, 3);
            }
            if (slots_per_rank >= 2) {
                engine.prepare_dspark_dp(2);
                if (engine.tp4_dense_enabled() && (engine.host_kv_offload_enabled() || engine.is_dp2_tp4())) {
                    engine.ensure_dspark_dp_ctx(2, 3);
                }
                if (engine.is_dp2_tp4() && slots_per_rank >= 4) {
                    engine.prepare_dspark_dp(4);
                    engine.ensure_dspark_dp_ctx(4, 3);
                }
            }
        }
    } else {
        engine.prepare_dp_bucket(1);
        if (throughput_profile && slots_per_rank >= 16) {
            engine.prepare_dp_bucket(16);
        } else if (slots_per_rank >= 2) {
            engine.prepare_dp_bucket(2);
        }
    }

    constexpr bool pfx_shm_share_en = true;
    const int64_t pfx_req_mb = engine.dfly2_enabled()
        ? 0
        : std::max<int64_t>(0, (args.prefix_cache_mb >= 0) ? args.prefix_cache_mb
                                                           : server_env_int64("G2M_PREFIX_CACHE_MB", 32768));
    const std::string pfx_disk_dir = !args.prefix_disk_dir.empty()
        ? args.prefix_disk_dir
        : server_env_str("G2M_PREFIX_DISK_DIR", "");

    PrefixShmPool pfx_pool;
    uint64_t pfx_eff_budget_bytes = 0;
    PrefixShmPool::Config pfx_pool_cfg{};
    if (rank == 0 && pfx_req_mb > 0) {
        const PrefixKvLayout layout = engine.prefix_kv_layout();
        pfx_pool_cfg = PrefixShmPool::plan_pool(layout, uint64_t(pfx_req_mb) << 20,
                                                pfx_shm_share_en, pfx_shm_name, pfx_eff_budget_bytes);
        if (pfx_eff_budget_bytes > 0) {
            try {
                pfx_pool.create_owner(pfx_pool_cfg);
                rpc->arena.pfx_pool_enabled = 1;
                rpc->arena.pfx_pool_shm_share = pfx_pool_cfg.shm_share ? 1 : 0;
                rpc->arena.pfx_pool_block_stride = pfx_pool_cfg.block_stride;
                rpc->arena.pfx_pool_ckpt_stride = pfx_pool_cfg.ckpt_stride;
                rpc->arena.pfx_pool_max_blocks = pfx_pool_cfg.max_blocks;
                rpc->arena.pfx_pool_max_ckpts = pfx_pool_cfg.max_ckpts;
                rpc->arena.pfx_pool_block_data_off = pfx_pool_cfg.block_data_off;
                rpc->arena.pfx_pool_ckpt_data_off = pfx_pool_cfg.ckpt_data_off;
                rpc->arena.pfx_pool_total_bytes = pfx_pool_cfg.total_bytes;
                if ((pfx_eff_budget_bytes >> 20) < uint64_t(pfx_req_mb)) {
                    std::printf("[prefix_radix] Auto-capped G2M_PREFIX_CACHE_MB %lld -> %llu MiB (<= shm_avail/3)\n",
                                static_cast<long long>(pfx_req_mb),
                                static_cast<unsigned long long>(pfx_eff_budget_bytes >> 20));
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr,
                             "[prefix_radix] WARNING: failed to reserve /dev/shm pool (%s); disabling RAM prefix cache cleanly\n",
                             e.what());
                pfx_eff_budget_bytes = 0;
                rpc->arena.pfx_pool_enabled = 0;
            }
        }
    }
    coord.barrier();
    if (rank > 0 && rpc->arena.pfx_pool_enabled) {
        PrefixShmPool::Config wcfg;
        wcfg.shm_name = pfx_shm_name;
        wcfg.shm_share = (rpc->arena.pfx_pool_shm_share != 0);
        wcfg.block_stride = rpc->arena.pfx_pool_block_stride;
        wcfg.ckpt_stride = rpc->arena.pfx_pool_ckpt_stride;
        wcfg.max_blocks = rpc->arena.pfx_pool_max_blocks;
        wcfg.max_ckpts = rpc->arena.pfx_pool_max_ckpts;
        wcfg.block_data_off = rpc->arena.pfx_pool_block_data_off;
        wcfg.ckpt_data_off = rpc->arena.pfx_pool_ckpt_data_off;
        wcfg.total_bytes = rpc->arena.pfx_pool_total_bytes;
        pfx_pool.attach_worker(wcfg);
    }
    if (pfx_req_mb > 0) engine.warm_prefix_stage_bufs();
    publish_rank_telemetry(engine, rank, rpc);
    coord.barrier();

    std::vector<float> logits_tmp;
    SlotHistory slot_hist[kMaxSlotsPerRank];
    LocalPrefixStore pfx_store;
    GuidedRuntimeCtx guided_ctx;
    guided_ctx.vocab = guided_vocab;
    guided_ctx.enabled = args.guided_decoding && (guided_vocab != nullptr) && guided_vocab->ready();

    if (rank > 0) {
        Dsv41ModelBackend worker_backend(engine, rank, world_size, slots_per_rank);
        constexpr int rpc_spin_us = 2000;
        uint64_t seen = 0;
        for (;;) {
            if (rpc->seq.load(std::memory_order_acquire) == seen) {
                if (rpc_spin_us > 0) {
                    const auto t_spin = std::chrono::steady_clock::now();
                    while (rpc->seq.load(std::memory_order_acquire) == seen) {
                        if (rpc->telemetry.shutdown_requested.load(std::memory_order_acquire) != 0 || coord.has_error()) break;
                        for (int k = 0; k < 64; ++k) {
#if defined(__x86_64__) || defined(__i386__)
                            __builtin_ia32_pause();
#endif
                        }
                        const auto el_us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_spin).count();
                        if (el_us >= rpc_spin_us) break;
                    }
                }
                while (rpc->seq.load(std::memory_order_acquire) == seen) {
                    if (coord.has_error()) break;
                    if (rpc->telemetry.shutdown_requested.load(std::memory_order_acquire) != 0 &&
                        rpc->ctrl.hdr.kind == g2m::StepFrameKind::Quit) {
                        break;
                    }
                    if (g_worker_sig_num != 0 && ::getppid() == 1) break;
                    usleep(20);
                }
            }
            const uint64_t cur_seq = rpc->seq.load(std::memory_order_acquire);
            if (cur_seq == seen) {
                if (coord.has_error() || rpc->ctrl.hdr.kind == g2m::StepFrameKind::Quit ||
                    (g_worker_sig_num != 0 && ::getppid() == 1))
                    break;
                continue;
            }
            seen = cur_seq;
            if (rpc->ctrl.hdr.abi_ver != g2m::kStepFrameAbiVersion) {
                std::fprintf(stderr,
                             "FATAL [rank %d]: StepFrame ABI mismatch (peer=%u local=%u); aborting worker loop\n",
                             rank, static_cast<unsigned>(rpc->ctrl.hdr.abi_ver),
                             static_cast<unsigned>(g2m::kStepFrameAbiVersion));
                coord.signal_error();
                break;
            }
            if (rpc->ctrl.hdr.kind == g2m::StepFrameKind::Quit) break;
            execute_rpc_command(engine, coord, rank, rpc, logits_tmp, slot_hist, pfx_store, pfx_pool, slots_per_rank, &guided_ctx);
            coord.barrier();
        }
        rpc->telemetry.quit_acked_mask.fetch_or(1u << uint32_t(rank), std::memory_order_release);
        guided_ctx.stop_prefetcher();
        worker_backend.shutdown();
        return 0;
    }

    // ---- Rank 0: Unified Layer-2 ServingEngine + OpenAI HTTP Frontend ----
    std::unique_ptr<Tokenizer> owned_tok;
    if (!shared_tok) {
        owned_tok = std::make_unique<Tokenizer>(args.ckpt_dir + "/tokenizer.json");
        shared_tok = owned_tok.get();
    }
    const Tokenizer& tok = *shared_tok;

    PrefixDiskStore pfx_disk;
    PrefixRadixDir radix_dir;
    if (pfx_eff_budget_bytes > 0) {
        const PrefixKvLayout pfx_layout = engine.prefix_kv_layout();
        if (!pfx_disk_dir.empty()) {
            PrefixDiskStore::Config dcfg;
            dcfg.dir = pfx_disk_dir;
            dcfg.max_disk_bytes = (args.prefix_disk_max_mb > 0) ? (uint64_t(args.prefix_disk_max_mb) << 20) : 0ull;
            dcfg.async_writes = args.prefix_disk_async;
            dcfg.io_threads = uint32_t(std::clamp(args.prefix_disk_io_threads, 1, 16));
            dcfg.model_fingerprint = pfx_layout.model_fingerprint;
            if (!args.prefix_disk_fp_salt.empty()) {
                dcfg.model_fingerprint.h1 ^= PrefixHash128::checksum64(args.prefix_disk_fp_salt.data(),
                                                                       args.prefix_disk_fp_salt.size());
                dcfg.model_fingerprint.h2 ^= (uint64_t(PrefixHash128::crc32(args.prefix_disk_fp_salt.data(),
                                                                            args.prefix_disk_fp_salt.size())) << 17) ^
                                             0x53414c5446503230ull;
            }
            pfx_disk.init(dcfg, pfx_layout);
            if (pfx_disk.enabled()) {
                std::printf("[prefix_disk] L2/L3 NVMe persistence active: dir=%s budget=%lld MiB async=%d io_threads=%u fp=%s\n",
                            pfx_disk.dir().c_str(), static_cast<long long>(args.prefix_disk_max_mb),
                            dcfg.async_writes ? 1 : 0, dcfg.io_threads, pfx_disk.model_fingerprint().hex().c_str());
            }
        }
        radix_dir.init(pfx_layout, pfx_eff_budget_bytes, pfx_pool_cfg.max_blocks, pfx_pool_cfg.max_ckpts,
                       &pfx_pool, pfx_disk.enabled() ? &pfx_disk : nullptr);
    }

    Dsv41ClusterBackend cluster_backend(args, engine, coord, rpc, logits_tmp, slot_hist, pfx_store,
                                        pfx_pool, guided_ctx, world_size, slots_per_rank);
    const int32_t think_end_id = tok.token_id("</think>");
    Dsv41ChatCodec chat_codec(think_end_id);

    const bool tp4 = engine.tp4_dense_enabled();
    const int sched_world = engine.dp_groups();
    const bool single_dp = (sched_world == 1);
    const int max_conc = sched_world * slots_per_rank;
    const std::string topo_mode = cluster_backend.capabilities().architecture_tag;

    const char* env_raw_slice = std::getenv("G2M_CHUNKED_PREFILL_SLICE");
    const bool slice_env_explicit = (env_raw_slice && *env_raw_slice);
    const int raw_slice = std::max(0, server_env_int("G2M_CHUNKED_PREFILL_SLICE", tp4 ? 4096 : 2048));
    const int chunk_slice_toks = (raw_slice > 0) ? std::max(1024, ((raw_slice + 1023) / 1024) * 1024) : 0;
    const int default_active_slice = throughput_profile ? 4096 : 512;
    const int raw_active_slice = (args.chunk_active_slice_toks > 0)
        ? args.chunk_active_slice_toks
        : (slice_env_explicit ? chunk_slice_toks : default_active_slice);
    const int chunk_active_slice_toks = (chunk_slice_toks == 0 || raw_active_slice <= 0)
        ? 0
        : std::max(256, ((raw_active_slice + 255) / 256) * 256);

    const bool hybrid_batch_enabled = resolve_hybrid_batch_enabled(
        args.hybrid_batch, single_dp, engine.is_dp2_tp4(), throughput_profile, use_dspark,
        engine.supports_hybrid_step());
    const int default_prefill_share = throughput_profile ? 75 : 50;
    const int prefill_share_pct = std::clamp(server_env_int("G2M_PREFILL_SHARE_PCT", default_prefill_share), 0, 95);
    const int eff_coalesce_ms = args.coalesce_ms_set ? args.coalesce_ms : (throughput_profile ? 5 : 2);
    const float default_temperature = std::max(0.0f, float(server_env_double("G2M_DEFAULT_TEMPERATURE", 0.0)));
    const float default_top_p = std::clamp(float(server_env_double("G2M_DEFAULT_TOP_P", 1.0)), 1e-4f, 1.0f);
    std::string api_key = args.api_key;
    if (api_key.empty()) {
        if (const char* env_k = std::getenv("G2M_API_KEY"); env_k && *env_k) api_key = env_k;
    }
    const char* env_max_q = std::getenv("G2M_MAX_QUEUE");
    const bool max_q_explicit = args.max_queue_set || (env_max_q && *env_max_q);
    const int default_max_queue = std::max(args.max_queue, max_conc);
    const int max_queue = std::max(0, server_env_int("G2M_MAX_QUEUE", max_q_explicit ? args.max_queue : default_max_queue));
    const int default_max_tokens = std::max(1, server_env_int("G2M_DEFAULT_MAX_TOKENS", args.default_max_tokens));
    const int keepalive_sec = std::max(0, server_env_int("G2M_SSE_KEEPALIVE_SEC", args.keepalive_sec));
    const bool log_requests = (server_env_int("G2M_LOG_REQUESTS", 1) != 0);

    ServingEngineConfig se_cfg;
    se_cfg.arch_name = "dsv41";
    se_cfg.topology_label = topo_mode;
    se_cfg.profile_name = serving_profile;
    se_cfg.dp_size = sched_world;
    se_cfg.tp_size = engine.tp_size();
    se_cfg.max_slots = slots_per_rank;
    se_cfg.kv_cap = gen_seq_cap;
    se_cfg.prompt_logprobs_cap = kMaxPromptLpTokens;
    se_cfg.prefill_share_pct = prefill_share_pct;
    se_cfg.roce_sysfs_dir = args.roce_sysfs_dir;
    se_cfg.roce_modules = args.modules;

    se_cfg.frontend.served_name = args.served_name;
    se_cfg.frontend.ckpt_dir = args.ckpt_dir;
    se_cfg.frontend.api_key = api_key;
    se_cfg.frontend.max_seq_len = args.max_seq_len;
    se_cfg.frontend.gen_seq_cap = gen_seq_cap;
    se_cfg.frontend.seq_guard_cfg = seq_guard_cfg;
    se_cfg.frontend.max_conc = max_conc;
    se_cfg.frontend.max_queue = max_queue;
    se_cfg.frontend.default_max_tokens = default_max_tokens;
    se_cfg.frontend.keepalive_sec = keepalive_sec;
    se_cfg.frontend.default_temperature = default_temperature;
    se_cfg.frontend.default_top_p = default_top_p;
    se_cfg.frontend.log_requests = log_requests;
    se_cfg.frontend.max_decompress_mb = args.max_decompress_mb;
    se_cfg.frontend.guided_decoding_enabled = guided_ctx.enabled;
    se_cfg.frontend.server_role = args.server_role;
    se_cfg.frontend.listen_port = args.port;

    auto& cl = se_cfg.cluster;
    cl.enable_cluster_scheduler = true;
    cl.world_size = world_size;
    cl.slots_per_rank = slots_per_rank;
    cl.dummy_slot = dummy_slot;
    cl.gen_seq_cap = gen_seq_cap;
    cl.seq_guard_cfg = seq_guard_cfg;
    cl.throughput_profile = throughput_profile;
    cl.use_spec_drafter = use_dspark;
    cl.smart_dyn_k_mode = smart_dyn_k_mode;
    cl.eos_id = tok.eos_id();
    cl.eot_id = tok.token_id("<|EOT|>");
    cl.think_end_id = think_end_id;
    cl.bos_id = std::max(0, tok.bos_id());
    cl.chunk_slice_toks = chunk_slice_toks;
    cl.chunk_active_slice_toks = chunk_active_slice_toks;
    cl.user_chunk_active_slice_toks = args.chunk_active_slice_toks;
    cl.slice_env_explicit = slice_env_explicit;
    cl.hybrid_batch_enabled = hybrid_batch_enabled;
    cl.prefill_share_pct = prefill_share_pct;
    cl.eff_coalesce_ms = eff_coalesce_ms;
    cl.allow_dp_prefill = (sched_world > 1);
    cl.http_batch_prefill = use_dspark && !engine.use_tp4_moe();
    const bool smart_dyn_k_on = (smart_dyn_k_mode != g2m::DynKMode::Off);
    cl.mtp_varlen = use_dspark && !smart_dyn_k_on && engine.mtp_varlen_enabled();
    cl.prompt_lookup_enabled = use_dspark && (args.prompt_lookup != 0);
    cl.dp_length_aware = args.dp_length_aware;
    cl.c1_t12_enabled = cl.prompt_lookup_enabled && engine.c1_t12_supported();
    cl.c1_t12_max_pos = cl.c1_t12_enabled ? engine.c1_t12_max_pos() : 0;
    cl.leviathan_draft = use_dspark;
    cl.adaptive_spec = false;
    cl.c1_tree_mode = args.c1_tree_mode;
    cl.replay_tail = server_replay_tail();
    cl.prefill_bypass_max_delta = args.prefill_bypass_max_delta;
    cl.prefill_aging_sec = args.prefill_aging_sec;
    cl.prefill_bypass_quota = args.prefill_bypass_quota;
    cl.snap_policy.async_finalize = args.prefix_async_snapshot;
    cl.snap_policy.post_decode_enabled = args.prefix_post_decode_snapshot;
    (void)PrefixSnapshotPolicy::parse_think_mode(args.prefix_think_snapshot, cl.snap_policy.think_mode);
    cl.prefix_post_decode_snapshot = args.prefix_post_decode_snapshot;
    cl.prefix_async_snapshot = args.prefix_async_snapshot;
    cl.prefix_think_snapshot = args.prefix_think_snapshot;
    cl.prefix_peer_auto = args.prefix_peer_auto;
    cl.prefix_peer_shms = args.prefix_peer_shms;
    cl.prefix_shm_name = pfx_shm_name;
    cl.prefix_eff_budget_bytes = pfx_eff_budget_bytes;
    cl.prefix_req_mb = pfx_req_mb;
    cl.pfx_pool = &pfx_pool;
    cl.pfx_disk = &pfx_disk;
    cl.radix_dir = (pfx_eff_budget_bytes > 0) ? &radix_dir : nullptr;
    // W9 Phase 2: Unified HPU 32L/3x3 VisionTowerRunner + LGPL libav + Issue #9 VisionMetaCache (Rank 0 only; 0 B HBM on Stream).
    std::shared_ptr<VisionPipeline> vis_pipe;
    std::atomic<ServingEngine*> srv_wake_ptr{nullptr};
    std::string vis_bundle;
    const size_t meta_cache_bytes = size_t(std::max(0, args.vision_meta_cache_mb)) << 20;
    if (parse_hpu_vision_arg(args.vision_endpoint, "/dev/shm/g2m/vision/dsv41_vision.bin", vis_bundle)) {
        VisionHpuMode vmode = VisionHpuMode::Auto;
        (void)parse_vision_hpu_mode(args.vision_hpu_mode, vmode);
        VideoDecoderBackend vdec = VideoDecoderBackend::Auto;
        (void)parse_video_decoder_backend(args.video_decoder, vdec);
        vis_pipe = std::make_shared<VisionPipeline>();
        vis_pipe->init_tower_hpu(
            dev, syn_st, rt, VisionTowerSpec::make_vit_32l_3x3_exact(), vis_bundle, vmode,
            engine.ephemeral_prefill_scratch_view(), args.tpc_obj_dir,
            args.vision_fallback_endpoint, args.vision_timeout_ms, vdec, meta_cache_bytes,
            [&srv_wake_ptr]() {
                if (ServingEngine* sp = srv_wake_ptr.load(std::memory_order_acquire)) {
                    sp->wake_scheduler();
                }
            });
        cl.vision_client = vis_pipe->client();
        cl.vision_has_pending_fn = [vis_pipe]() { return vis_pipe->queued_job_count() > 0; };
        cl.vision_drain_fn = [vis_pipe](bool has_dec, bool has_pf, double itl_ms) {
            (void)vis_pipe->drain_interleaved(has_dec, has_pf, itl_ms);
        };
        std::printf("[g2m_server] HPU vision tower enabled: %s (mode=%s, w=%.2f MiB, sc=%.2f MiB, borrowed=%.2f MiB, huge2m=%d, video=%s, meta_cache=%d MiB)\n",
                    vis_bundle.c_str(),
                    vis_pipe->tower_active_mode() == VisionHpuMode::Stream ? "stream" : "resident",
                    double(vis_pipe->weights_bytes()) / double(1ull << 20),
                    double(vis_pipe->scratch_bytes()) / double(1ull << 20),
                    double(vis_pipe->tower_borrowed_scratch_bytes()) / double(1ull << 20),
                    int(vis_pipe->tower_host_slab_is_hugepage()),
                    vis_pipe->video_backend_active().c_str(),
                    args.vision_meta_cache_mb);
    } else {
        cl.vision_client = std::make_shared<VisionSidecarClient>(
            args.vision_endpoint, args.vision_fallback_endpoint, args.vision_timeout_ms);
        cl.vision_client->set_backend_info("sidecar", "pyav");
        if (meta_cache_bytes > 0 && cl.vision_client->enabled()) {
            auto mc = std::make_shared<VisionMetaCache>(meta_cache_bytes);
            std::array<uint8_t, 16> pfx{};
            (void)mc->set_epoch("sidecar:" + args.vision_endpoint, pfx, "bf16");
            cl.vision_client->set_meta_cache(std::move(mc));
        }
    }
    cl.cb_cfg.enabled = args.circuit_breaker || (server_env_int("G2M_CIRCUIT_BREAKER", 0) != 0);
    cl.cb_cfg.max_cycles = std::max(0, args.cb_max_cycles);
    cl.cb_cfg.min_span = std::max(1, args.cb_min_span);
    cl.cb_cfg.max_nudges = std::max(0, args.cb_max_nudges);
    cl.cb_cfg.test_nan_step = server_env_int("G2M_CB_TEST_NAN", -1);
    cl.cb_cfg.snapshot_path = !args.cb_snapshot_path.empty()
                                  ? args.cb_snapshot_path
                                  : server_env_str("G2M_CB_SNAPSHOT", "");
    cl.fr_cfg.dump_path = !args.flight_recorder_path.empty()
                              ? args.flight_recorder_path
                              : server_env_str("G2M_FLIGHT_RECORDER_PATH", "");
    cl.fr_cfg.enabled = !cl.fr_cfg.dump_path.empty() || (server_env_int("G2M_FLIGHT_RECORDER", 0) != 0);

    ServingEngine serving_engine(cluster_backend, tok, chat_codec, /*vision=*/nullptr,
                                 guided_ctx.enabled ? guided_vocab : nullptr, se_cfg);
    srv_wake_ptr.store(&serving_engine, std::memory_order_release);

    httplib::Server svr;
    register_frontend_routes(svr, serving_engine);
    svr.new_task_queue = [max_conc]() -> httplib::TaskQueue* {
        return new httplib::ThreadPool(std::max<size_t>(128, size_t(max_conc) + 32));
    };

    g_rank0_sig_num = 0;
    if (::pipe2(g_rank0_sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        g_rank0_sig_pipe[0] = -1;
        g_rank0_sig_pipe[1] = -1;
    }
    install_signal_handler(SIGINT, handle_rank0_sig);
    install_signal_handler(SIGTERM, handle_rank0_sig);

    std::atomic<bool> watch_exit{false};
    std::thread shutdown_watcher([&]() {
        bool logged = false;
        while (!watch_exit.load(std::memory_order_acquire)) {
            if (g_rank0_sig_pipe[0] >= 0) {
                struct pollfd pfd{g_rank0_sig_pipe[0], POLLIN, 0};
                const int pr = ::poll(&pfd, 1, 50);
                if (pr > 0 && (pfd.revents & POLLIN)) {
                    char sink[32];
                    while (::read(g_rank0_sig_pipe[0], sink, sizeof(sink)) > 0) {}
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (g_rank0_sig_num != 0) {
                if (!logged) {
                    logged = true;
                    std::printf("[g2m_server] received signal %d: draining HTTP & shutting down cleanly...\n",
                                int(g_rank0_sig_num));
                    std::fflush(stdout);
                    serving_engine.begin_drain();
                }
                svr.stop();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    });

    const int64_t pfx_budget_mb = int64_t(pfx_eff_budget_bytes >> 20);
    const bool pfx_active = (pfx_budget_mb > 0);
    std::printf("[g2m_server] READY on http://%s:%d (%d-card %s continuous batching, profile=%s, drafter=%s, max_seq=%d, max_conc=%d, max_queue=%d, default_max_tok=%d, keepalive=%ds, auth=%d, chunk_slice=%d, active_slice=%d, prefill_share=%d%%, coalesce_ms=%d, default_temp=%.2f, default_top_p=%.2f, prefix_cache=%lld MiB [req=%lld MiB radix=%d shm=%d post_decode=%d disk=%d], shutdown_timeout=%ds, model=%s, vocab=%zu)\n",
                args.host.c_str(), args.port, world_size, topo_mode.c_str(), serving_profile.c_str(),
                use_dspark ? engine.drafter_name() : "none", args.max_seq_len, max_conc,
                max_queue, default_max_tokens, keepalive_sec, api_key.empty() ? 0 : 1,
                chunk_slice_toks, chunk_active_slice_toks, prefill_share_pct, eff_coalesce_ms,
                double(default_temperature), double(default_top_p),
                static_cast<long long>(pfx_budget_mb),
                static_cast<long long>(pfx_req_mb),
                pfx_active ? 1 : 0, (pfx_active && pfx_shm_share_en) ? 1 : 0,
                (pfx_active && args.prefix_post_decode_snapshot) ? 1 : 0,
                pfx_disk.enabled() ? 1 : 0, args.shutdown_timeout_sec,
                args.served_name.c_str(), tok.vocab_size());
    {
        const auto em = engine.effective_manifest();
        std::printf("[g2m_server] EFFECTIVE_MANIFEST commit=%s topo=%s comm=%s dense_w=%s dense_pf=%s dense_dec=%s moe_w=%s moe_act=%s kv=%s lm_head=%s coll=%s pf_hilo=%d pf_attn_fp8=%d pf_w2_1p=%d two_stage_lm=%d hcl_f32=%d comm_rs_fp32=%d pf_1cat=%d pf_tbo=%d comm_max_lanes=%u moe_f8_143=%d w2_hilo=%d hbmL=%d wht_rot=%d wht64=%d(%s,%s,%d/40) wht32=%d(%s,%d/40) zsurv=%d epifuse=%d ep8_rep=%d eplb_trickle=%d dp_mme_idx=%d route3b=%d route3b_l20=%d route1c=%d pf_idx_fp8=%d pf_sp_dedup=%d mme_merge=%d dyn_ovf_b=%d splitk=%d dp_la=%d rdec=%d(surplus=%d,applied=%d,smir=%d,unbound=%d) c1_r3b=%d c1_short4k=%d(act=%d) eng_pre=%d draft_tp_moe=%d(f=%d,%s) fp=%s\n",
                    em.git_commit.c_str(), em.topology.c_str(), em.comm_backend.c_str(),
                    em.dense_weight_dtype.c_str(), em.dense_act_prefill.c_str(), em.dense_act_decode.c_str(),
                    em.moe_weight_dtype.c_str(), em.moe_act_dtype.c_str(), em.kv_dtype.c_str(),
                    em.lm_head_dtype.c_str(), em.collective_dtype.c_str(),
                    em.pf_hilo_mask, em.pf_attn_fp8, em.pf_w2_1pass ? 1 : 0,
                    em.use_two_stage_lmhead ? 1 : 0, em.use_hcl_fp32 ? 1 : 0,
                    em.comm_rs_fp32 ? 1 : 0, em.pf_1cat_moe ? 1 : 0,
                    em.pf_tbo ? 1 : 0, em.comm_max_lanes,
                    em.use_moe_fp8_143 ? 1 : 0, em.use_moe_w2_hilo ? 1 : 0,
                    em.hbm_fp8_layers, em.moe_w2_wht_rot,
                    em.moe_w2_wht64 ? 1 : 0, em.moe_w2_wht64_scope.c_str(),
                    em.layer_wht64_mask_hex.c_str(), em.wht64_layer_count,
                    em.moe_w2_wht32 ? 1 : 0, em.layer_wht_mask_hex.c_str(), em.moe_w2_wht32_layers,
                    em.pf_idx_zero_survivor ? 1 : 0, em.epilogue_f8_fuse ? 1 : 0,
                    em.ep8_dyn_replicas, em.eplb_trickle ? 1 : 0,
                    em.dp_mme_idx_enabled ? 1 : 0, em.route3b ? 1 : 0, em.route3b_l20_only ? 1 : 0,
                    em.route1c ? 1 : 0, em.pf_idx_fp8 ? 1 : 0, em.pf_att_sp_dedup ? 1 : 0,
                    em.dsv41_mme_merge ? 1 : 0, em.dyn_ovf_batch ? 1 : 0, em.mme_splitk ? 1 : 0,
                    args.dp_length_aware ? 1 : 0,
                    em.host_kv_hbm_rows, em.rdec_surplus ? 1 : 0, em.rdec_surplus_applied ? 1 : 0,
                    em.stream_idx_mirror ? 1 : 0, em.stream_mir_unbound ? 1 : 0,
                    em.c1_route3b ? 1 : 0, em.c1_attn_short_4k ? 1 : 0, em.c1_attn_short_4k_active ? 1 : 0,
                    em.engram_l1_prelaunch ? 1 : 0, em.draft_tp_moe ? 1 : 0, em.draft_tp_moe_f_loc,
                    em.draft_tp_moe_reason.c_str(),
                    em.weight_fingerprint.c_str());
    }
    std::fflush(stdout);

    if (g_rank0_sig_num == 0) {
        svr.listen(args.host, args.port);
    }

    serving_engine.begin_drain();
    if (vis_pipe) vis_pipe->begin_shutdown();
    srv_wake_ptr.store(nullptr, std::memory_order_release);
    watch_exit.store(true, std::memory_order_release);
    if (shutdown_watcher.joinable()) shutdown_watcher.join();
    if (g_rank0_sig_pipe[0] >= 0) { ::close(g_rank0_sig_pipe[0]); g_rank0_sig_pipe[0] = -1; }
    if (g_rank0_sig_pipe[1] >= 0) { ::close(g_rank0_sig_pipe[1]); g_rank0_sig_pipe[1] = -1; }

    serving_engine.shutdown();
    return 0;
    } catch (...) {
        coord.signal_error();
        rpc->telemetry.shutdown_requested.store(1u, std::memory_order_release);
        if (rank == 0) {
            rpc->ctrl.reset_for(g2m::StepFrameKind::Quit, rpc->seq.load(std::memory_order_relaxed) + 1u);
            rpc->seq.fetch_add(1, std::memory_order_release);
        }
        throw;
    }
}

}  // namespace

std::unique_ptr<ChatCodec> make_dsv41_chat_codec(int32_t think_end_id) {
    return std::make_unique<Dsv41ChatCodec>(think_end_id);
}

int run_dsv41_worker(const ServerArgs& args, int rank, int world_size, int module_id,
                     const std::string& shm_name, const std::string& pfx_shm_name,
                     ServerRpcBoard* rpc, const Tokenizer* shared_tok,
                     const GuidedVocabIndex* shared_gv,
                     TinyLfuRowCache* const shared_engram_caches[2]) {
    return run_worker(args, rank, world_size, module_id, shm_name, pfx_shm_name, rpc, shared_tok, shared_gv,
                      shared_engram_caches);
}

}  // namespace srv_detail
}  // namespace g2m
