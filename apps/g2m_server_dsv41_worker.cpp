// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash worker lifecycle, chat codec, and telemetry publisher (Track C untouched).
#include "g2m_server_state.hpp"
#include "g2m/serving_supervisor.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/host_table_residency.hpp"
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

std::unique_ptr<ServingBackend> make_dsv41_serving_backend(ServerRuntimeContext& ctx);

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
        rpc->rank_admit_free[rank] = kb.admission_free_pages;
        rpc->rank_host_priv[rank] = kb.host_private_bytes;
    }
    rpc->rank_synapse_total_bytes[rank] = hb.synapse_total_bytes;
    rpc->rank_synapse_free_bytes[rank] = hb.synapse_free_bytes;
    rpc->rank_code_pool_used[rank] = hb.code_pool_used_bytes;
    rpc->rank_code_pool_cap[rank] = hb.code_pool_cap_bytes;
    rpc->rank_code_pool_evictions[rank] = engine.code_pool_eviction_count();
    rpc->rank_kv_pool_total_frames[rank] = uint64_t(std::max(0, kb.total_frames));
    rpc->rank_kv_pool_used_frames[rank] = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    rpc->rank_dp_residency_mask[rank] = engine.dp_plan_residency_mask();
    rpc->rank_telemetry_valid[rank] = 1;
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

void dsv41_populate_health(ServerRuntimeContext& ctx, ojson& j) {
    const auto& args = ctx.args;
    const int world_size = ctx.world_size;
    const auto& topo_mode = ctx.topo_mode;
    const int tp_sz = ctx.tp_sz;
    const int sched_world = ctx.sched_world;
    const auto& serving_profile = ctx.serving_profile;
    const bool tp4 = ctx.tp4;
    const bool use_dspark = ctx.use_dspark;
    auto& engine = ctx.engine;
    const int max_conc = ctx.max_conc;
    auto& active_gauge = ctx.active_gauge;
    auto& pending_gauge = ctx.pending_gauge;
    auto& req_counter = ctx.req_counter;
    auto& total_gen_tokens = ctx.total_gen_tokens;
    auto& total_decode_steps = ctx.total_decode_steps;
    auto& total_decode_wall_us = ctx.total_decode_wall_us;
    auto& cl1_cur_bucket_gauge = ctx.cl1_cur_bucket_gauge;
    auto& cl1_scale_ups_total = ctx.cl1_scale_ups_total;
    auto& cl1_scale_downs_total = ctx.cl1_scale_downs_total;
    auto& cl1_fb128_steps_total = ctx.cl1_fb128_steps_total;
    auto& cl1_fb128_f2_steps_total = ctx.cl1_fb128_f2_steps_total;
    auto& cl1_fb96_steps_total = ctx.cl1_fb96_steps_total;
    auto& cl1_b16_steps_total = ctx.cl1_b16_steps_total;
    auto& total_dspark_tokens = ctx.total_dspark_tokens;
    auto& total_dspark_slot_steps = ctx.total_dspark_slot_steps;
    auto& dspark_acc_hist = ctx.dspark_acc_hist;
    const auto smart_dyn_k_mode = ctx.smart_dyn_k_mode;
    auto& smart_dyn_k_cur_gauge = ctx.smart_dyn_k_cur_gauge;
    auto& smart_dyn_k_k1_steps = ctx.smart_dyn_k_k1_steps;
    auto& smart_dyn_k_k2_steps = ctx.smart_dyn_k_k2_steps;
    auto& smart_dyn_k_k3_steps = ctx.smart_dyn_k_k3_steps;
    auto& smart_dyn_k_k4_steps = ctx.smart_dyn_k_k4_steps;
    auto& smart_dyn_k_k6_steps = ctx.smart_dyn_k_k6_steps;
    auto& smart_dyn_k_tree6_steps = ctx.smart_dyn_k_tree6_steps;
    auto& smart_dyn_k_transitions = ctx.smart_dyn_k_transitions;
    auto& smart_dyn_k_k1_probes = ctx.smart_dyn_k_k1_probes;
    auto& smart_dyn_k_k_sum = ctx.smart_dyn_k_k_sum;
    auto& smart_dyn_k_steps_total = ctx.smart_dyn_k_steps_total;
    auto& low_accept_gauge = ctx.low_accept_gauge;
    auto& spec_paused_gauge = ctx.spec_paused_gauge;
    const bool adaptive_dspark = ctx.adaptive_dspark;
    const bool mtp_varlen = ctx.mtp_varlen;
    auto& total_mtp_verify_tokens = ctx.total_mtp_verify_tokens;
    auto& total_mtp_verify_slots = ctx.total_mtp_verify_slots;
    const bool http_batch_prefill = ctx.http_batch_prefill;
    constexpr bool async_deliver = true;
    constexpr bool sse_batch_flush = true;
    constexpr bool fast_sse_json = true;
    const int prefill_share_pct = ctx.prefill_share_pct;
    const int eff_coalesce_ms = ctx.eff_coalesce_ms;
    constexpr bool pfx_priority = true;
    const int chunk_slice_toks = ctx.chunk_slice_toks;
    const int chunk_active_slice_toks = ctx.chunk_active_slice_toks;
    const int64_t pfx_budget_mb = ctx.pfx_budget_mb;
    constexpr bool pfx_radix_en = true;
    constexpr bool pfx_shm_share_en = true;
    auto& pfx_disk = ctx.pfx_disk;
    auto& pfx_entries_gauge = ctx.pfx_entries_gauge;
    auto& pfx_blocks_gauge = ctx.pfx_blocks_gauge;
    auto& pfx_block_bytes_gauge = ctx.pfx_block_bytes_gauge;
    auto& pfx_ckpt_bytes_gauge = ctx.pfx_ckpt_bytes_gauge;
    auto& pfx_used_bytes_gauge = ctx.pfx_used_bytes_gauge;
    auto& pfx_hits_gauge = ctx.pfx_hits_gauge;
    auto& pfx_misses_gauge = ctx.pfx_misses_gauge;
    auto& pfx_saved_toks_gauge = ctx.pfx_saved_toks_gauge;
    auto& pfx_prompt_toks_gauge = ctx.pfx_prompt_toks_gauge;
    auto& pfx_post_decode_saves_gauge = ctx.pfx_post_decode_saves_gauge;
    auto& pfx_interior_saves_gauge = ctx.pfx_interior_saves_gauge;
    auto& pfx_think_saves_gauge = ctx.pfx_think_saves_gauge;
    auto& pfx_cancel_saves_gauge = ctx.pfx_cancel_saves_gauge;
    auto& pfx_evictions_gauge = ctx.pfx_evictions_gauge;
    auto& pfx_disk_hits_gauge = ctx.pfx_disk_hits_gauge;
    const auto& pfx_shm_name = ctx.pfx_shm_name;
    auto& pfx_peer_mounted_gauge = ctx.pfx_peer_mounted_gauge;
    auto& pfx_peer_hits_gauge = ctx.pfx_peer_hits_gauge;
    auto& pfx_peer_misses_gauge = ctx.pfx_peer_misses_gauge;
    auto& pfx_peer_csum_rej_gauge = ctx.pfx_peer_csum_rej_gauge;
    auto& pfx_peer_gen_conf_gauge = ctx.pfx_peer_gen_conf_gauge;
    auto& pfx_peer_bytes_gauge = ctx.pfx_peer_bytes_gauge;
    auto& pfx_peer_last_copy_us_gauge = ctx.pfx_peer_last_copy_us_gauge;
    auto& pfx_peer_dead_recl_gauge = ctx.pfx_peer_dead_recl_gauge;
    auto& pfx_peer_last_recl_us_gauge = ctx.pfx_peer_last_recl_us_gauge;
    auto& pfx_last_restore_us_gauge = ctx.pfx_last_restore_us_gauge;
    auto& pfx_total_restore_us_gauge = ctx.pfx_total_restore_us_gauge;
    auto& pfx_restore_count_gauge = ctx.pfx_restore_count_gauge;
    const float default_temperature = ctx.default_temperature;
    const float default_top_p = ctx.default_top_p;
    const int default_max_tokens = ctx.default_max_tokens;
    const int max_queue = ctx.max_queue;
    const int keepalive_sec = ctx.keepalive_sec;
    const bool allow_dp_prefill = ctx.allow_dp_prefill;
    const bool prompt_lookup_enabled = ctx.prompt_lookup_enabled;
    auto& prompt_lookup_hits = ctx.prompt_lookup_hits;
    auto& prompt_lookup_shared_hits = ctx.prompt_lookup_shared_hits;
    const bool c1_t12_enabled = ctx.c1_t12_enabled;
    auto& prompt_lookup_t12_hits = ctx.prompt_lookup_t12_hits;
    auto& prompt_lookup_tree_hits = ctx.prompt_lookup_tree_hits;
    auto& prompt_lookup_n8_hits = ctx.prompt_lookup_n8_hits;
    auto& prompt_lookup_n12_hits = ctx.prompt_lookup_n12_hits;
    auto& prompt_lookup_tokens_accepted = ctx.prompt_lookup_tokens_accepted;
    auto* rpc = ctx.rpc;
    auto& guided_ctx = ctx.guided_ctx;
    auto& c1_tree_steps = ctx.c1_tree_steps;
    auto& c1_tree_branch_b_wins = ctx.c1_tree_branch_b_wins;
    auto& c1_tree_n6_steps = ctx.c1_tree_n6_steps;
    auto& c1_tree_n8_steps = ctx.c1_tree_n8_steps;
    auto& c1_tree_n12_steps = ctx.c1_tree_n12_steps;
    const bool leviathan_draft = ctx.leviathan_draft;
    auto& flight_recorder = ctx.flight_recorder;
    const auto& cb_cfg = ctx.cb_cfg;
    auto& cb_trips_total = ctx.cb_trips_total;
    auto& cb_nudges_total = ctx.cb_nudges_total;
    const auto& api_key = ctx.api_key;
    auto& req_rejected_429 = ctx.req_rejected_429;
    auto& vision_client = ctx.vision_client;
    auto& hk_stats_mu = ctx.hk_stats_mu;
    auto& kv_budget_snap = ctx.kv_budget_snap;
    auto& shared_idx_snap = ctx.shared_idx_snap;
    auto& pcie_bp = ctx.pcie_bp;
    auto& pfx_active_leases_gauge = ctx.pfx_active_leases_gauge;
    auto& pfx_leased_blocks_gauge = ctx.pfx_leased_blocks_gauge;
    auto& pfx_active_pins_gauge = ctx.pfx_active_pins_gauge;
    auto& pfx_skipped_waiting_unpins_gauge = ctx.pfx_skipped_waiting_unpins_gauge;
    auto& admit_4b_page_defers = ctx.admit_4b_page_defers;
    auto& admit_4b_host_defers = ctx.admit_4b_host_defers;
    auto& admit_4b_cl2_defers = ctx.admit_4b_cl2_defers;
    auto& park_parked_slots_gauge = ctx.park_parked_slots_gauge;
    auto& park_pending_slots_gauge = ctx.park_pending_slots_gauge;
    auto& park_resumes_total = ctx.park_resumes_total;
    auto& park_evictions_total = ctx.park_evictions_total;
    auto& park_compacts_total = ctx.park_compacts_total;

        const uint64_t ss = total_dspark_slot_steps.load(std::memory_order_relaxed);
        const uint64_t dt = total_dspark_tokens.load(std::memory_order_relaxed);
        const uint64_t mvs = total_mtp_verify_slots.load(std::memory_order_relaxed);
        const uint64_t mvt = total_mtp_verify_tokens.load(std::memory_order_relaxed);
        const uint64_t saved_t = pfx_saved_toks_gauge.load(std::memory_order_relaxed);
        const uint64_t prompt_t = pfx_prompt_toks_gauge.load(std::memory_order_relaxed);
        const uint64_t rst_cnt = pfx_restore_count_gauge.load(std::memory_order_relaxed);
        const uint64_t rst_tot_us = pfx_total_restore_us_gauge.load(std::memory_order_relaxed);
            j["status"] = "ok";
        j["world_size"] = world_size;
        j["topology"] = topo_mode;
        j["tp_size"] = tp_sz;
        j["dp_groups"] = sched_world;
        j["ep_size"] = world_size;
        j["serving_profile"] = serving_profile;
        j["tp4_dense_enabled"] = tp4;
        j["dspark_enabled"] = use_dspark;
        j["drafter"] = use_dspark ? engine.drafter_name() : "none";
        j["max_seq_len"] = args.max_seq_len;
        j["max_concurrency"] = max_conc;
        j["active_requests"] = active_gauge.load(std::memory_order_relaxed);
        j["pending_requests"] = pending_gauge.load(std::memory_order_relaxed);
        j["total_requests"] = req_counter.load(std::memory_order_relaxed);
        j["total_gen_tokens"] = total_gen_tokens.load(std::memory_order_relaxed);
        j["total_decode_steps"] = total_decode_steps.load(std::memory_order_relaxed);
        j["total_decode_wall_us"] = total_decode_wall_us.load(std::memory_order_relaxed);
        j["cl1_cur_bucket"] = cl1_cur_bucket_gauge.load(std::memory_order_relaxed);
        j["cl1_scale_ups_total"] = cl1_scale_ups_total.load(std::memory_order_relaxed);
        j["cl1_scale_downs_total"] = cl1_scale_downs_total.load(std::memory_order_relaxed);
        j["cl1_fb128_steps_total"] = cl1_fb128_steps_total.load(std::memory_order_relaxed);
        j["cl1_fb128_f2_steps_total"] = cl1_fb128_f2_steps_total.load(std::memory_order_relaxed);
        j["cl1_fb96_steps_total"] = cl1_fb96_steps_total.load(std::memory_order_relaxed);
        j["cl1_b16_steps_total"] = cl1_b16_steps_total.load(std::memory_order_relaxed);
        j["code_pool_evictions_total"] = engine.code_pool_eviction_count();
        j["code_pool_fb128_degraded_f2"] = engine.fb128_degraded_to_f2();
        j["avg_tok_per_step"] = (ss > 0) ? (double(dt) / double(ss)) : 0.0;
        j["total_dspark_tokens"] = dt;
        j["total_dspark_slot_steps"] = ss;
        j["dspark_acc_hist"] = nlohmann::json::array({
            dspark_acc_hist[0].load(std::memory_order_relaxed),
            dspark_acc_hist[1].load(std::memory_order_relaxed),
            dspark_acc_hist[2].load(std::memory_order_relaxed),
            dspark_acc_hist[3].load(std::memory_order_relaxed),
            dspark_acc_hist[4].load(std::memory_order_relaxed),
            dspark_acc_hist[5].load(std::memory_order_relaxed),
        });
        {
            const uint64_t dk_tot = smart_dyn_k_steps_total.load(std::memory_order_relaxed);
            const uint64_t dk_sum = smart_dyn_k_k_sum.load(std::memory_order_relaxed);
            j["smart_dyn_k_mode"] = g2m::dyn_k_mode_name(smart_dyn_k_mode);
            j["smart_dyn_k_cur"] = smart_dyn_k_cur_gauge.load(std::memory_order_relaxed);
            j["smart_dyn_k_avg"] = (dk_tot > 0) ? (double(dk_sum) / double(dk_tot)) : 6.0;
            j["smart_dyn_k_k1_steps"] = smart_dyn_k_k1_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_k2_steps"] = smart_dyn_k_k2_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_k3_steps"] = smart_dyn_k_k3_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_k4_steps"] = smart_dyn_k_k4_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_k6_steps"] = smart_dyn_k_k6_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_tree6_steps"] = smart_dyn_k_tree6_steps.load(std::memory_order_relaxed);
            j["smart_dyn_k_transitions"] = smart_dyn_k_transitions.load(std::memory_order_relaxed);
            j["smart_dyn_k_k1_probes"] = smart_dyn_k_k1_probes.load(std::memory_order_relaxed);
        }
        j["low_accept_streams"] = low_accept_gauge.load(std::memory_order_relaxed);
        j["spec_paused_streams"] = spec_paused_gauge.load(std::memory_order_relaxed);
        j["adaptive_dspark"] = adaptive_dspark;
        j["mtp_varlen"] = mtp_varlen;
        j["mtp_avg_verify_len"] = (mvs > 0) ? (double(mvt) / double(mvs)) : 0.0;
        j["http_batch_prefill"] = http_batch_prefill;
        j["async_deliver"] = async_deliver;
        j["sse_batch_flush"] = sse_batch_flush;
        j["fast_sse_json"] = fast_sse_json;
        j["prefill_share_pct"] = prefill_share_pct;
        j["coalesce_ms"] = eff_coalesce_ms;
        j["prefix_priority"] = pfx_priority;
        j["chunked_prefill_slice"] = chunk_slice_toks;
        j["chunked_prefill_active_slice"] = chunk_active_slice_toks;
        j["prefill_bypass_max_delta"] = args.prefill_bypass_max_delta;
        j["prefill_aging_sec"] = args.prefill_aging_sec;
        j["prefill_bypass_quota"] = args.prefill_bypass_quota;
        j["srpt_hol_bypasses_total"] = ctx.srpt_hol_bypasses_total.load(std::memory_order_relaxed);
        j["srpt_overdue_promotions_total"] = ctx.srpt_overdue_promotions_total.load(std::memory_order_relaxed);
        j["prefix_cache_mb"] = pfx_budget_mb;
        j["prefix_radix_enabled"] = pfx_radix_en;
        j["prefix_shm_share"] = pfx_radix_en && pfx_shm_share_en;
        j["prefix_post_decode"] = args.prefix_post_decode_snapshot;
        j["prefix_async_snapshot"] = args.prefix_async_snapshot;
        j["prefix_think_snapshot"] = args.prefix_think_snapshot;
        j["prefix_async_commits_total"] = ctx.pfx_async_commits_total.load(std::memory_order_relaxed);
        j["prefix_async_aborts_total"] = ctx.pfx_async_aborts_total.load(std::memory_order_relaxed);
        j["prefix_async_backpressure_drops"] = ctx.pfx_async_backpressure_drops.load(std::memory_order_relaxed);
        j["prefix_think_deferred_total"] = ctx.pfx_think_deferred_total.load(std::memory_order_relaxed);
        const PrefixDiskStats dsk = pfx_disk.stats();
        j["prefix_disk_enabled"] = dsk.enabled;
        j["prefix_disk_async"] = dsk.async_writes;
        j["prefix_disk_used_mb"] = double(dsk.disk_used_bytes) / double(1ull << 20);
        j["prefix_disk_budget_mb"] = double(dsk.disk_budget_bytes) / double(1ull << 20);
        j["prefix_disk_blocks"] = dsk.disk_blocks;
        j["prefix_disk_ckpts"] = dsk.disk_ckpts;
        j["prefix_disk_evictions"] = dsk.disk_evictions;
        j["prefix_disk_writes"] = dsk.disk_writes;
        j["prefix_disk_write_errors"] = dsk.disk_write_errors;
        j["prefix_disk_corrupt_rejects"] = dsk.disk_corrupt_rejects;
        j["prefix_disk_fingerprint_mismatches"] = dsk.disk_fingerprint_mismatches;
        j["prefix_disk_async_pending"] = dsk.disk_async_pending;
        j["prefix_disk_last_save_ms"] = dsk.last_save_ms;
        j["prefix_disk_last_load_ms"] = dsk.last_load_ms;
        if (dsk.enabled) j["prefix_disk_fingerprint"] = pfx_disk.model_fingerprint().hex();
        j["prefix_cache_entries"] = pfx_entries_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_blocks"] = pfx_blocks_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_block_bytes_mb"] = double(pfx_block_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
        j["prefix_cache_ckpt_bytes_mb"] = double(pfx_ckpt_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
        j["prefix_cache_used_mb"] = double(pfx_used_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
        j["prefix_cache_hits"] = pfx_hits_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_misses"] = pfx_misses_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_saved_tokens"] = saved_t;
        j["prefix_cache_prompt_tokens"] = prompt_t;
        j["prefix_cache_token_hit_rate"] = (prompt_t > 0) ? (double(saved_t) / double(prompt_t)) : 0.0;
        j["prefix_cache_post_decode_saves"] = pfx_post_decode_saves_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_interior_saves"] = pfx_interior_saves_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_think_saves"] = pfx_think_saves_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_cancel_saves"] = pfx_cancel_saves_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_evictions"] = pfx_evictions_gauge.load(std::memory_order_relaxed);
        j["prefix_cache_disk_hits"] = pfx_disk_hits_gauge.load(std::memory_order_relaxed);
        j["prefix_shm_name"] = pfx_shm_name;
        j["prefix_peer_mounted"] = pfx_peer_mounted_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_hits"] = pfx_peer_hits_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_misses"] = pfx_peer_misses_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_checksum_rejects"] = pfx_peer_csum_rej_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_gen_conflicts"] = pfx_peer_gen_conf_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_bytes_copied"] = pfx_peer_bytes_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_last_copy_ms"] = double(pfx_peer_last_copy_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
        j["prefix_peer_dead_leases_reclaimed"] = pfx_peer_dead_recl_gauge.load(std::memory_order_relaxed);
        j["prefix_peer_last_reclaim_ms"] = double(pfx_peer_last_recl_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
        j["prefix_cache_last_restore_ms"] = double(pfx_last_restore_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
        j["prefix_cache_avg_restore_ms"] = (rst_cnt > 0) ? (double(rst_tot_us) / (1000.0 * double(rst_cnt))) : 0.0;
        j["default_temperature"] = default_temperature;
        j["default_top_p"] = default_top_p;
        j["default_max_tokens"] = default_max_tokens;
        j["max_queue"] = max_queue;
        j["keepalive_sec"] = keepalive_sec;
        j["tcp_nodelay"] = true;
        j["dp_prefill_enabled"] = allow_dp_prefill;
        j["prompt_lookup_enabled"] = prompt_lookup_enabled;
        j["prompt_lookup_hits"] = prompt_lookup_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_shared_hits"] = prompt_lookup_shared_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_t12_enabled"] = c1_t12_enabled;
        j["prompt_lookup_t12_hits"] = prompt_lookup_t12_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_tree_hits"] = prompt_lookup_tree_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_n8_hits"] = prompt_lookup_n8_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_n12_hits"] = prompt_lookup_n12_hits.load(std::memory_order_relaxed);
        j["prompt_lookup_tokens_accepted"] = prompt_lookup_tokens_accepted.load(std::memory_order_relaxed);
        {
            const uint64_t g_hits = rpc->guided_mask_cache_hits.load(std::memory_order_relaxed);
            const uint64_t g_miss = rpc->guided_mask_cache_misses.load(std::memory_order_relaxed);
            const uint64_t g_ns = rpc->guided_mask_total_ns.load(std::memory_order_relaxed);
            const uint64_t g_tot = g_hits + g_miss;
            j["guided_decoding_enabled"] = guided_ctx.enabled;
            j["guided_requests_total"] = rpc->guided_requests_total.load(std::memory_order_relaxed);
            j["guided_steps_total"] = rpc->guided_steps_total.load(std::memory_order_relaxed);
            j["guided_fast_accepts_total"] = rpc->guided_fast_accepts_total.load(std::memory_order_relaxed);
            j["guided_mask_interventions_total"] = rpc->guided_mask_interventions_total.load(std::memory_order_relaxed);
            j["guided_mask_cache_hits"] = g_hits;
            j["guided_mask_cache_misses"] = g_miss;
            j["guided_avg_mask_us"] = (g_tot > 0) ? (double(g_ns) / (1000.0 * double(g_tot))) : 0.0;
        }
        j["c1_tree_steps"] = c1_tree_steps.load(std::memory_order_relaxed);
        j["c1_tree_branch_b_wins"] = c1_tree_branch_b_wins.load(std::memory_order_relaxed);
        j["c1_tree_n6_steps"] = c1_tree_n6_steps.load(std::memory_order_relaxed);
        j["c1_tree_n8_steps"] = c1_tree_n8_steps.load(std::memory_order_relaxed);
        j["c1_tree_n12_steps"] = c1_tree_n12_steps.load(std::memory_order_relaxed);
        j["leviathan_draft_enabled"] = leviathan_draft;
        j["flight_recorder_enabled"] = flight_recorder.enabled();
        j["flight_recorder_frames"] = flight_recorder.total_recorded();
        j["circuit_breaker_enabled"] = cb_cfg.enabled;
        j["circuit_breaker_trips"] = cb_trips_total.load(std::memory_order_relaxed);
        j["circuit_breaker_nudges"] = cb_nudges_total.load(std::memory_order_relaxed);
        j["auth_enabled"] = !api_key.empty();
        j["requests_rejected_429"] = req_rejected_429.load(std::memory_order_relaxed);
        j["gzip_zstd_decompress"] = true;
        j["max_decompress_mb"] = args.max_decompress_mb;
        j["vision_enabled"] = vision_client->enabled();
        j["vision_endpoint"] = vision_client->primary_endpoint();
        j["vision_fallback_endpoint"] = vision_client->fallback_endpoint();
        j["vision_requests"] = vision_client->request_count();
        j["vision_failovers"] = vision_client->failover_count();
        j["bias_vl_loaded"] = engine.bias_vl_loaded();
        {
            KvBudgetInfo kb{};
            Dsv41Engine::SharedIdxStats sh{};
            bool bp_act = false;
            {
                std::lock_guard lk(hk_stats_mu);
                kb = kv_budget_snap;
                sh = shared_idx_snap;
                bp_act = pcie_bp.active;
            }
            j["kv_paged"] = kb.paged_idx;
            j["kv_pool_total_frames"] = kb.total_frames;
            j["kv_pool_free_frames"] = kb.free_frames;
            j["kv_pool_admission_free_pages"] = kb.admission_free_pages;
            j["kv_pool_used_idx_frames"] = kb.used_idx_frames;
            j["kv_pool_solo_frames"] = kb.solo_frames;
            j["kv_pool_stage_frames"] = kb.stage_frames;
            j["kv_pool_stage_max_seq"] = kb.stage_max_seq;
            j["kv_pool_evac_moves"] = kb.total_evac_moves;
            j["kv_pool_stage_borrows"] = kb.stage_borrows;
            j["kv_pool_stage_borrow_denials"] = kb.stage_borrow_denials;
            j["kv_pool_shared_page_refs"] = kb.shared_page_refs;
            j["kv_pool_cow_shares"] = kb.cow_shares;
            j["kv_pool_cow_splits"] = kb.cow_splits;
            j["shared_idx_batched_pages"] = sh.batched_pages;
            j["shared_idx_batched_slot_pages"] = sh.batched_slot_pages;
            j["shared_idx_batched_tokens"] = sh.batched_tokens;
            j["shared_idx_single_pages"] = sh.single_pages;
            j["shared_idx_reuse_plan_runs"] = sh.reuse_plan_runs;
            j["shared_idx_multi_plan_runs"] = sh.multi_plan_runs;
            j["host_private_mb"] = double(kb.host_private_bytes) / double(1ull << 20);
            j["host_private_budget_mb"] = double(kb.host_private_budget_bytes) / double(1ull << 20);
            j["prefix_active_leases"] = pfx_active_leases_gauge.load(std::memory_order_relaxed);
            j["prefix_leased_blocks"] = pfx_leased_blocks_gauge.load(std::memory_order_relaxed);
            j["prefix_active_pins"] = pfx_active_pins_gauge.load(std::memory_order_relaxed);
            j["prefix_skipped_waiting_unpins"] = pfx_skipped_waiting_unpins_gauge.load(std::memory_order_relaxed);
            j["admit_4b_page_defers"] = admit_4b_page_defers.load(std::memory_order_relaxed);
            j["admit_4b_host_defers"] = admit_4b_host_defers.load(std::memory_order_relaxed);
            j["admit_4b_cl2_defers"] = admit_4b_cl2_defers.load(std::memory_order_relaxed);
            j["cl2_pcie_backpressure_active"] = bp_act;
            j["parked_slots"] = park_parked_slots_gauge.load(std::memory_order_relaxed);
            j["park_pending_slots"] = park_pending_slots_gauge.load(std::memory_order_relaxed);
            j["park_resumes_total"] = park_resumes_total.load(std::memory_order_relaxed);
            j["park_evictions_total"] = park_evictions_total.load(std::memory_order_relaxed);
            j["park_compacts_total"] = park_compacts_total.load(std::memory_order_relaxed);
        }
        {
            const auto hb = engine.hbm_breakdown();
            const auto per_rank = ctx.collect_per_rank_hbm();
            ojson hbj;
            hbj["synapse_total_bytes"] = hb.synapse_total_bytes;
            hbj["synapse_free_bytes"] = hb.synapse_free_bytes;
            hbj["weights_bytes"] = hb.weights_bytes;
            hbj["kv_fix_bytes"] = hb.kv_fix_bytes;
            hbj["kv_pool_bytes"] = hb.kv_pool_bytes;
            hbj["kv_frame_bytes"] = hb.kv_frame_bytes;
            hbj["scratch_bytes"] = hb.scratch_bytes;
            hbj["code_pool_used_bytes"] = hb.code_pool_used_bytes;
            hbj["code_pool_cap_bytes"] = hb.code_pool_cap_bytes;
            hbj["code_pool_evictions"] = engine.code_pool_eviction_count();
            hbj["kv_pool_utilization"] = (!per_rank.empty()) ? per_rank[0].kv_pool_utilization() : 0.0;
            ojson ranks_arr = ojson::array();
            for (const auto& r : per_rank) {
                ojson rj;
                rj["rank"] = r.rank;
                rj["valid"] = r.valid;
                rj["synapse_total_bytes"] = r.synapse_total_bytes;
                rj["synapse_free_bytes"] = r.synapse_free_bytes;
                rj["code_pool_used_bytes"] = r.code_pool_used_bytes;
                rj["code_pool_cap_bytes"] = r.code_pool_cap_bytes;
                rj["code_pool_evictions"] = r.code_pool_evictions;
                rj["kv_pool_used_frames"] = r.kv_pool_used_frames;
                rj["kv_pool_total_frames"] = r.kv_pool_total_frames;
                rj["kv_pool_utilization"] = r.kv_pool_utilization();
                ranks_arr.push_back(std::move(rj));
            }
            hbj["ranks"] = std::move(ranks_arr);
            j["hbm_breakdown"] = std::move(hbj);
        }
        {
            const auto itl = ctx.itl_tracker.snapshot();
            ojson itlj;
            itlj["itl_p50_ms"] = itl.itl_p50_ms;
            itlj["itl_p95_ms"] = itl.itl_p95_ms;
            itlj["itl_p99_ms"] = itl.itl_p99_ms;
            itlj["itl_max_ms"] = itl.itl_max_ms;
            itlj["sample_count"] = itl.sample_count;
            itlj["total_samples"] = itl.total_samples;
            j["itl"] = std::move(itlj);
            j["itl_p50_ms"] = itl.itl_p50_ms;
            j["itl_p95_ms"] = itl.itl_p95_ms;
            j["itl_p99_ms"] = itl.itl_p99_ms;
            j["itl_max_ms"] = itl.itl_max_ms;
            j["itl_sample_count"] = itl.sample_count;
        }
        {
            const auto roce = ctx.roce_monitor.snapshot();
            ojson rj;
            rj["available"] = roce.available;
            rj["devices_scanned"] = roce.devices_scanned;
            rj["ports_scanned"] = roce.ports_scanned;
            rj["baseline_uncorrectable"] = roce.baseline_uncorrectable;
            rj["current_uncorrectable"] = roce.current_uncorrectable;
            rj["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
            rj["baseline_corrected"] = roce.baseline_corrected;
            rj["current_corrected"] = roce.current_corrected;
            rj["roce_corrected_delta"] = roce.corrected_delta;
            rj["baseline_link_toggles"] = roce.baseline_link_toggles;
            rj["current_link_toggles"] = roce.current_link_toggles;
            rj["roce_link_toggles_delta"] = roce.link_toggles_delta;
            rj["roce_degraded"] = roce.degraded;
            rj["last_refresh_unix_ms"] = roce.last_refresh_unix_ms;
            j["roce"] = std::move(rj);
            j["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
            j["roce_degraded"] = roce.degraded;
        }
        if (rpc) {
            auto load_d = [](const std::atomic<uint64_t>& a) {
                const uint64_t bits = a.load(std::memory_order_relaxed);
                double d = 0.0;
                std::memcpy(&d, &bits, sizeof(d));
                return d;
            };
            const auto amode = static_cast<g2m::ResidencyMode>(rpc->engram_active_residency_mode.load(std::memory_order_relaxed));
            ojson ej;
            ej["format"] = args.table_cache.pack_path.empty() ? "safetensors" : "g2ep0001";
            ej["residency_mode"] = g2m::residency_mode_name(amode);
            ej["residency_ready"] = (rpc->engram_residency_ready.load(std::memory_order_relaxed) != 0);
            ej["keeper_detected"] = (rpc->engram_keeper_detected.load(std::memory_order_relaxed) != 0);
            ej["table_bytes"] = rpc->engram_total_bytes.load(std::memory_order_relaxed);
            ej["locked_bytes"] = rpc->engram_locked_bytes.load(std::memory_order_relaxed);
            ej["reused_locked_bytes"] = rpc->engram_reused_locked_bytes.load(std::memory_order_relaxed);
            ej["prewarmed_bytes"] = rpc->engram_prewarmed_bytes.load(std::memory_order_relaxed);
            ej["rewarm_count"] = rpc->engram_rewarm_count.load(std::memory_order_relaxed);
            ej["mlock_failures"] = rpc->engram_mlock_failures.load(std::memory_order_relaxed);
            ej["resident_ratio"] = load_d(rpc->engram_resident_ratio_bits);
            ej["resident_ratio_l1"] = load_d(rpc->engram_l1_ratio_bits);
            ej["resident_ratio_l14"] = load_d(rpc->engram_l14_ratio_bits);
            ej["prewarm_seconds"] = load_d(rpc->engram_prewarm_sec_bits);
            ej["other_claim_bytes"] = rpc->engram_other_claim_bytes.load(std::memory_order_relaxed);
            ej["headroom_insufficient"] = (rpc->engram_headroom_insufficient.load(std::memory_order_relaxed) != 0);
            const auto est = engine.engram().runtime_stats();
            const bool all_resident_mmap = (!est.using_tinylfu && est.shard_resident[0] && est.shard_resident[1]);
            ej["cache_mode"] = est.using_tinylfu ? "tinylfu" : (all_resident_mmap ? "resident_mmap" : "legacy_32m");
            ej["cache_budget_bytes"] = uint64_t(args.table_cache.cache_gb * double(1ull << 30));
            ej["cache_share"] = args.table_cache.cache_share;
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
            ej["io_qd"] = args.table_cache.io_qd;
            ej["effective_io_qd"] = est.effective_io_qd;
            ej["effective_io_threads"] = est.effective_io_threads;
            j["engram"] = std::move(ej);
        }
        {
            // W3.5 P2: Hard runtime slow-path degradation alerts (Layer-2 model-agnostic evaluator)
            SlowPathHealthInputs spi;
            if (rpc) {
                auto load_d = [](const std::atomic<uint64_t>& a) {
                    const uint64_t bits = a.load(std::memory_order_relaxed);
                    double d = 0.0;
                    std::memcpy(&d, &bits, sizeof(d));
                    return d;
                };
                const auto amode = static_cast<g2m::ResidencyMode>(
                    rpc->engram_active_residency_mode.load(std::memory_order_relaxed));
                const bool keeper = (rpc->engram_keeper_detected.load(std::memory_order_relaxed) != 0);
                const bool rready = (rpc->engram_residency_ready.load(std::memory_order_relaxed) != 0);
                const auto est = engine.engram().runtime_stats();
                const bool all_res = (est.shard_resident[0] && est.shard_resident[1]);
                const bool using_pread = est.using_tinylfu ? !est.using_uring : !all_res;
                spi.host_table_present = (rpc->engram_total_bytes.load(std::memory_order_relaxed) > 0);
                spi.host_table_locked_residency =
                    rready && (keeper || amode == g2m::ResidencyMode::kMlock || amode == g2m::ResidencyMode::kMlockStrict);
                spi.host_table_resident_ratio = load_d(rpc->engram_resident_ratio_bits);
                spi.host_table_using_pread = using_pread;
                spi.host_table_all_shards_resident = all_res;
                spi.host_table_io_reads = est.io_reads;
                spi.guided_steps_total = rpc->guided_steps_total.load(std::memory_order_relaxed);
                spi.guided_fast_accepts_total = rpc->guided_fast_accepts_total.load(std::memory_order_relaxed);
            }
            spi.guided_enabled = guided_ctx.enabled;
            {
                std::lock_guard lk(hk_stats_mu);
                spi.kv_pool_cow_shares = kv_budget_snap.cow_shares;
                spi.shared_idx_batched_pages = shared_idx_snap.batched_pages;
                spi.shared_idx_single_pages = shared_idx_snap.single_pages;
            }
            {
                const auto hb = engine.hbm_breakdown();
                spi.code_pool_used_bytes = hb.code_pool_used_bytes;
                spi.code_pool_cap_bytes = hb.code_pool_cap_bytes;
                spi.code_pool_evictions = engine.code_pool_eviction_count();
                spi.code_pool_fb128_degraded_f2 = engine.fb128_degraded_to_f2();
            }
            {
                const auto roce = ctx.roce_monitor.snapshot();
                spi.roce_degraded = roce.degraded;
                spi.roce_uncorrectable_delta = roce.uncorrectable_delta;
                spi.roce_link_toggles_delta = roce.link_toggles_delta;
            }
            SlowPathAlertLabels sp_labels;
            sp_labels.host_table_mlock_pread_fallback = "engram_mlock_pread_fallback";
            const auto sp_eval = evaluate_slowpath_alerts(spi, sp_labels);
            j["slowpath_degraded"] = sp_eval.degraded;
            ojson sp_arr = ojson::array();
            for (const auto& a : sp_eval.alerts) sp_arr.push_back(a);
            j["slowpath_alerts"] = std::move(sp_arr);
        }
        j["model"] = args.served_name;
    
}

void dsv41_append_prometheus_metrics(ServerRuntimeContext& ctx, std::string& m) {
    const auto& args = ctx.args;
    const int sched_world = ctx.sched_world;
    const int slots_per_rank = ctx.slots_per_rank;
    auto& engine = ctx.engine;
    auto* rpc = ctx.rpc;
    auto& total_dspark_slot_steps = ctx.total_dspark_slot_steps;
    auto& total_dspark_tokens = ctx.total_dspark_tokens;
    auto& pfx_saved_toks_gauge = ctx.pfx_saved_toks_gauge;
    auto& pfx_prompt_toks_gauge = ctx.pfx_prompt_toks_gauge;
    auto& ttft_us_sum = ctx.ttft_us_sum;
    auto& ttft_count = ctx.ttft_count;
    auto& wall_us_sum = ctx.wall_us_sum;
    auto& wall_count = ctx.wall_count;
    auto& active_gauge = ctx.active_gauge;
    auto& pending_gauge = ctx.pending_gauge;
    auto& active_kv_tokens_gauge = ctx.active_kv_tokens_gauge;
    auto& recent_gen_tps_bits = ctx.recent_gen_tps_bits;
    auto& last_decode_ns = ctx.last_decode_ns;
    auto& req_counter = ctx.req_counter;
    auto& req_rejected_429 = ctx.req_rejected_429;
    auto& req_done_stop = ctx.req_done_stop;
    auto& req_done_tool_calls = ctx.req_done_tool_calls;
    auto& req_done_length = ctx.req_done_length;
    auto& req_done_abort = ctx.req_done_abort;
    auto& total_prompt_tokens = ctx.total_prompt_tokens;
    auto& total_gen_tokens = ctx.total_gen_tokens;
    auto& total_decode_steps = ctx.total_decode_steps;
    auto& total_decode_wall_us = ctx.total_decode_wall_us;
    auto& cl1_cur_bucket_gauge = ctx.cl1_cur_bucket_gauge;
    auto& cl1_scale_ups_total = ctx.cl1_scale_ups_total;
    auto& cl1_scale_downs_total = ctx.cl1_scale_downs_total;
    auto& cl1_fb128_steps_total = ctx.cl1_fb128_steps_total;
    auto& cl1_fb128_f2_steps_total = ctx.cl1_fb128_f2_steps_total;
    auto& cl1_fb96_steps_total = ctx.cl1_fb96_steps_total;
    auto& cl1_b16_steps_total = ctx.cl1_b16_steps_total;
    auto& prompt_lookup_hits = ctx.prompt_lookup_hits;
    auto& prompt_lookup_shared_hits = ctx.prompt_lookup_shared_hits;
    auto& prompt_lookup_t12_hits = ctx.prompt_lookup_t12_hits;
    auto& prompt_lookup_tree_hits = ctx.prompt_lookup_tree_hits;
    auto& prompt_lookup_n8_hits = ctx.prompt_lookup_n8_hits;
    auto& prompt_lookup_n12_hits = ctx.prompt_lookup_n12_hits;
    auto& prompt_lookup_tokens_accepted = ctx.prompt_lookup_tokens_accepted;
    auto& pfx_disk = ctx.pfx_disk;
    auto& c1_tree_steps = ctx.c1_tree_steps;
    auto& c1_tree_branch_b_wins = ctx.c1_tree_branch_b_wins;
    auto& c1_tree_n6_steps = ctx.c1_tree_n6_steps;
    auto& c1_tree_n8_steps = ctx.c1_tree_n8_steps;
    auto& c1_tree_n12_steps = ctx.c1_tree_n12_steps;
    auto& smart_dyn_k_cur_gauge = ctx.smart_dyn_k_cur_gauge;
    auto& smart_dyn_k_k1_steps = ctx.smart_dyn_k_k1_steps;
    auto& smart_dyn_k_k2_steps = ctx.smart_dyn_k_k2_steps;
    auto& smart_dyn_k_k3_steps = ctx.smart_dyn_k_k3_steps;
    auto& smart_dyn_k_k4_steps = ctx.smart_dyn_k_k4_steps;
    auto& smart_dyn_k_k6_steps = ctx.smart_dyn_k_k6_steps;
    auto& smart_dyn_k_tree6_steps = ctx.smart_dyn_k_tree6_steps;
    auto& smart_dyn_k_transitions = ctx.smart_dyn_k_transitions;
    auto& smart_dyn_k_k1_probes = ctx.smart_dyn_k_k1_probes;
    auto& pfx_hits_gauge = ctx.pfx_hits_gauge;
    auto& pfx_misses_gauge = ctx.pfx_misses_gauge;
    auto& pfx_used_bytes_gauge = ctx.pfx_used_bytes_gauge;
    auto& pfx_think_saves_gauge = ctx.pfx_think_saves_gauge;
    auto& pfx_cancel_saves_gauge = ctx.pfx_cancel_saves_gauge;
    auto& pfx_peer_mounted_gauge = ctx.pfx_peer_mounted_gauge;
    auto& pfx_peer_hits_gauge = ctx.pfx_peer_hits_gauge;
    auto& pfx_peer_misses_gauge = ctx.pfx_peer_misses_gauge;
    auto& pfx_peer_csum_rej_gauge = ctx.pfx_peer_csum_rej_gauge;
    auto& pfx_peer_gen_conf_gauge = ctx.pfx_peer_gen_conf_gauge;
    auto& pfx_peer_bytes_gauge = ctx.pfx_peer_bytes_gauge;
    auto& pfx_peer_dead_recl_gauge = ctx.pfx_peer_dead_recl_gauge;
    auto& cb_trips_total = ctx.cb_trips_total;
    auto& cb_nudges_total = ctx.cb_nudges_total;
    auto& flight_recorder = ctx.flight_recorder;
    auto& hk_stats_mu = ctx.hk_stats_mu;
    auto& hk_stats_snap = ctx.hk_stats_snap;
    auto& kv_budget_snap = ctx.kv_budget_snap;
    auto& shared_idx_snap = ctx.shared_idx_snap;
    auto& pfx_active_leases_gauge = ctx.pfx_active_leases_gauge;
    auto& pfx_leased_blocks_gauge = ctx.pfx_leased_blocks_gauge;
    auto& admit_4b_page_defers = ctx.admit_4b_page_defers;
    auto& admit_4b_host_defers = ctx.admit_4b_host_defers;
    auto& admit_4b_cl2_defers = ctx.admit_4b_cl2_defers;
    auto& park_parked_slots_gauge = ctx.park_parked_slots_gauge;
    auto& park_pending_slots_gauge = ctx.park_pending_slots_gauge;
    auto& park_resumes_total = ctx.park_resumes_total;
    auto& park_evictions_total = ctx.park_evictions_total;
    auto& park_compacts_total = ctx.park_compacts_total;

        const uint64_t ss = total_dspark_slot_steps.load(std::memory_order_relaxed);
        const uint64_t dt = total_dspark_tokens.load(std::memory_order_relaxed);
        const uint64_t saved_t = pfx_saved_toks_gauge.load(std::memory_order_relaxed);
        const uint64_t prompt_t = pfx_prompt_toks_gauge.load(std::memory_order_relaxed);
        const double avg_step = (ss > 0) ? (double(dt) / double(ss)) : 0.0;
        const double hit_ratio = (prompt_t > 0) ? (double(saved_t) / double(prompt_t)) : 0.0;
        const double ttft_sum_s = double(ttft_us_sum.load(std::memory_order_relaxed)) / 1e6;
        const double wall_sum_s = double(wall_us_sum.load(std::memory_order_relaxed)) / 1e6;
        const uint64_t running = uint64_t(std::max(0, active_gauge.load(std::memory_order_relaxed)));
        const uint64_t waiting = uint64_t(std::max(0, pending_gauge.load(std::memory_order_relaxed)));
        const int64_t kv_used = std::max<int64_t>(0, active_kv_tokens_gauge.load(std::memory_order_relaxed));
        const int64_t kv_cap = std::max<int64_t>(1, int64_t(sched_world) * int64_t(slots_per_rank) * int64_t(args.max_seq_len));
        const double kv_ratio = std::clamp(double(kv_used) / double(kv_cap), 0.0, 1.0);
        const uint64_t tps_bits = recent_gen_tps_bits.load(std::memory_order_relaxed);
        double gen_tps = 0.0;
        std::memcpy(&gen_tps, &tps_bits, sizeof(double));
        const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const int64_t last_ns = last_decode_ns.load(std::memory_order_relaxed);
        if (running == 0 && (now_ns - last_ns) > 5000000000LL) gen_tps = 0.0;
        m.reserve(3072);
        PrometheusTextWriter pw(m);
        auto add_u64 = [&](const char* name, const char* type, uint64_t val) { pw.add_u64(name, type, val); };
        auto add_f64 = [&](const char* name, const char* type, double val) { pw.add_f64(name, type, val); };
        add_u64("g2m_requests_running", "gauge", running);
        add_u64("g2m_requests_waiting", "gauge", waiting);
        add_u64("g2m_kv_cache_used_tokens", "gauge", uint64_t(kv_used));
        add_u64("g2m_kv_cache_capacity_tokens", "gauge", uint64_t(kv_cap));
        add_f64("g2m_kv_cache_usage_ratio", "gauge", kv_ratio);
        add_u64("vllm:num_requests_running", "gauge", running);
        add_u64("vllm:num_requests_waiting", "gauge", waiting);
        add_f64("vllm:gpu_cache_usage_factor", "gauge", kv_ratio);
        add_f64("vllm:kv_cache_usage_perc", "gauge", kv_ratio * 100.0);
        add_f64("vllm:avg_generation_throughput_toks_per_s", "gauge", gen_tps);
        add_u64("g2m_requests_total", "counter", req_counter.load(std::memory_order_relaxed));
        add_u64("g2m_requests_rejected_total", "counter", req_rejected_429.load(std::memory_order_relaxed));
        m += "# TYPE g2m_requests_completed_total counter\n";
        m += "g2m_requests_completed_total{finish_reason=\"stop\"} " + std::to_string(req_done_stop.load(std::memory_order_relaxed)) + "\n";
        m += "g2m_requests_completed_total{finish_reason=\"tool_calls\"} " + std::to_string(req_done_tool_calls.load(std::memory_order_relaxed)) + "\n";
        m += "g2m_requests_completed_total{finish_reason=\"length\"} " + std::to_string(req_done_length.load(std::memory_order_relaxed)) + "\n";
        m += "g2m_requests_completed_total{finish_reason=\"abort\"} " + std::to_string(req_done_abort.load(std::memory_order_relaxed)) + "\n";
        add_u64("g2m_prompt_tokens_total", "counter", total_prompt_tokens.load(std::memory_order_relaxed));
        add_u64("g2m_generation_tokens_total", "counter", total_gen_tokens.load(std::memory_order_relaxed));
        add_u64("g2m_decode_steps_total", "counter", total_decode_steps.load(std::memory_order_relaxed));
        add_u64("g2m_decode_wall_us_total", "counter", total_decode_wall_us.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_cur_bucket", "gauge", uint64_t(cl1_cur_bucket_gauge.load(std::memory_order_relaxed)));
        add_u64("g2m_cl1_scale_ups_total", "counter", cl1_scale_ups_total.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_scale_downs_total", "counter", cl1_scale_downs_total.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_fb128_steps_total", "counter", cl1_fb128_steps_total.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_fb128_f2_steps_total", "counter", cl1_fb128_f2_steps_total.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_fb96_steps_total", "counter", cl1_fb96_steps_total.load(std::memory_order_relaxed));
        add_u64("g2m_cl1_b16_steps_total", "counter", cl1_b16_steps_total.load(std::memory_order_relaxed));
        add_f64("g2m_dspark_avg_tokens_per_step", "gauge", avg_step);
        add_u64("g2m_prompt_lookup_hits_total", "counter", prompt_lookup_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_shared_hits_total", "counter", prompt_lookup_shared_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_t12_hits_total", "counter", prompt_lookup_t12_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_tree_hits_total", "counter", prompt_lookup_tree_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_n8_hits_total", "counter", prompt_lookup_n8_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_n12_hits_total", "counter", prompt_lookup_n12_hits.load(std::memory_order_relaxed));
        add_u64("g2m_prompt_lookup_tokens_accepted_total", "counter", prompt_lookup_tokens_accepted.load(std::memory_order_relaxed));
        add_u64("g2m_guided_requests_total", "counter", rpc->guided_requests_total.load(std::memory_order_relaxed));
        add_u64("g2m_guided_steps_total", "counter", rpc->guided_steps_total.load(std::memory_order_relaxed));
        add_u64("g2m_guided_fast_accepts_total", "counter", rpc->guided_fast_accepts_total.load(std::memory_order_relaxed));
        add_u64("g2m_guided_mask_interventions_total", "counter", rpc->guided_mask_interventions_total.load(std::memory_order_relaxed));
        add_u64("g2m_guided_mask_cache_hits_total", "counter", rpc->guided_mask_cache_hits.load(std::memory_order_relaxed));
        add_u64("g2m_guided_mask_cache_misses_total", "counter", rpc->guided_mask_cache_misses.load(std::memory_order_relaxed));
        {
            const PrefixDiskStats dsk = pfx_disk.stats();
            add_u64("g2m_prefix_disk_enabled", "gauge", dsk.enabled ? 1ull : 0ull);
            add_u64("g2m_prefix_disk_used_bytes", "gauge", dsk.disk_used_bytes);
            add_u64("g2m_prefix_disk_blocks", "gauge", dsk.disk_blocks);
            add_u64("g2m_prefix_disk_ckpts", "gauge", dsk.disk_ckpts);
            add_u64("g2m_prefix_disk_evictions_total", "counter", dsk.disk_evictions);
            add_u64("g2m_prefix_disk_corrupt_rejects_total", "counter", dsk.disk_corrupt_rejects);
            add_u64("g2m_prefix_disk_fingerprint_mismatches_total", "counter", dsk.disk_fingerprint_mismatches);
        }
        add_u64("g2m_c1_tree_steps_total", "counter", c1_tree_steps.load(std::memory_order_relaxed));
        add_u64("g2m_c1_tree_branch_b_wins_total", "counter", c1_tree_branch_b_wins.load(std::memory_order_relaxed));
        add_u64("g2m_c1_tree_n6_steps_total", "counter", c1_tree_n6_steps.load(std::memory_order_relaxed));
        add_u64("g2m_c1_tree_n8_steps_total", "counter", c1_tree_n8_steps.load(std::memory_order_relaxed));
        add_u64("g2m_c1_tree_n12_steps_total", "counter", c1_tree_n12_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_cur", "gauge", uint64_t(smart_dyn_k_cur_gauge.load(std::memory_order_relaxed)));
        add_u64("g2m_smart_dyn_k_k1_steps_total", "counter", smart_dyn_k_k1_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_k2_steps_total", "counter", smart_dyn_k_k2_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_k3_steps_total", "counter", smart_dyn_k_k3_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_k4_steps_total", "counter", smart_dyn_k_k4_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_k6_steps_total", "counter", smart_dyn_k_k6_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_tree6_steps_total", "counter", smart_dyn_k_tree6_steps.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_transitions_total", "counter", smart_dyn_k_transitions.load(std::memory_order_relaxed));
        add_u64("g2m_smart_dyn_k_k1_probes_total", "counter", smart_dyn_k_k1_probes.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_hits_total", "counter", pfx_hits_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_misses_total", "counter", pfx_misses_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_saved_tokens_total", "counter", saved_t);
        add_u64("g2m_prefix_cache_used_bytes", "gauge", pfx_used_bytes_gauge.load(std::memory_order_relaxed));
        add_f64("g2m_prefix_cache_hit_ratio", "gauge", hit_ratio);
        add_u64("g2m_prefix_cache_think_saves_total", "counter", pfx_think_saves_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_think_deferred_total", "counter", ctx.pfx_think_deferred_total.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_async_commits_total", "counter", ctx.pfx_async_commits_total.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_async_aborts_total", "counter", ctx.pfx_async_aborts_total.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_async_backpressure_drops_total", "counter", ctx.pfx_async_backpressure_drops.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_cache_cancel_saves_total", "counter", pfx_cancel_saves_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_mounted", "gauge", pfx_peer_mounted_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_hits_total", "counter", pfx_peer_hits_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_misses_total", "counter", pfx_peer_misses_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_checksum_rejects_total", "counter", pfx_peer_csum_rej_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_gen_conflicts_total", "counter", pfx_peer_gen_conf_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_bytes_copied_total", "counter", pfx_peer_bytes_gauge.load(std::memory_order_relaxed));
        add_u64("g2m_prefix_peer_dead_leases_reclaimed_total", "counter", pfx_peer_dead_recl_gauge.load(std::memory_order_relaxed));
        add_f64("g2m_ttft_seconds_sum", "counter", ttft_sum_s);
        add_u64("g2m_ttft_seconds_count", "counter", ttft_count.load(std::memory_order_relaxed));
        add_f64("g2m_request_duration_seconds_sum", "counter", wall_sum_s);
        add_u64("g2m_request_duration_seconds_count", "counter", wall_count.load(std::memory_order_relaxed));
        add_u64("g2m_circuit_breaker_trips_total", "counter", cb_trips_total.load(std::memory_order_relaxed));
        add_u64("g2m_circuit_breaker_nudges_total", "counter", cb_nudges_total.load(std::memory_order_relaxed));
        add_u64("g2m_flight_recorder_frames_total", "counter", flight_recorder.total_recorded());
        add_u64("g2m_code_pool_evictions_total", "counter", engine.code_pool_eviction_count());
        add_u64("g2m_code_pool_fb128_degraded_f2", "gauge", engine.fb128_degraded_to_f2() ? 1ull : 0ull);
        add_u64("g2m_srpt_hol_bypasses_total", "counter", ctx.srpt_hol_bypasses_total.load(std::memory_order_relaxed));
        add_u64("g2m_srpt_overdue_promotions_total", "counter", ctx.srpt_overdue_promotions_total.load(std::memory_order_relaxed));
        // Phase 4A W0.2: HostKvStatsV2 Prometheus telemetry (rank 0 scheduler snapshot)
        const bool hk_en = engine.host_kv_offload_enabled();
        add_u64("g2m_host_kv_enabled", "gauge", hk_en ? 1ull : 0ull);
        if (hk_en) {
            HostKvStatsV2 hk{};
            {
                std::lock_guard lk(hk_stats_mu);
                hk = hk_stats_snap;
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
                m += "g2m_host_kv_stage_us_total{stage=\""; m += stage; m += "\"} "; m += std::to_string(us); m += "\n";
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
                m += "g2m_host_kv_unique_hits_total{src=\"" + std::to_string(s) + "\"} " + std::to_string(hk.by_src[s].unique_hits) + "\n";
            }
            m += "# TYPE g2m_host_kv_unique_misses_total counter\n";
            for (int s = 0; s < 4; ++s) {
                m += "g2m_host_kv_unique_misses_total{src=\"" + std::to_string(s) + "\"} " + std::to_string(hk.by_src[s].unique_misses) + "\n";
            }
            m += "# TYPE g2m_host_kv_unique_hit_rate gauge\n";
            for (int s = 0; s < 4; ++s) {
                char rbuf[64];
                std::snprintf(rbuf, sizeof(rbuf), "%.6f", hk.by_src[s].unique_hit_rate());
                m += "g2m_host_kv_unique_hit_rate{src=\"" + std::to_string(s) + "\"} " + rbuf + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_hits_total counter\n";
            for (int g = 0; g < 8; ++g) {
                m += "g2m_host_kv_layer_unique_hits_total{layer_group=\"" + std::to_string(g) + "\"} " + std::to_string(hk.by_layer[g].unique_hits) + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_misses_total counter\n";
            for (int g = 0; g < 8; ++g) {
                m += "g2m_host_kv_layer_unique_misses_total{layer_group=\"" + std::to_string(g) + "\"} " + std::to_string(hk.by_layer[g].unique_misses) + "\n";
            }
            m += "# TYPE g2m_host_kv_layer_unique_hit_rate gauge\n";
            for (int g = 0; g < 8; ++g) {
                char rbuf[64];
                std::snprintf(rbuf, sizeof(rbuf), "%.6f", hk.by_layer[g].unique_hit_rate());
                m += "g2m_host_kv_layer_unique_hit_rate{layer_group=\"" + std::to_string(g) + "\"} " + rbuf + "\n";
            }
        }
        {
            KvBudgetInfo kb{};
            Dsv41Engine::SharedIdxStats sh{};
            {
                std::lock_guard lk(hk_stats_mu);
                kb = kv_budget_snap;
                sh = shared_idx_snap;
            }
            add_u64("g2m_kv_paged_enabled", "gauge", kb.paged_idx ? 1ull : 0ull);
            add_u64("g2m_kv_pool_total_frames", "gauge", uint64_t(std::max(0, kb.total_frames)));
            add_u64("g2m_kv_pool_free_frames", "gauge", uint64_t(std::max(0, kb.free_frames)));
            add_u64("g2m_kv_pool_admission_free_pages", "gauge", uint64_t(std::max(0, kb.admission_free_pages)));
            add_u64("g2m_kv_pool_used_idx_frames", "gauge", uint64_t(std::max(0, kb.used_idx_frames)));
            add_u64("g2m_kv_pool_solo_frames", "gauge", uint64_t(std::max(0, kb.solo_frames)));
            add_u64("g2m_kv_pool_stage_frames", "gauge", uint64_t(std::max(0, kb.stage_frames)));
            add_u64("g2m_kv_pool_evac_moves_total", "counter", kb.total_evac_moves);
            add_u64("g2m_kv_pool_stage_borrows_total", "counter", kb.stage_borrows);
            add_u64("g2m_kv_pool_stage_borrow_denials_total", "counter", kb.stage_borrow_denials);
            add_u64("g2m_kv_pool_shared_page_refs", "gauge", uint64_t(std::max(0, kb.shared_page_refs)));
            add_u64("g2m_kv_pool_cow_shares_total", "counter", kb.cow_shares);
            add_u64("g2m_kv_pool_cow_splits_total", "counter", kb.cow_splits);
            add_u64("g2m_shared_idx_batched_pages_total", "counter", sh.batched_pages);
            add_u64("g2m_shared_idx_batched_slot_pages_total", "counter", sh.batched_slot_pages);
            add_u64("g2m_shared_idx_batched_tokens_total", "counter", sh.batched_tokens);
            add_u64("g2m_shared_idx_single_pages_total", "counter", sh.single_pages);
            add_u64("g2m_shared_idx_reuse_plan_runs_total", "counter", sh.reuse_plan_runs);
            add_u64("g2m_shared_idx_multi_plan_runs_total", "counter", sh.multi_plan_runs);
            add_u64("g2m_host_kv_private_bytes", "gauge", kb.host_private_bytes);
            add_u64("g2m_prefix_active_leases", "gauge", pfx_active_leases_gauge.load(std::memory_order_relaxed));
            add_u64("g2m_prefix_leased_blocks", "gauge", pfx_leased_blocks_gauge.load(std::memory_order_relaxed));
            add_u64("g2m_admit_4b_page_defers_total", "counter", admit_4b_page_defers.load(std::memory_order_relaxed));
            add_u64("g2m_admit_4b_host_defers_total", "counter", admit_4b_host_defers.load(std::memory_order_relaxed));
            add_u64("g2m_admit_4b_cl2_defers_total", "counter", admit_4b_cl2_defers.load(std::memory_order_relaxed));
            add_u64("g2m_parked_slots", "gauge", park_parked_slots_gauge.load(std::memory_order_relaxed));
            add_u64("g2m_park_pending_slots", "gauge", park_pending_slots_gauge.load(std::memory_order_relaxed));
            add_u64("g2m_park_resumes_total", "counter", park_resumes_total.load(std::memory_order_relaxed));
            add_u64("g2m_park_evictions_total", "counter", park_evictions_total.load(std::memory_order_relaxed));
            add_u64("g2m_park_compacts_total", "counter", park_compacts_total.load(std::memory_order_relaxed));
        }
        if (rpc) {
            auto load_d = [](const std::atomic<uint64_t>& a) {
                const uint64_t bits = a.load(std::memory_order_relaxed);
                double d = 0.0;
                std::memcpy(&d, &bits, sizeof(d));
                return d;
            };
            add_u64("g2m_engram_table_bytes", "gauge", rpc->engram_total_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_locked_bytes", "gauge", rpc->engram_locked_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_reused_locked_bytes", "gauge", rpc->engram_reused_locked_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_keeper_detected", "gauge", uint64_t(rpc->engram_keeper_detected.load(std::memory_order_relaxed)));
            add_u64("g2m_engram_rewarms_total", "counter", rpc->engram_rewarm_count.load(std::memory_order_relaxed));
            add_u64("g2m_engram_mlock_failures_total", "counter", rpc->engram_mlock_failures.load(std::memory_order_relaxed));
            add_f64("g2m_engram_resident_ratio", "gauge", load_d(rpc->engram_resident_ratio_bits));
            add_u64("g2m_engram_other_claim_bytes", "gauge", rpc->engram_other_claim_bytes.load(std::memory_order_relaxed));
            add_u64("g2m_engram_headroom_insufficient", "gauge",
                    uint64_t(rpc->engram_headroom_insufficient.load(std::memory_order_relaxed)));
            char rbuf[64];
            std::snprintf(rbuf, sizeof(rbuf), "%.6f", load_d(rpc->engram_l1_ratio_bits));
            m += "g2m_engram_layer_resident_ratio{layer=\"l1\"} " + std::string(rbuf) + "\n";
            std::snprintf(rbuf, sizeof(rbuf), "%.6f", load_d(rpc->engram_l14_ratio_bits));
            m += "g2m_engram_layer_resident_ratio{layer=\"l14\"} " + std::string(rbuf) + "\n";
            const auto est = engine.engram().runtime_stats();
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
        append_l6_prometheus_telemetry(m, ctx.collect_per_rank_hbm(), ctx.itl_tracker.snapshot(),
                                       ctx.roce_monitor.snapshot());
        {
            // W3.5 P2: Prometheus gauges for hard slow-path degradation alerts
            SlowPathHealthInputs spi;
            if (rpc) {
                auto load_d = [](const std::atomic<uint64_t>& a) {
                    const uint64_t bits = a.load(std::memory_order_relaxed);
                    double d = 0.0;
                    std::memcpy(&d, &bits, sizeof(d));
                    return d;
                };
                const auto amode = static_cast<g2m::ResidencyMode>(
                    rpc->engram_active_residency_mode.load(std::memory_order_relaxed));
                const bool keeper = (rpc->engram_keeper_detected.load(std::memory_order_relaxed) != 0);
                const bool rready = (rpc->engram_residency_ready.load(std::memory_order_relaxed) != 0);
                const auto est = engine.engram().runtime_stats();
                const bool all_res = (est.shard_resident[0] && est.shard_resident[1]);
                const bool using_pread = est.using_tinylfu ? !est.using_uring : !all_res;
                spi.host_table_present = (rpc->engram_total_bytes.load(std::memory_order_relaxed) > 0);
                spi.host_table_locked_residency =
                    rready && (keeper || amode == g2m::ResidencyMode::kMlock || amode == g2m::ResidencyMode::kMlockStrict);
                spi.host_table_resident_ratio = load_d(rpc->engram_resident_ratio_bits);
                spi.host_table_using_pread = using_pread;
                spi.host_table_all_shards_resident = all_res;
                spi.host_table_io_reads = est.io_reads;
                spi.guided_steps_total = rpc->guided_steps_total.load(std::memory_order_relaxed);
                spi.guided_fast_accepts_total = rpc->guided_fast_accepts_total.load(std::memory_order_relaxed);
            }
            spi.guided_enabled = ctx.guided_ctx.enabled;
            {
                std::lock_guard lk(hk_stats_mu);
                spi.kv_pool_cow_shares = kv_budget_snap.cow_shares;
                spi.shared_idx_batched_pages = shared_idx_snap.batched_pages;
                spi.shared_idx_single_pages = shared_idx_snap.single_pages;
            }
            {
                const auto hb = engine.hbm_breakdown();
                spi.code_pool_used_bytes = hb.code_pool_used_bytes;
                spi.code_pool_cap_bytes = hb.code_pool_cap_bytes;
                spi.code_pool_evictions = engine.code_pool_eviction_count();
                spi.code_pool_fb128_degraded_f2 = engine.fb128_degraded_to_f2();
            }
            {
                const auto roce = ctx.roce_monitor.snapshot();
                spi.roce_degraded = roce.degraded;
                spi.roce_uncorrectable_delta = roce.uncorrectable_delta;
                spi.roce_link_toggles_delta = roce.link_toggles_delta;
            }
            SlowPathAlertLabels sp_labels;
            sp_labels.host_table_mlock_pread_fallback = "engram_mlock_pread_fallback";
            const auto sp_eval = evaluate_slowpath_alerts(spi, sp_labels);
            add_u64("g2m_slowpath_degraded", "gauge", sp_eval.degraded ? 1ull : 0ull);
            m += "# TYPE g2m_slowpath_alert gauge\n";
            const char* kAlertNames[5] = {
                sp_labels.host_table_mlock_pread_fallback,
                sp_labels.guided_zero_fast_accept,
                sp_labels.shared_idx_inactive,
                sp_labels.code_pool_pressure,
                sp_labels.roce_degraded,
            };
            for (int k = 0; k < 5; ++k) {
                m += "g2m_slowpath_alert{alert=\"";
                m += kAlertNames[k];
                m += "\"} ";
                m += sp_eval.flags[k] ? "1\n" : "0\n";
            }
        }

}


namespace {

using namespace g2m::srv_detail;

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
void handle_worker_sig(int sig) {
    g_worker_sig_num = sig;
}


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
    // Catch SIGINT/SIGTERM early on worker ranks (SA_RESTART so Synapse ioctl teardown is never EINTR'd!).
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
    if (args.comm_backend == "native") {
        throw std::invalid_argument(
            "g2m_server(dsv41): --comm-backend native is not yet supported for --arch dsv41 (use hcl)");
    }
    Device dev(module_id);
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

    DirectRuntime rt(dev);
    std::unique_ptr<EpCommunicator> comm, tp_comm, dp_comm;
    if (world_size > 1) {
        comm = std::make_unique<EpCommunicator>(dev, coord, rank, world_size, /*requested_tier=*/2);
    }
    coord.barrier();
    if (world_size == 8 && req_tp_size == 4) {
        tp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank % 4, 4, /*requested_tier=*/2, /*group_id=*/rank / 4);
        coord.barrier();
        dp_comm = std::make_unique<EpCommunicator>(
            dev, coord, rank / 4, 2, /*requested_tier=*/2, /*group_id=*/rank % 4);
        coord.barrier();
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
    if (rpc && rpc->engram_residency_ready.load(std::memory_order_acquire) != 0) {
        const auto rmode = static_cast<g2m::ResidencyMode>(
            rpc->engram_active_residency_mode.load(std::memory_order_relaxed));
        const bool keeper = (rpc->engram_keeper_detected.load(std::memory_order_relaxed) != 0);
        const bool locked_mode = keeper || (rmode == g2m::ResidencyMode::kMlock) ||
                                 (rmode == g2m::ResidencyMode::kMlockStrict);
        auto load_d = [](const std::atomic<uint64_t>& a) -> double {
            const uint64_t bits = a.load(std::memory_order_relaxed);
            double d = 0.0;
            std::memcpy(&d, &bits, sizeof(d));
            return d;
        };
        const double tot_r = load_d(rpc->engram_resident_ratio_bits);
        const double l1_r  = load_d(rpc->engram_l1_ratio_bits);
        const double l14_r = load_d(rpc->engram_l14_ratio_bits);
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
    cfg.enable_dspark = args.dspark;
    cfg.dfly2_dir = args.dspark ? args.dfly2_dir : std::string{};
    cfg.dfly2_top_k = args.dfly2_topk;
    cfg.kv_trace_path = args.kv_trace_path;
    cfg.host_kv_hbm_rows = args.host_kv_hbm_rows;
    cfg.host_kv_private_budget_bytes = rpc->host_kv_private_budget_bytes;
    cfg.kv_paged = args.kv_paged;
    cfg.fb128_force_f2 = args.fb128_force_f2;
    cfg.hcl_fp32 = args.hcl_fp32;
    cfg.ep8_dyn_replicas = args.ep8_dyn_replicas;
    cfg.pf_hilo_mask = args.pf_hilo_mask;
    cfg.pf_w2_1pass = args.pf_w2_1pass;
    cfg.pf_attn_fp8 = args.pf_attn_fp8;
    if (!args.bias_vl_path.empty()) {
        cfg.bias_vl_path = args.bias_vl_path;
    } else if (!args.vision_endpoint.empty()) {
        constexpr const char* kDefaultBiasVl = "/dev/shm/g2m/vision/bias_vl.bin";
        if (::access(kDefaultBiasVl, R_OK) == 0) cfg.bias_vl_path = kDefaultBiasVl;
    }

    Dsv41Engine engine(cfg, dev, syn_st, rt, comm.get(), tp_comm.get(), dp_comm.get());
    Dsv41ModelBackend backend(engine, rank, world_size, slots_per_rank);
    const bool use_dspark = args.dspark && engine.dspark_enabled();
    g2m::DynKMode smart_dyn_k_mode = g2m::DynKMode::Auto;
    (void)g2m::parse_dyn_k_mode(args.smart_dyn_k_mode, smart_dyn_k_mode);
    if (use_dspark && smart_dyn_k_mode == g2m::DynKMode::Auto) {
        engine.set_smart_dyn_k_conf(true);
    }
    if (slots_per_rank > 16 && (!use_dspark || !engine.tp4_dense_enabled() || engine.dfly2_enabled())) {
        throw std::invalid_argument(
            "g2m_server: --max-slots > 16 (FB96/FB128) requires TP4-Dense DSpark engine (no --no-dspark / --drafter dfly2 / DP8)");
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
                rpc->pfx_pool_enabled = 1;
                rpc->pfx_pool_shm_share = pfx_pool_cfg.shm_share ? 1 : 0;
                rpc->pfx_pool_block_stride = pfx_pool_cfg.block_stride;
                rpc->pfx_pool_ckpt_stride = pfx_pool_cfg.ckpt_stride;
                rpc->pfx_pool_max_blocks = pfx_pool_cfg.max_blocks;
                rpc->pfx_pool_max_ckpts = pfx_pool_cfg.max_ckpts;
                rpc->pfx_pool_block_data_off = pfx_pool_cfg.block_data_off;
                rpc->pfx_pool_ckpt_data_off = pfx_pool_cfg.ckpt_data_off;
                rpc->pfx_pool_total_bytes = pfx_pool_cfg.total_bytes;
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
                rpc->pfx_pool_enabled = 0;
            }
        }
    }
    coord.barrier();
    if (rank > 0 && rpc->pfx_pool_enabled) {
        PrefixShmPool::Config wcfg;
        wcfg.shm_name = pfx_shm_name;
        wcfg.shm_share = (rpc->pfx_pool_shm_share != 0);
        wcfg.block_stride = rpc->pfx_pool_block_stride;
        wcfg.ckpt_stride = rpc->pfx_pool_ckpt_stride;
        wcfg.max_blocks = rpc->pfx_pool_max_blocks;
        wcfg.max_ckpts = rpc->pfx_pool_max_ckpts;
        wcfg.block_data_off = rpc->pfx_pool_block_data_off;
        wcfg.ckpt_data_off = rpc->pfx_pool_ckpt_data_off;
        wcfg.total_bytes = rpc->pfx_pool_total_bytes;
        pfx_pool.attach_worker(wcfg);
    }
    if (pfx_req_mb > 0) {
        engine.warm_prefix_stage_bufs();
    }
    publish_rank_telemetry(engine, rank, rpc);
    coord.barrier();

    std::vector<float> logits_tmp;
    SlotHistory slot_hist[kMaxSlotsPerRank];
    LocalPrefixStore pfx_store;
    GuidedRuntimeCtx guided_ctx;
    guided_ctx.vocab = guided_vocab;
    guided_ctx.enabled = args.guided_decoding && (guided_vocab != nullptr) && guided_vocab->ready();

    if (rank > 0) {
        constexpr int rpc_spin_us = 2000;
        uint64_t seen = 0;
        for (;;) {
            if (rpc->seq.load(std::memory_order_acquire) == seen) {
                if (rpc_spin_us > 0) {
                    const auto t_spin = std::chrono::steady_clock::now();
                    while (rpc->seq.load(std::memory_order_acquire) == seen) {
                        if (rpc->shutdown_requested.load(std::memory_order_acquire) != 0 || coord.has_error()) break;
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
                    if (rpc->shutdown_requested.load(std::memory_order_acquire) != 0 && rpc->cmd == CMD_QUIT) {
                        break;
                    }
                    if (g_worker_sig_num != 0 && ::getppid() == 1) {
                        break;  // Orphaned after unexpected parent death; unwind cleanly to release /dev/accel
                    }
                    usleep(20);
                }
            }
            const uint64_t cur_seq = rpc->seq.load(std::memory_order_acquire);
            if (cur_seq == seen) {
                if (coord.has_error() || rpc->cmd == CMD_QUIT || (g_worker_sig_num != 0 && ::getppid() == 1)) break;
                continue;
            }
            seen = cur_seq;
            if (rpc->cmd == CMD_QUIT) break;
            execute_rpc_command(engine, coord, rank, rpc, logits_tmp, slot_hist, pfx_store, pfx_pool, slots_per_rank, &guided_ctx);
            coord.barrier();
        }
        rpc->quit_acked_mask.fetch_or(1u << uint32_t(rank), std::memory_order_release);
        guided_ctx.stop_prefetcher();
        backend.shutdown();
        return 0;  // Normal stack unwinding runs ~Dsv41Engine -> ~EpCommunicator -> ~DirectRuntime -> ~Device (/dev/accel)
    }

    // ---- Rank 0: Tokenizer + Continuous-Batching Scheduler + OpenAI HTTP Server ----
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

    ServerRuntimeContext ctx(args, engine, backend, rt, coord, rpc, tok, logits_tmp, slot_hist,
                             pfx_store, pfx_pool, guided_ctx, pfx_disk, radix_dir);
    ctx.world_size = world_size;
    ctx.serving_profile = serving_profile;
    ctx.throughput_profile = throughput_profile;
    ctx.slots_per_rank = slots_per_rank;
    ctx.dummy_slot = dummy_slot;
    ctx.gen_seq_cap = gen_seq_cap;
    ctx.seq_guard_cfg = seq_guard_cfg;
    ctx.pfx_shm_name = pfx_shm_name;
    ctx.pfx_eff_budget_bytes = pfx_eff_budget_bytes;
    ctx.use_dspark = use_dspark;
    ctx.smart_dyn_k_mode = smart_dyn_k_mode;
    ctx.eos_id = tok.eos_id();
    ctx.eot_id = tok.token_id("<|EOT|>");
    ctx.think_end_id = tok.token_id("</think>");
    ctx.bos_id = std::max(0, tok.bos_id());
    ctx.tp4 = engine.tp4_dense_enabled();
    ctx.tp_sz = engine.tp_size();
    ctx.sched_world = engine.dp_groups();
    ctx.single_dp = (ctx.sched_world == 1);
    ctx.max_conc = ctx.sched_world * slots_per_rank;
    ctx.topo_mode = backend.capabilities().architecture_tag;

    ctx.pfx_budget_mb = int64_t(pfx_eff_budget_bytes >> 20);
    const char* env_raw_slice = std::getenv("G2M_CHUNKED_PREFILL_SLICE");
    const bool slice_env_explicit = (env_raw_slice && *env_raw_slice);
    const int raw_slice = std::max(0, server_env_int("G2M_CHUNKED_PREFILL_SLICE", ctx.tp4 ? 4096 : 2048));
    ctx.chunk_slice_toks = (raw_slice > 0) ? std::max(1024, ((raw_slice + 1023) / 1024) * 1024) : 0;
    const int default_active_slice = throughput_profile ? 4096 : 512;
    const int raw_active_slice = (args.chunk_active_slice_toks > 0)
        ? args.chunk_active_slice_toks
        : (slice_env_explicit ? ctx.chunk_slice_toks : default_active_slice);
    ctx.chunk_active_slice_toks = (ctx.chunk_slice_toks == 0 || raw_active_slice <= 0)
        ? 0
        : std::max(256, ((raw_active_slice + 255) / 256) * 256);

    ctx.vision_client = std::make_shared<VisionSidecarClient>(
        args.vision_endpoint, args.vision_fallback_endpoint, args.vision_timeout_ms);
    const int default_prefill_share = throughput_profile ? 75 : 50;
    ctx.prefill_share_pct = std::clamp(server_env_int("G2M_PREFILL_SHARE_PCT", default_prefill_share), 0, 95);
    ctx.eff_coalesce_ms = args.coalesce_ms_set ? args.coalesce_ms : (throughput_profile ? 5 : 2);
    ctx.allow_dp_prefill = (ctx.sched_world > 1) && !engine.is_dp2_tp4();
    ctx.http_batch_prefill = use_dspark && !engine.is_dp2_tp4() && !engine.use_tp4_moe();
    ctx.mtp_varlen = use_dspark && engine.mtp_varlen_enabled();
    ctx.prompt_lookup_enabled = use_dspark && (args.prompt_lookup != 0);
    ctx.c1_t12_enabled = ctx.prompt_lookup_enabled && engine.c1_t12_supported();
    ctx.c1_t12_max_pos = ctx.c1_t12_enabled ? engine.c1_t12_max_pos() : 0;
    ctx.leviathan_draft = use_dspark;
    ctx.adaptive_dspark = use_dspark && !ctx.mtp_varlen;
    const double raw_def_temp = server_env_double("G2M_DEFAULT_TEMPERATURE", 1.0);
    ctx.default_temperature = (std::isfinite(raw_def_temp) && raw_def_temp >= 0.0) ? float(raw_def_temp) : 1.0f;
    const double raw_def_top_p = server_env_double("G2M_DEFAULT_TOP_P", 1.0);
    ctx.default_top_p = std::isfinite(raw_def_top_p) ? std::clamp(float(raw_def_top_p), 1e-4f, 1.0f) : 1.0f;
    if (!args.api_key.empty()) {
        ctx.api_key = args.api_key;
    } else if (const char* env_k = std::getenv("G2M_API_KEY"); env_k && *env_k) {
        ctx.api_key = env_k;
    }
    const char* env_max_q = std::getenv("G2M_MAX_QUEUE");
    const bool max_q_explicit = args.max_queue_set || (env_max_q && *env_max_q);
    const int default_max_queue = std::max(args.max_queue, ctx.max_conc);
    ctx.max_queue = std::max(0, server_env_int("G2M_MAX_QUEUE", max_q_explicit ? args.max_queue : default_max_queue));
    ctx.default_max_tokens = std::max(1, server_env_int("G2M_DEFAULT_MAX_TOKENS", args.default_max_tokens));
    ctx.keepalive_sec = std::max(0, server_env_int("G2M_SSE_KEEPALIVE_SEC", args.keepalive_sec));
    ctx.log_requests = (server_env_int("G2M_LOG_REQUESTS", 1) != 0);

    {
        const g2m::DynKTopology dk_topo =
            (engine.tp4_dense_enabled() && !engine.is_dp2_tp4()) ? g2m::DynKTopology::TrackC_4c
            : (engine.is_dp2_tp4() ? g2m::DynKTopology::TrackA_8c : g2m::DynKTopology::TrackB_8c);
        ctx.smart_dyn_k.configure(dk_topo, smart_dyn_k_mode);
    }
    {
        FlightRecorderConfig fr_cfg;
        fr_cfg.dump_path = !args.flight_recorder_path.empty()
                               ? args.flight_recorder_path
                               : server_env_str("G2M_FLIGHT_RECORDER_PATH", "");
        fr_cfg.enabled = !fr_cfg.dump_path.empty() || (server_env_int("G2M_FLIGHT_RECORDER", 0) != 0);
        ctx.flight_recorder.configure(fr_cfg);
    }
    ctx.cb_cfg.enabled = args.circuit_breaker || (server_env_int("G2M_CIRCUIT_BREAKER", 0) != 0);
    ctx.cb_cfg.max_cycles = std::max(0, args.cb_max_cycles);
    ctx.cb_cfg.min_span = std::max(1, args.cb_min_span);
    ctx.cb_cfg.max_nudges = std::max(0, args.cb_max_nudges);
    ctx.cb_cfg.test_nan_step = server_env_int("G2M_CB_TEST_NAN", -1);
    ctx.cb_cfg.snapshot_path = !args.cb_snapshot_path.empty()
                                   ? args.cb_snapshot_path
                                   : server_env_str("G2M_CB_SNAPSHOT", "");
    ctx.kv_budget_snap = engine.kv_budget();

    // Start non-blocking background RoCE NIC telemetry refresher (interval >= 2.5s; 0 us on inference hot path!)
    ctx.roce_monitor.start_background();

    std::thread delivery_thread([&ctx]() { run_delivery_loop(ctx); });
    std::thread sched_thread([&ctx]() { run_scheduler_loop(ctx); });

    auto fe_backend_ptr = make_dsv41_serving_backend(ctx);
    ServingBackend& fe_backend = *fe_backend_ptr;
    httplib::Server svr;
    register_frontend_routes(svr, fe_backend);
    svr.new_task_queue = [max_conc = ctx.max_conc]() -> httplib::TaskQueue* {
        return new httplib::ThreadPool(std::max<size_t>(128, size_t(max_conc) + 32));
    };

    // Async-signal-safe self-pipe + dedicated shutdown watcher thread so signal handlers NEVER call httplib::stop() directly.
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
                    ctx.draining.store(true, std::memory_order_release);
                    ctx.stop_sched.store(true, std::memory_order_release);
                    ctx.q_cv.notify_all();
                }
                // Retry svr.stop() until svr.listen() returns (eliminates pre-listen signal race).
                svr.stop();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    });

    const bool pfx_active = (ctx.pfx_budget_mb > 0);
    std::printf("[g2m_server] READY on http://%s:%d (%d-card %s continuous batching, profile=%s, drafter=%s, max_seq=%d, max_conc=%d, max_queue=%d, default_max_tok=%d, keepalive=%ds, auth=%d, chunk_slice=%d, active_slice=%d, prefill_share=%d%%, coalesce_ms=%d, default_temp=%.2f, default_top_p=%.2f, prefix_cache=%lld MiB [req=%lld MiB radix=%d shm=%d post_decode=%d disk=%d], shutdown_timeout=%ds, model=%s, vocab=%zu)\n",
                args.host.c_str(), args.port, world_size, ctx.topo_mode.c_str(), serving_profile.c_str(),
                use_dspark ? engine.drafter_name() : "none", args.max_seq_len, ctx.max_conc,
                ctx.max_queue, ctx.default_max_tokens, ctx.keepalive_sec, ctx.api_key.empty() ? 0 : 1,
                ctx.chunk_slice_toks, ctx.chunk_active_slice_toks, ctx.prefill_share_pct, ctx.eff_coalesce_ms,
                double(ctx.default_temperature), double(ctx.default_top_p),
                static_cast<long long>(ctx.pfx_budget_mb),
                static_cast<long long>(pfx_req_mb),
                pfx_active ? 1 : 0, (pfx_active && pfx_shm_share_en) ? 1 : 0,
                (pfx_active && args.prefix_post_decode_snapshot) ? 1 : 0,
                pfx_disk.enabled() ? 1 : 0, args.shutdown_timeout_sec,
                args.served_name.c_str(), tok.vocab_size());
    std::fflush(stdout);

    if (g_rank0_sig_num == 0) {
        svr.listen(args.host, args.port);
    }

    // Orderly multi-stage teardown guaranteeing /dev/accel/accel* release across all ranks
    ctx.draining.store(true, std::memory_order_release);
    ctx.stop_sched.store(true, std::memory_order_release);
    ctx.q_cv.notify_all();
    watch_exit.store(true, std::memory_order_release);
    if (shutdown_watcher.joinable()) shutdown_watcher.join();
    if (g_rank0_sig_pipe[0] >= 0) { ::close(g_rank0_sig_pipe[0]); g_rank0_sig_pipe[0] = -1; }
    if (g_rank0_sig_pipe[1] >= 0) { ::close(g_rank0_sig_pipe[1]); g_rank0_sig_pipe[1] = -1; }

    sched_thread.join();
    ctx.roce_monitor.stop_background();
    pfx_disk.shutdown();
    guided_ctx.stop_prefetcher();
    if (ctx.flight_recorder.enabled()) ctx.flight_recorder.flush_to_file();
    if (engine.host_kv_offload_enabled()) engine.print_host_kv_stats_v2("server_r0");
    backend.shutdown();
    {
        std::lock_guard lk(ctx.deliv_mu);
        ctx.stop_deliv = true;
    }
    ctx.deliv_cv.notify_all();
    delivery_thread.join();

    // Dispatch orderly CMD_QUIT to worker ranks 1..W-1 and wait boundedly for ack so all workers unwind Synapse cleanly.
    rpc->shutdown_requested.store(1u, std::memory_order_release);
    rpc->cmd = CMD_QUIT;
    rpc->seq.fetch_add(1, std::memory_order_release);
    if (world_size > 1) {
        const uint32_t expected_mask = ((1u << uint32_t(world_size)) - 1u) & ~1u;
        const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);
        while ((rpc->quit_acked_mask.load(std::memory_order_acquire) & expected_mask) != expected_mask &&
               std::chrono::steady_clock::now() < ack_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    return 0;
    } catch (...) {
        coord.signal_error();
        rpc->shutdown_requested.store(1u, std::memory_order_release);
        if (rank == 0) {
            rpc->cmd = CMD_QUIT;
            rpc->seq.fetch_add(1u, std::memory_order_release);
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
