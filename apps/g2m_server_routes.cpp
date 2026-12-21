// g2m_server_routes.cpp: HTTP/OpenAI API routes (/v1/chat/completions, /v1/completions, /v1/models, /tokenize)
// and L6 7x24 telemetry endpoints (/health, /metrics, /g2m/flight-recorder).
#include "g2m_server_state.hpp"
#include "g2m/host_table_residency.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace g2m {
namespace srv_detail {

namespace {

void send_err(httplib::Response& res, int code, const std::string& msg,
              const char* err_type = "invalid_request_error") {
    res.status = code;
    ojson err = {{"error", {{"message", msg}, {"type", err_type}}}};
    res.set_content(err.dump(), "application/json");
}

bool parse_thinking_and_effort(const ojson& body, bool& enable_thinking, int& reasoning_effort,
                               std::string& err_msg) {
    bool has_explicit_thinking = false;
    enable_thinking = false;
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        enable_thinking = body["enable_thinking"].get<bool>();
        has_explicit_thinking = true;
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& ctk = body["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_boolean()) {
            enable_thinking = ctk["enable_thinking"].get<bool>();
            has_explicit_thinking = true;
        }
        if (ctk.contains("thinking") && ctk["thinking"].is_boolean()) {
            enable_thinking = ctk["thinking"].get<bool>();
            has_explicit_thinking = true;
        }
    }
    if (body.contains("thinking_mode") && body["thinking_mode"].is_string()) {
        const auto tm = body["thinking_mode"].get<std::string>();
        if (tm == "thinking") { enable_thinking = true; has_explicit_thinking = true; }
        else if (tm == "chat") { enable_thinking = false; has_explicit_thinking = true; }
    }
    reasoning_effort = 75;
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        if (body["reasoning_effort"].is_string()) {
            const auto re = body["reasoning_effort"].get<std::string>();
            if (re == "low") { reasoning_effort = 50; if (!has_explicit_thinking) enable_thinking = true; }
            else if (re == "medium") { reasoning_effort = 65; if (!has_explicit_thinking) enable_thinking = true; }
            else if (re == "high") { reasoning_effort = 75; if (!has_explicit_thinking) enable_thinking = true; }
            else if (re == "xhigh") { reasoning_effort = 90; if (!has_explicit_thinking) enable_thinking = true; }
            else if (re == "max") { reasoning_effort = 100; if (!has_explicit_thinking) enable_thinking = true; }
            else if (re == "none" || re == "off") { enable_thinking = false; }
            else {
                err_msg = "invalid reasoning_effort: " + re;
                return false;
            }
        } else if (body["reasoning_effort"].is_number_integer()) {
            reasoning_effort = body["reasoning_effort"].get<int>();
            if (reasoning_effort < 1 || reasoning_effort > 100) {
                err_msg = "reasoning_effort integer must be in [1, 100]";
                return false;
            }
            if (!has_explicit_thinking) enable_thinking = true;
        } else {
            err_msg = "reasoning_effort must be a string or integer in [1, 100]";
            return false;
        }
    }
    return true;
}

bool parse_tool_choice(const ojson& body, std::string& mode, std::string& forced_name,
                       bool& parallel_tools, std::string& err_msg) {
    mode = "auto";
    forced_name.clear();
    parallel_tools = true;
    if (body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()) {
        if (!body["parallel_tool_calls"].is_boolean()) {
            err_msg = "parallel_tool_calls must be a boolean";
            return false;
        }
        parallel_tools = body["parallel_tool_calls"].get<bool>();
    }
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) return true;
    const auto& tc = body["tool_choice"];
    if (tc.is_string()) {
        const auto s = tc.get<std::string>();
        if (s == "auto" || s == "none" || s == "required") {
            mode = s;
            return true;
        }
        err_msg = "invalid tool_choice string: " + s;
        return false;
    }
    if (tc.is_object()) {
        if (tc.contains("function") && tc["function"].is_object() &&
            tc["function"].contains("name") && tc["function"]["name"].is_string()) {
            forced_name = tc["function"]["name"].get<std::string>();
            if (!forced_name.empty()) {
                mode = "function";
                return true;
            }
        }
        err_msg = "tool_choice object must contain function.name";
        return false;
    }
    err_msg = "tool_choice must be a string or object";
    return false;
}

size_t find_earliest_stop(const std::string& s, const std::vector<std::string>& stops) {
    size_t best = std::string::npos;
    for (const auto& stp : stops) {
        if (stp.empty()) continue;
        const size_t pos = s.find(stp);
        if (pos != std::string::npos && pos < best) best = pos;
    }
    return best;
}

void record_request_done(ServerRuntimeContext& ctx, uint64_t rid, bool is_stream, size_t prompt_n, int cached_n,
                         int gen_n, int reason_n, bool has_ft, double ttft_s, double dec_tok_s, double wall_s,
                         const std::string& fr, bool aborted,
                         uint8_t cache_src, bool stage_used, uint64_t restore_us, uint64_t stage_upload_us,
                         uint64_t tail_prefill_us) {
    ctx.wall_us_sum.fetch_add(uint64_t(std::max(0.0, wall_s) * 1e6), std::memory_order_relaxed);
    ctx.wall_count.fetch_add(1, std::memory_order_relaxed);
    if (has_ft) {
        ctx.ttft_us_sum.fetch_add(uint64_t(std::max(0.0, ttft_s) * 1e6), std::memory_order_relaxed);
        ctx.ttft_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (aborted || fr == "abort") ctx.req_done_abort.fetch_add(1, std::memory_order_relaxed);
    else if (fr == "tool_calls") ctx.req_done_tool_calls.fetch_add(1, std::memory_order_relaxed);
    else if (fr == "length") ctx.req_done_length.fetch_add(1, std::memory_order_relaxed);
    else ctx.req_done_stop.fetch_add(1, std::memory_order_relaxed);

    if (ctx.log_requests) {
        std::printf("[req #%llu stream=%d] prompt=%zu(cached=%d) gen=%d(reason=%d) ttft=%.2fs dec=%.1f tok/s wall=%.2fs fr=%s active=%d src=%s stage=%d rst=%.1fms up=%.1fms pf=%.1fms\n",
                    (unsigned long long)rid, is_stream ? 1 : 0, prompt_n, cached_n, gen_n, reason_n,
                    has_ft ? ttft_s : -1.0, dec_tok_s, wall_s,
                    aborted ? "abort" : fr.c_str(),
                    ctx.active_gauge.load(std::memory_order_relaxed),
                    prompt_cache_source_str(cache_src), stage_used ? 1 : 0,
                    double(restore_us) / 1000.0, double(stage_upload_us) / 1000.0,
                    double(tail_prefill_us) / 1000.0);
        std::fflush(stdout);
    }
}

void handle_health(ServerRuntimeContext& ctx, httplib::Response& res) {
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
    constexpr bool pfx_post_decode_en = true;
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
        ojson j;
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
        j["prefix_cache_mb"] = pfx_budget_mb;
        j["prefix_radix_enabled"] = pfx_radix_en;
        j["prefix_shm_share"] = pfx_radix_en && pfx_shm_share_en;
        j["prefix_post_decode"] = pfx_post_decode_en;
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
            ej["format"] = args.engram_pack_path.empty() ? "safetensors" : "g2ep0001";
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
            ej["cache_mode"] = (args.engram_cache_gb > 0.0) ? "tinylfu" : "legacy_32m";
            ej["cache_budget_bytes"] = uint64_t(args.engram_cache_gb * double(1ull << 30));
            ej["cache_share"] = args.engram_cache_share;
            const auto est = engine.engram().runtime_stats();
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
            ej["io_engine"] = est.using_uring ? "uring" : "pread";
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
            ej["io_qd"] = args.engram_io_qd;
            ej["effective_io_qd"] = est.effective_io_qd;
            ej["effective_io_threads"] = est.effective_io_threads;
            j["engram"] = std::move(ej);
        }
        j["model"] = args.served_name;
        res.set_content(j.dump(), "application/json");

}

void handle_metrics(ServerRuntimeContext& ctx, httplib::Response& res) {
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
        std::string m;
        m.reserve(3072);
        auto add_u64 = [&](const char* name, const char* type, uint64_t val) {
            m += "# TYPE "; m += name; m += " "; m += type; m += "\n";
            m += name; m += " "; m += std::to_string(val); m += "\n";
        };
        auto add_f64 = [&](const char* name, const char* type, double val) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.6f", val);
            m += "# TYPE "; m += name; m += " "; m += type; m += "\n";
            m += name; m += " "; m += buf; m += "\n";
        };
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
        res.set_content(m, "text/plain; version=0.0.4; charset=utf-8");

}

void handle_tokenize(ServerRuntimeContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const auto& tok = ctx.tok;
        ojson body;
        try {
            body = ojson::parse(req.body);
        } catch (const std::exception& e) {
            send_err(res, 400, std::string("invalid JSON: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            send_err(res, 400, "request body must be a JSON object");
            return;
        }
        std::vector<int32_t> ids;
        if (body.contains("messages")) {
            if (!body["messages"].is_array() || body["messages"].empty()) {
                send_err(res, 400, "messages must be a non-empty array");
                return;
            }
            bool enable_thinking = false;
            int reasoning_effort = 75;
            std::string parse_err;
            if (!parse_thinking_and_effort(body, enable_thinking, reasoning_effort, parse_err)) {
                send_err(res, 400, parse_err);
                return;
            }
            std::string tool_choice_mode = "auto";
            std::string forced_tool_name;
            bool parallel_tools = true;
            if (!parse_tool_choice(body, tool_choice_mode, forced_tool_name, parallel_tools, parse_err)) {
                send_err(res, 400, parse_err);
                return;
            }
            const bool tool_choice_none = (tool_choice_mode == "none");
            const ojson* top_tools = (!tool_choice_none && body.contains("tools") && body["tools"].is_array() && !body["tools"].empty())
                                         ? &body["tools"]
                                         : nullptr;
            const ojson* top_rf = (body.contains("response_format") && body["response_format"].is_object() &&
                                   !body["response_format"].empty())
                                      ? &body["response_format"]
                                      : nullptr;
            const std::string text = format_deepseek_chat(body["messages"], top_tools, top_rf, tok,
                                                          enable_thinking, reasoning_effort,
                                                          tool_choice_mode, forced_tool_name, parallel_tools);
            ids = tok.encode(text, true);
        } else if (body.contains("prompt") && body["prompt"].is_string()) {
            ids = tok.encode(body["prompt"].get<std::string>(), true);
            if (tok.bos_id() >= 0 && (ids.empty() || ids[0] != tok.bos_id())) {
                ids.insert(ids.begin(), tok.bos_id());
            }
        } else {
            send_err(res, 400, "provide either messages array or string prompt");
            return;
        }
        ojson out = {{"tokens", ids}, {"count", int(ids.size())}};
        res.set_content(out.dump(), "application/json");

}

void handle_gen(ServerRuntimeContext& ctx, const httplib::Request& req, httplib::Response& res, bool is_chat) {
    const auto& args = ctx.args;
    const auto& tok = ctx.tok;
    auto& engine = ctx.engine;
    auto& guided_ctx = ctx.guided_ctx;
    auto& vision_client = ctx.vision_client;
    const int gen_seq_cap = ctx.gen_seq_cap;
    const int seq_guard_cfg = ctx.seq_guard_cfg;
    const int default_max_tokens = ctx.default_max_tokens;
    const float default_temperature = ctx.default_temperature;
    const float default_top_p = ctx.default_top_p;
    const int max_queue = ctx.max_queue;
    const int32_t eos_id = ctx.eos_id;
    const int32_t eot_id = ctx.eot_id;
    const int32_t think_end_id = ctx.think_end_id;
    const int32_t bos_id = ctx.bos_id;
    auto& q_mu = ctx.q_mu;
    auto& q_cv = ctx.q_cv;
    auto& pending_q = ctx.pending_q;
    auto& pending_gauge = ctx.pending_gauge;
    auto& req_counter = ctx.req_counter;
    auto& req_rejected_429 = ctx.req_rejected_429;
    auto& total_prompt_tokens = ctx.total_prompt_tokens;
    (void)eos_id; (void)eot_id; (void)engine;

        ojson body;
        try {
            body = ojson::parse(req.body);
        } catch (const std::exception& e) {
            send_err(res, 400, std::string("invalid JSON: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            send_err(res, 400, "request body must be a JSON object");
            return;
        }

        const bool stream = body.value("stream", false);
        bool include_stream_usage = false;
        if (body.contains("stream_options") && body["stream_options"].is_object()) {
            include_stream_usage = body["stream_options"].value("include_usage", false);
        }
        int req_max_tokens = default_max_tokens;
        if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
            if (!body["max_completion_tokens"].is_number_integer()) {
                send_err(res, 400, "max_completion_tokens must be an integer");
                return;
            }
            req_max_tokens = body["max_completion_tokens"].get<int>();
        } else if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
            if (!body["max_tokens"].is_number_integer()) {
                send_err(res, 400, "max_tokens must be an integer");
                return;
            }
            req_max_tokens = body["max_tokens"].get<int>();
        }
        if (req_max_tokens <= 0) {
            send_err(res, 400, "max_tokens must be > 0");
            return;
        }

        SamplingParams sp{};
        sp.temperature = default_temperature;
        sp.top_p = default_top_p;
        try {
            if (body.contains("temperature") && !body["temperature"].is_null())
                sp.temperature = body["temperature"].get<float>();
            if (body.contains("top_p") && !body["top_p"].is_null())
                sp.top_p = body["top_p"].get<float>();
            if (body.contains("top_k") && !body["top_k"].is_null())
                sp.top_k = body["top_k"].get<int32_t>();
            if (body.contains("repetition_penalty") && !body["repetition_penalty"].is_null())
                sp.repetition_penalty = body["repetition_penalty"].get<float>();
            if (body.contains("presence_penalty") && !body["presence_penalty"].is_null())
                sp.presence_penalty = body["presence_penalty"].get<float>();
            if (body.contains("frequency_penalty") && !body["frequency_penalty"].is_null())
                sp.frequency_penalty = body["frequency_penalty"].get<float>();
        } catch (const std::exception& e) {
            send_err(res, 400, std::string("invalid sampling parameter type: ") + e.what());
            return;
        }

        if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) {
            send_err(res, 400, "temperature must be finite and >= 0");
            return;
        }
        if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) {
            send_err(res, 400, "top_p must be in (0, 1]");
            return;
        }
        if (sp.top_k < 0) {
            send_err(res, 400, "top_k must be >= 0");
            return;
        }
        if (!std::isfinite(sp.repetition_penalty) || sp.repetition_penalty <= 0.0f) {
            send_err(res, 400, "repetition_penalty must be > 0");
            return;
        }
        if (!std::isfinite(sp.presence_penalty) || sp.presence_penalty < -2.0f || sp.presence_penalty > 2.0f) {
            send_err(res, 400, "presence_penalty must be in [-2, 2]");
            return;
        }
        if (!std::isfinite(sp.frequency_penalty) || sp.frequency_penalty < -2.0f || sp.frequency_penalty > 2.0f) {
            send_err(res, 400, "frequency_penalty must be in [-2, 2]");
            return;
        }

        bool has_seed = false;
        uint64_t user_seed = 0;
        if (body.contains("seed") && !body["seed"].is_null()) {
            if (!body["seed"].is_number_integer()) {
                send_err(res, 400, "seed must be an integer");
                return;
            }
            has_seed = true;
            user_seed = uint64_t(body["seed"].get<int64_t>());
        }

        std::vector<std::string> stop_seqs;
        if (body.contains("stop") && !body["stop"].is_null()) {
            if (body["stop"].is_string()) {
                const auto s = body["stop"].get<std::string>();
                if (!s.empty()) stop_seqs.push_back(s);
            } else if (body["stop"].is_array()) {
                for (const auto& item : body["stop"]) {
                    if (!item.is_string()) {
                        send_err(res, 400, "stop array entries must be strings");
                        return;
                    }
                    const auto s = item.get<std::string>();
                    if (!s.empty() && stop_seqs.size() < 16) stop_seqs.push_back(s);
                }
            } else {
                send_err(res, 400, "stop must be string or array of strings");
                return;
            }
        }

        const bool ignore_eos = body.value("ignore_eos", false);
        const std::string model_name = body.value("model", args.served_name);

        int req_prompt_logprobs = -1;
        if (body.contains("prompt_logprobs") && !body["prompt_logprobs"].is_null()) {
            if (!body["prompt_logprobs"].is_number_integer()) {
                send_err(res, 400, "prompt_logprobs must be an integer >= 0");
                return;
            }
            req_prompt_logprobs = body["prompt_logprobs"].get<int>();
            if (req_prompt_logprobs < 0) {
                send_err(res, 400, "prompt_logprobs must be >= 0");
                return;
            }
        }
        int req_logprobs = 0;
        if (body.contains("logprobs") && !body["logprobs"].is_null()) {
            if (body["logprobs"].is_boolean()) {
                req_logprobs = body["logprobs"].get<bool>() ? 1 : 0;
            } else if (body["logprobs"].is_number_integer()) {
                req_logprobs = body["logprobs"].get<int>();
                if (req_logprobs < 0) {
                    send_err(res, 400, "logprobs must be >= 0");
                    return;
                }
            } else {
                send_err(res, 400, "logprobs must be an integer >= 0 or boolean");
                return;
            }
        }
        if (req_logprobs > 0) sp.want_logprobs = 1;
        const bool return_tokens_as_token_ids = body.value("return_tokens_as_token_ids", false);

        bool enable_thinking = false;
        int reasoning_effort = 75;
        std::string parse_err;
        if (!parse_thinking_and_effort(body, enable_thinking, reasoning_effort, parse_err)) {
            send_err(res, 400, parse_err);
            return;
        }

        std::string tool_choice_mode = "auto";
        std::string forced_tool_name;
        bool parallel_tools = true;
        if (!parse_tool_choice(body, tool_choice_mode, forced_tool_name, parallel_tools, parse_err)) {
            send_err(res, 400, parse_err);
            return;
        }

        const bool tool_choice_none = (tool_choice_mode == "none");
        const ojson* top_tools = (!tool_choice_none && body.contains("tools") && body["tools"].is_array() && !body["tools"].empty())
                                     ? &body["tools"]
                                     : nullptr;
        if (is_chat && (tool_choice_mode == "required" || tool_choice_mode == "function")) {
            if (!top_tools) {
                send_err(res, 400, "tool_choice='" + tool_choice_mode + "' requires a non-empty tools array");
                return;
            }
            if (tool_choice_mode == "function") {
                bool found_fn = false;
                for (const auto& t : *top_tools) {
                    if (!t.is_object()) continue;
                    std::string nm;
                    if (t.contains("function") && t["function"].is_object()) {
                        nm = t["function"].value("name", std::string{});
                    } else {
                        nm = t.value("name", std::string{});
                    }
                    if (nm == forced_tool_name) { found_fn = true; break; }
                }
                if (!found_fn) {
                    send_err(res, 400, "tool_choice function '" + forced_tool_name + "' not found in tools");
                    return;
                }
            }
        }
        const ojson* top_rf = (body.contains("response_format") && body["response_format"].is_object() &&
                               !body["response_format"].empty())
                                  ? &body["response_format"]
                                  : nullptr;

        // Post-9 L3-B: Validate & serialize Guided JSON / JSON Schema / DSML Tool-Call specification upfront (HTTP 400 on invalid schema).
        std::string req_guided_wire;
        bool req_guided_need_tok0 = false;
        if (guided_ctx.enabled && (top_rf != nullptr || (is_chat && top_tools != nullptr))) {
            GuidedRequestSpec gspec;
            std::string gerr;
            if (!GuidedRequestSpec::from_openai_request(top_rf, is_chat ? top_tools : nullptr,
                                                        tool_choice_mode, forced_tool_name,
                                                        parallel_tools, is_chat && enable_thinking, gspec, gerr)) {
                send_err(res, 400, gerr);
                return;
            }
            if (gspec.active()) {
                const bool soft_auto_tools = (gspec.mode == GuidedRequestSpec::Mode::DsmlTools &&
                                              gspec.tool_choice_mode == "auto");
                req_guided_wire = gspec.serialize();
                if (req_guided_wire.size() > kMaxGuidedSpecBytes) {
                    if (soft_auto_tools) {
                        std::fprintf(stderr,
                                     "[guided] auto-tools wire spec (%zu B) exceeds %zu KiB cap; falling back to unguided DSML\n",
                                     req_guided_wire.size(), kMaxGuidedSpecBytes / 1024u);
                        req_guided_wire.clear();
                    } else {
                        send_err(res, 400, "guided schema/tools specification exceeds " +
                                               std::to_string(kMaxGuidedSpecBytes / 1024u) + " KiB server limit");
                        return;
                    }
                }
                if (!req_guided_wire.empty()) {
                    CompiledGuidedGrammar check_gram;
                    if (!guided_ctx.grammar_cache.get_or_compile(req_guided_wire, *guided_ctx.vocab, check_gram, gerr)) {
                        if (soft_auto_tools) {
                            std::fprintf(stderr,
                                         "[guided] auto-tools schema compile skipped (%s); falling back to unguided DSML\n",
                                         gerr.c_str());
                            req_guided_wire.clear();
                        } else {
                            send_err(res, 400, "invalid guided schema: " + gerr);
                            return;
                        }
                    } else {
                        req_guided_need_tok0 = !soft_auto_tools;
                    }
                }
            }
        }

        std::string prompt_text;
        std::vector<int32_t> prompt_ids;
        std::vector<VlPrefixSpan> req_vl_prefix_spans;
        std::vector<ParkedVlSpan> req_vl_parked_spans;
        std::vector<RpcVlSpan> req_vl_rpc_spans;
        std::vector<std::pair<std::string, std::string>> req_vl_shm_leases;
        // RAII guard ensures zero /dev/shm leak if validation, tokenization, or enqueue rejects the request!
        struct ScopedReqShmRelease {
            VisionSidecarClient* cli = nullptr;
            std::vector<std::pair<std::string, std::string>>* leases = nullptr;
            bool armed = true;
            ~ScopedReqShmRelease() {
                if (armed && cli && leases && !leases->empty()) {
                    std::unordered_map<std::string, std::vector<std::string>> by_ep;
                    for (const auto& kv : *leases) by_ep[kv.first].push_back(kv.second);
                    for (const auto& kv : by_ep) cli->release_spans(kv.first, kv.second);
                    leases->clear();
                }
            }
        } req_shm_guard{vision_client.get(), &req_vl_shm_leases, true};

        bool parse_tools = false;
        if (is_chat) {
            if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
                send_err(res, 400, "missing or empty messages array");
                return;
            }
            parse_tools = !tool_choice_none &&
                          (top_tools != nullptr || dsv41_codec::messages_have_tool_history(body["messages"]));
            auto vl_enc = format_deepseek_chat_vl(body["messages"], top_tools, top_rf, tok,
                                                  enable_thinking, reasoning_effort,
                                                  tool_choice_mode, forced_tool_name, parallel_tools);
            if (!vl_enc.error.empty()) {
                send_err(res, 400, vl_enc.error);
                return;
            }
            if (vl_enc.media_items.empty()) {
                prompt_text = vl_enc.text_parts.empty() ? std::string{} : std::move(vl_enc.text_parts[0]);
                prompt_ids = tok.encode(prompt_text, true);
            } else {
                if (!vision_client->enabled()) {
                    send_err(res, 400, "Multimodal image_url/video_url requires starting g2m_server with --vision-endpoint");
                    return;
                }
                // Batch all standalone image_url/image blocks in one concurrent sidecar call (dual-8375C parallel pool!)
                std::vector<size_t> img_media_idxs;
                std::vector<VisionImageReqSpec> img_specs;
                for (size_t mi = 0; mi < vl_enc.media_items.size(); ++mi) {
                    if (vl_enc.media_items[mi].kind == dsv41_codec::VlMediaItem::Kind::Image) {
                        img_media_idxs.push_back(mi);
                        img_specs.push_back(VisionImageReqSpec{vl_enc.media_items[mi].url, vl_enc.media_items[mi].max_n_token});
                    }
                }
                std::vector<VisionEncodedSpan> img_spans;
                if (!img_specs.empty()) {
                    std::string verr, used_ep;
                    int vcode = 500;
                    if (!vision_client->encode_images(img_specs, img_spans, verr, vcode, used_ep)) {
                        send_err(res, (vcode >= 400 && vcode < 600) ? vcode : 502, "vision encode failed: " + verr);
                        return;
                    }
                    for (const auto& sp : img_spans) req_vl_shm_leases.emplace_back(used_ep, sp.shm_path);
                }

                // Map media_idx -> index inside img_spans
                std::vector<int> img_slot_of(vl_enc.media_items.size(), -1);
                for (size_t k = 0; k < img_media_idxs.size(); ++k) img_slot_of[img_media_idxs[k]] = int(k);

                // Encode any video_url items
                std::vector<VisionEncodedVideo> vid_results(vl_enc.media_items.size());
                for (size_t mi = 0; mi < vl_enc.media_items.size(); ++mi) {
                    if (vl_enc.media_items[mi].kind != dsv41_codec::VlMediaItem::Kind::Video) continue;
                    std::string verr, used_ep;
                    int vcode = 500;
                    VisionVideoReqSpec vspec{
                        vl_enc.media_items[mi].url,
                        vl_enc.media_items[mi].max_frames,
                        vl_enc.media_items[mi].target_total_tokens,
                    };
                    if (!vision_client->encode_video(vspec, vid_results[mi], verr, vcode, used_ep)) {
                        send_err(res, (vcode >= 400 && vcode < 600) ? vcode : 502, "video encode failed: " + verr);
                        return;
                    }
                    for (const auto& vf : vid_results[mi].frames) req_vl_shm_leases.emplace_back(used_ep, vf.span.shm_path);
                }

                // Expand interleaved text parts + 129264 image/video frame spans in exact chronological order
                auto append_span = [&](const VisionEncodedSpan& sp) -> bool {
                    if (int(req_vl_rpc_spans.size()) >= kMaxRpcVlSpans) return false;
                    const int32_t sp_pos = int32_t(prompt_ids.size());
                    prompt_ids.insert(prompt_ids.end(), size_t(sp.n_tokens), EngramTable::kImageTokenId);

                    VlPrefixSpan ps{};
                    ps.start_pos = sp_pos;
                    ps.n_tokens = sp.n_tokens;
                    std::memcpy(ps.sha256.data(), sp.sha256, 32u);
                    req_vl_prefix_spans.push_back(ps);

                    ParkedVlSpan pks{};
                    pks.start_pos = sp_pos;
                    pks.n_tokens = sp.n_tokens;
                    std::memcpy(pks.sha256, sp.sha256, 32u);
                    req_vl_parked_spans.push_back(pks);

                    RpcVlSpan rs{};
                    rs.start_pos = sp_pos;
                    rs.n_tokens = sp.n_tokens;
                    rs.n_bytes = sp.n_bytes;
                    std::memcpy(rs.sha256, sp.sha256, 32u);
                    std::snprintf(rs.shm_path, sizeof(rs.shm_path), "%s", sp.shm_path.c_str());
                    req_vl_rpc_spans.push_back(rs);
                    return true;
                };

                for (size_t pi = 0; pi < vl_enc.text_parts.size(); ++pi) {
                    if (!vl_enc.text_parts[pi].empty()) {
                        auto seg_ids = tok.encode(vl_enc.text_parts[pi], true);
                        prompt_ids.insert(prompt_ids.end(), seg_ids.begin(), seg_ids.end());
                    }
                    if (pi < vl_enc.media_items.size()) {
                        if (vl_enc.media_items[pi].kind == dsv41_codec::VlMediaItem::Kind::Image) {
                            const int idx = img_slot_of[pi];
                            if (idx < 0 || !append_span(img_spans[size_t(idx)])) {
                                send_err(res, 400, "Too many visual spans in one request (max " + std::to_string(kMaxRpcVlSpans) + ")");
                                return;
                            }
                        } else {
                            const auto& vid = vid_results[pi];
                            for (size_t fi = 0; fi < vid.frames.size(); ++fi) {
                                const auto& vf = vid.frames[fi];
                                const std::string hdr = (fi > 0 ? "\n" : "") + vf.label + "\n";
                                auto h_ids = tok.encode(hdr, false);
                                prompt_ids.insert(prompt_ids.end(), h_ids.begin(), h_ids.end());
                                if (!append_span(vf.span)) {
                                    send_err(res, 400, "Too many visual spans in one request (max " + std::to_string(kMaxRpcVlSpans) + ")");
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (!body.contains("prompt") || body["prompt"].is_null()) {
                send_err(res, 400, "missing prompt");
                return;
            }
            if (body["prompt"].is_string()) {
                prompt_text = body["prompt"].get<std::string>();
                prompt_ids = tok.encode(prompt_text, true);
                if (tok.bos_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok.bos_id())) {
                    prompt_ids.insert(prompt_ids.begin(), tok.bos_id());
                }
            } else if (body["prompt"].is_array()) {
                if (body["prompt"].empty()) {
                    send_err(res, 400, "prompt token array must not be empty");
                    return;
                }
                prompt_ids.reserve(body["prompt"].size());
                const int64_t vs = int64_t(tok.vocab_size());
                for (const auto& item : body["prompt"]) {
                    if (!item.is_number_integer()) {
                        send_err(res, 400, "prompt token array entries must be integers");
                        return;
                    }
                    const int64_t tid = item.get<int64_t>();
                    if (tid < 0 || tid >= vs) {
                        send_err(res, 400, "prompt token id out of vocabulary range");
                        return;
                    }
                    prompt_ids.push_back(int32_t(tid));
                }
            } else {
                send_err(res, 400, "prompt must be a string or array of token integers");
                return;
            }
        }
        if (prompt_ids.empty()) prompt_ids.push_back(bos_id);
        const int cap_pf = std::min<int>(int(kMaxRpcTokens), gen_seq_cap - 16);
        if (int(prompt_ids.size()) > cap_pf) {
            send_err(res, 400,
                     "prompt length (" + std::to_string(prompt_ids.size()) +
                         ") exceeds server limit (" + std::to_string(cap_pf) + ")");
            return;
        }
        const int max_tokens =
            std::min<int>(req_max_tokens, std::max<int>(1, gen_seq_cap - int(prompt_ids.size()) - seq_guard_cfg));

        const int64_t created = std::time(nullptr);

        auto st = std::make_shared<RequestState>();
        {
            const bool is_4c_srv = (args.modules.size() == 4);
            const bool is_dp2_tp4_srv = (args.modules.size() == 8) && (args.profile != "throughput");
            if (args.c1_tree_mode == "n6" || args.c1_tree_mode == "fixed6") {
                st->tree_ctl.configure(is_4c_srv, /*enable_n8=*/false, /*enable_n12=*/false);
            } else if (args.c1_tree_mode == "n8" || args.c1_tree_mode == "fixed8") {
                st->tree_ctl.configure(is_4c_srv, /*enable_n8=*/(is_4c_srv || is_dp2_tp4_srv), /*enable_n12=*/false);
            } else if (args.c1_tree_mode == "n12" || args.c1_tree_mode == "fixed12") {
                st->tree_ctl.configure(is_4c_srv, /*enable_n8=*/(is_4c_srv || is_dp2_tp4_srv), /*enable_n12=*/is_dp2_tp4_srv);
            } else {  // "auto": empirically gated to N=6 <-> N=8 on BOTH 8c & 4c (N=12 gated out: loses -1.7%..-19% on silicon A/B + saves 15.9 MiB code_pool!)
                st->tree_ctl.configure(is_4c_srv, /*enable_n8=*/(is_4c_srv || is_dp2_tp4_srv), /*enable_n12=*/false);
            }
        }
        st->prompt_ids = std::move(prompt_ids);
        st->guided_wire_spec = std::move(req_guided_wire);
        st->guided_need_tok0 = req_guided_need_tok0;
        st->vl_prefix_spans = std::move(req_vl_prefix_spans);
        st->vl_parked_spans = std::move(req_vl_parked_spans);
        st->vl_rpc_spans = std::move(req_vl_rpc_spans);
        if (!req_vl_shm_leases.empty()) {
            st->vl_client = vision_client;
            st->vl_shm_leases = std::move(req_vl_shm_leases);
            req_shm_guard.armed = false;  // Ownership transferred to RequestState RAII!
        }
        st->max_tokens = max_tokens;
        st->sp = sp;
        st->ignore_eos = ignore_eos;
        st->enable_thinking = is_chat && enable_thinking;
        st->parse_tools = is_chat && parse_tools;
        st->parallel_tool_calls = parallel_tools;
        st->include_stream_usage = include_stream_usage;
        st->req_prompt_logprobs = req_prompt_logprobs;
        st->req_logprobs = req_logprobs;
        st->return_tokens_as_token_ids = return_tokens_as_token_ids;
        st->stop_seqs = std::move(stop_seqs);
        st->t_enqueued = std::chrono::steady_clock::now();

        bool queue_full = false;
        bool shutting_down = false;
        size_t q_depth = 0;
        uint64_t rid = 0;
        {
            std::lock_guard lk(q_mu);
            if (ctx.draining.load(std::memory_order_acquire) || ctx.stop_sched.load(std::memory_order_acquire)) {
                shutting_down = true;
            } else if (max_queue > 0 && int(pending_q.size()) >= max_queue) {
                queue_full = true;
                q_depth = pending_q.size();
            } else {
                rid = ++req_counter;
                st->id = rid;
                st->rng_state = has_seed
                                    ? (user_seed ^ 0x9e3779b97f4a7c15ull)
                                    : (uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                                       (rid * 0x9e3779b97f4a7c15ull));
                pending_q.push_back(st);
                pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
            }
        }
        if (shutting_down) {
            send_err(res, 503, "Server is shutting down", "server_shutting_down");
            return;
        }
        if (queue_full) {
            req_rejected_429.fetch_add(1, std::memory_order_relaxed);
            send_err(res, 429,
                     "server queue full (" + std::to_string(q_depth) + "/" + std::to_string(max_queue) + ")",
                     "rate_limit_error");
            return;
        }
        const std::string cid = (is_chat ? "chatcmpl-g2m-" : "cmpl-g2m-") + std::to_string(rid);
        total_prompt_tokens.fetch_add(uint64_t(st->prompt_ids.size()), std::memory_order_relaxed);
        q_cv.notify_one();

        auto make_usage_json = [](int prompt_toks, int comp_toks, int cached_toks, int reasoning_toks,
                                  uint8_t cache_src, bool stage_used, uint64_t restore_us,
                                  uint64_t stage_upload_us, uint64_t tail_prefill_us) -> ojson {
            const int clamped_cached = std::clamp(cached_toks, 0, std::max(0, prompt_toks));
            const int clamped_reason = std::clamp(reasoning_toks, 0, std::max(0, comp_toks));
            return ojson{
                {"prompt_tokens", prompt_toks},
                {"completion_tokens", comp_toks},
                {"total_tokens", prompt_toks + comp_toks},
                {"prompt_tokens_details", {{"cached_tokens", clamped_cached}}},
                {"prompt_cache_hit_tokens", clamped_cached},
                {"prompt_cache_miss_tokens", prompt_toks - clamped_cached},
                {"completion_tokens_details", {{"reasoning_tokens", clamped_reason}}},
                {"prompt_cache_timing", {
                    {"cache_source", prompt_cache_source_str(cache_src)},
                    {"prefill_stage_used", stage_used},
                    {"restore_ms", std::round(double(restore_us) / 100.0) / 10.0},
                    {"stage_upload_ms", std::round(double(stage_upload_us) / 100.0) / 10.0},
                    {"tail_prefill_ms", std::round(double(tail_prefill_us) / 100.0) / 10.0},
                }},
            };
        };

        if (!stream) {
            Detokenizer detok(tok, /*skip_special=*/true);
            std::string full_text;
            std::string finish_reason = "length";
            int gen_count = 0;
            int reasoning_toks = 0;
            bool in_think_count = is_chat && st->enable_thinking;
            bool hit_stop = false;
            bool aborted = false;
            const size_t max_tc = st->parallel_tool_calls ? 0u : 1u;
            std::vector<int32_t> gen_tok_ids;
            std::vector<float> gen_tok_lps;
            auto t_last_poll = std::chrono::steady_clock::now();

            for (;;) {
                std::deque<int32_t> local_toks;
                std::deque<float> local_lps;
                bool done = false;
                {
                    std::unique_lock lk(st->mu);
                    st->cv.wait_for(lk, std::chrono::milliseconds(250),
                                    [&]() { return !st->out_q.empty() || st->finished; });
                    local_toks.swap(st->out_q);
                    local_lps.swap(st->out_lp_q);
                    done = st->finished;
                    if (done) finish_reason = st->finish_reason;
                }
                if (local_toks.empty() && !done) {
                    if (req.is_connection_closed()) {
                        aborted = true;
                        st->stop_keep_cache.store(true, std::memory_order_relaxed);
                        st->cancelled.store(true, std::memory_order_release);
                        break;
                    }
                    t_last_poll = std::chrono::steady_clock::now();
                    continue;
                }
                for (size_t ti = 0; ti < local_toks.size(); ++ti) {
                    const int32_t t = local_toks[ti];
                    const float lp = (ti < local_lps.size()) ? local_lps[ti] : 0.0f;
                    const std::string piece = detok.push(t);
                    full_text += piece;
                    gen_tok_ids.push_back(t);
                    gen_tok_lps.push_back(lp);
                    ++gen_count;
                    if (in_think_count) {
                        if ((think_end_id >= 0 && t == think_end_id) || piece.find("</think>") != std::string::npos) {
                            in_think_count = false;
                        } else {
                            ++reasoning_toks;
                        }
                    }
                    if (!st->stop_seqs.empty()) {
                        const size_t spos = find_earliest_stop(full_text, st->stop_seqs);
                        if (spos != std::string::npos) {
                            full_text.resize(spos);
                            finish_reason = "stop";
                            hit_stop = true;
                            st->stop_keep_cache.store(true, std::memory_order_relaxed);
                            st->cancelled.store(true, std::memory_order_release);
                            break;
                        }
                    }
                    if (st->parse_tools && full_text.find(dsv41_codec::kCallsClose) != std::string::npos) {
                        const auto chk = dsv41_codec::parse_dsv41_completion(full_text, st->enable_thinking, true, rid, max_tc);
                        if (chk.calls_closed && !chk.tool_calls.empty()) {
                            finish_reason = "tool_calls";
                            hit_stop = true;
                            st->stop_keep_cache.store(true, std::memory_order_relaxed);
                            st->cancelled.store(true, std::memory_order_release);
                            break;
                        }
                    }
                }
                if (hit_stop || done) break;
                const auto now_poll = std::chrono::steady_clock::now();
                if (now_poll - t_last_poll >= std::chrono::milliseconds(250)) {
                    t_last_poll = now_poll;
                    if (req.is_connection_closed()) {
                        aborted = true;
                        st->stop_keep_cache.store(true, std::memory_order_relaxed);
                        st->cancelled.store(true, std::memory_order_release);
                        break;
                    }
                }
            }
            if (aborted) {
                const auto t_end = std::chrono::steady_clock::now();
                const double wall_s = std::chrono::duration<double>(t_end - st->t_enqueued).count();
                const bool has_ft = st->has_first_tok.load(std::memory_order_acquire);
                const double ttft_s = has_ft ? std::chrono::duration<double>(st->t_first_tok - st->t_enqueued).count() : -1.0;
                const double dec_s = has_ft ? std::chrono::duration<double>(t_end - st->t_first_tok).count() : 0.0;
                const double dec_tok_s = (has_ft && dec_s > 0.0 && gen_count > 1) ? double(gen_count - 1) / dec_s : 0.0;
                record_request_done(ctx, rid, /*is_stream=*/false, st->prompt_ids.size(),
                                    st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                    gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                    finish_reason, /*aborted=*/true,
                                    st->cache_source.load(std::memory_order_relaxed),
                                    st->prefill_stage_used.load(std::memory_order_relaxed),
                                    st->restore_us.load(std::memory_order_relaxed),
                                    st->stage_upload_us.load(std::memory_order_relaxed),
                                    st->tail_prefill_us.load(std::memory_order_relaxed));
                return;
            }
            if (!hit_stop) {
                full_text += detok.flush();
                if (!st->stop_seqs.empty()) {
                    const size_t spos = find_earliest_stop(full_text, st->stop_seqs);
                    if (spos != std::string::npos) {
                        full_text.resize(spos);
                        finish_reason = "stop";
                    }
                }
            }

            ojson out;
            out["id"] = cid;
            out["object"] = is_chat ? "chat.completion" : "text_completion";
            out["created"] = created;
            out["model"] = model_name;
            ojson choice0;
            if (is_chat) {
                ojson msg = {{"role", "assistant"}};
                const auto parsed = dsv41_codec::parse_dsv41_completion(full_text, st->enable_thinking, st->parse_tools, rid, max_tc);
                if (st->enable_thinking) {
                    msg["reasoning_content"] = parsed.reasoning_content;
                }
                if (!parsed.tool_calls.empty()) {
                    msg["content"] = parsed.content.empty() ? ojson(nullptr) : ojson(parsed.content);
                    ojson tcs = ojson::array();
                    for (const auto& tc : parsed.tool_calls) {
                        tcs.push_back({
                            {"id", tc.id},
                            {"type", "function"},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
                        });
                    }
                    msg["tool_calls"] = std::move(tcs);
                    if (finish_reason != "length") finish_reason = "tool_calls";
                } else {
                    msg["content"] = parsed.content;
                }
                choice0 = {
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason},
                };
            } else {
                choice0 = {
                    {"index", 0},
                    {"text", full_text},
                    {"finish_reason", finish_reason},
                };
            }
            {
                const auto t_end = std::chrono::steady_clock::now();
                const double wall_s = std::chrono::duration<double>(t_end - st->t_enqueued).count();
                const bool has_ft = st->has_first_tok.load(std::memory_order_acquire);
                const double ttft_s = has_ft ? std::chrono::duration<double>(st->t_first_tok - st->t_enqueued).count() : -1.0;
                const double dec_s = has_ft ? std::chrono::duration<double>(t_end - st->t_first_tok).count() : 0.0;
                const double dec_tok_s = (has_ft && dec_s > 0.0 && gen_count > 1) ? double(gen_count - 1) / dec_s : 0.0;
                record_request_done(ctx, rid, /*is_stream=*/false, st->prompt_ids.size(),
                                    st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                    gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                    finish_reason, /*aborted=*/false,
                                    st->cache_source.load(std::memory_order_relaxed),
                                    st->prefill_stage_used.load(std::memory_order_relaxed),
                                    st->restore_us.load(std::memory_order_relaxed),
                                    st->stage_upload_us.load(std::memory_order_relaxed),
                                    st->tail_prefill_us.load(std::memory_order_relaxed));
            }
            if (st->req_logprobs > 0) {
                ojson tok_strs = ojson::array();
                ojson tok_ids_j = ojson::array();
                ojson tok_lps_j = ojson::array();
                for (size_t i = 0; i < gen_tok_ids.size(); ++i) {
                    const int32_t tid = gen_tok_ids[i];
                    if (st->return_tokens_as_token_ids) {
                        tok_strs.push_back("token_id:" + std::to_string(tid));
                    } else {
                        const int32_t single[1] = {tid};
                        tok_strs.push_back(tok.decode(single, /*skip_special=*/false));
                    }
                    tok_ids_j.push_back(tid);
                    tok_lps_j.push_back(gen_tok_lps[i]);
                }
                choice0["logprobs"] = {
                    {"tokens", tok_strs},
                    {"token_ids", tok_ids_j},
                    {"token_logprobs", tok_lps_j},
                };
            }
            if (st->req_prompt_logprobs >= 0) {
                ojson plp = ojson::array();
                plp.push_back(nullptr);  // position 0 has no preceding target
                for (size_t i = 0; i < st->prompt_lps.size(); ++i) {
                    const auto& e = st->prompt_lps[i];
                    ojson pos_map = ojson::object();
                    pos_map[std::to_string(e.token_id)] = {{"logprob", e.logprob}, {"rank", e.rank}};
                    if (st->req_prompt_logprobs >= 1 && e.top1_id != e.token_id) {
                        pos_map[std::to_string(e.top1_id)] = {{"logprob", e.top1_logprob}, {"rank", 1}};
                    }
                    plp.push_back(std::move(pos_map));
                }
                choice0["prompt_logprobs"] = std::move(plp);
            }
            out["choices"] = ojson::array({std::move(choice0)});
            out["usage"] = make_usage_json(int(st->prompt_ids.size()), gen_count,
                                           st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                           reasoning_toks,
                                           st->cache_source.load(std::memory_order_relaxed),
                                           st->prefill_stage_used.load(std::memory_order_relaxed),
                                           st->restore_us.load(std::memory_order_relaxed),
                                           st->stage_upload_us.load(std::memory_order_relaxed),
                                           st->tail_prefill_us.load(std::memory_order_relaxed));
            res.set_content(
                out.dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace),
                "application/json");
            return;
        }

        // Streaming SSE response (ASCII-safe JSON prevents U+2028/U+2029 line splitting!)
        // IMPORTANT: Explicit capture list ONLY (never `[&]`!) because this provider runs after handle_gen() returns.
        res.set_chunked_content_provider(
            "text/event-stream",
            [&ctx, st, model_name, cid, created, is_chat, rid, make_usage_json](size_t, httplib::DataSink& sink) {
                const auto& tok = ctx.tok;
                const int keepalive_sec = ctx.keepalive_sec;
                const int32_t think_end_id = ctx.think_end_id;
                constexpr bool sse_batch_flush = true;
                constexpr bool fast_sse_json = true;
                Detokenizer detok(tok, /*skip_special=*/true);
                std::string finish_reason = "length";
                int gen_count = 0;
                int reasoning_toks = 0;
                bool in_think_count = is_chat && st->enable_thinking;
                bool sent_role = false;
                size_t max_stop_len = 0;
                for (const auto& s : st->stop_seqs) max_stop_len = std::max(max_stop_len, s.size());
                std::string pending;
                auto t_last_write = std::chrono::steady_clock::now();
                auto t_last_alive_chk = t_last_write;

                std::string sse_prefix;
                std::string frame_buf;
                if (fast_sse_json) {
                    sse_prefix.reserve(192);
                    sse_prefix += "data: {\"id\":\"";
                    append_json_escaped_ascii(sse_prefix, cid);
                    sse_prefix += "\",\"object\":\"";
                    sse_prefix += is_chat ? "chat.completion.chunk" : "text_completion";
                    sse_prefix += "\",\"created\":";
                    sse_prefix += std::to_string(created);
                    sse_prefix += ",\"model\":\"";
                    append_json_escaped_ascii(sse_prefix, model_name);
                    sse_prefix += is_chat ? "\",\"choices\":[{\"index\":0,\"delta\":{"
                                          : "\",\"choices\":[{\"index\":0,\"text\":\"";
                    frame_buf.reserve(512);
                }

                auto write_sse = [&](const char* data, size_t len) -> bool {
                    if (!sink.write(data, len)) return false;
                    t_last_write = std::chrono::steady_clock::now();
                    return true;
                };

                auto check_keepalive_and_peer = [&]() -> bool {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - t_last_alive_chk >= std::chrono::milliseconds(250)) {
                        t_last_alive_chk = now;
                        if (!sink.is_writable()) return false;
                    }
                    if (keepalive_sec > 0 && now - t_last_write >= std::chrono::seconds(keepalive_sec)) {
                        static constexpr char kKeepAlive[] = ": keepalive\n\n";
                        if (!write_sse(kKeepAlive, sizeof(kKeepAlive) - 1)) return false;
                    }
                    return true;
                };

                auto emit_delta = [&](const std::string& delta, bool is_reasoning, const char* fr,
                                      bool force_content_key = false) {
                    if (fast_sse_json) {
                        frame_buf.clear();
                        frame_buf.append(sse_prefix);
                        if (is_chat) {
                            bool need_comma = false;
                            if (!sent_role && (!delta.empty() || force_content_key || fr != nullptr)) {
                                frame_buf.append("\"role\":\"assistant\"");
                                sent_role = true;
                                need_comma = true;
                            }
                            if (!delta.empty() || force_content_key) {
                                if (need_comma) frame_buf.push_back(',');
                                frame_buf.append(is_reasoning ? "\"reasoning_content\":\"" : "\"content\":\"");
                                append_json_escaped_ascii(frame_buf, delta);
                                frame_buf.push_back('"');
                            }
                            frame_buf.append("},\"finish_reason\":");
                        } else {
                            append_json_escaped_ascii(frame_buf, delta);
                            frame_buf.append("\",\"finish_reason\":");
                        }
                        if (fr) {
                            frame_buf.push_back('"');
                            frame_buf.append(fr);
                            frame_buf.push_back('"');
                        } else {
                            frame_buf.append("null");
                        }
                        frame_buf.append("}]}\n\n");
                        return write_sse(frame_buf.data(), frame_buf.size());
                    }
                    ojson ch;
                    ch["id"] = cid;
                    ch["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    ch["created"] = created;
                    ch["model"] = model_name;
                    if (is_chat) {
                        ojson d = ojson::object();
                        if (!sent_role && (!delta.empty() || force_content_key || fr != nullptr)) {
                            d["role"] = "assistant";
                            sent_role = true;
                        }
                        if (!delta.empty() || force_content_key) {
                            d[is_reasoning ? "reasoning_content" : "content"] = delta;
                        }
                        ch["choices"] = ojson::array({{
                            {"index", 0},
                            {"delta", d},
                            {"finish_reason", fr ? ojson(fr) : ojson(nullptr)},
                        }});
                    } else {
                        ch["choices"] = ojson::array({{
                            {"index", 0},
                            {"text", delta},
                            {"finish_reason", fr ? ojson(fr) : ojson(nullptr)},
                        }});
                    }
                    const std::string frame = "data: " + ch.dump(-1, ' ', /*ensure_ascii=*/true) + "\n\n";
                    return write_sse(frame.data(), frame.size());
                };

                auto emit_tool_call_start = [&](size_t idx, const std::string& tc_id, const std::string& tc_name) {
                    if (fast_sse_json) {
                        frame_buf.clear();
                        frame_buf.append(sse_prefix);
                        if (!sent_role) {
                            frame_buf.append("\"role\":\"assistant\",");
                            sent_role = true;
                        }
                        frame_buf.append("\"tool_calls\":[{\"index\":");
                        frame_buf += std::to_string(idx);
                        frame_buf.append(",\"id\":\"");
                        append_json_escaped_ascii(frame_buf, tc_id);
                        frame_buf.append("\",\"type\":\"function\",\"function\":{\"name\":\"");
                        append_json_escaped_ascii(frame_buf, tc_name);
                        frame_buf.append("\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
                        return write_sse(frame_buf.data(), frame_buf.size());
                    }
                    ojson d = ojson::object();
                    if (!sent_role) {
                        d["role"] = "assistant";
                        sent_role = true;
                    }
                    ojson tc_obj = {
                        {"index", idx},
                        {"id", tc_id},
                        {"type", "function"},
                        {"function", {{"name", tc_name}, {"arguments", ""}}},
                    };
                    d["tool_calls"] = ojson::array({std::move(tc_obj)});
                    ojson ch;
                    ch["id"] = cid;
                    ch["object"] = "chat.completion.chunk";
                    ch["created"] = created;
                    ch["model"] = model_name;
                    ch["choices"] = ojson::array({{
                        {"index", 0},
                        {"delta", std::move(d)},
                        {"finish_reason", nullptr},
                    }});
                    const std::string frame = "data: " + ch.dump(-1, ' ', /*ensure_ascii=*/true) + "\n\n";
                    return write_sse(frame.data(), frame.size());
                };

                auto emit_tool_call_args = [&](size_t idx, const std::string& args_delta) {
                    if (args_delta.empty()) return true;
                    if (fast_sse_json) {
                        frame_buf.clear();
                        frame_buf.append(sse_prefix);
                        frame_buf.append("\"tool_calls\":[{\"index\":");
                        frame_buf += std::to_string(idx);
                        frame_buf.append(",\"function\":{\"arguments\":\"");
                        append_json_escaped_ascii(frame_buf, args_delta);
                        frame_buf.append("\"}}]},\"finish_reason\":null}]}\n\n");
                        return write_sse(frame_buf.data(), frame_buf.size());
                    }
                    ojson tc_obj = {
                        {"index", idx},
                        {"function", {{"arguments", args_delta}}},
                    };
                    ojson ch;
                    ch["id"] = cid;
                    ch["object"] = "chat.completion.chunk";
                    ch["created"] = created;
                    ch["model"] = model_name;
                    ch["choices"] = ojson::array({{
                        {"index", 0},
                        {"delta", {{"tool_calls", ojson::array({std::move(tc_obj)})}}},
                        {"finish_reason", nullptr},
                    }});
                    const std::string frame = "data: " + ch.dump(-1, ' ', /*ensure_ascii=*/true) + "\n\n";
                    return write_sse(frame.data(), frame.size());
                };

                const size_t max_tc = st->parallel_tool_calls ? 0u : 1u;
                dsv41_codec::Dsv41StreamParser stream_parser(
                    is_chat && st->enable_thinking,
                    is_chat && st->parse_tools,
                    rid,
                    {
                        [&](const std::string& d) { return emit_delta(d, /*is_reasoning=*/true, nullptr); },
                        [&](const std::string& d) { return emit_delta(d, /*is_reasoning=*/false, nullptr); },
                        nullptr,
                        [&](size_t idx, const std::string& id, const std::string& name) {
                            return emit_tool_call_start(idx, id, name);
                        },
                        [&](size_t idx, const std::string& args_delta) {
                            return emit_tool_call_args(idx, args_delta);
                        },
                    },
                    max_tc);

                bool alive = true;
                bool hit_stop = false;
                bool emitted_batch = false;
                auto feed_stream = [&](std::string_view text) {
                    if (text.empty() || !alive) return;
                    emitted_batch = true;
                    if (is_chat) {
                        stream_parser.push(text);
                        alive = stream_parser.alive();
                        if (alive && stream_parser.calls_closed()) {
                            finish_reason = "tool_calls";
                            hit_stop = true;
                            st->stop_keep_cache.store(true, std::memory_order_relaxed);
                            st->cancelled.store(true, std::memory_order_release);
                        }
                    } else {
                        if (!emit_delta(std::string(text), false, nullptr)) alive = false;
                    }
                };

                auto try_flush_pending = [&]() {
                    if (!alive || hit_stop) return;
                    const size_t hold = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
                    if (pending.size() > hold) {
                        const size_t emit_n = dsv41_codec::utf8_safe_prefix_len(pending, pending.size() - hold);
                        if (emit_n > 0) {
                            feed_stream(std::string_view(pending).substr(0, emit_n));
                            pending.erase(0, emit_n);
                        }
                        if (!alive) {
                            st->stop_keep_cache.store(true, std::memory_order_relaxed);
                            st->cancelled.store(true, std::memory_order_release);
                        }
                    }
                };
                for (;;) {
                    std::deque<int32_t> local_toks;
                    bool done = false;
                    {
                        std::unique_lock lk(st->mu);
                        st->cv.wait_for(lk, std::chrono::milliseconds(250),
                                        [&]() { return !st->out_q.empty() || st->finished; });
                        local_toks.swap(st->out_q);
                        done = st->finished;
                        if (done) finish_reason = st->finish_reason;
                    }
                    if (local_toks.empty() && !done) {
                        if (!check_keepalive_and_peer()) {
                            alive = false;
                            st->stop_keep_cache.store(true, std::memory_order_relaxed);
                            st->cancelled.store(true, std::memory_order_release);
                            break;
                        }
                        continue;
                    }
                    emitted_batch = false;
                    for (int32_t t : local_toks) {
                        const std::string piece = detok.push(t);
                        ++gen_count;
                        if (in_think_count) {
                            if ((think_end_id >= 0 && t == think_end_id) || piece.find("</think>") != std::string::npos) {
                                in_think_count = false;
                            } else {
                                ++reasoning_toks;
                            }
                        }
                        if (piece.empty()) continue;
                        pending += piece;
                        if (!st->stop_seqs.empty()) {
                            const size_t spos = find_earliest_stop(pending, st->stop_seqs);
                            if (spos != std::string::npos) {
                                feed_stream(std::string_view(pending).substr(0, spos));
                                pending.clear();
                                if (!stream_parser.saw_tool_calls()) finish_reason = "stop";
                                hit_stop = true;
                                st->stop_keep_cache.store(true, std::memory_order_relaxed);
                                st->cancelled.store(true, std::memory_order_release);
                                break;
                            }
                        }
                        if (!sse_batch_flush) {
                            try_flush_pending();
                            if (!alive || hit_stop) break;
                        }
                    }
                    if (sse_batch_flush) try_flush_pending();
                    if (st->ignore_eos && !emitted_batch && !local_toks.empty() && alive && !hit_stop && !done) {
                        if (!emit_delta("", false, nullptr, /*force_content_key=*/true)) alive = false;
                    }
                    if (alive && !hit_stop && !done && !check_keepalive_and_peer()) {
                        alive = false;
                        st->stop_keep_cache.store(true, std::memory_order_relaxed);
                        st->cancelled.store(true, std::memory_order_release);
                    }
                    if (!alive || hit_stop || done) break;
                }
                if (alive) {
                    if (!hit_stop) {
                        pending += detok.flush();
                        if (!st->stop_seqs.empty()) {
                            const size_t spos = find_earliest_stop(pending, st->stop_seqs);
                            if (spos != std::string::npos) {
                                pending.resize(spos);
                                finish_reason = "stop";
                            }
                        }
                        feed_stream(pending);
                        pending.clear();
                    }
                    if (alive && is_chat) {
                        stream_parser.finish();
                        alive = stream_parser.alive();
                        if (stream_parser.saw_tool_calls() && finish_reason != "length") {
                            finish_reason = "tool_calls";
                        }
                    }
                    if (alive) {
                        if (!emit_delta("", false, finish_reason.c_str())) alive = false;
                    }
                    if (alive) {
                        if (st->include_stream_usage) {
                            ojson uch;
                            uch["id"] = cid;
                            uch["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                            uch["created"] = created;
                            uch["model"] = model_name;
                            uch["choices"] = ojson::array();
                            uch["usage"] = make_usage_json(int(st->prompt_ids.size()), gen_count,
                                                           st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                                           reasoning_toks,
                                                           st->cache_source.load(std::memory_order_relaxed),
                                                           st->prefill_stage_used.load(std::memory_order_relaxed),
                                                           st->restore_us.load(std::memory_order_relaxed),
                                                           st->stage_upload_us.load(std::memory_order_relaxed),
                                                           st->tail_prefill_us.load(std::memory_order_relaxed));
                            const std::string uframe = "data: " + uch.dump(-1, ' ', /*ensure_ascii=*/true) + "\n\n";
                            if (!write_sse(uframe.data(), uframe.size())) alive = false;
                        }
                    }
                    if (alive) {
                        const char* done_str = "data: [DONE]\n\n";
                        if (!write_sse(done_str, std::strlen(done_str))) alive = false;
                    }
                }
                {
                    const auto t_end = std::chrono::steady_clock::now();
                    const double wall_s = std::chrono::duration<double>(t_end - st->t_enqueued).count();
                    const bool has_ft = st->has_first_tok.load(std::memory_order_acquire);
                    const double ttft_s = has_ft ? std::chrono::duration<double>(st->t_first_tok - st->t_enqueued).count() : -1.0;
                    const double dec_s = has_ft ? std::chrono::duration<double>(t_end - st->t_first_tok).count() : 0.0;
                    const double dec_tok_s = (has_ft && dec_s > 0.0 && gen_count > 1) ? double(gen_count - 1) / dec_s : 0.0;
                    record_request_done(ctx, rid, /*is_stream=*/true, st->prompt_ids.size(),
                                        st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                        gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                        finish_reason, /*aborted=*/!alive,
                                        st->cache_source.load(std::memory_order_relaxed),
                                        st->prefill_stage_used.load(std::memory_order_relaxed),
                                        st->restore_us.load(std::memory_order_relaxed),
                                        st->stage_upload_us.load(std::memory_order_relaxed),
                                        st->tail_prefill_us.load(std::memory_order_relaxed));
                }
                sink.done();
                return true;
            });
}

}  // namespace

void register_server_routes(httplib::Server& svr, ServerRuntimeContext& ctx) {
    svr.set_tcp_nodelay(true);
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(60, 0);
    svr.set_payload_max_length(size_t(std::max(1, ctx.args.max_decompress_mb)) * 1024ull * 1024ull);
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, X-Requested-With"},
    });
    svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });
    svr.set_pre_routing_handler([&ctx](const httplib::Request& req, httplib::Response& res) {
        if (req.method == "OPTIONS" || req.path == "/health" || req.path == "/metrics") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (ctx.draining.load(std::memory_order_acquire)) {
            res.status = 503;
            ojson err = {{"error", {{"message", "Server is shutting down"}, {"type", "server_shutting_down"}}}};
            res.set_content(err.dump(), "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!ctx.api_key.empty()) {
            const std::string expected = "Bearer " + ctx.api_key;
            if (!req.has_header("Authorization") || req.get_header_value("Authorization") != expected) {
                res.status = 401;
                ojson err = {{"error", {{"message", "Invalid or missing Authorization Bearer token"}, {"type", "authentication_error"}}}};
                res.set_content(err.dump(), "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.Get("/health", [&ctx](const httplib::Request&, httplib::Response& res) {
        handle_health(ctx, res);
    });
    svr.Get("/g2m/flight-recorder", [&ctx](const httplib::Request& req, httplib::Response& res) {
        uint64_t since = 0;
        if (req.has_param("since")) since = std::strtoull(req.get_param_value("since").c_str(), nullptr, 10);
        res.set_content(ctx.flight_recorder.to_json(since), "application/json");
    });
    svr.Get("/metrics", [&ctx](const httplib::Request&, httplib::Response& res) {
        handle_metrics(ctx, res);
    });
    svr.Get("/v1/models", [&ctx](const httplib::Request&, httplib::Response& res) {
        ojson m;
        m["id"] = ctx.args.served_name;
        m["object"] = "model";
        m["created"] = std::time(nullptr);
        m["owned_by"] = "g2m";
        m["max_model_len"] = ctx.args.max_seq_len;
        m["root"] = ctx.args.ckpt_dir;
        ojson j;
        j["object"] = "list";
        j["data"] = ojson::array({m});
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/tokenize", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(ctx, req, res);
    });
    svr.Post("/v1/chat/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_gen(ctx, req, res, /*is_chat=*/true);
    });
    svr.Post("/v1/completions", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_gen(ctx, req, res, /*is_chat=*/false);
    });
}

}  // namespace srv_detail
}  // namespace g2m
