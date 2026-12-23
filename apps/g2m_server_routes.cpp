// g2m_server_routes.cpp: HTTP/OpenAI API routes (/v1/chat/completions, /v1/completions, /v1/models, /tokenize)
// and L6 7x24 telemetry endpoints (/health, /metrics, /g2m/flight-recorder).
#include "g2m/serving_frontend.hpp"
#include "g2m/tool_call_format.hpp"
#include "httplib/httplib.h"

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
            const int64_t re_i64 = body["reasoning_effort"].get<int64_t>();
            if (re_i64 < 1 || re_i64 > 100) {
                err_msg = "reasoning_effort integer must be in [1, 100]";
                return false;
            }
            reasoning_effort = int(re_i64);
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

void record_request_done(ServingBackend& backend, uint64_t rid, bool is_stream, size_t prompt_n, int cached_n,
                         int gen_n, int reason_n, bool has_ft, double ttft_s, double dec_tok_s, double wall_s,
                         const std::string& fr, bool aborted, uint8_t cache_src, bool stage_used,
                         uint64_t queue_wait_us, uint64_t restore_us, uint64_t stage_upload_us,
                         uint64_t tail_prefill_us, uint64_t post_restore_gap_us,
                         const SamplingParams& sp) {
    auto& c = backend.counters();
    c.wall_us_sum.fetch_add(uint64_t(std::max(0.0, wall_s) * 1e6), std::memory_order_relaxed);
    c.wall_count.fetch_add(1, std::memory_order_relaxed);
    if (has_ft) {
        c.ttft_us_sum.fetch_add(uint64_t(std::max(0.0, ttft_s) * 1e6), std::memory_order_relaxed);
        c.ttft_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (aborted || fr == "abort") c.req_done_abort.fetch_add(1, std::memory_order_relaxed);
    else if (fr == "tool_calls") c.req_done_tool_calls.fetch_add(1, std::memory_order_relaxed);
    else if (fr == "length") c.req_done_length.fetch_add(1, std::memory_order_relaxed);
    else c.req_done_stop.fetch_add(1, std::memory_order_relaxed);

    if (backend.config().log_requests) {
        if (sp.min_p > 0.0f) {
            std::printf("[req #%llu stream=%d] prompt=%zu(cached=%d) gen=%d(reason=%d) ttft=%.2fs dec=%.1f tok/s wall=%.2fs fr=%s active=%d src=%s stage=%d qwait=%.1fms rst=%.1fms up=%.1fms gap=%.1fms pf=%.1fms temp=%.2f top_p=%.2f min_p=%.2f\n",
                        (unsigned long long)rid, is_stream ? 1 : 0, prompt_n, cached_n, gen_n, reason_n,
                        has_ft ? ttft_s : -1.0, dec_tok_s, wall_s,
                        aborted ? "abort" : fr.c_str(),
                        c.active_gauge.load(std::memory_order_relaxed),
                        prompt_cache_source_str(cache_src), stage_used ? 1 : 0,
                        double(queue_wait_us) / 1000.0, double(restore_us) / 1000.0,
                        double(stage_upload_us) / 1000.0, double(post_restore_gap_us) / 1000.0,
                        double(tail_prefill_us) / 1000.0,
                        double(sp.temperature), double(sp.top_p), double(sp.min_p));
        } else {
            std::printf("[req #%llu stream=%d] prompt=%zu(cached=%d) gen=%d(reason=%d) ttft=%.2fs dec=%.1f tok/s wall=%.2fs fr=%s active=%d src=%s stage=%d qwait=%.1fms rst=%.1fms up=%.1fms gap=%.1fms pf=%.1fms temp=%.2f top_p=%.2f\n",
                        (unsigned long long)rid, is_stream ? 1 : 0, prompt_n, cached_n, gen_n, reason_n,
                        has_ft ? ttft_s : -1.0, dec_tok_s, wall_s,
                        aborted ? "abort" : fr.c_str(),
                        c.active_gauge.load(std::memory_order_relaxed),
                        prompt_cache_source_str(cache_src), stage_used ? 1 : 0,
                        double(queue_wait_us) / 1000.0, double(restore_us) / 1000.0,
                        double(stage_upload_us) / 1000.0, double(post_restore_gap_us) / 1000.0,
                        double(tail_prefill_us) / 1000.0,
                        double(sp.temperature), double(sp.top_p));
        }
        std::fflush(stdout);
    }
}

void handle_tokenize(ServingBackend& backend, const httplib::Request& req, httplib::Response& res) {
    const auto& tok = backend.tokenizer();
    const auto& codec = backend.chat_codec();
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
            std::string text;
            try {
                text = codec.format_chat(body["messages"], top_tools, top_rf, tok,
                                         enable_thinking, reasoning_effort,
                                         tool_choice_mode, forced_tool_name, parallel_tools);
            } catch (const nlohmann::json::exception& e) {
                send_err(res, 400, std::string("malformed chat message/tool JSON: ") + e.what());
                return;
            }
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

void handle_gen(ServingBackend& backend, const httplib::Request& req, httplib::Response& res, bool is_chat) {
    const auto& cfg = backend.config();
    const auto& tok = backend.tokenizer();
    const auto& codec = backend.chat_codec();
    auto vision_client = backend.vision_client();
    const int gen_seq_cap = cfg.gen_seq_cap;
    const int seq_guard_cfg = cfg.seq_guard_cfg;
    const int default_max_tokens = cfg.default_max_tokens;
    const float default_temperature = cfg.default_temperature;
    const float default_top_p = cfg.default_top_p;
    const int32_t think_end_id = codec.think_end_token_id();
    const int32_t bos_id = tok.bos_id();
    const std::string_view think_end_marker = codec.think_end_marker();
    auto& req_rejected_429 = backend.counters().req_rejected_429;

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

        auto parse_opt_bool = [&](const ojson& obj, const char* key, bool& out_val) -> bool {
            if (!obj.contains(key) || obj[key].is_null()) return true;
            if (!obj[key].is_boolean()) {
                send_err(res, 400, std::string(key) + " must be a boolean");
                return false;
            }
            out_val = obj[key].get<bool>();
            return true;
        };

        bool stream = false;
        if (!parse_opt_bool(body, "stream", stream)) return;
        bool include_stream_usage = false;
        if (body.contains("stream_options") && !body["stream_options"].is_null()) {
            if (!body["stream_options"].is_object()) {
                send_err(res, 400, "stream_options must be an object");
                return;
            }
            if (!parse_opt_bool(body["stream_options"], "include_usage", include_stream_usage)) return;
        }
        int req_max_tokens = default_max_tokens;
        auto parse_positive_tok_cap = [&](const char* key, int& out_val) -> bool {
            if (!body[key].is_number_integer()) {
                send_err(res, 400, std::string(key) + " must be an integer");
                return false;
            }
            int64_t v = 0;
            try {
                v = body[key].get<int64_t>();
            } catch (const std::exception&) {
                send_err(res, 400, std::string(key) + " is out of range");
                return false;
            }
            if (v <= 0 || v > 1048576) {
                send_err(res, 400, std::string(key) + " must be in [1, 1048576]");
                return false;
            }
            out_val = int(v);
            return true;
        };
        if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
            if (!parse_positive_tok_cap("max_completion_tokens", req_max_tokens)) return;
        } else if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
            if (!parse_positive_tok_cap("max_tokens", req_max_tokens)) return;
        }

        SamplingParams sp{};
        sp.temperature = default_temperature;
        sp.top_p = default_top_p;
        auto parse_opt_number = [&](const char* key, float& out_val) -> bool {
            if (!body.contains(key) || body[key].is_null()) return true;
            if (!body[key].is_number()) {
                send_err(res, 400, std::string(key) + " must be a number");
                return false;
            }
            try {
                out_val = body[key].get<float>();
            } catch (const std::exception& e) {
                send_err(res, 400, std::string("invalid ") + key + ": " + e.what());
                return false;
            }
            return true;
        };
        if (!parse_opt_number("temperature", sp.temperature)) return;
        if (!parse_opt_number("top_p", sp.top_p)) return;
        if (!parse_opt_number("min_p", sp.min_p)) return;
        if (body.contains("top_k") && !body["top_k"].is_null()) {
            if (!body["top_k"].is_number_integer()) {
                send_err(res, 400, "top_k must be an integer");
                return;
            }
            try {
                const int64_t tk = body["top_k"].get<int64_t>();
                if (tk < 0 || tk > 2147483647LL) {
                    send_err(res, 400, "top_k must be >= 0");
                    return;
                }
                sp.top_k = int32_t(tk);
            } catch (const std::exception& e) {
                send_err(res, 400, std::string("invalid top_k: ") + e.what());
                return;
            }
        }
        if (body.contains("repeat_penalty") && !body["repeat_penalty"].is_null()) {
            float rp_alias = 1.0f;
            if (!parse_opt_number("repeat_penalty", rp_alias)) return;
            if (!std::isfinite(rp_alias) || rp_alias <= 0.0f) {
                send_err(res, 400, "repeat_penalty must be > 0");
                return;
            }
            sp.repetition_penalty = rp_alias;
        }
        if (!parse_opt_number("repetition_penalty", sp.repetition_penalty)) return;
        if (!parse_opt_number("presence_penalty", sp.presence_penalty)) return;
        if (!parse_opt_number("frequency_penalty", sp.frequency_penalty)) return;

        if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) {
            send_err(res, 400, "temperature must be finite and >= 0");
            return;
        }
        if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) {
            send_err(res, 400, "top_p must be in (0, 1]");
            return;
        }
        if (!std::isfinite(sp.min_p) || sp.min_p < 0.0f || sp.min_p > 1.0f) {
            send_err(res, 400, "min_p must be in [0, 1]");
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

        bool ignore_eos = false;
        if (!parse_opt_bool(body, "ignore_eos", ignore_eos)) return;
        std::string model_name = cfg.served_name;
        if (body.contains("model") && !body["model"].is_null()) {
            if (!body["model"].is_string()) {
                send_err(res, 400, "model must be a string");
                return;
            }
            model_name = body["model"].get<std::string>();
        }

        int req_prompt_logprobs = -1;
        if (body.contains("prompt_logprobs") && !body["prompt_logprobs"].is_null()) {
            if (!body["prompt_logprobs"].is_number_integer()) {
                send_err(res, 400, "prompt_logprobs must be an integer >= 0");
                return;
            }
            int64_t v = -1;
            try {
                v = body["prompt_logprobs"].get<int64_t>();
            } catch (const std::exception&) {
                send_err(res, 400, "prompt_logprobs is out of range");
                return;
            }
            if (v < 0 || v > 1024) {
                send_err(res, 400, "prompt_logprobs must be in [0, 1024]");
                return;
            }
            req_prompt_logprobs = int(v);
        }
        int req_logprobs = 0;
        if (body.contains("logprobs") && !body["logprobs"].is_null()) {
            if (body["logprobs"].is_boolean()) {
                req_logprobs = body["logprobs"].get<bool>() ? 1 : 0;
            } else if (body["logprobs"].is_number_integer()) {
                int64_t v = -1;
                try {
                    v = body["logprobs"].get<int64_t>();
                } catch (const std::exception&) {
                    send_err(res, 400, "logprobs is out of range");
                    return;
                }
                if (v < 0 || v > 1024) {
                    send_err(res, 400, "logprobs must be in [0, 1024]");
                    return;
                }
                req_logprobs = int(v);
            } else {
                send_err(res, 400, "logprobs must be an integer >= 0 or boolean");
                return;
            }
        }
        if (req_logprobs > 0) sp.want_logprobs = 1;
        bool return_tokens_as_token_ids = false;
        if (!parse_opt_bool(body, "return_tokens_as_token_ids", return_tokens_as_token_ids)) return;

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
                        if (t["function"].contains("name") && t["function"]["name"].is_string()) {
                            nm = t["function"]["name"].get<std::string>();
                        }
                    } else if (t.contains("name") && t["name"].is_string()) {
                        nm = t["name"].get<std::string>();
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
        if (cfg.guided_decoding_enabled && (top_rf != nullptr || (is_chat && top_tools != nullptr && codec.supports_dsml_guided_tools()))) {
            GuidedRequestSpec gspec;
            std::string gerr;
            const ojson* guided_tools = (is_chat && codec.supports_dsml_guided_tools()) ? top_tools : nullptr;
            if (!GuidedRequestSpec::from_openai_request(top_rf, guided_tools,
                                                        tool_choice_mode, forced_tool_name,
                                                        parallel_tools, is_chat && enable_thinking, gspec, gerr)) {
                send_err(res, 400, gerr);
                return;
            }
            if (gspec.active()) {
                const bool soft_auto_tools = (gspec.mode == GuidedRequestSpec::Mode::DsmlTools &&
                                              gspec.tool_choice_mode == "auto");
                req_guided_wire = gspec.serialize();
                if (req_guided_wire.size() > kFrontendMaxGuidedSpecBytes) {
                    if (soft_auto_tools) {
                        std::fprintf(stderr,
                                     "[guided] auto-tools wire spec (%zu B) exceeds %zu KiB cap; falling back to unguided tool output\n",
                                     req_guided_wire.size(), kFrontendMaxGuidedSpecBytes / 1024u);
                        req_guided_wire.clear();
                    } else {
                        send_err(res, 400, "guided schema/tools specification exceeds " +
                                               std::to_string(kFrontendMaxGuidedSpecBytes / 1024u) + " KiB server limit");
                        return;
                    }
                }
                if (!req_guided_wire.empty()) {
                    if (!backend.validate_guided_spec(req_guided_wire, gerr)) {
                        if (soft_auto_tools) {
                            std::fprintf(stderr,
                                         "[guided] auto-tools schema compile skipped (%s); falling back to unguided tool output\n",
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
            for (size_t mi = 0; mi < body["messages"].size(); ++mi) {
                const auto& m = body["messages"][mi];
                if (!m.is_object()) {
                    send_err(res, 400, "messages[" + std::to_string(mi) + "] must be an object");
                    return;
                }
                if (!m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>().empty()) {
                    send_err(res, 400, "messages[" + std::to_string(mi) + "].role must be a non-empty string");
                    return;
                }
            }
            FrontendVlEncodedChat vl_enc;
            try {
                parse_tools = !tool_choice_none &&
                              (top_tools != nullptr || codec.messages_have_tool_history(body["messages"]));
                vl_enc = codec.format_chat_vl(body["messages"], top_tools, top_rf, tok,
                                              enable_thinking, reasoning_effort,
                                              tool_choice_mode, forced_tool_name, parallel_tools);
            } catch (const nlohmann::json::exception& e) {
                send_err(res, 400, std::string("malformed chat message/tool JSON: ") + e.what());
                return;
            }
            if (!vl_enc.error.empty()) {
                send_err(res, 400, vl_enc.error);
                return;
            }
            if (vl_enc.media_items.empty()) {
                prompt_text = vl_enc.text_parts.empty() ? std::string{} : std::move(vl_enc.text_parts[0]);
                prompt_ids = tok.encode(prompt_text, true);
            } else {
                if (!vision_client || !vision_client->enabled()) {
                    send_err(res, 400, "Multimodal image_url/video_url requires starting g2m_server with --vision-endpoint");
                    return;
                }
                // Batch all standalone image_url/image blocks in one concurrent sidecar call (dual-8375C parallel pool!)
                std::vector<size_t> img_media_idxs;
                std::vector<VisionImageReqSpec> img_specs;
                for (size_t mi = 0; mi < vl_enc.media_items.size(); ++mi) {
                    if (vl_enc.media_items[mi].kind == FrontendVlMediaItem::Kind::Image) {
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
                    if (vl_enc.media_items[mi].kind != FrontendVlMediaItem::Kind::Video) continue;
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
                    if (int(req_vl_rpc_spans.size()) >= kFrontendMaxRpcVlSpans) return false;
                    const int32_t sp_pos = int32_t(prompt_ids.size());
                    prompt_ids.insert(prompt_ids.end(), size_t(sp.n_tokens), codec.image_token_id());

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
                        if (vl_enc.media_items[pi].kind == FrontendVlMediaItem::Kind::Image) {
                            const int idx = img_slot_of[pi];
                            if (idx < 0 || !append_span(img_spans[size_t(idx)])) {
                                send_err(res, 400, "Too many visual spans in one request (max " + std::to_string(kFrontendMaxRpcVlSpans) + ")");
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
                                    send_err(res, 400, "Too many visual spans in one request (max " + std::to_string(kFrontendMaxRpcVlSpans) + ")");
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
        const int cap_pf = std::min<int>(int(kFrontendMaxRpcTokens), gen_seq_cap - 16);
        if (int(prompt_ids.size()) > cap_pf) {
            send_err(res, 400,
                     "prompt length (" + std::to_string(prompt_ids.size()) +
                         ") exceeds server limit (" + std::to_string(cap_pf) + ")");
            return;
        }
        if (req_prompt_logprobs >= 0) {
            if (!backend.supports_prompt_logprobs()) {
                send_err(res, 400, "prompt_logprobs is not supported by this backend");
                return;
            }
            if (backend.is_prompt_logprobs_over_cap(prompt_ids.size())) {
                send_err(res, 400, "prompt length exceeds prompt_logprobs cap");
                return;
            }
        }
        const int max_tokens =
            std::min<int>(req_max_tokens, std::max<int>(1, gen_seq_cap - int(prompt_ids.size()) - seq_guard_cfg));

        const int64_t created = std::time(nullptr);

        auto st = backend.create_request();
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

        st->rng_state = has_seed
                            ? (user_seed ^ 0x9e3779b97f4a7c15ull)
                            : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
        std::string sub_err;
        int sub_status = 200;
        if (!backend.submit_request(st, sub_err, sub_status)) {
            if (sub_status == 429) req_rejected_429.fetch_add(1, std::memory_order_relaxed);
            send_err(res, sub_status, sub_err,
                     sub_status == 429 ? "rate_limit_error" : "server_shutting_down");
            return;
        }
        const uint64_t rid = st->id;
        const std::string cid = (is_chat ? "chatcmpl-g2m-" : "cmpl-g2m-") + std::to_string(rid);

        auto make_usage_json = [](int prompt_toks, int comp_toks, int cached_toks, int reasoning_toks,
                                  uint8_t cache_src, bool stage_used, uint64_t ttft_us, uint64_t queue_wait_us,
                                  uint64_t restore_us, uint64_t stage_upload_us,
                                  uint64_t tail_prefill_us, uint64_t post_restore_gap_us) -> ojson {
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
                    {"ttft_ms", std::round(double(ttft_us) / 100.0) / 10.0},
                    {"queue_wait_ms", std::round(double(queue_wait_us) / 100.0) / 10.0},
                    {"restore_ms", std::round(double(restore_us) / 100.0) / 10.0},
                    {"stage_upload_ms", std::round(double(stage_upload_us) / 100.0) / 10.0},
                    {"tail_prefill_ms", std::round(double(tail_prefill_us) / 100.0) / 10.0},
                    {"post_restore_gap_ms", std::round(double(post_restore_gap_us) / 100.0) / 10.0},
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
                    if (!st->ignore_eos && tok.eos_id() >= 0 && t == tok.eos_id()) {
                        continue;
                    }
                    const std::string piece =
                        detok.push(t, is_chat && codec.keep_special_token(t, st->parse_tools, st->enable_thinking));
                    full_text += piece;
                    gen_tok_ids.push_back(t);
                    gen_tok_lps.push_back(lp);
                    ++gen_count;
                    if (in_think_count) {
                        if ((think_end_id >= 0 && t == think_end_id) || (!think_end_marker.empty() && piece.find(think_end_marker) != std::string::npos)) {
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
                    if (st->parse_tools && codec.has_calls_close_marker(full_text)) {
                        const auto chk = codec.parse_completion(full_text, st->enable_thinking, true, rid, max_tc);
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
                record_request_done(backend, rid, /*is_stream=*/false, st->prompt_ids.size(),
                                    st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                    gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                    finish_reason, /*aborted=*/true,
                                    st->cache_source.load(std::memory_order_relaxed),
                                    st->prefill_stage_used.load(std::memory_order_relaxed),
                                    st->queue_wait_us.load(std::memory_order_relaxed),
                                    st->restore_us.load(std::memory_order_relaxed),
                                    st->stage_upload_us.load(std::memory_order_relaxed),
                                    st->tail_prefill_us.load(std::memory_order_relaxed),
                                    st->post_restore_gap_us.load(std::memory_order_relaxed),
                                    st->sp);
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
                const auto parsed = codec.parse_completion(full_text, st->enable_thinking, st->parse_tools, rid, max_tc);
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
                record_request_done(backend, rid, /*is_stream=*/false, st->prompt_ids.size(),
                                    st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                    gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                    finish_reason, /*aborted=*/false,
                                    st->cache_source.load(std::memory_order_relaxed),
                                    st->prefill_stage_used.load(std::memory_order_relaxed),
                                    st->queue_wait_us.load(std::memory_order_relaxed),
                                    st->restore_us.load(std::memory_order_relaxed),
                                    st->stage_upload_us.load(std::memory_order_relaxed),
                                    st->tail_prefill_us.load(std::memory_order_relaxed),
                                    st->post_restore_gap_us.load(std::memory_order_relaxed),
                                    st->sp);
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
                                           st->ttft_us.load(std::memory_order_relaxed),
                                           st->queue_wait_us.load(std::memory_order_relaxed),
                                           st->restore_us.load(std::memory_order_relaxed),
                                           st->stage_upload_us.load(std::memory_order_relaxed),
                                           st->tail_prefill_us.load(std::memory_order_relaxed),
                                           st->post_restore_gap_us.load(std::memory_order_relaxed));
            res.set_content(
                out.dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace),
                "application/json");
            return;
        }

        // Streaming SSE response (ASCII-safe JSON prevents U+2028/U+2029 line splitting!)
        // IMPORTANT: Explicit capture list ONLY (never `[&]`!) because this provider runs after handle_gen() returns.
        res.set_chunked_content_provider(
            "text/event-stream",
            [&backend, st, model_name, cid, created, is_chat, rid, make_usage_json](size_t, httplib::DataSink& sink) {
                const auto& tok = backend.tokenizer();
                const auto& codec = backend.chat_codec();
                const int keepalive_sec = backend.config().keepalive_sec;
                const int32_t think_end_id = codec.think_end_token_id();
                const std::string_view think_end_marker = codec.think_end_marker();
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
                auto stream_parser_ptr = codec.make_stream_parser(
                    is_chat && st->enable_thinking,
                    is_chat && st->parse_tools,
                    rid,
                    {
                        [&](const std::string& d) { return emit_delta(d, /*is_reasoning=*/true, nullptr); },
                        [&](const std::string& d) { return emit_delta(d, /*is_reasoning=*/false, nullptr); },
                        [&](size_t idx, const std::string& id, const std::string& name) {
                            return emit_tool_call_start(idx, id, name);
                        },
                        [&](size_t idx, const std::string& args_delta) {
                            return emit_tool_call_args(idx, args_delta);
                        },
                    },
                    max_tc);
                auto& stream_parser = *stream_parser_ptr;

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
                        const size_t emit_n = tool_format::utf8_safe_prefix_len(pending, pending.size() - hold);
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
                        if (!st->ignore_eos && tok.eos_id() >= 0 && t == tok.eos_id()) {
                            continue;
                        }
                        const std::string piece =
                            detok.push(t, is_chat && codec.keep_special_token(t, st->parse_tools, st->enable_thinking));
                        ++gen_count;
                        if (in_think_count) {
                            if ((think_end_id >= 0 && t == think_end_id) || (!think_end_marker.empty() && piece.find(think_end_marker) != std::string::npos)) {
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
                                                           st->ttft_us.load(std::memory_order_relaxed),
                                                           st->queue_wait_us.load(std::memory_order_relaxed),
                                                           st->restore_us.load(std::memory_order_relaxed),
                                                           st->stage_upload_us.load(std::memory_order_relaxed),
                                                           st->tail_prefill_us.load(std::memory_order_relaxed),
                                                           st->post_restore_gap_us.load(std::memory_order_relaxed));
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
                    record_request_done(backend, rid, /*is_stream=*/true, st->prompt_ids.size(),
                                        st->cached_prompt_tokens.load(std::memory_order_relaxed),
                                        gen_count, reasoning_toks, has_ft, ttft_s, dec_tok_s, wall_s,
                                        finish_reason, /*aborted=*/!alive,
                                        st->cache_source.load(std::memory_order_relaxed),
                                        st->prefill_stage_used.load(std::memory_order_relaxed),
                                        st->queue_wait_us.load(std::memory_order_relaxed),
                                        st->restore_us.load(std::memory_order_relaxed),
                                        st->stage_upload_us.load(std::memory_order_relaxed),
                                        st->tail_prefill_us.load(std::memory_order_relaxed),
                                        st->post_restore_gap_us.load(std::memory_order_relaxed),
                                        st->sp);
                }
                sink.done();
                return true;
            });
}

}  // namespace

void register_frontend_routes(httplib::Server& svr, ServingBackend& backend) {
    const auto& cfg = backend.config();
    svr.set_tcp_nodelay(true);
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(60, 0);
    svr.set_payload_max_length(size_t(std::max(1, cfg.max_decompress_mb)) * 1024ull * 1024ull);
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, X-Requested-With"},
    });
    svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });
    svr.set_pre_routing_handler([&backend](const httplib::Request& req, httplib::Response& res) {
        if (req.method == "OPTIONS" || req.path == "/health" || req.path == "/metrics") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (backend.is_draining()) {
            res.status = 503;
            ojson err = {{"error", {{"message", "Server is shutting down"}, {"type", "server_shutting_down"}}}};
            res.set_content(err.dump(), "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        const auto& api_key = backend.config().api_key;
        if (!api_key.empty()) {
            const std::string expected = "Bearer " + api_key;
            if (!req.has_header("Authorization") || req.get_header_value("Authorization") != expected) {
                res.status = 401;
                ojson err = {{"error", {{"message", "Invalid or missing Authorization Bearer token"}, {"type", "authentication_error"}}}};
                res.set_content(err.dump(), "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.Get("/health", [&backend](const httplib::Request&, httplib::Response& res) {
        ojson j;
        backend.populate_health(j);
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/g2m/flight-recorder", [&backend](const httplib::Request& req, httplib::Response& res) {
        uint64_t since = 0;
        if (req.has_param("since")) since = std::strtoull(req.get_param_value("since").c_str(), nullptr, 10);
        auto* fr = backend.flight_recorder();
        res.set_content(fr ? fr->to_json(since) : R"({"enabled":false,"frames":[]})", "application/json");
    });
    svr.Get("/metrics", [&backend](const httplib::Request&, httplib::Response& res) {
        std::string m;
        backend.append_prometheus_metrics(m);
        res.set_content(m, "text/plain; version=0.0.4; charset=utf-8");
    });
    svr.Get("/v1/models", [&backend](const httplib::Request&, httplib::Response& res) {
        const int64_t created_unix = int64_t(std::time(nullptr));
        res.set_content(build_models_response(backend.models_metadata(), created_unix).dump(),
                        "application/json");
    });
    svr.Post("/tokenize", [&backend](const httplib::Request& req, httplib::Response& res) {
        handle_tokenize(backend, req, res);
    });
    svr.Post("/v1/chat/completions", [&backend](const httplib::Request& req, httplib::Response& res) {
        handle_gen(backend, req, res, /*is_chat=*/true);
    });
    svr.Post("/v1/completions", [&backend](const httplib::Request& req, httplib::Response& res) {
        handle_gen(backend, req, res, /*is_chat=*/false);
    });
}

}  // namespace g2m
