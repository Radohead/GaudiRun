#pragma once

// Official DeepSeek-V4.1-Flash Chat & DSML Tool-Call Codec
// Matches /mnt/dsv41/DeepSeek-V4.1-Flash/encoding/encoding.py byte-for-byte:
//   - DSML tags: <｜DSML｜ calls>, <｜DSML｜ invoke name="...">, <｜DSML｜ parameter name="..." string="true|false">
//   - Top-level `tools` & `response_format` system prompt rendering
//   - `developer` role normalization -> `system`
//   - `merge_tool_messages` + `sort_tool_results_by_call_order` (<tool_result>...</tool_result>)
//   - `effective_drop_thinking = false` when tools are present
//   - Non-streaming & incremental streaming SSE DSML -> OpenAI `tool_calls` parser

#include "g2m/tool_call_format.hpp"
#include "g2m/vision_spec_clamp.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2m::dsv41_codec {

using ojson = nlohmann::ordered_json;

// Exact DeepSeek-V4.1-Flash special tokens and DSML tags (UTF-8)
inline constexpr std::string_view kBosToken = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view kEosToken = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view kSysToken = "<｜System｜>";
inline constexpr std::string_view kUserToken = "<｜User｜>";
inline constexpr std::string_view kAsstToken = "<｜Assistant｜>";
inline constexpr std::string_view kLatestReminderToken = "<｜latest_reminder｜>";
inline constexpr std::string_view kImagePlaceholder = "<｜deepseek_image｜>";
inline constexpr std::string_view kThinkStart = "<think>";
inline constexpr std::string_view kThinkEnd = "</think>";
using g2m::tool_format::kDsmlToken;
using g2m::tool_format::kCallsOpen;
using g2m::tool_format::kCallsClose;
using g2m::tool_format::kInvokePrefix;
using g2m::tool_format::kInvokeClose;
using g2m::tool_format::kParamPrefix;
using g2m::tool_format::kParamClose;

// Serialize JSON identically to Python `json.dumps(val, ensure_ascii=False)` (", " and ": " separators).
inline void append_python_json(std::string& out, const ojson& v) {
    if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out.append(", ");
            first = false;
            out.append(ojson(it.key()).dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace));
            out.append(": ");
            append_python_json(out, it.value());
        }
        out.push_back('}');
    } else if (v.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out.append(", ");
            append_python_json(out, v[i]);
        }
        out.push_back(']');
    } else {
        out.append(v.dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace));
    }
}

inline std::string to_python_json(const ojson& v) {
    std::string out;
    out.reserve(128);
    append_python_json(out, v);
    return out;
}

using g2m::tool_format::split_tool_name;
using g2m::tool_format::tool_name_for_encoding;
using g2m::tool_format::tools_from_openai_format;

inline std::string render_tools(const ojson& functions) {
    std::string schemas;
    for (size_t i = 0; i < functions.size(); ++i) {
        if (i > 0) schemas.push_back('\n');
        schemas += to_python_json(functions[i]);
    }
    std::string out;
    out.reserve(schemas.size() + 1024);
    out += "## Tools\n\n";
    out += "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n";
    out += "<｜DSML｜ calls>\n";
    out += "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n";
    out += "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n";
    out += "...\n";
    out += "</｜DSML｜ invoke>\n";
    out += "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n";
    out += "...\n";
    out += "</｜DSML｜ invoke>\n";
    out += "</｜DSML｜ calls>\n\n";
    out += "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n";
    out += "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n";
    out += "Otherwise, output directly after </think> with tool calls or final response.\n\n";
    out += "### Available Tool Schemas\n\n";
    out += schemas;
    out += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return out;
}

inline std::string encode_arguments_to_dsml(const ojson& raw_arguments) {
    ojson args = raw_arguments;
    if (!args.is_object()) {
        for (int pass = 0; pass < 2 && args.is_string(); ++pass) {
            try {
                args = ojson::parse(args.get<std::string>());
            } catch (...) {
                break;
            }
        }
        if (!args.is_object()) {
            ojson wrapped = ojson::object();
            wrapped["arguments"] = raw_arguments;
            args = std::move(wrapped);
        }
    }
    std::string out;
    bool first = true;
    for (auto it = args.begin(); it != args.end(); ++it) {
        if (!first) out.push_back('\n');
        first = false;
        const bool is_str = it.value().is_string();
        out += "<｜DSML｜ parameter name=\"";
        out += it.key();
        out += "\" string=\"";
        out += is_str ? "true" : "false";
        out += "\">";
        out += is_str ? it.value().get<std::string>() : to_python_json(it.value());
        out += "</｜DSML｜ parameter>";
    }
    return out;
}

inline std::string json_str_or(const ojson& obj, const char* key, const char* def = "") {
    if (obj.is_object() && obj.contains(key) && obj[key].is_string()) {
        return obj[key].get<std::string>();
    }
    return std::string(def);
}

inline bool json_bool_or(const ojson& obj, const char* key, bool def = false) {
    if (obj.is_object() && obj.contains(key) && obj[key].is_boolean()) {
        return obj[key].get<bool>();
    }
    return def;
}

inline std::string extract_text_from_content(const ojson& content) {
    if (content.is_null()) return {};
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        bool first = true;
        for (const auto& b : content) {
            if (!b.is_object()) continue;
            const std::string t = json_str_or(b, "type");
            if (t == "text" && b.contains("text") && b["text"].is_string()) {
                if (!first) out += "\n\n";
                first = false;
                out += b["text"].get<std::string>();
            }
        }
        return out;
    }
    return {};
}

inline bool messages_have_tool_history(const ojson& messages) {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string r = json_str_or(m, "role");
        if (r == "tool") return true;
        if (r == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty())
            return true;
        if (m.contains("tools") && m["tools"].is_array() && !m["tools"].empty()) return true;
    }
    return false;
}

struct ChatEncodeOptions {
    bool enable_thinking = false;
    int reasoning_effort = 75;
    bool drop_thinking = true;
    bool add_bos = true;
    bool has_ds_user = true;
    bool has_ds_sys = true;
    bool has_think = true;
    std::string tool_choice_mode = "auto";  // "auto", "none", "required", "function"
    std::string forced_tool_name;
    bool parallel_tool_calls = true;
};

struct VlMediaItem {
    enum class Kind : uint8_t { Image = 0, Video = 1 };
    Kind kind = Kind::Image;
    std::string url;
    int max_n_token = 1024;
    int max_frames = 20;
    int target_total_tokens = 0;  // 0 -> auto (4K-16K sweet spot)
};

struct VlMsgAnchor {
    size_t part_idx = 0u;
    size_t byte_off = 0u;
};

struct VlEncodedChat {
    // text_parts.size() == media_items.size() + 1;
    // media_items[i] is placed strictly between text_parts[i] and text_parts[i+1].
    std::vector<std::string> text_parts;
    std::vector<VlMediaItem> media_items;
    std::vector<VlMsgAnchor> msg_start_anchors;
    std::vector<VlMsgAnchor> msg_end_anchors;
    std::string error;  // non-empty on invalid media block or forbidden literal placeholder injection
};

inline bool parse_vl_media_block(const ojson& b, VlMediaItem& item, std::string& err) {
    const std::string bt = json_str_or(b, "type");
    auto str_or = [](const ojson& obj, const char* key, const char* def_val) -> std::string {
        if (obj.contains(key) && obj[key].is_string()) {
            const std::string v = obj[key].get<std::string>();
            if (!v.empty()) return v;
        }
        return std::string(def_val);
    };
    auto trim_ascii = [](const std::string& s) -> std::string {
        size_t lo = 0, hi = s.size();
        while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
        while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
        return s.substr(lo, hi - lo);
    };
    auto starts_with_icase = [](const std::string& s, std::string_view pfx) -> bool {
        if (s.size() < pfx.size()) return false;
        for (size_t i = 0; i < pfx.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(s[i])) !=
                std::tolower(static_cast<unsigned char>(pfx[i]))) return false;
        }
        return true;
    };
    auto clamp_json_max_tok = [](const ojson& v) -> int {
        return v.is_number_unsigned()
                   ? g2m::clamp_vision_max_tokens_u64(v.get<uint64_t>())
                   : g2m::clamp_vision_max_tokens(v.get<int64_t>());
    };
    if (bt == "image_url") {
        item.kind = VlMediaItem::Kind::Image;
        if (!b.contains("image_url") || b["image_url"].is_null()) {
            err = "image_url block missing 'image_url' field";
            return false;
        }
        const auto& iu = b["image_url"];
        if (iu.is_string()) {
            item.url = iu.get<std::string>();
        } else if (iu.is_object()) {
            item.url = str_or(iu, "url", "");
            if (iu.contains("detail") && iu["detail"].is_string()) {
                const std::string det = iu["detail"].get<std::string>();
                if (det == "low") item.max_n_token = 256;
                else if (det == "high") item.max_n_token = 1024;
            }
            if (iu.contains("max_n_token") && iu["max_n_token"].is_number_integer()) {
                item.max_n_token = clamp_json_max_tok(iu["max_n_token"]);
            }
        } else {
            err = "image_url must be a string or object";
            return false;
        }
        if (b.contains("max_n_token") && b["max_n_token"].is_number_integer()) {
            item.max_n_token = clamp_json_max_tok(b["max_n_token"]);
        }
        if (item.url.empty()) {
            err = "image_url block contains empty URL";
            return false;
        }
        return true;
    }
    if (bt == "image") {
        item.kind = VlMediaItem::Kind::Image;
        if (b.contains("source") && b["source"].is_object()) {
            const auto& src = b["source"];
            const std::string st = str_or(src, "type", "");
            if (st == "base64" && src.contains("data") && src["data"].is_string()) {
                const std::string sdata = trim_ascii(src["data"].get<std::string>());
                if (!sdata.empty()) {
                    const std::string mime = str_or(src, "media_type", "image/png");
                    item.url = "data:" + mime + ";base64," + sdata;
                }
            } else if (src.contains("url") && src["url"].is_string()) {
                item.url = src["url"].get<std::string>();
            }
        } else if (b.contains("url") && b["url"].is_string()) {
            item.url = b["url"].get<std::string>();
        } else if (b.contains("data") && b["data"].is_string()) {
            const std::string data = trim_ascii(b["data"].get<std::string>());
            if (!data.empty()) {
                if (starts_with_icase(data, "data:") || starts_with_icase(data, "http://") ||
                    starts_with_icase(data, "https://")) {
                    item.url = data;
                } else {
                    const std::string mime = str_or(b, "media_type", "image/png");
                    item.url = "data:" + mime + ";base64," + data;
                }
            }
        }
        if (b.contains("max_n_token") && b["max_n_token"].is_number_integer()) {
            item.max_n_token = clamp_json_max_tok(b["max_n_token"]);
        }
        if (item.url.empty()) {
            err = "image block does not contain a valid source/url";
            return false;
        }
        return true;
    }
    if (bt == "video_url") {
        item.kind = VlMediaItem::Kind::Video;
        if (!b.contains("video_url") || b["video_url"].is_null()) {
            err = "video_url block missing 'video_url' field";
            return false;
        }
        const auto& vu = b["video_url"];
        if (vu.is_string()) {
            item.url = vu.get<std::string>();
        } else if (vu.is_object()) {
            item.url = str_or(vu, "url", "");
            if (vu.contains("max_frames") && vu["max_frames"].is_number_integer()) {
                item.max_frames = std::clamp(vu["max_frames"].get<int>(), 1, 32);
            }
            if (vu.contains("target_total_tokens") && vu["target_total_tokens"].is_number_integer()) {
                item.target_total_tokens = std::clamp(vu["target_total_tokens"].get<int>(), 4096, 16384);
            }
        } else {
            err = "video_url must be a string or object";
            return false;
        }
        if (b.contains("max_frames") && b["max_frames"].is_number_integer()) {
            item.max_frames = std::clamp(b["max_frames"].get<int>(), 1, 32);
        }
        if (b.contains("target_total_tokens") && b["target_total_tokens"].is_number_integer()) {
            item.target_total_tokens = std::clamp(b["target_total_tokens"].get<int>(), 4096, 16384);
        }
        if (item.url.empty()) {
            err = "video_url block contains empty URL";
            return false;
        }
        return true;
    }
    return false;
}

inline std::string encode_dsv41_chat_impl(const ojson& messages_in,
                                          const ojson* top_level_tools,
                                          const ojson* top_level_response_format,
                                          const ChatEncodeOptions& opt,
                                          VlEncodedChat* vl_out) {
    auto check_no_img_tok = [&](const std::string& s, const char* where) -> bool {
        if (!vl_out) return true;
        if (s.find(kImagePlaceholder) != std::string::npos) {
            vl_out->error = std::string(where) + " contains forbidden image placeholder '" +
                            std::string(kImagePlaceholder) + "'. Provide images via image_url content blocks.";
            return false;
        }
        return true;
    };
    std::string out;
    auto emit_media = [&](VlMediaItem item) {
        vl_out->text_parts.push_back(std::move(out));
        out.clear();
        vl_out->media_items.push_back(std::move(item));
    };
    // 1. Copy & normalize messages (developer -> system, inject top-level tools / response_format)
    // Track original input message index for exact P1-14 canonical prefix block anchoring.
    std::vector<ojson> norm;
    std::vector<int> norm_orig_idx;
    size_t n_orig_msgs = 0u;
    if (messages_in.is_array()) {
        norm.reserve(messages_in.size() + 1);
        norm_orig_idx.reserve(messages_in.size() + 1);
        for (const auto& raw_m : messages_in) {
            if (!raw_m.is_object()) continue;
            ojson m = raw_m;
            if (json_str_or(m, "role") == "developer") m["role"] = "system";
            norm.push_back(std::move(m));
            norm_orig_idx.push_back(int(n_orig_msgs++));
        }
    }

    const bool has_top_tools = (top_level_tools && top_level_tools->is_array() && !top_level_tools->empty());
    const bool has_top_rf = (top_level_response_format && top_level_response_format->is_object() &&
                             !top_level_response_format->empty() &&
                             json_str_or(*top_level_response_format, "type") != "text");
    if (has_top_tools || has_top_rf) {
        if (norm.empty() || json_str_or(norm[0], "role") != "system") {
            ojson sys_msg = ojson::object();
            sys_msg["role"] = "system";
            sys_msg["content"] = "";
            norm.insert(norm.begin(), std::move(sys_msg));
            norm_orig_idx.insert(norm_orig_idx.begin(), -1);  // synthetic preamble (holds tools/rf)
        }
        if (has_top_tools && (!norm[0].contains("tools") || norm[0]["tools"].is_null())) {
            norm[0]["tools"] = *top_level_tools;
        }
        if (has_top_rf && (!norm[0].contains("response_format") || norm[0]["response_format"].is_null())) {
            norm[0]["response_format"] = *top_level_response_format;
        }
    }

    // 2. merge_tool_messages (encoding.py:184-226)
    std::vector<ojson> merged;
    std::vector<int> merged_orig_idx;
    std::vector<std::vector<int>> merged_block_orig_idx;
    merged.reserve(norm.size());
    merged_orig_idx.reserve(norm.size());
    merged_block_orig_idx.reserve(norm.size());
    for (size_t ni = 0; ni < norm.size(); ++ni) {
        auto& msg = norm[ni];
        const int oi = norm_orig_idx[ni];
        const std::string role = json_str_or(msg, "role", "user");
        if (role == "tool") {
            ojson tool_block = ojson::object();
            tool_block["type"] = "tool_result";
            tool_block["tool_use_id"] = json_str_or(msg, "tool_call_id");
            if (msg.contains("content") && !msg["content"].is_null()) {
                tool_block["content"] = msg["content"];
            } else {
                tool_block["content"] = "";
            }
            if (!merged.empty() && json_str_or(merged.back(), "role") == "user" &&
                merged.back().contains("content_blocks") && merged.back()["content_blocks"].is_array()) {
                merged.back()["content_blocks"].push_back(std::move(tool_block));
                merged_block_orig_idx.back().push_back(oi);
            } else {
                ojson u = ojson::object();
                u["role"] = "user";
                u["content_blocks"] = ojson::array({std::move(tool_block)});
                merged.push_back(std::move(u));
                merged_orig_idx.push_back(oi);
                merged_block_orig_idx.push_back({oi});
            }
        } else if (role == "user") {
            ojson blocks = ojson::array();
            if (msg.contains("content_blocks") && msg["content_blocks"].is_array()) {
                blocks = msg["content_blocks"];
            } else if (msg.contains("content") && msg["content"].is_array()) {
                blocks = msg["content"];
            } else {
                ojson tb = ojson::object();
                tb["type"] = "text";
                tb["text"] = (msg.contains("content") && msg["content"].is_string())
                                 ? msg["content"].get<std::string>()
                                 : std::string{};
                blocks.push_back(std::move(tb));
            }
            if (!merged.empty() && json_str_or(merged.back(), "role") == "user" &&
                merged.back().contains("content_blocks") && merged.back()["content_blocks"].is_array() &&
                (!merged.back().contains("task") || merged.back()["task"].is_null())) {
                for (auto& b : blocks) {
                    merged.back()["content_blocks"].push_back(std::move(b));
                    merged_block_orig_idx.back().push_back(oi);
                }
            } else {
                const size_t nb = blocks.size();
                msg["content_blocks"] = std::move(blocks);
                merged.push_back(std::move(msg));
                merged_orig_idx.push_back(oi);
                merged_block_orig_idx.emplace_back(nb, oi);
            }
        } else {
            merged.push_back(std::move(msg));
            merged_orig_idx.push_back(oi);
            merged_block_orig_idx.emplace_back();
        }
    }

    // 3. sort_tool_results_by_call_order (encoding.py:229-262)
    {
        std::unordered_map<std::string, int> last_tc_order;
        for (size_t mi = 0; mi < merged.size(); ++mi) {
            auto& msg = merged[mi];
            const std::string role = json_str_or(msg, "role");
            if (role == "assistant" && msg.contains("tool_calls") && msg["tool_calls"].is_array() &&
                !msg["tool_calls"].empty()) {
                last_tc_order.clear();
                int idx = 0;
                for (const auto& tc : msg["tool_calls"]) {
                    std::string id;
                    if (tc.is_object()) {
                        if (tc.contains("id") && tc["id"].is_string()) id = tc["id"].get<std::string>();
                        else if (tc.contains("function") && tc["function"].is_object() &&
                                 tc["function"].contains("id") && tc["function"]["id"].is_string()) {
                            id = tc["function"]["id"].get<std::string>();
                        }
                    }
                    if (!id.empty()) last_tc_order[id] = idx;
                    ++idx;
                }
            } else if (role == "user" && msg.contains("content_blocks") && msg["content_blocks"].is_array() &&
                       !last_tc_order.empty()) {
                auto& cbs = msg["content_blocks"];
                auto& bo = merged_block_orig_idx[mi];
                std::vector<std::pair<ojson, int>> tool_blocks;
                for (size_t bi = 0; bi < cbs.size(); ++bi) {
                    const auto& b = cbs[bi];
                    if (b.is_object() && json_str_or(b, "type") == "tool_result") {
                        tool_blocks.emplace_back(b, bi < bo.size() ? bo[bi] : -1);
                    }
                }
                if (tool_blocks.size() > 1) {
                    std::stable_sort(tool_blocks.begin(), tool_blocks.end(), [&](const auto& a, const auto& b) {
                        const auto ita = last_tc_order.find(json_str_or(a.first, "tool_use_id"));
                        const auto itb = last_tc_order.find(json_str_or(b.first, "tool_use_id"));
                        const int oa = (ita != last_tc_order.end()) ? ita->second : 0;
                        const int ob = (itb != last_tc_order.end()) ? itb->second : 0;
                        return oa < ob;
                    });
                    size_t ti = 0;
                    for (size_t bi = 0; bi < cbs.size(); ++bi) {
                        auto& b = cbs[bi];
                        if (b.is_object() && json_str_or(b, "type") == "tool_result") {
                            b = std::move(tool_blocks[ti].first);
                            if (bi < bo.size()) bo[bi] = tool_blocks[ti].second;
                            ++ti;
                        }
                    }
                }
            }
        }
    }

    // 4. Resolve effective_drop_thinking (encoding.py:781-784): if any message has tools defined, don't drop thinking!
    bool effective_drop_thinking = opt.drop_thinking;
    for (const auto& m : merged) {
        if (m.contains("tools") && m["tools"].is_array() && !m["tools"].empty()) {
            effective_drop_thinking = false;
            break;
        }
    }

    // 5. Find last_user_idx (mid-conversation system messages also count as user turns)
    const size_t n = merged.size();
    int last_user_idx = -1;
    for (int i = int(n) - 1; i >= 0; --i) {
        const std::string r = json_str_or(merged[size_t(i)], "role", "user");
        if (r == "user" || (r == "system" && i > 0)) {
            last_user_idx = i;
            break;
        }
    }

    const std::string bos = (opt.add_bos && opt.has_ds_user) ? std::string(kBosToken) : std::string{};
    const std::string s_tag = opt.has_ds_sys ? std::string(kSysToken) : std::string{};
    const std::string u_tag = opt.has_ds_user ? std::string(kUserToken) : "\nUser: ";
    const std::string a_tag = opt.has_ds_user ? std::string(kAsstToken) : "\nAssistant: ";
    const std::string eos = opt.has_ds_user ? std::string(kEosToken) : "\n";

    out = bos;
    out.reserve(4096);

    std::vector<VlMsgAnchor> msg_starts(n_orig_msgs);
    std::vector<VlMsgAnchor> msg_ends(n_orig_msgs);
    std::vector<uint8_t> has_start(n_orig_msgs, 0u);
    std::vector<uint8_t> has_end(n_orig_msgs, 0u);
    auto cur_anchor = [&]() -> VlMsgAnchor {
        return VlMsgAnchor{vl_out ? vl_out->text_parts.size() : 0u, out.size()};
    };
    auto mark_start = [&](int oi) {
        if (!vl_out || oi < 0 || size_t(oi) >= n_orig_msgs) return;
        if (!has_start[size_t(oi)]) {
            msg_starts[size_t(oi)] = cur_anchor();
            has_start[size_t(oi)] = 1u;
        }
    };
    auto mark_end = [&](int oi) {
        if (!vl_out || oi < 0 || size_t(oi) >= n_orig_msgs) return;
        msg_ends[size_t(oi)] = cur_anchor();
        has_end[size_t(oi)] = 1u;
    };

    for (size_t i = 0; i < n; ++i) {
        const auto& m = merged[i];
        const int oi = merged_orig_idx[i];
        const std::string role = json_str_or(m, "role", "user");

        std::string effort_prefix;
        if (i == 0 && opt.enable_thinking && opt.has_ds_sys) {
            const int budget = std::clamp(opt.reasoning_effort, 1, 100);
            effort_prefix = "Reasoning Effort: " + std::to_string(budget) +
                            " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        }
        if (i == 0 && (!effort_prefix.empty() || role == "system")) {
            out += s_tag;
        }
        out += effort_prefix;

        if (role == "system") {
            if (i > 0) out += s_tag;
            mark_start(oi);
            if (m.contains("content")) {
                const std::string stxt = extract_text_from_content(m["content"]);
                if (!check_no_img_tok(stxt, "system content")) return {};
                out += stxt;
            }
            if (m.contains("tools") && m["tools"].is_array() && !m["tools"].empty()) {
                const ojson fns = tools_from_openai_format(m["tools"]);
                if (!fns.empty()) {
                    out += "\n\n";
                    out += render_tools(fns);
                }
            }
            if (m.contains("response_format") && m["response_format"].is_object() && !m["response_format"].empty()) {
                out += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
                out += to_python_json(m["response_format"]);
            }
            if (!opt.has_ds_sys) out += "\n\n";
            mark_end(oi);
        } else if (role == "user") {
            out += u_tag;
            if (m.contains("content_blocks") && m["content_blocks"].is_array() && !m["content_blocks"].empty()) {
                const auto& cbs = m["content_blocks"];
                const auto& bo = merged_block_orig_idx[i];
                bool first = true;
                for (size_t bi = 0; bi < cbs.size(); ++bi) {
                    const auto& b = cbs[bi];
                    if (!b.is_object()) continue;
                    const int boi = (bi < bo.size()) ? bo[bi] : oi;
                    if (!first) out += "\n\n";
                    first = false;
                    mark_start(boi);
                    const std::string bt = json_str_or(b, "type");
                    if (bt == "text") {
                        const std::string t = json_str_or(b, "text");
                        if (!check_no_img_tok(t, "user text block")) return {};
                        out += t;
                    } else if (vl_out && (bt == "image_url" || bt == "image" || bt == "video_url")) {
                        VlMediaItem mi;
                        if (!parse_vl_media_block(b, mi, vl_out->error)) return {};
                        emit_media(std::move(mi));
                    } else if (bt == "tool_result") {
                        out += "<tool_result>";
                        if (b.contains("content")) {
                            if (b["content"].is_string()) {
                                const std::string tc_text = b["content"].get<std::string>();
                                if (!check_no_img_tok(tc_text, "tool_result content")) return {};
                                out += tc_text;
                            } else if (b["content"].is_array()) {
                                bool tf = true;
                                for (const auto& sub : b["content"]) {
                                    if (!sub.is_object()) continue;
                                    if (!tf) out += "\n\n";
                                    tf = false;
                                    const std::string sbt = json_str_or(sub, "type");
                                    if (sbt == "text") {
                                        const std::string st = json_str_or(sub, "text");
                                        if (!check_no_img_tok(st, "tool_result text block")) return {};
                                        out += st;
                                    } else if (vl_out && (sbt == "image_url" || sbt == "image" || sbt == "video_url")) {
                                        VlMediaItem mi;
                                        if (!parse_vl_media_block(sub, mi, vl_out->error)) return {};
                                        emit_media(std::move(mi));
                                    } else {
                                        out += "[Unsupported " + json_str_or(sub, "type", "block") + "]";
                                    }
                                }
                            }
                        }
                        out += "</tool_result>";
                    } else {
                        out += "[Unsupported " + bt + "]";
                    }
                    mark_end(boi);
                }
            } else if (m.contains("content")) {
                mark_start(oi);
                const std::string utxt = extract_text_from_content(m["content"]);
                if (!check_no_img_tok(utxt, "user content")) return {};
                out += utxt;
                mark_end(oi);
            } else {
                mark_start(oi);
                mark_end(oi);
            }
        } else if (role == "latest_reminder") {
            out += std::string(kLatestReminderToken);
            mark_start(oi);
            if (m.contains("content")) {
                const std::string rtxt = extract_text_from_content(m["content"]);
                if (!check_no_img_tok(rtxt, "latest_reminder content")) return {};
                out += rtxt;
            }
            mark_end(oi);
        } else if (role == "assistant") {
            mark_start(oi);
            std::string thinking_part;
            if (opt.enable_thinking && opt.has_think) {
                if (!effective_drop_thinking || int(i) > last_user_idx) {
                    const std::string rc = (m.contains("reasoning_content") && m["reasoning_content"].is_string())
                                               ? m["reasoning_content"].get<std::string>()
                                               : std::string{};
                    if (!check_no_img_tok(rc, "reasoning_content")) return {};
                    thinking_part = rc + std::string(kThinkEnd);
                }
            } else if (vl_out && m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                if (!check_no_img_tok(m["reasoning_content"].get<std::string>(), "reasoning_content")) return {};
            }

            std::string summary_content = m.contains("content") ? extract_text_from_content(m["content"]) : std::string{};
            if (!check_no_img_tok(summary_content, "assistant content")) return {};

            std::string tc_content;
            if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
                std::string tc_list;
                bool first_tc = true;
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string tc_name;
                    ojson tc_args = ojson::object();
                    if (tc.contains("function") && tc["function"].is_object()) {
                        const auto& fn = tc["function"];
                        const std::string ns = tc.contains("namespace") && tc["namespace"].is_string()
                                                   ? tc["namespace"].get<std::string>()
                                                   : std::string{};
                        tc_name = tool_name_for_encoding(fn, ns);
                        if (fn.contains("arguments")) tc_args = fn["arguments"];
                    } else if (tc.contains("custom") && tc["custom"].is_object()) {
                        const auto& cu = tc["custom"];
                        tc_name = json_str_or(cu, "name");
                        if (cu.contains("input")) {
                            tc_args = ojson::object();
                            tc_args["input"] = cu["input"];
                        }
                    } else {
                        continue;
                    }
                    if (!first_tc) tc_list.push_back('\n');
                    first_tc = false;
                    tc_list += "<｜DSML｜ invoke name=\"";
                    tc_list += tc_name;
                    tc_list += "\">\n";
                    tc_list += encode_arguments_to_dsml(tc_args);
                    tc_list += "\n</｜DSML｜ invoke>";
                }
                if (!tc_list.empty()) {
                    tc_content += "\n\n";
                    tc_content += std::string(kCallsOpen);
                    tc_content.push_back('\n');
                    tc_content += tc_list;
                    tc_content.push_back('\n');
                    tc_content += std::string(kCallsClose);
                }
            }

            const bool wo_eos = json_bool_or(m, "wo_eos", false);
            out += thinking_part;
            out += summary_content;
            out += tc_content;
            if (!wo_eos) out += eos;
            mark_end(oi);
        }

        // Transition header (encoding.py:701-731)
        const bool is_last = (i + 1 == n);
        if (is_last && (role == "user" || (role == "system" && i > 0))) {
            // Append non-default tool_choice / parallel_tool_calls constraints at the end of the final turn
            // so the System Prompt KV prefix cache remains 100% intact across turns!
            if (opt.tool_choice_mode == "required") {
                out += "\n\n[Instruction: You MUST invoke at least one available tool in this turn.]";
            } else if (opt.tool_choice_mode == "function" && !opt.forced_tool_name.empty()) {
                out += "\n\n[Instruction: You MUST invoke the tool named \"";
                out += opt.forced_tool_name;
                out += "\" in this turn.]";
            }
            if (!opt.parallel_tool_calls && opt.tool_choice_mode != "none") {
                out += "\n\n[Instruction: Invoke at most ONE tool in this turn.]";
            }
        }
        const std::string next_role = is_last ? std::string{} : json_str_or(merged[i + 1], "role");
        const bool next_is_asst_or_rem = (next_role == "assistant" || next_role == "latest_reminder");
        if ((is_last || next_is_asst_or_rem) && (role == "user" || (role == "system" && i > 0))) {
            out += a_tag;
            if (opt.has_think) {
                const bool open_think =
                    (!effective_drop_thinking && opt.enable_thinking) ||
                    (effective_drop_thinking && opt.enable_thinking && int(i) >= last_user_idx);
                out += open_think ? std::string(kThinkStart) : std::string(kThinkEnd);
            }
        }
    }

    if (n == 0) {
        out += a_tag;
        if (opt.has_think) out += opt.enable_thinking ? std::string(kThinkStart) : std::string(kThinkEnd);
    }
    if (vl_out) {
        vl_out->text_parts.push_back(std::move(out));
        auto anc_lt = [](const VlMsgAnchor& a, const VlMsgAnchor& b) noexcept {
            return (a.part_idx != b.part_idx) ? (a.part_idx < b.part_idx) : (a.byte_off < b.byte_off);
        };
        VlMsgAnchor prev_end{0u, 0u};
        for (size_t k = 0; k < n_orig_msgs; ++k) {
            if (!has_start[k]) msg_starts[k] = prev_end;
            if (!has_end[k]) msg_ends[k] = msg_starts[k];
            if (anc_lt(msg_ends[k], prev_end)) msg_ends[k] = prev_end;
            if (anc_lt(msg_ends[k], msg_starts[k])) msg_starts[k] = msg_ends[k];
            prev_end = msg_ends[k];
        }
        vl_out->msg_start_anchors = std::move(msg_starts);
        vl_out->msg_end_anchors = std::move(msg_ends);
        return {};
    }
    return out;
}

inline std::string encode_dsv41_chat(const ojson& messages_in,
                                     const ojson* top_level_tools,
                                     const ojson* top_level_response_format,
                                     const ChatEncodeOptions& opt) {
    return encode_dsv41_chat_impl(messages_in, top_level_tools, top_level_response_format, opt, nullptr);
}

inline VlEncodedChat encode_dsv41_chat_vl(const ojson& messages_in,
                                          const ojson* top_level_tools,
                                          const ojson* top_level_response_format,
                                          const ChatEncodeOptions& opt) {
    VlEncodedChat res;
    (void)encode_dsv41_chat_impl(messages_in, top_level_tools, top_level_response_format, opt, &res);
    return res;
}

// ============================================================================
// DSML Output Decoder (Non-Streaming & Streaming SSE)
// ============================================================================

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

inline std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

// Parse one `<｜DSML｜ invoke name="...">...</｜DSML｜ invoke>` body (slice starting right after `<｜DSML｜ invoke` up to `</｜DSML｜ invoke>`).
inline bool parse_dsml_invoke_body(std::string_view body, ParsedToolCall& out) {
    // Expect: optional whitespace, `name="TOOL_NAME">`
    const size_t name_attr = body.find("name=\"");
    if (name_attr == std::string_view::npos) return false;
    const size_t name_start = name_attr + 6;
    const size_t name_end = body.find('"', name_start);
    if (name_end == std::string_view::npos) return false;
    const size_t gt = body.find('>', name_end + 1);
    if (gt == std::string_view::npos) return false;

    const std::string raw_name(body.substr(name_start, name_end - name_start));
    if (raw_name.empty()) return false;
    out.name = raw_name;

    std::string args_json = "{";
    bool first_arg = true;
    size_t cur = gt + 1;
    while (cur < body.size()) {
        const size_t p_start = body.find(kParamPrefix, cur);
        if (p_start == std::string_view::npos) break;
        const size_t after_pfx = p_start + kParamPrefix.size();
        const size_t p_end = body.find(kParamClose, after_pfx);
        if (p_end == std::string_view::npos) break;

        const std::string_view p_slice = body.substr(after_pfx, p_end - after_pfx);
        const size_t pn_attr = p_slice.find("name=\"");
        if (pn_attr != std::string_view::npos) {
            const size_t pn_s = pn_attr + 6;
            const size_t pn_e = p_slice.find('"', pn_s);
            if (pn_e != std::string_view::npos) {
                const std::string param_name(p_slice.substr(pn_s, pn_e - pn_s));
                const size_t str_attr = p_slice.find("string=\"", pn_e + 1);
                bool is_string = true;
                size_t val_gt = std::string_view::npos;
                if (str_attr != std::string_view::npos) {
                    const size_t s_s = str_attr + 8;
                    const size_t s_e = p_slice.find('"', s_s);
                    if (s_e != std::string_view::npos) {
                        is_string = (p_slice.substr(s_s, s_e - s_s) != "false");
                        val_gt = p_slice.find('>', s_e + 1);
                    }
                } else {
                    val_gt = p_slice.find('>', pn_e + 1);
                }

                if (val_gt != std::string_view::npos) {
                    const std::string_view val_sv = p_slice.substr(val_gt + 1);
                    if (!first_arg) args_json += ", ";
                    first_arg = false;
                    args_json += ojson(param_name).dump(-1, ' ', /*ensure_ascii=*/false,
                                                        nlohmann::json::error_handler_t::replace);
                    args_json += ": ";
                    if (is_string) {
                        args_json += ojson(std::string(val_sv)).dump(-1, ' ', /*ensure_ascii=*/false,
                                                                     nlohmann::json::error_handler_t::replace);
                    } else {
                        const std::string trimmed = trim_ws(val_sv);
                        if (!trimmed.empty() && ojson::accept(trimmed)) {
                            args_json += trimmed;
                        } else {
                            args_json += ojson(std::string(val_sv)).dump(-1, ' ', /*ensure_ascii=*/false,
                                                                         nlohmann::json::error_handler_t::replace);
                        }
                    }
                }
            }
        }
        cur = p_end + kParamClose.size();
    }
    args_json.push_back('}');
    out.arguments_json = std::move(args_json);
    return true;
}

inline std::vector<ParsedToolCall> parse_dsml_calls_inner(std::string_view inner, uint64_t req_id, size_t start_idx = 0) {
    std::vector<ParsedToolCall> out;
    size_t cur = 0;
    while (cur < inner.size()) {
        const size_t inv_s = inner.find(kInvokePrefix, cur);
        if (inv_s == std::string_view::npos) break;
        const size_t body_s = inv_s + kInvokePrefix.size();
        const size_t inv_e = inner.find(kInvokeClose, body_s);
        if (inv_e == std::string_view::npos) break;
        ParsedToolCall tc;
        if (parse_dsml_invoke_body(inner.substr(body_s, inv_e - body_s), tc)) {
            tc.id = "call_g2m_" + std::to_string(req_id) + "_" + std::to_string(start_idx + out.size());
            out.push_back(std::move(tc));
        }
        cur = inv_e + kInvokeClose.size();
    }
    return out;
}

// Strip the optional `\n\n` or `\n` separator that immediately precedes `<｜DSML｜ calls>`.
inline std::string strip_dsml_leading_sep(std::string_view prefix) {
    if (prefix.size() >= 2 && prefix[prefix.size() - 2] == '\n' && prefix[prefix.size() - 1] == '\n') {
        return std::string(prefix.substr(0, prefix.size() - 2));
    }
    if (!prefix.empty() && prefix.back() == '\n') {
        return std::string(prefix.substr(0, prefix.size() - 1));
    }
    return std::string(prefix);
}

struct ParsedCompletion {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    bool calls_closed = false;
};

// Back off split point so we never slice in the middle of a UTF-8 multi-byte character.
using g2m::tool_format::utf8_safe_prefix_len;

// Append RFC-8259 JSON-escaped string content (without outer quotes), replacing invalid UTF-8 with U+FFFD.
inline void append_json_string_content(std::string& out, std::string_view s) {
    if (s.empty()) return;
    const std::string dumped = ojson(std::string(s)).dump(-1, ' ', /*ensure_ascii=*/false,
                                                          nlohmann::json::error_handler_t::replace);
    if (dumped.size() >= 2) {
        out.append(dumped.data() + 1, dumped.size() - 2);
    }
}

// Incremental streaming parser for SSE: separates reasoning_content, content, and TRUE incremental OpenAI tool_calls
// deltas (emits id/name immediately on `<｜DSML｜ invoke ...>` header and streams `arguments` JSON fragments token-by-token
// for string parameters, while staying immune to literal `</｜DSML｜ invoke>` / `</｜DSML｜ calls>` inside param values!).
class Dsv41StreamParser {
public:
    struct Callbacks {
        std::function<bool(const std::string&)> on_reasoning;
        std::function<bool(const std::string&)> on_content;
        std::function<bool(size_t, const ParsedToolCall&)> on_tool_call;
        std::function<bool(size_t, const std::string&, const std::string&)> on_tool_call_start;
        std::function<bool(size_t, const std::string&)> on_tool_call_args;
    };

    Dsv41StreamParser(bool enable_thinking, bool parse_tools, uint64_t req_id, Callbacks cb, size_t max_tool_calls = 0)
        : state_(enable_thinking ? State::kThink : State::kContent),
          parse_tools_(parse_tools),
          req_id_(req_id),
          max_tool_calls_(max_tool_calls),
          cb_(std::move(cb)) {}

    bool alive() const { return alive_; }
    bool saw_tool_calls() const { return emitted_calls_ > 0 || invoke_open_; }
    bool calls_closed() const { return state_ == State::kDoneAfterCalls; }

    void push(std::string_view piece) {
        if (!alive_ || piece.empty() || state_ == State::kDoneAfterCalls) return;
        buf_.append(piece.data(), piece.size());
        process(/*eof=*/false);
    }

    void finish() {
        if (!alive_) return;
        process(/*eof=*/true);
    }

private:
    enum class State { kThink, kContent, kCalls, kDoneAfterCalls };
    enum class CallsSub {
        kAwaitInvoke,
        kAwaitInvokeGt,
        kAwaitParam,
        kAwaitParamGt,
        kStreamStrParam,
        kBufferRawParam,
    };

    bool emit_args_delta(const std::string& delta) {
        if (delta.empty()) return true;
        cur_call_args_ += delta;
        if (cb_.on_tool_call_args) {
            if (!cb_.on_tool_call_args(cur_call_idx_, delta)) {
                alive_ = false;
                return false;
            }
        }
        return true;
    }

    bool finish_open_invoke(bool also_close_calls) {
        if (!invoke_open_) return true;
        if (!emit_args_delta("}")) return false;
        if (cb_.on_tool_call) {
            ParsedToolCall tc{cur_call_id_, cur_call_name_, cur_call_args_};
            if (!cb_.on_tool_call(cur_call_idx_, tc)) {
                alive_ = false;
                return false;
            }
        }
        ++emitted_calls_;
        invoke_open_ = false;
        if (also_close_calls || (max_tool_calls_ > 0 && emitted_calls_ >= max_tool_calls_)) {
            state_ = State::kDoneAfterCalls;
            buf_.clear();
        } else {
            calls_sub_ = CallsSub::kAwaitInvoke;
        }
        return true;
    }

    bool flush_raw_param() {
        const std::string trimmed = trim_ws(cur_raw_param_val_);
        std::string val_json;
        if (!trimmed.empty() && ojson::accept(trimmed)) {
            val_json = trimmed;
        } else {
            val_json = ojson(cur_raw_param_val_).dump(-1, ' ', /*ensure_ascii=*/false,
                                                      nlohmann::json::error_handler_t::replace);
        }
        const std::string delta = cur_raw_param_prefix_ + val_json;
        cur_raw_param_prefix_.clear();
        cur_raw_param_val_.clear();
        if (!emit_args_delta(delta)) return false;
        ++cur_arg_count_;
        calls_sub_ = CallsSub::kAwaitParam;
        return true;
    }

    void process(bool eof) {
        for (;;) {
            if (!alive_) return;
            if (state_ == State::kThink) {
                const size_t tp = buf_.find(kThinkEnd);
                if (tp != std::string::npos) {
                    if (tp > 0 && cb_.on_reasoning && !cb_.on_reasoning(buf_.substr(0, tp))) { alive_ = false; return; }
                    buf_.erase(0, tp + kThinkEnd.size());
                    state_ = State::kContent;
                    continue;
                }
                if (eof) {
                    if (!buf_.empty() && cb_.on_reasoning && !cb_.on_reasoning(buf_)) alive_ = false;
                    buf_.clear();
                    return;
                }
                const size_t hold = kThinkEnd.size() - 1;
                if (buf_.size() > hold) {
                    const size_t emit_n = utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0) {
                        if (cb_.on_reasoning && !cb_.on_reasoning(buf_.substr(0, emit_n))) { alive_ = false; return; }
                        buf_.erase(0, emit_n);
                    }
                }
                return;
            }

            if (state_ == State::kContent) {
                if (!parse_tools_) {
                    if (!buf_.empty()) {
                        const size_t emit_n = eof ? buf_.size() : utf8_safe_prefix_len(buf_, buf_.size());
                        if (emit_n > 0) {
                            if (cb_.on_content && !cb_.on_content(buf_.substr(0, emit_n))) { alive_ = false; return; }
                            buf_.erase(0, emit_n);
                        }
                    }
                    return;
                }
                const size_t cp = buf_.find(kCallsOpen);
                if (cp != std::string::npos) {
                    const std::string pre = strip_dsml_leading_sep(std::string_view(buf_).substr(0, cp));
                    if (!pre.empty() && cb_.on_content && !cb_.on_content(pre)) { alive_ = false; return; }
                    buf_.erase(0, cp + kCallsOpen.size());
                    state_ = State::kCalls;
                    calls_sub_ = CallsSub::kAwaitInvoke;
                    raw_invoke_lead_.clear();
                    continue;
                }
                if (eof) {
                    if (!buf_.empty() && cb_.on_content && !cb_.on_content(buf_)) alive_ = false;
                    buf_.clear();
                    return;
                }
                // Hold back `"\n\n" + kCallsOpen - 1` bytes so the separator before `<｜DSML｜ calls>` is never leaked.
                const size_t hold = kCallsOpen.size() + 1;
                if (buf_.size() > hold) {
                    const size_t emit_n = utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0) {
                        if (cb_.on_content && !cb_.on_content(buf_.substr(0, emit_n))) { alive_ = false; return; }
                        buf_.erase(0, emit_n);
                    }
                }
                return;
            }

            if (state_ == State::kCalls) {
                if (calls_sub_ == CallsSub::kAwaitInvoke) {
                    const size_t inv_s = buf_.find(kInvokePrefix);
                    const size_t close_pos = buf_.find(kCallsClose);
                    if (inv_s != std::string::npos && (close_pos == std::string::npos || inv_s < close_pos)) {
                        const size_t consume = inv_s + kInvokePrefix.size();
                        raw_invoke_lead_ = buf_.substr(0, consume);
                        buf_.erase(0, consume);
                        calls_sub_ = CallsSub::kAwaitInvokeGt;
                        continue;
                    }
                    if (close_pos != std::string::npos) {
                        const size_t block_end = close_pos + kCallsClose.size();
                        if (emitted_calls_ > 0) {
                            state_ = State::kDoneAfterCalls;
                            buf_.clear();
                            return;
                        }
                        // Empty/unparseable closed calls block: preserve raw text rather than silently dropping!
                        const std::string raw = std::string(kCallsOpen) + buf_.substr(0, block_end);
                        buf_.erase(0, block_end);
                        if (cb_.on_content && !cb_.on_content(raw)) { alive_ = false; return; }
                        state_ = State::kContent;
                        continue;
                    }
                    if (eof) {
                        if (emitted_calls_ == 0) {
                            const std::string raw = std::string(kCallsOpen) + buf_;
                            if (cb_.on_content && !cb_.on_content(raw)) alive_ = false;
                        }
                        buf_.clear();
                        return;
                    }
                    return;
                }

                if (calls_sub_ == CallsSub::kAwaitInvokeGt) {
                    const size_t gt = buf_.find('>');
                    if (gt == std::string::npos) {
                        if (eof) {
                            if (emitted_calls_ == 0) {
                                const std::string raw = std::string(kCallsOpen) + raw_invoke_lead_ + buf_;
                                if (cb_.on_content && !cb_.on_content(raw)) alive_ = false;
                            }
                            buf_.clear();
                        }
                        return;
                    }
                    const std::string_view hdr(buf_.data(), gt);
                    std::string raw_name;
                    const size_t name_attr = hdr.find("name=\"");
                    if (name_attr != std::string_view::npos) {
                        const size_t ns = name_attr + 6;
                        const size_t ne = hdr.find('"', ns);
                        if (ne != std::string_view::npos) raw_name.assign(hdr.substr(ns, ne - ns));
                    }
                    buf_.erase(0, gt + 1);
                    raw_invoke_lead_.clear();
                    if (raw_name.empty()) {
                        calls_sub_ = CallsSub::kAwaitInvoke;
                        continue;
                    }
                    cur_call_idx_ = emitted_calls_;
                    cur_call_id_ = "call_g2m_" + std::to_string(req_id_) + "_" + std::to_string(cur_call_idx_);
                    cur_call_name_ = std::move(raw_name);
                    cur_call_args_.clear();
                    cur_arg_count_ = 0;
                    invoke_open_ = true;
                    if (cb_.on_tool_call_start &&
                        !cb_.on_tool_call_start(cur_call_idx_, cur_call_id_, cur_call_name_)) {
                        alive_ = false;
                        return;
                    }
                    if (!emit_args_delta("{")) return;
                    calls_sub_ = CallsSub::kAwaitParam;
                    continue;
                }

                if (calls_sub_ == CallsSub::kAwaitParam) {
                    const size_t p_s = buf_.find(kParamPrefix);
                    const size_t inv_e = buf_.find(kInvokeClose);
                    const size_t calls_e = buf_.find(kCallsClose);
                    size_t best = std::string::npos;
                    int kind = 0;  // 1=param, 2=invoke_close, 3=calls_close
                    if (p_s != std::string::npos && p_s < best) { best = p_s; kind = 1; }
                    if (inv_e != std::string::npos && inv_e < best) { best = inv_e; kind = 2; }
                    if (calls_e != std::string::npos && calls_e < best) { best = calls_e; kind = 3; }

                    if (kind == 1) {
                        buf_.erase(0, p_s + kParamPrefix.size());
                        calls_sub_ = CallsSub::kAwaitParamGt;
                        continue;
                    }
                    if (kind == 2) {
                        buf_.erase(0, inv_e + kInvokeClose.size());
                        if (!finish_open_invoke(/*also_close_calls=*/false)) return;
                        if (state_ == State::kDoneAfterCalls) return;
                        continue;
                    }
                    if (kind == 3) {
                        // Graceful close if model omitted `</｜DSML｜ invoke>` before `</｜DSML｜ calls>`!
                        buf_.erase(0, calls_e + kCallsClose.size());
                        finish_open_invoke(/*also_close_calls=*/true);
                        return;
                    }
                    if (eof) {
                        finish_open_invoke(/*also_close_calls=*/true);
                        buf_.clear();
                        return;
                    }
                    return;
                }

                if (calls_sub_ == CallsSub::kAwaitParamGt) {
                    const size_t gt = buf_.find('>');
                    if (gt == std::string::npos) {
                        if (eof) {
                            finish_open_invoke(/*also_close_calls=*/true);
                            buf_.clear();
                        }
                        return;
                    }
                    const std::string_view hdr(buf_.data(), gt);
                    std::string param_name;
                    bool is_string = true;
                    const size_t pn_attr = hdr.find("name=\"");
                    if (pn_attr != std::string_view::npos) {
                        const size_t pns = pn_attr + 6;
                        const size_t pne = hdr.find('"', pns);
                        if (pne != std::string_view::npos) {
                            param_name.assign(hdr.substr(pns, pne - pns));
                            const size_t sa = hdr.find("string=\"", pne + 1);
                            if (sa != std::string_view::npos) {
                                const size_t ss = sa + 8;
                                const size_t se = hdr.find('"', ss);
                                if (se != std::string_view::npos) {
                                    is_string = (hdr.substr(ss, se - ss) != "false");
                                }
                            }
                        }
                    }
                    buf_.erase(0, gt + 1);
                    if (param_name.empty()) {
                        calls_sub_ = CallsSub::kAwaitParam;
                        continue;
                    }
                    std::string key_pfx;
                    if (cur_arg_count_ > 0) key_pfx += ", ";
                    key_pfx += ojson(param_name).dump(-1, ' ', /*ensure_ascii=*/false,
                                                      nlohmann::json::error_handler_t::replace);
                    key_pfx += ": ";
                    if (is_string) {
                        key_pfx.push_back('"');
                        if (!emit_args_delta(key_pfx)) return;
                        calls_sub_ = CallsSub::kStreamStrParam;
                        continue;
                    }
                    cur_raw_param_prefix_ = std::move(key_pfx);
                    cur_raw_param_val_.clear();
                    calls_sub_ = CallsSub::kBufferRawParam;
                    continue;
                }

                if (calls_sub_ == CallsSub::kStreamStrParam) {
                    // Only `</｜DSML｜ parameter>` terminates the string value — immune to literal `</｜DSML｜ invoke>` / `</｜DSML｜ calls>` inside content!
                    const size_t p_end = buf_.find(kParamClose);
                    if (p_end != std::string::npos) {
                        std::string delta;
                        if (p_end > 0) append_json_string_content(delta, std::string_view(buf_).substr(0, p_end));
                        delta.push_back('"');
                        buf_.erase(0, p_end + kParamClose.size());
                        if (!emit_args_delta(delta)) return;
                        ++cur_arg_count_;
                        calls_sub_ = CallsSub::kAwaitParam;
                        continue;
                    }
                    if (eof) {
                        std::string delta;
                        if (!buf_.empty()) append_json_string_content(delta, buf_);
                        delta.push_back('"');
                        buf_.clear();
                        if (!emit_args_delta(delta)) return;
                        ++cur_arg_count_;
                        finish_open_invoke(/*also_close_calls=*/true);
                        return;
                    }
                    const size_t hold = kParamClose.size() - 1;
                    if (buf_.size() > hold) {
                        const size_t emit_n = utf8_safe_prefix_len(buf_, buf_.size() - hold);
                        if (emit_n > 0) {
                            std::string delta;
                            append_json_string_content(delta, std::string_view(buf_).substr(0, emit_n));
                            buf_.erase(0, emit_n);
                            if (!emit_args_delta(delta)) return;
                        }
                    }
                    return;
                }

                if (calls_sub_ == CallsSub::kBufferRawParam) {
                    const size_t p_end = buf_.find(kParamClose);
                    if (p_end != std::string::npos) {
                        cur_raw_param_val_.append(buf_.data(), p_end);
                        buf_.erase(0, p_end + kParamClose.size());
                        if (!flush_raw_param()) return;
                        continue;
                    }
                    if (eof) {
                        cur_raw_param_val_.append(buf_);
                        buf_.clear();
                        if (!flush_raw_param()) return;
                        finish_open_invoke(/*also_close_calls=*/true);
                        return;
                    }
                    return;
                }
            }

            return;
        }
    }

    State state_;
    CallsSub calls_sub_ = CallsSub::kAwaitInvoke;
    bool parse_tools_ = false;
    bool alive_ = true;
    bool invoke_open_ = false;
    uint64_t req_id_ = 0;
    size_t max_tool_calls_ = 0;
    size_t emitted_calls_ = 0;
    size_t cur_call_idx_ = 0;
    size_t cur_arg_count_ = 0;
    std::string cur_call_id_;
    std::string cur_call_name_;
    std::string cur_call_args_;
    std::string cur_raw_param_prefix_;
    std::string cur_raw_param_val_;
    std::string raw_invoke_lead_;
    std::string buf_;
    Callbacks cb_;
};

// Non-streaming parser delegates directly to the parameter-boundary-safe Dsv41StreamParser for 100% parity!
inline ParsedCompletion parse_dsv41_completion(std::string_view full_text,
                                               bool enable_thinking,
                                               bool parse_tools,
                                               uint64_t req_id,
                                               size_t max_tool_calls = 0) {
    ParsedCompletion res;
    std::string_view body = full_text;
    if (enable_thinking) {
        const size_t tp = full_text.find(kThinkEnd);
        if (tp != std::string_view::npos) {
            res.reasoning_content = std::string(full_text.substr(0, tp));
            body = full_text.substr(tp + kThinkEnd.size());
        } else {
            res.reasoning_content = std::string(full_text);
            return res;
        }
    }
    if (!parse_tools) {
        res.content = std::string(body);
        return res;
    }

    std::string parsed_content;
    std::vector<ParsedToolCall> calls;
    Dsv41StreamParser parser(/*enable_thinking=*/false, /*parse_tools=*/true, req_id,
                             {
                                 [](const std::string&) { return true; },
                                 [&](const std::string& d) { parsed_content += d; return true; },
                                 [&](size_t, const ParsedToolCall& tc) { calls.push_back(tc); return true; },
                                 nullptr,
                                 nullptr,
                             },
                             max_tool_calls);
    parser.push(body);
    res.calls_closed = parser.calls_closed();
    parser.finish();

    if (!calls.empty()) {
        res.content = std::move(parsed_content);
        res.tool_calls = std::move(calls);
    } else {
        // Malformed / empty block: preserve raw text (including separator) rather than silently losing output
        res.content = std::string(body);
    }
    return res;
}

}  // namespace g2m::dsv41_codec
