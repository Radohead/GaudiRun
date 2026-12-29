#pragma once

// Mistral Tekken v15 Chat, Thinking ([THINK]/[/THINK]), Model-Settings, and Tool-Call Codec
// Matches tekken.json v15 special tokens verified on NemoChonk-Nano-95B-A7B-Preview:
//   <s> (1), </s> (2), [INST] (3), [/INST] (4),
//   [AVAILABLE_TOOLS] (5), [/AVAILABLE_TOOLS] (6),
//   [TOOL_RESULTS] (7), [/TOOL_RESULTS] (8), [TOOL_CALLS] (9),
//   [SYSTEM_PROMPT] (17), [/SYSTEM_PROMPT] (18),
//   [ARGS] (32), [CALL_ID] (33), [THINK] (34), [/THINK] (35),
//   [MODEL_SETTINGS] (36), [/MODEL_SETTINGS] (37)
//
// NC-3 alignment with Mistral v15 (`InstructRequestNormalizerV15` + `InstructTokenizerV15`):
//   - Encodes JSON via `g2m::pyjson::dumps` (exact Python json.dumps(ensure_ascii=False) floats/spacing).
//   - Emits `[MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "..."}[/MODEL_SETTINGS]`.
//   - Encode side stops emitting legacy `[CALL_ID]` (v13+/v15 format: `[TOOL_CALLS]name[ARGS]{...}`).
//   - Decode / streaming side retains backward-compatible `[CALL_ID]` parsing alongside `{` fallback
//     when `[ARGS]` is omitted, `pyjson::first_json_value` garbage stripping, trailing-whitespace
//     hold-back drop before `[/THINK]`/`[TOOL_CALLS]`, and true chunk-by-chunk `Delta::ToolArgs`.

#include "g2m/pyjson.hpp"
#include "g2m/tool_call_format.hpp"
#include "g2m/vision_spec_clamp.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace g2m::mistral_codec {

using ojson = nlohmann::ordered_json;

inline constexpr std::string_view kBosToken = "<s>";
inline constexpr std::string_view kEosToken = "</s>";
inline constexpr std::string_view kInstOpen = "[INST]";
inline constexpr std::string_view kInstClose = "[/INST]";
inline constexpr std::string_view kSysOpen = "[SYSTEM_PROMPT]";
inline constexpr std::string_view kSysClose = "[/SYSTEM_PROMPT]";
inline constexpr std::string_view kToolsOpen = "[AVAILABLE_TOOLS]";
inline constexpr std::string_view kToolsClose = "[/AVAILABLE_TOOLS]";
inline constexpr std::string_view kToolResultsOpen = "[TOOL_RESULTS]";
inline constexpr std::string_view kToolResultsClose = "[/TOOL_RESULTS]";
inline constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
inline constexpr std::string_view kCallId = "[CALL_ID]";
inline constexpr std::string_view kArgs = "[ARGS]";
inline constexpr std::string_view kThinkOpen = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";
inline constexpr std::string_view kModelSettingsOpen = "[MODEL_SETTINGS]";
inline constexpr std::string_view kModelSettingsClose = "[/MODEL_SETTINGS]";

inline constexpr int32_t kBosId = 1;
inline constexpr int32_t kEosId = 2;
inline constexpr int32_t kInstOpenId = 3;
inline constexpr int32_t kInstCloseId = 4;
inline constexpr int32_t kToolCallsId = 9;
inline constexpr int32_t kArgsId = 32;
inline constexpr int32_t kCallIdId = 33;
inline constexpr int32_t kThinkOpenId = 34;
inline constexpr int32_t kThinkCloseId = 35;
inline constexpr int32_t kModelSettingsOpenId = 36;
inline constexpr int32_t kModelSettingsCloseId = 37;

struct ChatEncodeOptions {
    bool add_bos = true;
    bool enable_thinking = false;
    bool parallel_tool_calls = true;
    std::string tool_choice_mode = "auto";
    std::string forced_tool_name;
    // Mistral v15 reasoning_effort in {"low", "high", "max"} (default "high").
    std::string reasoning_effort = "high";
    // Emit `[MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "..."}[/MODEL_SETTINGS]`.
    bool emit_model_settings = true;
};

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedCompletion {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
    bool calls_closed = false;
};

inline std::string json_str_or(const ojson& obj, const char* key, const std::string& def = {}) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string()) return def;
    return obj[key].get<std::string>();
}

inline std::string normalize_reasoning_effort(std::string_view eff) {
    if (eff == "low" || eff == "high" || eff == "max") return std::string(eff);
    return "high";
}

inline std::string reasoning_effort_from_int(int effort) {
    if (effort <= 55) return "low";
    if (effort >= 90) return "max";
    return "high";
}

inline std::string extract_message_text(const ojson& msg) {
    if (!msg.contains("content") || msg["content"].is_null()) return {};
    const auto& c = msg["content"];
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string out;
        for (const auto& part : c) {
            if (part.is_object() && json_str_or(part, "type") == "text" && part.contains("text") &&
                part["text"].is_string()) {
                out += part["text"].get<std::string>();
            }
        }
        return out;
    }
    return pyjson::dumps(c, /*strict_utf8=*/false);
}

inline bool messages_have_tool_history(const ojson& messages) {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string role = json_str_or(m, "role");
        if (role == "tool") return true;
        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array() &&
            !m["tool_calls"].empty()) {
            return true;
        }
    }
    return false;
}

// Normalizes a tool definition to mistral-common v15 canonical schema:
// `{"type": "function", "function": {"name": ..., "description": "", "parameters": {}}}`.
inline ojson normalize_mistral_tool(const ojson& t) {
    const ojson& src = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
    ojson fn = ojson::object();
    fn["name"] = json_str_or(src, "name");
    fn["description"] = json_str_or(src, "description", "");
    if (src.contains("parameters") && !src["parameters"].is_null()) {
        fn["parameters"] = src["parameters"];
    } else {
        fn["parameters"] = ojson::object();
    }
    ojson wrapped = ojson::object();
    wrapped["type"] = "function";
    wrapped["function"] = std::move(fn);
    return wrapped;
}

inline ojson filter_mistral_tools(const ojson* tools, const ChatEncodeOptions& opt) {
    if (!tools || !tools->is_array() || tools->empty() || opt.tool_choice_mode == "none") {
        return ojson::array();
    }
    ojson normalized = ojson::array();
    for (const auto& t : *tools) {
        if (!t.is_object()) continue;
        normalized.push_back(normalize_mistral_tool(t));
    }
    if (opt.tool_choice_mode == "function" && !opt.forced_tool_name.empty()) {
        ojson filtered = ojson::array();
        for (const auto& t : normalized) {
            if (json_str_or(t["function"], "name") == opt.forced_tool_name) {
                filtered.push_back(t);
            }
        }
        if (!filtered.empty()) return filtered;
    }
    return normalized;
}

inline void append_mistral_tool_choice_guidance(std::string& system_text, bool has_tools,
                                                const ChatEncodeOptions& opt) {
    if (!has_tools || opt.tool_choice_mode == "none") return;
    auto add_line = [&](const std::string& line) {
        if (!system_text.empty()) system_text.append("\n\n");
        system_text.append(line);
    };
    if (opt.tool_choice_mode == "function" && !opt.forced_tool_name.empty()) {
        add_line("You must call the function '" + opt.forced_tool_name + "' using [TOOL_CALLS].");
    } else if (opt.tool_choice_mode == "required") {
        add_line("You must call at least one of the available tools using [TOOL_CALLS].");
    }
    if (!opt.parallel_tool_calls) {
        add_line("Call at most one tool per turn.");
    }
}

// Build `[MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "..."}[/MODEL_SETTINGS]`.
// Keys are emitted in sorted order (`json_schema` before `reasoning_effort`) matching mistral-common v15.
inline std::string encode_model_settings(const ojson* response_format, const ChatEncodeOptions& opt) {
    if (!opt.emit_model_settings) return {};
    ojson settings = ojson::object();
    if (response_format && response_format->is_object() && !response_format->empty()) {
        const std::string rtype = json_str_or(*response_format, "type");
        if (rtype == "json_object") {
            settings["json_schema"] = ojson{
                {"anyOf", ojson::array({ojson{{"type", "object"}}, ojson{{"type", "array"}}})}};
        } else if (rtype == "json_schema" && response_format->contains("json_schema") &&
                   response_format->at("json_schema").is_object()) {
            const auto& js = response_format->at("json_schema");
            if (js.contains("schema") && !js["schema"].is_null()) {
                settings["json_schema"] = js["schema"];
            } else {
                settings["json_schema"] = js;
            }
        }
    }
    settings["reasoning_effort"] = normalize_reasoning_effort(opt.reasoning_effort);
    std::string out;
    out.append(kModelSettingsOpen);
    out.append(pyjson::dumps(settings, /*strict_utf8=*/false));
    out.append(kModelSettingsClose);
    return out;
}

// ---------------------------------------------------------------------------
// InstructRequestNormalizerV15 (shared by text and VL encoders)
// ---------------------------------------------------------------------------
namespace detail {

enum class V15Role : uint8_t { System = 0, User = 1, Assistant = 2, Tool = 3 };

struct V15Chunk {
    enum class Kind : uint8_t { Text, Think, Media };
    Kind kind = Kind::Text;
    std::string text;
    bool closed = true;   // for Think
    ojson media_block;    // for Media (image_url / image / video_url)
};

struct V15ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct V15Message {
    V15Role role = V15Role::User;
    std::vector<V15Chunk> chunks;
    std::vector<V15ToolCall> tool_calls;
    std::string tool_call_id;
    bool prefix = false;
};

inline bool parse_v15_role(const std::string& r, V15Role& out) noexcept {
    if (r == "system" || r == "developer") { out = V15Role::System; return true; }
    if (r == "user") { out = V15Role::User; return true; }
    if (r == "assistant") { out = V15Role::Assistant; return true; }
    if (r == "tool") { out = V15Role::Tool; return true; }
    return false;
}

inline void extract_raw_chunks(const ojson& m, bool allow_media, std::vector<V15Chunk>& out) {
    // Assistant `reasoning` / `reasoning_content` prepended as a closed Think chunk.
    if (json_str_or(m, "role") == "assistant") {
        std::string rtxt;
        if (m.contains("reasoning") && m["reasoning"].is_string() && !m["reasoning"].get<std::string>().empty()) {
            rtxt = m["reasoning"].get<std::string>();
        } else if (m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
                   !m["reasoning_content"].get<std::string>().empty()) {
            rtxt = m["reasoning_content"].get<std::string>();
        }
        if (!rtxt.empty()) {
            V15Chunk ch;
            ch.kind = V15Chunk::Kind::Think;
            ch.text = std::move(rtxt);
            ch.closed = true;
            out.push_back(std::move(ch));
        }
    }
    if (!m.contains("content") || m["content"].is_null()) return;
    const auto& c = m["content"];
    if (c.is_string()) {
        const std::string s = c.get<std::string>();
        if (!s.empty()) {
            V15Chunk ch;
            ch.kind = V15Chunk::Kind::Text;
            ch.text = s;
            out.push_back(std::move(ch));
        }
        return;
    }
    if (c.is_array()) {
        for (const auto& part : c) {
            if (!part.is_object()) continue;
            const std::string pt = json_str_or(part, "type");
            if (pt == "text") {
                if (part.contains("text") && part["text"].is_string()) {
                    const std::string s = part["text"].get<std::string>();
                    if (!s.empty()) {
                        V15Chunk ch;
                        ch.kind = V15Chunk::Kind::Text;
                        ch.text = s;
                        out.push_back(std::move(ch));
                    }
                }
            } else if (pt == "thinking") {
                if (part.contains("thinking") && part["thinking"].is_string()) {
                    V15Chunk ch;
                    ch.kind = V15Chunk::Kind::Think;
                    ch.text = part["thinking"].get<std::string>();
                    ch.closed = (part.contains("closed") && part["closed"].is_boolean())
                                    ? part["closed"].get<bool>()
                                    : true;
                    out.push_back(std::move(ch));
                }
            } else if (allow_media && (pt == "image_url" || pt == "image" || pt == "video_url")) {
                V15Chunk ch;
                ch.kind = V15Chunk::Kind::Media;
                ch.media_block = part;
                out.push_back(std::move(ch));
            }
        }
        return;
    }
    // Non-string, non-array content fallback (JSON serialized).
    V15Chunk ch;
    ch.kind = V15Chunk::Kind::Text;
    ch.text = pyjson::dumps(c, /*strict_utf8=*/false);
    if (!ch.text.empty()) out.push_back(std::move(ch));
}

// Aggregates consecutive messages' chunks: within one message adjacent Text chunks join with "",
// across consecutive messages Text joins with "\n\n", while Think/Media chunks stay distinct.
inline std::vector<V15Chunk> aggregate_message_chunks(const std::vector<std::vector<V15Chunk>>& per_msg) {
    std::vector<V15Chunk> out;
    std::string text;
    bool has_text = false;
    auto flush_text = [&]() {
        if (has_text) {
            V15Chunk ch;
            ch.kind = V15Chunk::Kind::Text;
            ch.text = std::move(text);
            text.clear();
            has_text = false;
            out.push_back(std::move(ch));
        }
    };
    for (const auto& chunks : per_msg) {
        if (chunks.empty()) continue;
        bool new_message = has_text;
        for (const auto& ch : chunks) {
            if (ch.kind == V15Chunk::Kind::Text) {
                if (ch.text.empty()) continue;
                if (has_text) {
                    if (new_message) text.append("\n\n");
                }
                text.append(ch.text);
                has_text = true;
                new_message = false;
            } else {
                flush_text();
                out.push_back(ch);
                new_message = false;
            }
        }
    }
    flush_text();
    return out;
}

inline std::vector<V15Message> normalize_v15_messages(const ojson& messages, bool allow_media) {
    std::vector<V15Message> out;
    if (!messages.is_array()) return out;

    // Collect valid raw entries first so we can chunk consecutive identical roles.
    struct RawEntry {
        V15Role role;
        size_t orig_idx;
        const ojson* msg;
    };
    std::vector<RawEntry> raw;
    raw.reserve(messages.size());
    for (size_t i = 0; i < messages.size(); ++i) {
        if (!messages[i].is_object()) continue;
        V15Role r{};
        if (!parse_v15_role(json_str_or(messages[i], "role"), r)) continue;
        raw.push_back({r, i, &messages[i]});
    }

    std::vector<std::string> latest_call_ids;
    size_t i = 0;
    while (i < raw.size()) {
        const V15Role role = raw[i].role;
        size_t j = i + 1u;
        while (j < raw.size() && raw[j].role == role) ++j;

        if (role == V15Role::System) {
            std::vector<std::vector<V15Chunk>> grp;
            grp.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                std::vector<V15Chunk> c;
                extract_raw_chunks(*raw[k].msg, /*allow_media=*/false, c);
                grp.push_back(std::move(c));
            }
            V15Message vm;
            vm.role = V15Role::System;
            vm.chunks = aggregate_message_chunks(grp);
            out.push_back(std::move(vm));
        } else if (role == V15Role::User) {
            std::vector<std::vector<V15Chunk>> grp;
            grp.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                std::vector<V15Chunk> c;
                extract_raw_chunks(*raw[k].msg, allow_media, c);
                grp.push_back(std::move(c));
            }
            V15Message vm;
            vm.role = V15Role::User;
            vm.chunks = aggregate_message_chunks(grp);
            out.push_back(std::move(vm));
        } else if (role == V15Role::Assistant) {
            std::vector<std::vector<V15Chunk>> grp;
            grp.reserve(j - i);
            V15Message vm;
            vm.role = V15Role::Assistant;
            for (size_t k = i; k < j; ++k) {
                const ojson& m = *raw[k].msg;
                std::vector<V15Chunk> c;
                extract_raw_chunks(m, /*allow_media=*/false, c);
                grp.push_back(std::move(c));
                if (m.contains("prefix") && m["prefix"].is_boolean() && m["prefix"].get<bool>()) {
                    vm.prefix = true;
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        if (!tc.is_object()) continue;
                        V15ToolCall vtc;
                        vtc.id = json_str_or(tc, "id");
                        if (tc.contains("function") && tc["function"].is_object()) {
                            vtc.name = json_str_or(tc["function"], "name");
                            if (tc["function"].contains("arguments") && !tc["function"]["arguments"].is_null()) {
                                const auto& a = tc["function"]["arguments"];
                                vtc.arguments_json = a.is_string()
                                                         ? pyjson::normalize_json_str(a.get<std::string>())
                                                         : pyjson::dumps(a, /*strict_utf8=*/false);
                            } else {
                                vtc.arguments_json = "{}";
                            }
                        } else {
                            vtc.arguments_json = "{}";
                        }
                        if (!vtc.id.empty()) latest_call_ids.push_back(vtc.id);
                        vm.tool_calls.push_back(std::move(vtc));
                    }
                }
            }
            vm.chunks = aggregate_message_chunks(grp);
            out.push_back(std::move(vm));
        } else if (role == V15Role::Tool) {
            struct ToolItem {
                size_t call_ord;
                size_t last_seen_ord;
                size_t orig_ord;
                V15Message msg;
            };
            const size_t n_tools = j - i;
            std::vector<std::string> t_ids(n_tools);
            for (size_t k = 0; k < n_tools; ++k) {
                t_ids[k] = json_str_or(*raw[i + k].msg, "tool_call_id");
            }
            std::vector<ToolItem> items;
            items.reserve(n_tools);
            for (size_t k = 0; k < n_tools; ++k) {
                const std::string& tid = t_ids[k];
                size_t c_ord = std::numeric_limits<size_t>::max();
                if (!tid.empty()) {
                    for (size_t ci = 0; ci < latest_call_ids.size(); ++ci) {
                        if (latest_call_ids[ci] == tid) { c_ord = ci; break; }
                    }
                }
                size_t last_ord = k;
                if (!tid.empty()) {
                    for (size_t r = n_tools; r > 0; --r) {
                        if (t_ids[r - 1u] == tid) { last_ord = r - 1u; break; }
                    }
                }
                std::vector<V15Chunk> c;
                extract_raw_chunks(*raw[i + k].msg, allow_media, c);
                V15Message vm;
                vm.role = V15Role::Tool;
                vm.tool_call_id = tid;
                vm.chunks = aggregate_message_chunks({std::move(c)});
                items.push_back({c_ord, last_ord, k, std::move(vm)});
            }
            std::stable_sort(items.begin(), items.end(), [](const ToolItem& a, const ToolItem& b) {
                if (a.call_ord != b.call_ord) return a.call_ord < b.call_ord;
                if (a.last_seen_ord != b.last_seen_ord) return a.last_seen_ord < b.last_seen_ord;
                return a.orig_ord < b.orig_ord;
            });
            for (auto& it : items) out.push_back(std::move(it.msg));
            latest_call_ids.clear();
        }
        i = j;
    }
    return out;
}

inline std::string chunks_to_plain_text(const std::vector<V15Chunk>& chunks) {
    std::string s;
    for (const auto& ch : chunks) {
        if (ch.kind == V15Chunk::Kind::Text) s.append(ch.text);
    }
    return s;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Stage M4: Mistral 5 VL chat encoding (OpenAI image_url / Anthropic image / video_url)
// ---------------------------------------------------------------------------

struct VlMediaItem {
    enum class Kind { Image, Video };
    Kind kind = Kind::Image;
    std::string url;
    int max_n_token = 1024;
    int max_frames = 20;
    int target_total_tokens = 0;  // 0 -> auto
};

struct VlEncodedChat {
    // text_parts.size() == media_items.size() + 1;
    // media_items[i] is placed strictly between text_parts[i] and text_parts[i+1].
    std::vector<std::string> text_parts;
    std::vector<VlMediaItem> media_items;
    std::string error;  // non-empty on invalid media block or forbidden literal placeholder injection
};

inline bool vl_check_no_placeholder(const std::string& s, const char* where, std::string& err) {
    static constexpr std::string_view kForbidden[] = {"[IMG]", "[IMG_BREAK]", "[IMG_END]"};
    for (const std::string_view ph : kForbidden) {
        if (s.find(ph) != std::string::npos) {
            err = std::string(where) + " contains forbidden image placeholder '" + std::string(ph) +
                  "'. Provide images via image_url/image/video_url content blocks.";
            return false;
        }
    }
    return true;
}

inline bool parse_vl_media_block(const ojson& b, VlMediaItem& item, std::string& err) {
    const std::string bt = b.value("type", std::string{});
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

inline VlEncodedChat encode_mistral_chat_impl(const ojson& messages, const ojson* tools,
                                              const ojson* response_format, const ChatEncodeOptions& opt,
                                              bool allow_media) {
    VlEncodedChat res;
    std::string out;
    if (opt.add_bos) out.append(kBosToken);

    auto fail = [&]() -> VlEncodedChat {
        res.text_parts.clear();
        res.media_items.clear();
        return res;
    };
    auto emit_media = [&](VlMediaItem item) {
        res.text_parts.push_back(std::move(out));
        out.clear();
        res.media_items.push_back(std::move(item));
    };
    auto append_checked = [&](const std::string& s, const char* where) -> bool {
        if (allow_media && !vl_check_no_placeholder(s, where, res.error)) return false;
        out.append(s);
        return true;
    };

    const auto norm = detail::normalize_v15_messages(messages, allow_media);
    const ojson effective_tools = filter_mistral_tools(tools, opt);

    // Collect leading system messages (merged via InstructRequestNormalizerV15) + tool-choice guidance.
    size_t idx = 0;
    std::string system_text;
    while (idx < norm.size() && norm[idx].role == detail::V15Role::System) {
        const std::string st = detail::chunks_to_plain_text(norm[idx].chunks);
        if (allow_media && !vl_check_no_placeholder(st, "system content", res.error)) return fail();
        if (!st.empty()) {
            if (!system_text.empty()) system_text.append("\n\n");
            system_text.append(st);
        }
        ++idx;
    }
    append_mistral_tool_choice_guidance(system_text, !effective_tools.empty(), opt);

    if (!system_text.empty()) {
        out.append(kSysOpen);
        out.append(system_text);
        out.append(kSysClose);
    }

    auto emit_tools_and_settings = [&]() {
        if (!effective_tools.empty()) {
            out.append(kToolsOpen);
            out.append(pyjson::dumps(effective_tools, /*strict_utf8=*/false));
            out.append(kToolsClose);
        }
        out.append(encode_model_settings(response_format, opt));
    };

    // Locate first user message (v15 places [AVAILABLE_TOOLS] + [MODEL_SETTINGS] right before first [INST]).
    size_t first_user_idx = norm.size();
    for (size_t k = idx; k < norm.size(); ++k) {
        if (norm[k].role == detail::V15Role::User) {
            first_user_idx = k;
            break;
        }
    }
    bool emitted_preamble = false;
    if (first_user_idx == norm.size()) {
        emit_tools_and_settings();
        emitted_preamble = true;
    }

    auto emit_chunks = [&](const std::vector<detail::V15Chunk>& chunks, const char* where,
                           bool strip_trailing_spaces_last) -> bool {
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const auto& ch = chunks[ci];
            if (ch.kind == detail::V15Chunk::Kind::Text) {
                std::string txt = ch.text;
                if (strip_trailing_spaces_last && ci + 1u == chunks.size()) {
                    while (!txt.empty() && txt.back() == ' ') txt.pop_back();
                }
                if (!append_checked(txt, where)) return false;
            } else if (ch.kind == detail::V15Chunk::Kind::Think) {
                if (!append_checked(std::string(kThinkOpen), where)) return false;
                if (!append_checked(ch.text, where)) return false;
                if (ch.closed) {
                    if (!append_checked(std::string(kThinkClose), where)) return false;
                }
            } else if (ch.kind == detail::V15Chunk::Kind::Media && allow_media) {
                VlMediaItem mi;
                if (!parse_vl_media_block(ch.media_block, mi, res.error)) return false;
                emit_media(std::move(mi));
            }
        }
        return true;
    };

    bool ends_with_prefix = false;
    for (size_t k = idx; k < norm.size(); ++k) {
        const auto& m = norm[k];
        if (k == first_user_idx && !emitted_preamble) {
            emit_tools_and_settings();
            emitted_preamble = true;
        }
        if (m.role == detail::V15Role::User) {
            out.append(kInstOpen);
            if (!emit_chunks(m.chunks, "user content", /*strip_trailing_spaces_last=*/false)) return fail();
            out.append(kInstClose);
        } else if (m.role == detail::V15Role::Assistant) {
            const bool is_final_prefix = m.prefix && (k + 1u == norm.size());
            if (!emit_chunks(m.chunks, "assistant content", is_final_prefix)) return fail();
            // Mistral v15 encode policy (user-approved): stop emitting `[CALL_ID]`; emit `[TOOL_CALLS]name[ARGS]pyjson`.
            for (const auto& tc : m.tool_calls) {
                out.append(kToolCalls);
                out.append(tc.name);
                out.append(kArgs);
                out.append(tc.arguments_json.empty() ? "{}" : tc.arguments_json);
            }
            if (is_final_prefix) {
                ends_with_prefix = true;
            } else {
                out.append(kEosToken);
            }
        } else if (m.role == detail::V15Role::Tool) {
            out.append(kToolResultsOpen);
            if (!emit_chunks(m.chunks, "tool content", /*strip_trailing_spaces_last=*/false)) return fail();
            out.append(kToolResultsClose);
        } else if (m.role == detail::V15Role::System) {
            out.append(kSysOpen);
            const std::string st = detail::chunks_to_plain_text(m.chunks);
            if (!append_checked(st, "system content")) return fail();
            out.append(kSysClose);
        }
    }

    if (opt.enable_thinking && !ends_with_prefix) {
        out.append(kThinkOpen);
    }
    res.text_parts.push_back(std::move(out));
    return res;
}

inline std::string encode_mistral_chat(const ojson& messages, const ojson* tools,
                                       const ojson* response_format, const ChatEncodeOptions& opt) {
    const VlEncodedChat enc = encode_mistral_chat_impl(messages, tools, response_format, opt, /*allow_media=*/false);
    return enc.text_parts.empty() ? std::string{} : enc.text_parts[0];
}

inline VlEncodedChat encode_mistral_chat_vl(const ojson& messages, const ojson* tools,
                                            const ojson* response_format, const ChatEncodeOptions& opt) {
    return encode_mistral_chat_impl(messages, tools, response_format, opt, /*allow_media=*/true);
}

// ---------------------------------------------------------------------------
// NC-3: 4-State Incremental Streaming Mistral v15 Parser
//   States: Content / Reasoning / ToolName (+ backward-compat ToolCallId) / ToolArgs
//   - Emits `on_tool_call_args` incrementally chunk-by-chunk (NEVER buffers until EOF).
//   - Falls back on first `{` in ToolName when model omits `[ARGS]`.
//   - Retains backward-compatible `[CALL_ID]` reading on decode.
//   - Holds back trailing ASCII whitespace in Reasoning/Content and drops it before
//     `[/THINK]` or `[TOOL_CALLS]`; flushes on EOF in Content when no tool calls occurred.
// ---------------------------------------------------------------------------
class MistralStreamParser {
public:
    struct Callbacks {
        std::function<bool(const std::string&)> on_reasoning;
        std::function<bool(const std::string&)> on_content;
        std::function<bool(size_t, const std::string&, const std::string&)> on_tool_call_start;
        std::function<bool(size_t, const std::string&)> on_tool_call_args;
    };

    MistralStreamParser(bool enable_thinking, bool parse_tools, uint64_t req_id,
                        Callbacks cb, size_t max_tool_calls = 0)
        : enable_thinking_(enable_thinking),
          parse_tools_(parse_tools),
          state_(enable_thinking ? State::Reasoning : State::Content),
          req_id_(req_id),
          max_tool_calls_(max_tool_calls),
          cb_(std::move(cb)) {}

    void push(std::string_view chunk) {
        if (!alive_ || chunk.empty() || state_ == State::DoneMaxCalls) return;
        buf_.append(chunk);
        drain(false);
    }

    void finish() {
        if (!alive_) return;
        drain(true);
        if (alive_) {
            if (state_ == State::Content && tc_emitted_ == 0u && !held_.empty()) {
                std::string h = std::move(held_);
                held_.clear();
                emit_text_direct(State::Content, h);
            } else if ((state_ == State::ToolName || state_ == State::ToolCallId) &&
                       !trim_ascii(cur_name_).empty()) {
                start_call();
            }
        }
        if (tc_emitted_ > 0u) calls_closed_ = true;
    }

    bool alive() const noexcept { return alive_; }
    bool calls_closed() const noexcept { return calls_closed_; }
    bool saw_tool_calls() const noexcept { return tc_emitted_ > 0u || calls_closed_; }

private:
    enum class State : uint8_t {
        Content,
        Reasoning,
        ToolName,
        ToolCallId,   // backward-compat substate when legacy `[CALL_ID]` precedes `[ARGS]` / `{`
        ToolArgs,
        DoneMaxCalls,
    };

    static bool is_ascii_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static std::string trim_ascii(std::string_view s) {
        size_t lo = 0, hi = s.size();
        while (lo < hi && is_ascii_ws(s[lo])) ++lo;
        while (hi > lo && is_ascii_ws(s[hi - 1u])) --hi;
        return std::string(s.substr(lo, hi - lo));
    }

    static size_t partial_tag_hold(std::string_view s, std::string_view tag) noexcept {
        const size_t lim = std::min(s.size(), tag.size() - 1u);
        for (size_t k = lim; k > 0; --k) {
            if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
        }
        return 0u;
    }

    void emit_text_direct(State st, const std::string& piece) {
        if (piece.empty() || !alive_) return;
        if (st == State::Reasoning) {
            if (cb_.on_reasoning) alive_ = cb_.on_reasoning(piece);
        } else {
            if (cb_.on_content) alive_ = cb_.on_content(piece);
        }
    }

    void emit_with_ws_hold(std::string_view seg) {
        if (seg.empty() || !alive_) return;
        size_t trim_end = seg.size();
        while (trim_end > 0u && is_ascii_ws(seg[trim_end - 1u])) --trim_end;
        if (trim_end == 0u) {
            held_.append(seg);
            return;
        }
        std::string piece = std::move(held_);
        held_.clear();
        piece.append(seg.data(), trim_end);
        held_.append(seg.data() + trim_end, seg.size() - trim_end);
        emit_text_direct(state_, piece);
    }

    void start_call() {
        if (max_tool_calls_ > 0u && tc_emitted_ >= max_tool_calls_) {
            state_ = State::DoneMaxCalls;
            calls_closed_ = true;
            cur_name_.clear();
            cur_call_id_.clear();
            return;
        }
        const std::string name = trim_ascii(cur_name_);
        std::string id = trim_ascii(cur_call_id_);
        if (id.empty()) {
            id = "call_" + std::to_string(req_id_) + "_" + std::to_string(tc_emitted_);
        }
        cur_name_.clear();
        cur_call_id_.clear();
        cur_tc_idx_ = tc_emitted_;
        ++tc_emitted_;
        if (cb_.on_tool_call_start) {
            alive_ = cb_.on_tool_call_start(cur_tc_idx_, id, name);
        }
    }

    void begin_next_tool_call() {
        if (max_tool_calls_ > 0u && tc_emitted_ >= max_tool_calls_) {
            state_ = State::DoneMaxCalls;
            calls_closed_ = true;
            buf_.clear();
            return;
        }
        cur_name_.clear();
        cur_call_id_.clear();
        state_ = State::ToolName;
    }

    void drain(bool eof) {
        while (alive_ && !buf_.empty() && state_ != State::DoneMaxCalls) {
            if (state_ == State::Reasoning) {
                if (!think_started_) {
                    if (buf_.size() < kThinkOpen.size()) {
                        if (kThinkOpen.substr(0, buf_.size()) == buf_ && !eof) break;
                        think_started_ = true;
                    } else {
                        if (buf_.compare(0, kThinkOpen.size(), kThinkOpen) == 0) {
                            buf_.erase(0, kThinkOpen.size());
                        }
                        think_started_ = true;
                        continue;
                    }
                }
                const size_t p_close = buf_.find(kThinkClose);
                const size_t p_tc = parse_tools_ ? buf_.find(kToolCalls) : std::string::npos;
                const size_t p_eos = buf_.find(kEosToken);
                size_t earliest = std::string::npos;
                int kind = 0;  // 1=ThinkClose, 2=ToolCalls, 3=Eos
                if (p_close != std::string::npos && p_close < earliest) { earliest = p_close; kind = 1; }
                if (p_tc != std::string::npos && p_tc < earliest) { earliest = p_tc; kind = 2; }
                if (p_eos != std::string::npos && p_eos < earliest) { earliest = p_eos; kind = 3; }

                if (kind != 0) {
                    if (earliest > 0u) emit_with_ws_hold(std::string_view(buf_).substr(0, earliest));
                    if (kind == 1) {
                        held_.clear();  // drop trailing reasoning whitespace before [/THINK]
                        buf_.erase(0, earliest + kThinkClose.size());
                        state_ = State::Content;
                    } else if (kind == 2) {
                        held_.clear();  // drop trailing reasoning whitespace before [TOOL_CALLS]
                        buf_.erase(0, earliest + kToolCalls.size());
                        begin_next_tool_call();
                    } else {
                        buf_.erase(0, earliest + kEosToken.size());
                    }
                    continue;
                }

                size_t hold = 0u;
                if (!eof) {
                    hold = std::max(hold, partial_tag_hold(buf_, kThinkClose));
                    if (parse_tools_) hold = std::max(hold, partial_tag_hold(buf_, kToolCalls));
                    hold = std::max(hold, partial_tag_hold(buf_, kEosToken));
                }
                if (buf_.size() > hold) {
                    const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0u) {
                        emit_with_ws_hold(std::string_view(buf_).substr(0, emit_n));
                        buf_.erase(0, emit_n);
                        continue;
                    }
                }
                break;
            }

            if (state_ == State::Content) {
                const size_t p_tc = parse_tools_ ? buf_.find(kToolCalls) : std::string::npos;
                const size_t p_think = enable_thinking_ ? buf_.find(kThinkOpen) : std::string::npos;
                const size_t p_eos = buf_.find(kEosToken);
                size_t earliest = std::string::npos;
                int kind = 0;  // 1=ToolCalls, 2=ThinkOpen, 3=Eos
                if (p_tc != std::string::npos && p_tc < earliest) { earliest = p_tc; kind = 1; }
                if (p_think != std::string::npos && p_think < earliest) { earliest = p_think; kind = 2; }
                if (p_eos != std::string::npos && p_eos < earliest) { earliest = p_eos; kind = 3; }

                if (kind != 0) {
                    if (earliest > 0u) emit_with_ws_hold(std::string_view(buf_).substr(0, earliest));
                    if (kind == 1) {
                        held_.clear();  // drop whitespace-only gap before [TOOL_CALLS]
                        buf_.erase(0, earliest + kToolCalls.size());
                        begin_next_tool_call();
                    } else if (kind == 2) {
                        if (!held_.empty() && tc_emitted_ == 0u) {
                            std::string h = std::move(held_);
                            held_.clear();
                            emit_text_direct(State::Content, h);
                        } else {
                            held_.clear();
                        }
                        buf_.erase(0, earliest + kThinkOpen.size());
                        think_started_ = true;
                        state_ = State::Reasoning;
                    } else {
                        buf_.erase(0, earliest + kEosToken.size());
                    }
                    continue;
                }

                size_t hold = 0u;
                if (!eof) {
                    if (parse_tools_) hold = std::max(hold, partial_tag_hold(buf_, kToolCalls));
                    if (enable_thinking_) hold = std::max(hold, partial_tag_hold(buf_, kThinkOpen));
                    hold = std::max(hold, partial_tag_hold(buf_, kEosToken));
                }
                if (buf_.size() > hold) {
                    const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0u) {
                        emit_with_ws_hold(std::string_view(buf_).substr(0, emit_n));
                        buf_.erase(0, emit_n);
                        continue;
                    }
                }
                break;
            }

            if (state_ == State::ToolName || state_ == State::ToolCallId) {
                const bool in_name = (state_ == State::ToolName);
                const size_t p_cid = in_name ? buf_.find(kCallId) : std::string::npos;
                const size_t p_args = buf_.find(kArgs);
                const size_t p_tc = buf_.find(kToolCalls);
                const size_t p_eos = buf_.find(kEosToken);
                const size_t p_brace = buf_.find('{');

                size_t earliest = std::string::npos;
                int kind = 0;  // 1=CallId, 2=Args, 3=BraceFallback, 4=NextToolCalls, 5=Eos
                if (p_cid != std::string::npos && p_cid < earliest) { earliest = p_cid; kind = 1; }
                if (p_args != std::string::npos && p_args < earliest) { earliest = p_args; kind = 2; }
                if (p_brace != std::string::npos && p_brace < earliest) { earliest = p_brace; kind = 3; }
                if (p_tc != std::string::npos && p_tc < earliest) { earliest = p_tc; kind = 4; }
                if (p_eos != std::string::npos && p_eos < earliest) { earliest = p_eos; kind = 5; }

                std::string& target = in_name ? cur_name_ : cur_call_id_;
                if (kind != 0) {
                    if (earliest > 0u) target.append(buf_, 0u, earliest);
                    if (kind == 1) {
                        buf_.erase(0, earliest + kCallId.size());
                        state_ = State::ToolCallId;
                    } else if (kind == 2) {
                        buf_.erase(0, earliest + kArgs.size());
                        start_call();
                        if (state_ != State::DoneMaxCalls) state_ = State::ToolArgs;
                    } else if (kind == 3) {
                        // Omitted `[ARGS]` fallback: `{` belongs to ToolArgs!
                        buf_.erase(0, earliest);
                        start_call();
                        if (state_ != State::DoneMaxCalls) state_ = State::ToolArgs;
                    } else if (kind == 4) {
                        buf_.erase(0, earliest + kToolCalls.size());
                        if (!trim_ascii(cur_name_).empty()) start_call();
                        if (state_ != State::DoneMaxCalls) begin_next_tool_call();
                    } else {
                        buf_.erase(0, earliest + kEosToken.size());
                        if (!trim_ascii(cur_name_).empty()) start_call();
                        if (state_ != State::DoneMaxCalls) state_ = State::Content;
                    }
                    continue;
                }

                size_t hold = 0u;
                if (!eof) {
                    if (in_name) hold = std::max(hold, partial_tag_hold(buf_, kCallId));
                    hold = std::max(hold, partial_tag_hold(buf_, kArgs));
                    hold = std::max(hold, partial_tag_hold(buf_, kToolCalls));
                    hold = std::max(hold, partial_tag_hold(buf_, kEosToken));
                }
                if (buf_.size() > hold) {
                    const size_t n = buf_.size() - hold;
                    target.append(buf_, 0u, n);
                    buf_.erase(0, n);
                    continue;
                }
                break;
            }

            if (state_ == State::ToolArgs) {
                const size_t p_tc = buf_.find(kToolCalls);
                const size_t p_eos = buf_.find(kEosToken);
                size_t earliest = std::string::npos;
                int kind = 0;  // 1=ToolCalls, 2=Eos
                if (p_tc != std::string::npos && p_tc < earliest) { earliest = p_tc; kind = 1; }
                if (p_eos != std::string::npos && p_eos < earliest) { earliest = p_eos; kind = 2; }

                if (kind != 0) {
                    if (earliest > 0u && cb_.on_tool_call_args) {
                        alive_ = cb_.on_tool_call_args(cur_tc_idx_, buf_.substr(0, earliest));
                    }
                    if (kind == 1) {
                        buf_.erase(0, earliest + kToolCalls.size());
                        begin_next_tool_call();
                    } else {
                        buf_.erase(0, earliest + kEosToken.size());
                    }
                    continue;
                }

                size_t hold = 0u;
                if (!eof) {
                    hold = std::max(hold, partial_tag_hold(buf_, kToolCalls));
                    hold = std::max(hold, partial_tag_hold(buf_, kEosToken));
                }
                if (buf_.size() > hold) {
                    const size_t emit_n = tool_format::utf8_safe_prefix_len(buf_, buf_.size() - hold);
                    if (emit_n > 0u) {
                        if (cb_.on_tool_call_args) {
                            alive_ = cb_.on_tool_call_args(cur_tc_idx_, buf_.substr(0, emit_n));
                        }
                        buf_.erase(0, emit_n);
                        continue;
                    }
                }
                break;
            }
        }
    }

    bool enable_thinking_ = false;
    bool parse_tools_ = false;
    State state_ = State::Content;
    bool think_started_ = false;
    bool alive_ = true;
    bool calls_closed_ = false;
    uint64_t req_id_ = 0;
    size_t max_tool_calls_ = 0;
    size_t tc_emitted_ = 0;
    size_t cur_tc_idx_ = 0;
    std::string held_;
    std::string cur_name_;
    std::string cur_call_id_;
    std::string buf_;
    Callbacks cb_;
};

// Non-streaming parser shares the exact same 4-state FSM and applies `pyjson::first_json_value`
// to strip trailing garbage after the first JSON value and canonicalize via `pyjson::dumps`.
inline ParsedCompletion parse_mistral_completion(std::string_view raw, bool enable_thinking,
                                                 bool parse_tools, uint64_t req_id = 0,
                                                 size_t max_tool_calls = 0) {
    ParsedCompletion out;
    std::vector<std::string> raw_args;
    MistralStreamParser sp(
        enable_thinking, parse_tools, req_id,
        {
            [&](const std::string& d) { out.reasoning_content.append(d); return true; },
            [&](const std::string& d) { out.content.append(d); return true; },
            [&](size_t idx, const std::string& id, const std::string& name) {
                if (idx >= out.tool_calls.size()) {
                    out.tool_calls.resize(idx + 1u);
                    raw_args.resize(idx + 1u);
                }
                out.tool_calls[idx].id = id;
                out.tool_calls[idx].name = name;
                return true;
            },
            [&](size_t idx, const std::string& a) {
                if (idx < raw_args.size()) raw_args[idx].append(a);
                return true;
            },
        },
        max_tool_calls);
    sp.push(raw);
    sp.finish();

    for (size_t i = 0; i < out.tool_calls.size(); ++i) {
        out.tool_calls[i].arguments_json = pyjson::first_json_value(raw_args[i]);
    }
    if (!out.tool_calls.empty()) {
        // Trim surrounding ASCII whitespace on content when tool calls are present (matches yage).
        size_t lo = 0, hi = out.content.size();
        while (lo < hi && (out.content[lo] == ' ' || out.content[lo] == '\t' ||
                           out.content[lo] == '\n' || out.content[lo] == '\r')) {
            ++lo;
        }
        while (hi > lo && (out.content[hi - 1u] == ' ' || out.content[hi - 1u] == '\t' ||
                           out.content[hi - 1u] == '\n' || out.content[hi - 1u] == '\r')) {
            --hi;
        }
        out.content = out.content.substr(lo, hi - lo);
    }
    out.calls_closed = !out.tool_calls.empty();
    return out;
}

}  // namespace g2m::mistral_codec
