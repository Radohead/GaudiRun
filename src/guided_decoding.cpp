#include "g2m/guided_decoding.hpp"
#include "g2m/tool_call_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <unordered_set>

namespace g2m {

namespace {

using ojson = nlohmann::ordered_json;

constexpr uint8_t kMaxWsCount = 8;
constexpr uint8_t kMaxAnyJsonDepth = 16;
constexpr uint8_t kMaxStructDepth = 32;
constexpr size_t kMaxActiveThreads = 64;
constexpr int kMaxRefDepth = 32;
constexpr int kMaxPropsPerObject = 128;
constexpr uint8_t kMaxNumLen = 64;
constexpr std::string_view kDsmlCallsOpen = tool_format::kCallsOpen;
constexpr std::string_view kDsmlCallsClose = tool_format::kCallsClose;
constexpr std::string_view kDsmlInvokeClose = tool_format::kInvokeClose;
constexpr std::string_view kDsmlParamClose = tool_format::kParamClose;

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline void hash_combine(uint64_t& h1, uint64_t& h2, uint64_t v) noexcept {
    const uint64_t x = v + 0x9e3779b97f4a7c15ull;
    h1 = (h1 ^ x) * 0xbf58476d1ce4e5b9ull;
    h1 ^= (h1 >> 30);
    h2 = (h2 + (x ^ (h2 >> 27))) * 0x94d049bb133111ebull;
    h2 ^= (h2 >> 31);
}

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline void set_byte_bit(uint64_t bm[4], uint8_t b) noexcept {
    bm[b >> 6] |= (1ull << (b & 63u));
}

inline void set_ws_bits(uint64_t bm[4]) noexcept {
    set_byte_bit(bm, ' ');
    set_byte_bit(bm, '\t');
    set_byte_bit(bm, '\n');
    set_byte_bit(bm, '\r');
}

inline void set_utf8_lead_and_ascii_bits(uint64_t bm[4], bool allow_quote, bool allow_bslash,
                                         bool allow_ctrl_ws) noexcept {
    if (allow_ctrl_ws) {
        set_byte_bit(bm, '\t');
        set_byte_bit(bm, '\n');
        set_byte_bit(bm, '\r');
    }
    for (int c = 0x20; c <= 0x7E; ++c) {
        if (!allow_quote && c == '"') continue;
        if (!allow_bslash && c == '\\') continue;
        set_byte_bit(bm, uint8_t(c));
    }
    for (int c = 0xC2; c <= 0xF4; ++c) {
        set_byte_bit(bm, uint8_t(c));
    }
}

// Validate a complete standalone UTF-8 byte sequence (RFC 3629 strict).
bool is_valid_standalone_utf8(std::string_view sv) noexcept {
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(sv[i]);
        if (b < 0x80u) {
            ++i;
        } else if (b >= 0xC2u && b <= 0xDFu) {
            if (i + 1 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            if (b1 < 0x80u || b1 > 0xBFu) return false;
            i += 2;
        } else if (b == 0xE0u) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            if (b1 < 0xA0u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu) return false;
            i += 3;
        } else if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu) return false;
            i += 3;
        } else if (b == 0xEDu) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            if (b1 < 0x80u || b1 > 0x9Fu || b2 < 0x80u || b2 > 0xBFu) return false;
            i += 3;
        } else if (b == 0xF0u) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(sv[i + 3]);
            if (b1 < 0x90u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu || b3 < 0x80u || b3 > 0xBFu) return false;
            i += 4;
        } else if (b >= 0xF1u && b <= 0xF3u) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(sv[i + 3]);
            if (b1 < 0x80u || b1 > 0xBFu || b2 < 0x80u || b2 > 0xBFu || b3 < 0x80u || b3 > 0xBFu) return false;
            i += 4;
        } else if (b == 0xF4u) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(sv[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(sv[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(sv[i + 3]);
            if (b1 < 0x80u || b1 > 0x8Fu || b2 < 0x80u || b2 > 0xBFu || b3 < 0x80u || b3 > 0xBFu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline bool advance_utf8_lead(uint8_t b, uint8_t& need, uint8_t& lo, uint8_t& hi) noexcept {
    if (b >= 0xC2u && b <= 0xDFu) {
        need = 1; lo = 0x80u; hi = 0xBFu; return true;
    }
    if (b == 0xE0u) {
        need = 2; lo = 0xA0u; hi = 0xBFu; return true;
    }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
        need = 2; lo = 0x80u; hi = 0xBFu; return true;
    }
    if (b == 0xEDu) {
        need = 2; lo = 0x80u; hi = 0x9Fu; return true;
    }
    if (b == 0xF0u) {
        need = 3; lo = 0x90u; hi = 0xBFu; return true;
    }
    if (b >= 0xF1u && b <= 0xF3u) {
        need = 3; lo = 0x80u; hi = 0xBFu; return true;
    }
    if (b == 0xF4u) {
        need = 3; lo = 0x80u; hi = 0x8Fu; return true;
    }
    return false;
}

// 128-bit mask for up to 128 object properties / tool parameters.
struct Mask128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const Mask128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Mask128& o) const noexcept { return !(*this == o); }
    bool empty() const noexcept { return lo == 0 && hi == 0; }
    void set(int idx) noexcept {
        if (idx >= 0 && idx < 64) lo |= (1ull << uint32_t(idx));
        else if (idx >= 64 && idx < 128) hi |= (1ull << uint32_t(idx - 64));
    }
    bool test(int idx) const noexcept {
        if (idx >= 0 && idx < 64) return ((lo >> uint32_t(idx)) & 1ull) != 0ull;
        if (idx >= 64 && idx < 128) return ((hi >> uint32_t(idx - 64)) & 1ull) != 0ull;
        return false;
    }
    void or_with(Mask128 o) noexcept {
        lo |= o.lo;
        hi |= o.hi;
    }
    bool contains_all(Mask128 req) const noexcept {
        return ((lo & req.lo) == req.lo) && ((hi & req.hi) == req.hi);
    }
    bool has_unseen(Mask128 seen) const noexcept {
        return ((lo & ~seen.lo) != 0ull) || ((hi & ~seen.hi) != 0ull);
    }
};

// Deterministic byte trie for O(1) multi-key / enum / DSML tag matching without NFA thread blowup!
struct ByteTrie {
    struct Edge {
        uint8_t byte = 0;
        uint32_t next = 0;
    };
    struct Node {
        std::vector<Edge> edges;
        Mask128 reachable{};     // OR of leaf indices reachable from this subtree (when masked)
        bool has_any_leaf = false;
        int32_t terminal_id = -1;  // >= 0 if a complete literal terminates here
    };

    std::vector<Node> nodes;
    bool use_mask_pruning = false;

    ByteTrie() { nodes.emplace_back(); }

    void add_literal(std::string_view lit, int32_t id, bool track_mask) {
        if (track_mask) use_mask_pruning = true;
        uint32_t cur = 0;
        nodes[cur].has_any_leaf = true;
        if (track_mask && id >= 0 && id < 128) nodes[cur].reachable.set(id);
        for (char ch : lit) {
            const uint8_t b = static_cast<uint8_t>(ch);
            uint32_t nxt = 0;
            bool found = false;
            for (const auto& e : nodes[cur].edges) {
                if (e.byte == b) {
                    nxt = e.next;
                    found = true;
                    break;
                }
            }
            if (!found) {
                nxt = uint32_t(nodes.size());
                nodes.emplace_back();
                nodes[cur].edges.push_back({b, nxt});
            }
            cur = nxt;
            nodes[cur].has_any_leaf = true;
            if (track_mask && id >= 0 && id < 128) nodes[cur].reachable.set(id);
        }
        if (nodes[cur].terminal_id < 0) {
            nodes[cur].terminal_id = id;
        }
    }

    int32_t find_child(uint32_t node_idx, uint8_t b, Mask128 seen) const noexcept {
        const auto& nd = nodes[node_idx];
        for (const auto& e : nd.edges) {
            if (e.byte == b) {
                if (use_mask_pruning && !nodes[e.next].reachable.has_unseen(seen)) {
                    return -1;
                }
                return int32_t(e.next);
            }
        }
        return -1;
    }

    bool can_terminate(uint32_t node_idx, Mask128 seen) const noexcept {
        const int32_t tid = nodes[node_idx].terminal_id;
        if (tid < 0) return false;
        if (use_mask_pruning && tid < 128 && seen.test(tid)) return false;
        return true;
    }

    void collect_next_bytes(uint32_t node_idx, Mask128 seen, uint64_t bm[4]) const noexcept {
        const auto& nd = nodes[node_idx];
        for (const auto& e : nd.edges) {
            if (use_mask_pruning && !nodes[e.next].reachable.has_unseen(seen)) continue;
            set_byte_bit(bm, e.byte);
        }
    }
};

struct SchemaNode {
    enum class Kind : uint8_t {
        AnyJson = 0,
        Null = 1,
        Bool = 2,
        Integer = 3,
        Number = 4,
        String = 5,
        Enum = 6,
        Array = 7,
        Object = 8,
        Union = 9,
    };

    struct Property {
        std::string name;
        int val_node = 0;
        bool required = false;
    };

    Kind kind = Kind::AnyJson;
    // String constraints
    int min_len = 0;
    int max_len = -1;
    // Array constraints
    int item_node = 0;
    int min_items = 0;
    int max_items = -1;
    // Object constraints
    std::vector<Property> props;
    Mask128 required_mask{};
    Mask128 all_props_mask{};
    int key_trie_id = -1;
    bool allow_additional = true;
    int additional_node = 0;
    std::set<std::string> declared_names;
    // Enum / Const
    int enum_trie_id = -1;
    // Union (anyOf / oneOf / type array)
    std::vector<int> alts;
};

struct DsmlToolParam {
    std::string name;
    bool is_raw_string = false;
    bool required = false;
    int val_node = 0;      // compiled SchemaNode for string="false"
    int enum_trie_id = -1; // optional unquoted enum trie for string="true"
};

struct DsmlToolDef {
    std::string name;
    std::vector<DsmlToolParam> params;
    Mask128 required_mask{};
    Mask128 all_params_mask{};
    int param_open_trie_id = -1;  // maps `<｜DSML｜ parameter name="P" string="true|false">` -> param_idx
    bool allow_additional = false;
    std::set<std::string> declared_param_names;
};

std::string json_quote_string(const std::string& s) {
    return ojson(s).dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace);
}

// Resolve a local JSON pointer like "#/$defs/Address" or "#/definitions/Node".
const ojson* resolve_json_ref(const ojson& root, const std::string& ref) {
    if (ref == "#") return &root;
    if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
    const ojson* cur = &root;
    size_t pos = 2;
    while (pos <= ref.size()) {
        size_t slash = ref.find('/', pos);
        if (slash == std::string::npos) slash = ref.size();
        std::string seg = ref.substr(pos, slash - pos);
        // RFC 6901 unescaping (~1 -> /, ~0 -> ~)
        std::string unesc;
        unesc.reserve(seg.size());
        for (size_t i = 0; i < seg.size(); ++i) {
            if (seg[i] == '~' && i + 1 < seg.size()) {
                if (seg[i + 1] == '1') { unesc.push_back('/'); ++i; continue; }
                if (seg[i + 1] == '0') { unesc.push_back('~'); ++i; continue; }
            }
            unesc.push_back(seg[i]);
        }
        if (cur->is_object() && cur->contains(unesc)) {
            cur = &((*cur)[unesc]);
        } else {
            return nullptr;
        }
        if (slash == ref.size()) break;
        pos = slash + 1;
    }
    return cur;
}

// Strip non-structural JSON Schema annotation/prose keys (description, title, examples, default, etc.)
// before serializing GuidedRequestSpec over the RPC wire and hashing into GuidedGrammarCache.
// Preserves user property names inside "properties" and definition names inside "$defs"/"definitions",
// as well as literal JSON values inside "const"/"enum".
ojson strip_non_structural_schema(const ojson& node, int depth = 0) {
    if (!node.is_object() || depth > 64) return node;
    ojson out = ojson::object();
    for (auto it = node.begin(); it != node.end(); ++it) {
        const std::string& k = it.key();
        if (k == "description" || k == "title" || k == "examples" || k == "example" ||
            k == "default" || k == "$comment" || k == "$schema" || k == "$id" ||
            k == "format" || k == "readOnly" || k == "writeOnly" || k == "deprecated" ||
            k == "contentEncoding" || k == "contentMediaType") {
            continue;
        }
        const ojson& v = it.value();
        if (k == "const" || k == "enum") {
            out[k] = v;
        } else if ((k == "properties" || k == "$defs" || k == "definitions") && v.is_object()) {
            ojson m = ojson::object();
            for (auto pit = v.begin(); pit != v.end(); ++pit) {
                m[pit.key()] = strip_non_structural_schema(pit.value(), depth + 1);
            }
            out[k] = std::move(m);
        } else if ((k == "anyOf" || k == "oneOf" || k == "allOf") && v.is_array()) {
            ojson arr = ojson::array();
            for (const auto& elem : v) {
                arr.push_back(strip_non_structural_schema(elem, depth + 1));
            }
            out[k] = std::move(arr);
        } else if ((k == "items" || k == "additionalProperties") && v.is_object()) {
            out[k] = strip_non_structural_schema(v, depth + 1);
        } else {
            out[k] = v;
        }
    }
    return out;
}

}  // namespace

// ============================================================================
// GuidedVocabIndex
// ============================================================================

void GuidedVocabIndex::build(const Tokenizer& tok, int32_t eot_override, int32_t think_end_override) {
    const size_t V = tok.vocab_size();
    std::vector<std::string> tb(V);
    std::vector<uint8_t> sp(V, 0);
    for (size_t i = 0; i < V; ++i) {
        const int32_t id = int32_t(i);
        sp[i] = tok.is_special(id) ? 1u : 0u;
        if (!sp[i]) {
            tb[i] = tok.token_bytes(id);
        }
    }
    const int32_t eot_id = (eot_override >= 0) ? eot_override : tok.token_id("<|EOT|>");
    const int32_t think_end_id = (think_end_override >= 0) ? think_end_override : tok.token_id("</think>");
    build_from_vocab(tb, sp, tok.eos_id(), eot_id, think_end_id);
}

void GuidedVocabIndex::build_from_vocab(const std::vector<std::string>& token_bytes,
                                        const std::vector<uint8_t>& is_special,
                                        int32_t eos_id, int32_t eot_id, int32_t think_end_id) {
    vocab_size_ = token_bytes.size();
    bitset_words_ = (vocab_size_ + 63u) / 64u;
    eos_id_ = eos_id;
    eot_id_ = eot_id;
    think_end_id_ = think_end_id;
    token_bytes_ = token_bytes;
    is_special_ = is_special;
    if (is_special_.size() < vocab_size_) is_special_.resize(vocab_size_, 0);

    for (auto& b : first_byte_buckets_) b.clear();
    pure_ws_tokens_.clear();
    for (auto& b : ws_then_byte_buckets_) b.clear();
    eos_mask_.assign(bitset_words_, 0ull);
    thinking_base_mask_.assign(bitset_words_, 0ull);
    thinking_disallowed_tokens_.clear();
    pure_ascii_str_mask_.assign(bitset_words_, 0ull);
    clean_str_cp_len_.assign(vocab_size_, 0u);
    str_complex_tokens_.clear();
    dsml_raw_str_safe_mask_.assign(bitset_words_, 0ull);
    dsml_raw_str_complex_tokens_.clear();

    auto set_bit = [](std::vector<uint64_t>& bm, int32_t id) {
        if (id >= 0) bm[size_t(id) >> 6] |= (1ull << (uint32_t(id) & 63u));
    };
    if (eos_id_ >= 0 && size_t(eos_id_) < vocab_size_) set_bit(eos_mask_, eos_id_);
    if (eot_id_ >= 0 && size_t(eot_id_) < vocab_size_) set_bit(eos_mask_, eot_id_);
    if (think_end_id_ >= 0 && size_t(think_end_id_) < vocab_size_) set_bit(thinking_base_mask_, think_end_id_);

    for (size_t i = 0; i < vocab_size_; ++i) {
        const int32_t id = int32_t(i);
        const bool is_te = (think_end_id_ >= 0 && id == think_end_id_);
        const bool is_sp_or_stop = is_special_[i] || is_stop_token(id);
        const auto& s = token_bytes_[i];
        if (!is_sp_or_stop && !s.empty()) {
            set_bit(thinking_base_mask_, id);
        } else if (!is_te) {
            thinking_disallowed_tokens_.push_back(id);
        }
        if (is_sp_or_stop) continue;
        if (s.empty()) continue;

        const uint8_t b0 = static_cast<uint8_t>(s[0]);
        first_byte_buckets_[b0].push_back(id);
        if (is_json_ws(b0)) {
            size_t k = 1;
            while (k < s.size() && is_json_ws(static_cast<uint8_t>(s[k]))) ++k;
            if (k == s.size()) {
                pure_ws_tokens_.push_back(id);
            } else {
                ws_then_byte_buckets_[static_cast<uint8_t>(s[k])].push_back(id);
            }
        }

        bool has_json_str_special = false;
        bool has_lt = false;
        bool has_bad_raw_ctrl = false;
        size_t cp_cnt = 0;
        for (char ch : s) {
            const uint8_t b = static_cast<uint8_t>(ch);
            if (b < 0x20u || b == 0x7Fu || b == '"' || b == '\\') {
                has_json_str_special = true;
            }
            if ((b & 0xC0u) != 0x80u) ++cp_cnt;
            if (b == '<') has_lt = true;
            if (b == 0x00u) has_bad_raw_ctrl = true;
        }
        const bool valid_utf8 = is_valid_standalone_utf8(s);
        clean_str_cp_len_[i] = uint16_t(std::min<size_t>(cp_cnt, 65535u));
        if (!has_json_str_special && valid_utf8) {
            set_bit(pure_ascii_str_mask_, id);
        } else {
            str_complex_tokens_.push_back(id);
        }

        if (!has_lt && !has_bad_raw_ctrl && valid_utf8) {
            set_bit(dsml_raw_str_safe_mask_, id);
        } else {
            dsml_raw_str_complex_tokens_.push_back(id);
        }
    }
}

size_t GuidedVocabIndex::memory_bytes() const noexcept {
    size_t tot = is_special_.capacity() +
                 clean_str_cp_len_.capacity() * sizeof(uint16_t) +
                 (eos_mask_.capacity() + thinking_base_mask_.capacity() +
                  pure_ascii_str_mask_.capacity() + dsml_raw_str_safe_mask_.capacity()) * sizeof(uint64_t) +
                 (thinking_disallowed_tokens_.capacity() + pure_ws_tokens_.capacity() +
                  str_complex_tokens_.capacity() + dsml_raw_str_complex_tokens_.capacity()) * sizeof(int32_t);
    for (const auto& s : token_bytes_) tot += sizeof(std::string) + s.capacity();
    for (const auto& b : first_byte_buckets_) tot += b.capacity() * sizeof(int32_t);
    for (const auto& b : ws_then_byte_buckets_) tot += b.capacity() * sizeof(int32_t);
    return tot;
}

// ============================================================================
// GuidedRequestSpec
// ============================================================================

bool GuidedRequestSpec::from_openai_request(const ojson* response_format,
                                            const ojson* tools,
                                            const std::string& tool_choice_mode,
                                            const std::string& forced_tool_name,
                                            bool parallel_tool_calls,
                                            bool enable_thinking,
                                            GuidedRequestSpec& out,
                                            std::string& err_msg) {
    out = GuidedRequestSpec{};
    out.enable_thinking = enable_thinking;
    out.parallel_tool_calls = parallel_tool_calls;
    out.tool_choice_mode = tool_choice_mode.empty() ? "auto" : tool_choice_mode;
    out.forced_tool_name = forced_tool_name;
    err_msg.clear();

    const bool has_tools = (tools != nullptr && tools->is_array() && !tools->empty() && out.tool_choice_mode != "none");
    const bool force_tools = has_tools && (out.tool_choice_mode == "required" || out.tool_choice_mode == "function");

    if (response_format && response_format->is_object() && !response_format->empty() && !force_tools) {
        const std::string rtype = response_format->value("type", std::string{});
        if (rtype.empty() || rtype == "text") {
            // Fall through to tools if present
        } else if (rtype == "json_object") {
            out.mode = Mode::JsonObject;
            return true;
        } else if (rtype == "json_schema") {
            if (!response_format->contains("json_schema") || !(*response_format)["json_schema"].is_object()) {
                err_msg = "response_format type='json_schema' requires a 'json_schema' object";
                return false;
            }
            const auto& js = (*response_format)["json_schema"];
            if (!js.contains("schema") || !js["schema"].is_object()) {
                err_msg = "response_format.json_schema must contain a 'schema' JSON object";
                return false;
            }
            out.mode = Mode::JsonSchema;
            out.schema_json = strip_non_structural_schema(js["schema"]);
            return true;
        } else {
            err_msg = "unsupported response_format.type '" + rtype + "' (expected text, json_object, or json_schema)";
            return false;
        }
    }

    if (has_tools) {
        ojson fns = tool_format::tools_from_openai_format(*tools);
        if (!fns.empty()) {
            ojson compact_fns = ojson::array();
            for (const auto& fn : fns) {
                if (!fn.is_object()) continue;
                const std::string tname = fn.value("name", std::string{});
                if (tname.empty()) continue;
                if (out.tool_choice_mode == "function" && !out.forced_tool_name.empty() &&
                    tname != out.forced_tool_name) {
                    continue;
                }
                ojson cf = ojson::object();
                cf["name"] = tname;
                if (fn.contains("parameters") && fn["parameters"].is_object()) {
                    cf["parameters"] = strip_non_structural_schema(fn["parameters"]);
                }
                compact_fns.push_back(std::move(cf));
            }
            if (out.tool_choice_mode == "function" && !out.forced_tool_name.empty() && compact_fns.empty()) {
                err_msg = "tool_choice function '" + out.forced_tool_name + "' not found in tools";
                return false;
            }
            if (!compact_fns.empty()) {
                out.mode = Mode::DsmlTools;
                out.tools_json = std::move(compact_fns);
                return true;
            }
        }
    }

    out.mode = Mode::None;
    return true;
}

std::string GuidedRequestSpec::serialize() const {
    if (mode == Mode::None) return {};
    ojson j;
    j["m"] = int(mode);
    j["th"] = enable_thinking ? 1 : 0;
    j["pt"] = parallel_tool_calls ? 1 : 0;
    if (mode == Mode::JsonSchema) {
        j["s"] = schema_json;
    } else if (mode == Mode::DsmlTools) {
        j["tc"] = tool_choice_mode;
        if (!forced_tool_name.empty()) j["fn"] = forced_tool_name;
        j["t"] = tools_json;
    }
    return j.dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace);
}

bool GuidedRequestSpec::deserialize(std::string_view wire, GuidedRequestSpec& out, std::string& err_msg) {
    out = GuidedRequestSpec{};
    err_msg.clear();
    if (wire.empty()) return true;
    try {
        ojson j = ojson::parse(wire);
        if (!j.is_object()) {
            err_msg = "invalid guided spec wire format";
            return false;
        }
        const int m = j.value("m", 0);
        if (m < 0 || m > 3) {
            err_msg = "invalid guided spec mode";
            return false;
        }
        out.mode = static_cast<Mode>(m);
        out.enable_thinking = (j.value("th", 0) != 0);
        out.parallel_tool_calls = (j.value("pt", 1) != 0);
        if (out.mode == Mode::JsonSchema) {
            if (!j.contains("s") || !j["s"].is_object()) {
                err_msg = "missing schema in guided spec";
                return false;
            }
            out.schema_json = j["s"];
        } else if (out.mode == Mode::DsmlTools) {
            out.tool_choice_mode = j.value("tc", std::string{"auto"});
            out.forced_tool_name = j.value("fn", std::string{});
            if (!j.contains("t") || !j["t"].is_array()) {
                err_msg = "missing tools in guided spec";
                return false;
            }
            out.tools_json = j["t"];
        }
        return true;
    } catch (const std::exception& e) {
        err_msg = std::string("failed to deserialize guided spec: ") + e.what();
        return false;
    }
}

// ============================================================================
// GuidedMaskCache & GuidedGrammarCache
// ============================================================================

GuidedMaskCache::MaskPtr GuidedMaskCache::find(Key k) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(k);
    if (it == map_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->second;
}

void GuidedMaskCache::insert(Key k, MaskPtr mask) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(k);
    if (it != map_.end()) {
        it->second->second = std::move(mask);
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    if (lru_.size() >= max_entries_ && !lru_.empty()) {
        map_.erase(lru_.back().first);
        lru_.pop_back();
    }
    lru_.emplace_front(k, std::move(mask));
    map_[k] = lru_.begin();
}

void GuidedMaskCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    map_.clear();
}

size_t GuidedMaskCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
}

bool GuidedGrammarCache::get_or_compile(std::string_view wire_spec,
                                        const GuidedVocabIndex& vocab,
                                        CompiledGuidedGrammar& out,
                                        std::string& err_msg) {
    const std::string key(wire_spec);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            out = it->second->second;
            return true;
        }
    }
    GuidedRequestSpec spec;
    if (!GuidedRequestSpec::deserialize(wire_spec, spec, err_msg)) return false;
    CompiledGuidedGrammar compiled;
    if (!CompiledGuidedGrammar::compile(spec, vocab, compiled, err_msg)) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            out = it->second->second;
            return true;
        }
        if (lru_.size() >= max_entries_ && !lru_.empty()) {
            map_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, compiled);
        map_[key] = lru_.begin();
    }
    out = std::move(compiled);
    return true;
}

void GuidedGrammarCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    map_.clear();
}

// ============================================================================
// CompiledGuidedGrammar::Impl
// ============================================================================

struct CompiledGuidedGrammar::Impl {
    GuidedRequestSpec::Mode mode = GuidedRequestSpec::Mode::None;
    bool enable_thinking = false;
    bool parallel_tool_calls = true;
    bool dsml_auto_mode = false;     // true when tool_choice == "auto"
    bool require_structured = true;  // true when EOS is disallowed before structured/tool completion

    int any_json_node = 0;
    int any_object_node = 0;
    int root_node = 0;

    std::vector<SchemaNode> nodes;
    std::vector<ByteTrie> tries;
    std::vector<std::string> literals;
    int lit_null = -1;
    int lit_true = -1;
    int lit_false = -1;
    int lit_calls_open = -1;
    int lit_calls_close = -1;
    int lit_invoke_close = -1;
    int lit_param_close = -1;

    // DSML Tool definitions
    std::vector<DsmlToolDef> tools;
    int tool_open_trie_id = -1;  // maps `<｜DSML｜ invoke name="X">` -> tool_idx

    int add_literal(std::string s) {
        for (size_t i = 0; i < literals.size(); ++i) {
            if (literals[i] == s) return int(i);
        }
        const int id = int(literals.size());
        literals.push_back(std::move(s));
        return id;
    }

    int add_trie(ByteTrie t) {
        const int id = int(tries.size());
        tries.push_back(std::move(t));
        return id;
    }

    int add_node(SchemaNode n) {
        const int id = int(nodes.size());
        nodes.push_back(std::move(n));
        return id;
    }

    int compile_schema_node(const ojson& sch, const ojson& root_doc, int depth,
                            std::unordered_map<std::string, int>& ref_memo,
                            std::unordered_set<std::string>& direct_refs,
                            std::string& err_msg) {
        if (depth > kMaxRefDepth) {
            err_msg = "JSON schema nesting/$ref depth exceeded limit (" + std::to_string(kMaxRefDepth) + ")";
            return -1;
        }
        if (!sch.is_object()) {
            err_msg = "JSON schema node must be an object";
            return -1;
        }

        // 1. $ref resolution with cycle-safe memoization (rejects non-productive direct/mutual/union cycles!)
        if (sch.contains("$ref") && sch["$ref"].is_string()) {
            const std::string ref = sch["$ref"].get<std::string>();
            if (direct_refs.count(ref) != 0) {
                err_msg = "cyclic non-productive JSON schema $ref: '" + ref + "'";
                return -1;
            }
            auto mit = ref_memo.find(ref);
            if (mit != ref_memo.end()) return mit->second;
            const ojson* target = resolve_json_ref(root_doc, ref);
            if (!target || !target->is_object()) {
                err_msg = "unresolvable JSON schema $ref: '" + ref + "'";
                return -1;
            }
            // Reserve a placeholder node slot first so productive recursive $ref points to its exact node ID!
            const int placeholder = add_node(SchemaNode{});
            ref_memo[ref] = placeholder;
            direct_refs.insert(ref);
            const int built = compile_schema_node(*target, root_doc, depth + 1, ref_memo, direct_refs, err_msg);
            direct_refs.erase(ref);
            if (built < 0) return -1;
            nodes[size_t(placeholder)] = nodes[size_t(built)];
            return placeholder;
        }

        // 2. const / enum
        if (sch.contains("const")) {
            ByteTrie bt;
            bt.add_literal(json_dump_exact(sch["const"]), 0, /*track_mask=*/false);
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Enum;
            sn.enum_trie_id = add_trie(std::move(bt));
            return add_node(std::move(sn));
        }
        if (sch.contains("enum")) {
            if (!sch["enum"].is_array() || sch["enum"].empty()) {
                err_msg = "JSON schema 'enum' must be a non-empty array";
                return -1;
            }
            ByteTrie bt;
            int idx = 0;
            for (const auto& ev : sch["enum"]) {
                bt.add_literal(json_dump_exact(ev), idx++, /*track_mask=*/false);
            }
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Enum;
            sn.enum_trie_id = add_trie(std::move(bt));
            return add_node(std::move(sn));
        }

        // 3. anyOf / oneOf
        for (const char* comb : {"anyOf", "oneOf"}) {
            if (sch.contains(comb)) {
                if (!sch[comb].is_array() || sch[comb].empty()) {
                    err_msg = std::string("JSON schema '") + comb + "' must be a non-empty array";
                    return -1;
                }
                SchemaNode sn;
                sn.kind = SchemaNode::Kind::Union;
                for (const auto& sub : sch[comb]) {
                    const int cid = compile_schema_node(sub, root_doc, depth + 1, ref_memo, direct_refs, err_msg);
                    if (cid < 0) return -1;
                    sn.alts.push_back(cid);
                }
                if (sn.alts.size() == 1) return sn.alts[0];
                return add_node(std::move(sn));
            }
        }

        // 3b. allOf (unwrap single-branch $ref wrappers, merge compatible object schemas, or fail-closed)
        if (sch.contains("allOf")) {
            if (!sch["allOf"].is_array() || sch["allOf"].empty()) {
                err_msg = "JSON schema 'allOf' must be a non-empty array";
                return -1;
            }
            auto has_structural_kw = [](const ojson& obj) noexcept -> bool {
                return obj.contains("type") || obj.contains("properties") || obj.contains("required") ||
                       obj.contains("additionalProperties") || obj.contains("items") ||
                       obj.contains("minItems") || obj.contains("maxItems") ||
                       obj.contains("minLength") || obj.contains("maxLength") ||
                       obj.contains("enum") || obj.contains("const") ||
                       obj.contains("anyOf") || obj.contains("oneOf") ||
                       obj.contains("allOf") || obj.contains("$ref") ||
                       obj.contains("minimum") || obj.contains("maximum") ||
                       obj.contains("exclusiveMinimum") || obj.contains("exclusiveMaximum") ||
                       obj.contains("pattern") || obj.contains("multipleOf");
            };
            ojson sch_without_allof = sch;
            sch_without_allof.erase("allOf");
            const bool has_sibling = has_structural_kw(sch_without_allof);
            if (!has_sibling && sch["allOf"].size() == 1) {
                return compile_schema_node(sch["allOf"][0], root_doc, depth + 1, ref_memo, direct_refs, err_msg);
            }

            std::vector<ojson> branches;
            std::unordered_set<std::string> seen_allof_refs = direct_refs;
            std::function<bool(const ojson&, int)> collect_branches = [&](const ojson& node, int d) -> bool {
                if (d > kMaxRefDepth) {
                    err_msg = "JSON schema 'allOf' nesting/$ref depth exceeded limit (" + std::to_string(kMaxRefDepth) + ")";
                    return false;
                }
                if (!node.is_object()) {
                    err_msg = "JSON schema 'allOf' entries must be objects";
                    return false;
                }
                if (node.contains("$ref") && node["$ref"].is_string()) {
                    const std::string ref = node["$ref"].get<std::string>();
                    if (seen_allof_refs.count(ref) != 0) {
                        err_msg = "cyclic non-productive JSON schema $ref inside 'allOf': '" + ref + "'";
                        return false;
                    }
                    const ojson* target = resolve_json_ref(root_doc, ref);
                    if (!target || !target->is_object()) {
                        err_msg = "unresolvable JSON schema $ref inside 'allOf': '" + ref + "'";
                        return false;
                    }
                    seen_allof_refs.insert(ref);
                    const bool ok = collect_branches(*target, d + 1);
                    seen_allof_refs.erase(ref);
                    if (!ok) return false;
                    if (node.size() > 1) {
                        ojson rem = node;
                        rem.erase("$ref");
                        // Ignore pure annotation siblings (description/title/default/examples) next to $ref.
                        if (has_structural_kw(rem) && !collect_branches(rem, d + 1)) return false;
                    }
                    return true;
                }
                if (node.contains("allOf")) {
                    if (!node["allOf"].is_array() || node["allOf"].empty()) {
                        err_msg = "JSON schema 'allOf' must be a non-empty array";
                        return false;
                    }
                    for (const auto& sub : node["allOf"]) {
                        if (!collect_branches(sub, d + 1)) return false;
                    }
                    ojson rem = node;
                    rem.erase("allOf");
                    if (has_structural_kw(rem)) branches.push_back(std::move(rem));
                    return true;
                }
                // Skip pure annotation/prose objects (e.g. {"description": "..."} in Draft-07 allOf $ref wrappers).
                if (has_structural_kw(node)) {
                    branches.push_back(node);
                }
                return true;
            };

            if (!collect_branches(sch, depth + 1)) return -1;
            if (branches.empty()) {
                err_msg = "JSON schema 'allOf' resolved to empty constraints";
                return -1;
            }
            if (branches.size() == 1) {
                return compile_schema_node(branches[0], root_doc, depth + 1, ref_memo, direct_refs, err_msg);
            }

            // Merge compatible object schemas; fail-closed on non-object or conflicting intersections.
            ojson merged = ojson::object();
            merged["type"] = "object";
            ojson merged_props = ojson::object();
            ojson merged_req = ojson::array();
            std::set<std::string> req_seen;
            bool ap_false = false;
            bool has_ap_obj = false;
            ojson ap_obj;

            for (const auto& br : branches) {
                if (br.contains("const") || br.contains("enum") || br.contains("anyOf") ||
                    br.contains("oneOf") || br.contains("items") || br.contains("minItems") ||
                    br.contains("maxItems") || br.contains("minLength") || br.contains("maxLength")) {
                    err_msg = "JSON schema 'allOf' intersection of non-object subschemas is not supported";
                    return -1;
                }
                if (br.contains("type")) {
                    if (!br["type"].is_string() || br["type"].get<std::string>() != "object") {
                        err_msg = "JSON schema 'allOf' intersection requires object subschemas";
                        return -1;
                    }
                }
                if (br.contains("properties")) {
                    if (!br["properties"].is_object()) {
                        err_msg = "JSON schema 'properties' must be an object";
                        return -1;
                    }
                    for (auto pit = br["properties"].begin(); pit != br["properties"].end(); ++pit) {
                        if (merged_props.contains(pit.key())) {
                            if (merged_props[pit.key()] != pit.value()) {
                                err_msg = "JSON schema 'allOf' has conflicting definitions for property '" + pit.key() + "'";
                                return -1;
                            }
                        } else {
                            merged_props[pit.key()] = pit.value();
                        }
                    }
                }
                if (br.contains("required")) {
                    if (!br["required"].is_array()) {
                        err_msg = "JSON schema 'required' must be an array of strings";
                        return -1;
                    }
                    for (const auto& r : br["required"]) {
                        if (!r.is_string()) {
                            err_msg = "JSON schema 'required' items must be strings";
                            return -1;
                        }
                        const std::string rs = r.get<std::string>();
                        if (req_seen.insert(rs).second) merged_req.push_back(rs);
                    }
                }
                if (br.contains("additionalProperties")) {
                    const auto& ap = br["additionalProperties"];
                    if (ap.is_boolean()) {
                        if (!ap.get<bool>()) ap_false = true;
                    } else if (ap.is_object()) {
                        if (has_ap_obj && ap_obj != ap) {
                            err_msg = "JSON schema 'allOf' has conflicting 'additionalProperties' schemas";
                            return -1;
                        }
                        has_ap_obj = true;
                        ap_obj = ap;
                    } else {
                        err_msg = "JSON schema 'additionalProperties' must be a boolean or object";
                        return -1;
                    }
                }
            }
            if (!merged_props.empty()) merged["properties"] = std::move(merged_props);
            if (!merged_req.empty()) merged["required"] = std::move(merged_req);
            if (ap_false) {
                merged["additionalProperties"] = false;
            } else if (has_ap_obj) {
                merged["additionalProperties"] = std::move(ap_obj);
            }
            return compile_schema_node(merged, root_doc, depth + 1, ref_memo, direct_refs, err_msg);
        }

        // 4. type array e.g. ["string", "null"]
        if (sch.contains("type") && sch["type"].is_array()) {
            if (sch["type"].empty()) {
                err_msg = "JSON schema 'type' array must not be empty";
                return -1;
            }
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Union;
            for (const auto& tv : sch["type"]) {
                if (!tv.is_string()) {
                    err_msg = "JSON schema 'type' array entries must be strings";
                    return -1;
                }
                ojson sub = sch;
                sub["type"] = tv.get<std::string>();
                const int cid = compile_schema_node(sub, root_doc, depth + 1, ref_memo, direct_refs, err_msg);
                if (cid < 0) return -1;
                sn.alts.push_back(cid);
            }
            if (sn.alts.size() == 1) return sn.alts[0];
            return add_node(std::move(sn));
        }

        // 5. Explicit or inferred single type
        std::string tp;
        if (sch.contains("type")) {
            if (!sch["type"].is_string()) {
                err_msg = "JSON schema 'type' must be a string or array of strings";
                return -1;
            }
            tp = sch["type"].get<std::string>();
        } else if (sch.contains("properties") || sch.contains("required") || sch.contains("additionalProperties")) {
            tp = "object";
        } else if (sch.contains("items") || sch.contains("minItems") || sch.contains("maxItems")) {
            tp = "array";
        } else {
            return any_json_node;
        }

        if (tp == "null") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Null;
            return add_node(std::move(sn));
        }
        if (tp == "boolean") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Bool;
            return add_node(std::move(sn));
        }
        if (tp == "integer") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Integer;
            return add_node(std::move(sn));
        }
        if (tp == "number") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Number;
            return add_node(std::move(sn));
        }
        if (tp == "string") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::String;
            if (sch.contains("minLength") && sch["minLength"].is_number_integer()) {
                sn.min_len = std::max(0, sch["minLength"].get<int>());
            }
            if (sch.contains("maxLength") && sch["maxLength"].is_number_integer()) {
                sn.max_len = sch["maxLength"].get<int>();
                if (sn.max_len < sn.min_len) {
                    err_msg = "JSON schema string maxLength < minLength";
                    return -1;
                }
            }
            return add_node(std::move(sn));
        }
        if (tp == "array") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Array;
            sn.item_node = any_json_node;
            if (sch.contains("items") && sch["items"].is_object()) {
                std::unordered_set<std::string> child_direct_refs;  // productive Array boundary resets direct cycle guard
                const int iid = compile_schema_node(sch["items"], root_doc, depth + 1, ref_memo, child_direct_refs, err_msg);
                if (iid < 0) return -1;
                sn.item_node = iid;
            }
            if (sch.contains("minItems") && sch["minItems"].is_number_integer()) {
                sn.min_items = std::max(0, sch["minItems"].get<int>());
            }
            if (sch.contains("maxItems") && sch["maxItems"].is_number_integer()) {
                sn.max_items = sch["maxItems"].get<int>();
                if (sn.max_items < 0 || sn.max_items < sn.min_items) {
                    err_msg = "JSON schema array maxItems < minItems";
                    return -1;
                }
            }
            return add_node(std::move(sn));
        }
        if (tp == "object") {
            SchemaNode sn;
            sn.kind = SchemaNode::Kind::Object;
            sn.allow_additional = true;
            sn.additional_node = any_json_node;

            if (sch.contains("additionalProperties")) {
                const auto& ap = sch["additionalProperties"];
                if (ap.is_boolean()) {
                    sn.allow_additional = ap.get<bool>();
                } else if (ap.is_object()) {
                    sn.allow_additional = true;
                    std::unordered_set<std::string> child_direct_refs;  // productive Object boundary
                    const int aid = compile_schema_node(ap, root_doc, depth + 1, ref_memo, child_direct_refs, err_msg);
                    if (aid < 0) return -1;
                    sn.additional_node = aid;
                }
            }

            std::set<std::string> req_set;
            if (sch.contains("required")) {
                if (!sch["required"].is_array()) {
                    err_msg = "JSON schema 'required' must be an array of strings";
                    return -1;
                }
                for (const auto& r : sch["required"]) {
                    if (!r.is_string()) {
                        err_msg = "JSON schema 'required' items must be strings";
                        return -1;
                    }
                    req_set.insert(r.get<std::string>());
                }
            }

            if (sch.contains("properties")) {
                if (!sch["properties"].is_object()) {
                    err_msg = "JSON schema 'properties' must be an object";
                    return -1;
                }
                for (auto it = sch["properties"].begin(); it != sch["properties"].end(); ++it) {
                    if (int(sn.props.size()) >= kMaxPropsPerObject) {
                        err_msg = "JSON schema object exceeds maximum 128 properties";
                        return -1;
                    }
                    std::unordered_set<std::string> child_direct_refs;  // productive Object boundary
                    const int vid = compile_schema_node(it.value(), root_doc, depth + 1, ref_memo, child_direct_refs, err_msg);
                    if (vid < 0) return -1;
                    SchemaNode::Property prop;
                    prop.name = it.key();
                    prop.val_node = vid;
                    prop.required = (req_set.count(prop.name) != 0);
                    sn.declared_names.insert(prop.name);
                    sn.props.push_back(std::move(prop));
                }
            }

            // Handle required keys not listed in `properties`
            for (const auto& rk : req_set) {
                if (sn.declared_names.count(rk) != 0) continue;
                if (!sn.allow_additional) {
                    err_msg = "required property '" + rk + "' not declared in properties while additionalProperties=false";
                    return -1;
                }
                if (int(sn.props.size()) >= kMaxPropsPerObject) {
                    err_msg = "JSON schema object exceeds maximum 128 properties";
                    return -1;
                }
                SchemaNode::Property prop;
                prop.name = rk;
                prop.val_node = sn.additional_node;
                prop.required = true;
                sn.declared_names.insert(rk);
                sn.props.push_back(std::move(prop));
            }

            ByteTrie kt;
            for (int i = 0; i < int(sn.props.size()); ++i) {
                sn.all_props_mask.set(i);
                if (sn.props[size_t(i)].required) sn.required_mask.set(i);
                kt.add_literal(json_quote_string(sn.props[size_t(i)].name), i, /*track_mask=*/true);
            }
            if (!sn.props.empty()) {
                sn.key_trie_id = add_trie(std::move(kt));
            }
            return add_node(std::move(sn));
        }

        err_msg = "unsupported JSON schema type: '" + tp + "'";
        return -1;
    }

    static std::string json_dump_exact(const ojson& v) {
        return v.dump(-1, ' ', /*ensure_ascii=*/false, nlohmann::json::error_handler_t::replace);
    }
};

bool CompiledGuidedGrammar::compile(const GuidedRequestSpec& spec,
                                    const GuidedVocabIndex& vocab,
                                    CompiledGuidedGrammar& out,
                                    std::string& err_msg) {
    out = CompiledGuidedGrammar{};
    err_msg.clear();
    if (!spec.active()) return true;
    if (!vocab.ready()) {
        err_msg = "guided vocab index is not initialized";
        return false;
    }

    auto g = std::make_shared<Impl>();
    g->mode = spec.mode;
    g->enable_thinking = spec.enable_thinking;
    g->parallel_tool_calls = spec.parallel_tool_calls;

    g->lit_null = g->add_literal("null");
    g->lit_true = g->add_literal("true");
    g->lit_false = g->add_literal("false");
    g->lit_calls_open = g->add_literal(std::string(kDsmlCallsOpen));
    g->lit_calls_close = g->add_literal(std::string(kDsmlCallsClose));
    g->lit_invoke_close = g->add_literal(std::string(kDsmlInvokeClose));
    g->lit_param_close = g->add_literal(std::string(kDsmlParamClose));

    // Built-in node 0: AnyJson
    {
        SchemaNode any;
        any.kind = SchemaNode::Kind::AnyJson;
        g->any_json_node = g->add_node(std::move(any));
    }
    // Built-in node 1: AnyObject (used by json_object & AnyJson object expansion)
    {
        SchemaNode obj;
        obj.kind = SchemaNode::Kind::Object;
        obj.allow_additional = true;
        obj.additional_node = g->any_json_node;
        g->any_object_node = g->add_node(std::move(obj));
    }

    if (spec.mode == GuidedRequestSpec::Mode::JsonObject) {
        g->require_structured = true;
        g->root_node = g->any_object_node;
    } else if (spec.mode == GuidedRequestSpec::Mode::JsonSchema) {
        g->require_structured = true;
        std::unordered_map<std::string, int> ref_memo;
        std::unordered_set<std::string> direct_refs;
        const int rid = g->compile_schema_node(spec.schema_json, spec.schema_json, 0, ref_memo, direct_refs, err_msg);
        if (rid < 0) return false;
        g->root_node = rid;
    } else if (spec.mode == GuidedRequestSpec::Mode::DsmlTools) {
        g->dsml_auto_mode = (spec.tool_choice_mode == "auto");
        g->require_structured = !g->dsml_auto_mode;
        if (!spec.tools_json.is_array() || spec.tools_json.empty()) {
            err_msg = "DSML tools mode requires non-empty tools list";
            return false;
        }
        ByteTrie tool_trie;
        for (const auto& fn : spec.tools_json) {
            if (!fn.is_object()) continue;
            const std::string tname = fn.value("name", std::string{});
            if (tname.empty()) continue;
            if (spec.tool_choice_mode == "function" && tname != spec.forced_tool_name) {
                continue;
            }
            DsmlToolDef td;
            td.name = tname;
            td.allow_additional = false;

            const ojson* params_sch =
                (fn.contains("parameters") && fn["parameters"].is_object()) ? &fn["parameters"] : nullptr;
            if (params_sch) {
                if (params_sch->contains("additionalProperties")) {
                    const auto& ap = (*params_sch)["additionalProperties"];
                    td.allow_additional = !ap.is_boolean() || ap.get<bool>();
                } else if (!params_sch->contains("properties") || (*params_sch)["properties"].empty()) {
                    td.allow_additional = true;
                }
                std::set<std::string> req_set;
                if (params_sch->contains("required") && (*params_sch)["required"].is_array()) {
                    for (const auto& r : (*params_sch)["required"]) {
                        if (r.is_string()) req_set.insert(r.get<std::string>());
                    }
                }
                if (params_sch->contains("properties") && (*params_sch)["properties"].is_object()) {
                    for (auto it = (*params_sch)["properties"].begin(); it != (*params_sch)["properties"].end(); ++it) {
                        if (int(td.params.size()) >= kMaxPropsPerObject) {
                            err_msg = "DSML tool '" + tname + "' parameters exceed maximum " +
                                      std::to_string(kMaxPropsPerObject) + " properties";
                            return false;
                        }
                        DsmlToolParam tp;
                        tp.name = it.key();
                        tp.required = (req_set.count(tp.name) != 0);
                        const ojson& ps = it.value();
                        if (ps.is_object() && ps.contains("type") && ps["type"].is_string() &&
                            ps["type"].get<std::string>() == "string") {
                            tp.is_raw_string = true;
                            if (ps.contains("const") && ps["const"].is_string()) {
                                ByteTrie et;
                                et.add_literal(ps["const"].get<std::string>(), 0, /*track_mask=*/false);
                                tp.enum_trie_id = g->add_trie(std::move(et));
                            } else if (ps.contains("enum") && ps["enum"].is_array() && !ps["enum"].empty()) {
                                ByteTrie et;
                                int eidx = 0;
                                bool all_str = true;
                                for (const auto& ev : ps["enum"]) {
                                    if (!ev.is_string()) { all_str = false; break; }
                                    et.add_literal(ev.get<std::string>(), eidx++, /*track_mask=*/false);
                                }
                                if (all_str && eidx > 0) {
                                    tp.enum_trie_id = g->add_trie(std::move(et));
                                }
                            }
                        } else {
                            tp.is_raw_string = false;
                            std::unordered_map<std::string, int> rm;
                            std::unordered_set<std::string> dr;
                            std::string pe;
                            const int vid = ps.is_object()
                                                ? g->compile_schema_node(ps, *params_sch, 0, rm, dr, pe)
                                                : g->any_json_node;
                            tp.val_node = (vid >= 0) ? vid : g->any_json_node;
                        }
                        td.declared_param_names.insert(tp.name);
                        td.params.push_back(std::move(tp));
                    }
                }
                for (const auto& rk : req_set) {
                    if (td.declared_param_names.count(rk) != 0) continue;
                    if (int(td.params.size()) >= kMaxPropsPerObject) {
                        err_msg = "DSML tool '" + tname + "' required parameters exceed maximum " +
                                  std::to_string(kMaxPropsPerObject) + " properties";
                        return false;
                    }
                    DsmlToolParam tp;
                    tp.name = rk;
                    tp.is_raw_string = true;
                    tp.required = true;
                    td.declared_param_names.insert(rk);
                    td.params.push_back(std::move(tp));
                }
            } else {
                td.allow_additional = true;
            }

            ByteTrie pt;
            for (int i = 0; i < int(td.params.size()); ++i) {
                td.all_params_mask.set(i);
                if (td.params[size_t(i)].required) td.required_mask.set(i);
                std::string tag = "<｜DSML｜ parameter name=\"";
                tag += td.params[size_t(i)].name;
                tag += "\" string=\"";
                tag += td.params[size_t(i)].is_raw_string ? "true" : "false";
                tag += "\">";
                pt.add_literal(tag, i, /*track_mask=*/true);
            }
            if (!td.params.empty()) {
                td.param_open_trie_id = g->add_trie(std::move(pt));
            }
            const int tidx = int(g->tools.size());
            std::string inv_tag = "<｜DSML｜ invoke name=\"" + td.name + "\">";
            tool_trie.add_literal(inv_tag, tidx, /*track_mask=*/false);
            g->tools.push_back(std::move(td));
        }
        if (g->tools.empty()) {
            err_msg = "no matching tool found for tool_choice='" + spec.tool_choice_mode + "'";
            return false;
        }
        g->tool_open_trie_id = g->add_trie(std::move(tool_trie));
    }

    const std::string wire = spec.serialize();
    uint64_t h = 0x47324d4755494445ull;
    for (char ch : wire) h = mix64(h ^ uint64_t(static_cast<uint8_t>(ch)));
    out.impl = std::move(g);
    out.mask_cache = std::make_shared<GuidedMaskCache>(512);
    out.grammar_hash = h;
    return true;
}

// ============================================================================
// Byte-Level NFA-over-PDA Execution Engine
// ============================================================================

namespace {

enum class FrameKind : uint8_t {
    Literal = 0,
    Trie = 1,
    JsonString = 2,
    JsonNumber = 3,
    JsonArray = 4,
    JsonObject = 5,
    DsmlCalls = 6,
    DsmlInvoke = 7,
    DsmlRawStr = 8,
    DsmlDynParamOpen = 9,
};

struct PdaFrame {
    FrameKind kind = FrameKind::Literal;
    uint8_t sub = 0;
    uint8_t aux0 = 0;       // utf8_need / ws / is_int / calls_emitted / kmp_matched / depth
    uint8_t aux1 = 0;       // utf8_lo / hex_rem / num_len
    uint8_t aux2 = 0;       // utf8_hi / is_raw_dyn
    uint8_t depth = 0;      // AnyJson nesting depth
    int32_t id = 0;         // lit_id / trie_id / node_id / tool_idx
    uint32_t pos = 0;       // byte pos in lit / trie_node / elem_cnt / cp_count
    int32_t active_idx = -1; // active_prop / active_param / forbid_keys_node
    Mask128 seen{};         // seen_mask for JsonObject / DsmlInvoke / Trie pruning
    std::string key_buf;    // only used when forbid_keys_node >= 0 (rare: additionalProperties + declared props)

    bool operator==(const PdaFrame& o) const noexcept {
        return kind == o.kind && sub == o.sub && aux0 == o.aux0 && aux1 == o.aux1 &&
               aux2 == o.aux2 && depth == o.depth && id == o.id && pos == o.pos &&
               active_idx == o.active_idx && seen == o.seen && key_buf == o.key_buf;
    }

    void hash_into(uint64_t& h1, uint64_t& h2) const noexcept {
        const uint64_t packed = uint64_t(kind) | (uint64_t(sub) << 8) | (uint64_t(aux0) << 16) |
                                (uint64_t(aux1) << 24) | (uint64_t(aux2) << 32) | (uint64_t(depth) << 40);
        hash_combine(h1, h2, packed);
        hash_combine(h1, h2, (uint64_t(uint32_t(id)) << 32) | uint64_t(pos));
        hash_combine(h1, h2, uint64_t(uint32_t(active_idx)));
        if (!seen.empty()) {
            hash_combine(h1, h2, seen.lo);
            hash_combine(h1, h2, seen.hi);
        }
        if (!key_buf.empty()) {
            for (char c : key_buf) hash_combine(h1, h2, uint64_t(static_cast<uint8_t>(c)));
        }
    }
};

enum class TopMode : uint8_t {
    Thinking = 0,
    DsmlAutoFree = 1,
    ActivePda = 2,
    Done = 3,
};

struct PdaThread {
    TopMode mode = TopMode::ActivePda;
    uint8_t ws_cnt = 0;
    uint8_t auto_match = 0;  // KMP match progress for `<｜DSML｜ calls>` in DsmlAutoFree
    std::vector<PdaFrame> stack;

    bool operator==(const PdaThread& o) const noexcept {
        return mode == o.mode && ws_cnt == o.ws_cnt && auto_match == o.auto_match && stack == o.stack;
    }

    GuidedMaskCache::Key hash() const noexcept {
        uint64_t h1 = 0x5044415448524431ull;
        uint64_t h2 = 0x9e3779b97f4a7c15ull;
        hash_combine(h1, h2, uint64_t(mode) | (uint64_t(ws_cnt) << 8) | (uint64_t(auto_match) << 16) |
                                 (uint64_t(stack.size()) << 32));
        for (const auto& f : stack) f.hash_into(h1, h2);
        return {h1, h2};
    }
};

using GImpl = CompiledGuidedGrammar::Impl;

PdaFrame make_lit_frame(int lit_id) {
    PdaFrame f;
    f.kind = FrameKind::Literal;
    f.id = lit_id;
    return f;
}

PdaFrame make_trie_frame(int trie_id, Mask128 seen = {}) {
    PdaFrame f;
    f.kind = FrameKind::Trie;
    f.id = trie_id;
    f.pos = 0;
    f.seen = seen;
    return f;
}

PdaFrame make_str_frame(int node_id, int forbid_keys_node = -1) {
    PdaFrame f;
    f.kind = FrameKind::JsonString;
    f.id = node_id;
    f.active_idx = forbid_keys_node;
    return f;
}

PdaFrame make_num_frame(bool is_int) {
    PdaFrame f;
    f.kind = FrameKind::JsonNumber;
    f.aux0 = is_int ? 1 : 0;
    return f;
}

PdaFrame make_arr_frame(int node_id, uint8_t depth) {
    PdaFrame f;
    f.kind = FrameKind::JsonArray;
    f.id = node_id;
    f.depth = depth;
    return f;
}

PdaFrame make_obj_frame(int node_id, uint8_t depth) {
    PdaFrame f;
    f.kind = FrameKind::JsonObject;
    f.id = node_id;
    f.depth = depth;
    return f;
}

// Expand a SchemaNode into one or more concrete starter PdaThreads (handles Union & AnyJson cleanly).
void expand_value_node(const GImpl& g, const PdaThread& base, int node_id, uint8_t depth,
                       std::vector<PdaThread>& out, int rec_guard = 0) {
    if (rec_guard > 16 || out.size() >= kMaxActiveThreads) return;
    const auto& sn = g.nodes[size_t(node_id)];
    switch (sn.kind) {
        case SchemaNode::Kind::AnyJson: {
            // Primitives: null, true, false, string, number
            {
                PdaThread t = base;
                t.stack.push_back(make_lit_frame(g.lit_null));
                out.push_back(std::move(t));
            }
            {
                PdaThread t = base;
                t.stack.push_back(make_lit_frame(g.lit_true));
                out.push_back(std::move(t));
            }
            {
                PdaThread t = base;
                t.stack.push_back(make_lit_frame(g.lit_false));
                out.push_back(std::move(t));
            }
            {
                PdaThread t = base;
                t.stack.push_back(make_str_frame(-1, -1));
                out.push_back(std::move(t));
            }
            {
                PdaThread t = base;
                t.stack.push_back(make_num_frame(/*is_int=*/false));
                out.push_back(std::move(t));
            }
            if (depth < kMaxAnyJsonDepth) {
                {
                    PdaThread t = base;
                    PdaFrame af = make_arr_frame(-1, uint8_t(depth + 1));
                    t.stack.push_back(std::move(af));
                    out.push_back(std::move(t));
                }
                {
                    PdaThread t = base;
                    t.stack.push_back(make_obj_frame(g.any_object_node, uint8_t(depth + 1)));
                    out.push_back(std::move(t));
                }
            }
            break;
        }
        case SchemaNode::Kind::Null: {
            PdaThread t = base;
            t.stack.push_back(make_lit_frame(g.lit_null));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Bool: {
            {
                PdaThread t = base;
                t.stack.push_back(make_lit_frame(g.lit_true));
                out.push_back(std::move(t));
            }
            {
                PdaThread t = base;
                t.stack.push_back(make_lit_frame(g.lit_false));
                out.push_back(std::move(t));
            }
            break;
        }
        case SchemaNode::Kind::Integer: {
            PdaThread t = base;
            t.stack.push_back(make_num_frame(/*is_int=*/true));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Number: {
            PdaThread t = base;
            t.stack.push_back(make_num_frame(/*is_int=*/false));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::String: {
            PdaThread t = base;
            t.stack.push_back(make_str_frame(node_id, -1));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Enum: {
            PdaThread t = base;
            t.stack.push_back(make_trie_frame(sn.enum_trie_id));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Array: {
            PdaThread t = base;
            t.stack.push_back(make_arr_frame(node_id, depth));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Object: {
            PdaThread t = base;
            t.stack.push_back(make_obj_frame(node_id, depth));
            out.push_back(std::move(t));
            break;
        }
        case SchemaNode::Kind::Union: {
            bool has_non_container = false;
            if (depth >= kMaxStructDepth) {
                for (int alt : sn.alts) {
                    const auto ak = g.nodes[size_t(alt)].kind;
                    if (ak != SchemaNode::Kind::Object && ak != SchemaNode::Kind::Array && ak != SchemaNode::Kind::Union) {
                        has_non_container = true;
                        break;
                    }
                }
            }
            for (int alt : sn.alts) {
                if (depth >= kMaxStructDepth && has_non_container) {
                    const auto ak = g.nodes[size_t(alt)].kind;
                    if (ak == SchemaNode::Kind::Object || ak == SchemaNode::Kind::Array) continue;
                }
                expand_value_node(g, base, alt, depth, out, rec_guard + 1);
            }
            break;
        }
    }
}

void push_initial_after_think(const GImpl& g, std::vector<PdaThread>& out) {
    if (g.mode == GuidedRequestSpec::Mode::JsonObject || g.mode == GuidedRequestSpec::Mode::JsonSchema) {
        PdaThread base;
        base.mode = TopMode::ActivePda;
        expand_value_node(g, base, g.root_node, 0, out);
    } else if (g.mode == GuidedRequestSpec::Mode::DsmlTools) {
        if (g.dsml_auto_mode) {
            PdaThread t;
            t.mode = TopMode::DsmlAutoFree;
            out.push_back(std::move(t));
        } else {
            PdaThread t;
            t.mode = TopMode::ActivePda;
            PdaFrame cf;
            cf.kind = FrameKind::DsmlCalls;
            cf.sub = 0;  // expect `<｜DSML｜ calls>`
            t.stack.push_back(std::move(cf));
            out.push_back(std::move(t));
        }
    }
}

// Pop top completed frame and notify its parent (may expand into multiple threads on value push!).
void on_child_done(const GImpl& g, PdaThread st, int32_t result_id, std::vector<PdaThread>& out) {
    st.ws_cnt = 0;
    if (st.stack.empty()) {
        st.mode = TopMode::Done;
        out.push_back(std::move(st));
        return;
    }
    PdaFrame& par = st.stack.back();
    switch (par.kind) {
        case FrameKind::JsonArray: {
            // Child element finished!
            const int min_it = (par.id >= 0) ? g.nodes[size_t(par.id)].min_items : 0;
            const int max_it = (par.id >= 0) ? g.nodes[size_t(par.id)].max_items : -1;
            if (max_it >= 0) {
                if (int(par.pos) < max_it) ++par.pos;
            } else {
                if (int(par.pos) < min_it) ++par.pos;
            }
            par.sub = 3;  // ArrAfterElem
            out.push_back(std::move(st));
            break;
        }
        case FrameKind::JsonObject: {
            if (par.sub == 2) {
                // Key finished!
                if (result_id >= 0) {
                    par.active_idx = result_id;
                    par.seen.set(result_id);
                } else {
                    par.active_idx = -1;  // additional property
                }
                par.sub = 3;  // Expect ':'
                out.push_back(std::move(st));
            } else if (par.sub == 5) {
                // Value finished!
                par.active_idx = -1;
                par.sub = 6;  // After value: ',' or '}'
                out.push_back(std::move(st));
            }
            break;
        }
        case FrameKind::DsmlCalls: {
            if (par.sub == 1) {
                par.sub = 2;  // Inside <｜DSML｜ calls>
                out.push_back(std::move(st));
            } else if (par.sub == 3) {
                // `<｜DSML｜ invoke name="X">` finished with tool_idx = result_id
                par.sub = 4;
                PdaFrame inv;
                inv.kind = FrameKind::DsmlInvoke;
                inv.id = result_id;
                inv.sub = 0;
                st.stack.push_back(std::move(inv));
                out.push_back(std::move(st));
            } else if (par.sub == 4) {
                // Invoke body finished
                if (par.aux0 < 2) ++par.aux0;
                par.sub = 2;
                out.push_back(std::move(st));
            } else if (par.sub == 5) {
                // `</｜DSML｜ calls>` finished -> done!
                st.stack.pop_back();
                on_child_done(g, std::move(st), 0, out);
            }
            break;
        }
        case FrameKind::DsmlInvoke: {
            const auto& td = g.tools[size_t(par.id)];
            if (par.sub == 1) {
                // Declared param open tag finished with param_idx = result_id
                par.active_idx = result_id;
                par.seen.set(result_id);
                const auto& prm = td.params[size_t(result_id)];
                if (prm.is_raw_string && prm.enum_trie_id >= 0) {
                    par.sub = 2;  // wait for enum string, then match `</｜DSML｜ parameter>`
                    st.stack.push_back(make_trie_frame(prm.enum_trie_id));
                    out.push_back(std::move(st));
                } else if (prm.is_raw_string) {
                    par.sub = 5;  // DsmlRawStr consumes `</｜DSML｜ parameter>` itself and returns to sub=0!
                    PdaFrame rs;
                    rs.kind = FrameKind::DsmlRawStr;
                    st.stack.push_back(std::move(rs));
                    out.push_back(std::move(st));
                } else {
                    par.sub = 2;  // wait for JSON Schema value, then match `</｜DSML｜ parameter>`
                    expand_value_node(g, st, prm.val_node, 0, out);
                }
            } else if (par.sub == 6) {
                // Dynamic additional param open tag finished; result_id: 1=string="true", 0=string="false"
                if (result_id != 0) {
                    par.sub = 5;
                    PdaFrame rs;
                    rs.kind = FrameKind::DsmlRawStr;
                    st.stack.push_back(std::move(rs));
                    out.push_back(std::move(st));
                } else {
                    par.sub = 2;
                    expand_value_node(g, st, g.any_json_node, 0, out);
                }
            } else if (par.sub == 2) {
                // Param value finished -> now expect optional ws + `</｜DSML｜ parameter>`
                par.sub = 3;
                out.push_back(std::move(st));
            } else if (par.sub == 3) {
                // `</｜DSML｜ parameter>` finished -> back to invoke body!
                par.sub = 0;
                par.active_idx = -1;
                out.push_back(std::move(st));
            } else if (par.sub == 5) {
                // DsmlRawStr already consumed `</｜DSML｜ parameter>` -> back to invoke body!
                par.sub = 0;
                par.active_idx = -1;
                out.push_back(std::move(st));
            } else if (par.sub == 4) {
                // `</｜DSML｜ invoke>` finished!
                st.stack.pop_back();
                on_child_done(g, std::move(st), 0, out);
            }
            break;
        }
        default:
            out.push_back(std::move(st));
            break;
    }
}

void dedup_threads(std::vector<PdaThread>& threads) {
    if (threads.size() <= 1) return;
    std::vector<PdaThread> uniq;
    uniq.reserve(std::min(threads.size(), kMaxActiveThreads));
    for (auto& t : threads) {
        bool dup = false;
        for (const auto& u : uniq) {
            if (u == t) { dup = true; break; }
        }
        if (!dup) {
            uniq.push_back(std::move(t));
            if (uniq.size() >= kMaxActiveThreads) break;
        }
    }
    threads.swap(uniq);
}

bool json_unescape_simple_matches(const std::string& raw_body, const std::set<std::string>& declared) {
    if (declared.count(raw_body) != 0) return true;
    if (raw_body.find('\\') == std::string::npos) return false;
    try {
        const std::string quoted = "\"" + raw_body + "\"";
        const std::string unesc = ojson::parse(quoted).get<std::string>();
        return declared.count(unesc) != 0;
    } catch (...) {
        return false;
    }
}

inline bool allows_val_leading_ws(const PdaThread& cur) noexcept {
    if (cur.stack.size() == 1) return true;
    if (cur.stack.size() >= 2) {
        const auto& par = cur.stack[cur.stack.size() - 2];
        if (par.kind == FrameKind::DsmlInvoke && par.sub == 2) return true;
    }
    return false;
}

// Advance ONE PdaThread by ONE raw byte `b` (appends 0+ successor threads to `out`).
void step_thread_byte(const GImpl& g, const PdaThread& cur, uint8_t b, std::vector<PdaThread>& out, int eps_depth = 0) {
    if (eps_depth > 12 || out.size() >= kMaxActiveThreads) return;

    if (cur.mode == TopMode::Thinking) {
        // Free reasoning bytes until `</think>` token (handled at token level in step_token)
        out.push_back(cur);
        return;
    }
    if (cur.mode == TopMode::DsmlAutoFree) {
        PdaThread nxt = cur;
        uint8_t m = cur.auto_match;
        if (b == static_cast<uint8_t>(kDsmlCallsOpen[m])) {
            ++m;
        } else if (b == static_cast<uint8_t>(kDsmlCallsOpen[0])) {
            m = 1;
        } else {
            m = 0;
        }
        if (m == kDsmlCallsOpen.size()) {
            // Entered `<｜DSML｜ calls>`! Snap immediately into strict DSML Calls mode!
            nxt.mode = TopMode::ActivePda;
            nxt.auto_match = 0;
            nxt.ws_cnt = 0;
            PdaFrame cf;
            cf.kind = FrameKind::DsmlCalls;
            cf.sub = 2;  // already consumed `<｜DSML｜ calls>`!
            nxt.stack.push_back(std::move(cf));
            out.push_back(std::move(nxt));
        } else {
            nxt.auto_match = m;
            out.push_back(std::move(nxt));
        }
        return;
    }
    if (cur.mode == TopMode::Done) {
        // Allow up to 2 trailing whitespace bytes after complete JSON / DSML before EOS
        if (is_json_ws(b) && cur.ws_cnt < 2) {
            PdaThread nxt = cur;
            ++nxt.ws_cnt;
            out.push_back(std::move(nxt));
        }
        return;
    }
    if (cur.stack.empty()) return;

    const PdaFrame& top = cur.stack.back();
    switch (top.kind) {
        case FrameKind::Literal: {
            const std::string& lit = g.literals[size_t(top.id)];
            // Allow leading whitespace ONLY at root or DSML JSON-parameter value start
            if (top.pos == 0 && is_json_ws(b) && cur.ws_cnt < kMaxWsCount && allows_val_leading_ws(cur)) {
                PdaThread nxt = cur;
                ++nxt.ws_cnt;
                out.push_back(std::move(nxt));
                break;
            }
            if (top.pos < lit.size() && b == static_cast<uint8_t>(lit[top.pos])) {
                PdaThread nxt = cur;
                nxt.ws_cnt = 0;
                ++nxt.stack.back().pos;
                if (nxt.stack.back().pos == lit.size()) {
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), 0, out);
                } else {
                    out.push_back(std::move(nxt));
                }
            }
            break;
        }
        case FrameKind::Trie: {
            const ByteTrie& tr = g.tries[size_t(top.id)];
            // Leading whitespace allowed at root or DSML JSON-parameter value start before an enum value
            if (top.pos == 0 && !tr.use_mask_pruning && is_json_ws(b) && cur.ws_cnt < kMaxWsCount &&
                allows_val_leading_ws(cur)) {
                PdaThread nxt = cur;
                ++nxt.ws_cnt;
                out.push_back(std::move(nxt));
                break;
            }
            // Epsilon-finish if already at a terminal node (including empty-string literal at node 0 or prefix of longer enum!)
            if (tr.can_terminate(top.pos, top.seen)) {
                const int32_t tid = tr.nodes[top.pos].terminal_id;
                PdaThread fin = cur;
                fin.stack.pop_back();
                std::vector<PdaThread> popped;
                on_child_done(g, std::move(fin), tid, popped);
                for (const auto& pt : popped) {
                    step_thread_byte(g, pt, b, out, eps_depth + 1);
                }
            }
            const int32_t child = tr.find_child(top.pos, b, top.seen);
            if (child >= 0) {
                PdaThread nxt = cur;
                nxt.ws_cnt = 0;
                nxt.stack.back().pos = uint32_t(child);
                const bool is_term = tr.can_terminate(uint32_t(child), top.seen);
                const bool has_more = !tr.nodes[size_t(child)].edges.empty();
                if (is_term && !has_more) {
                    // Leaf terminal: pop immediately!
                    const int32_t tid = tr.nodes[size_t(child)].terminal_id;
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), tid, out);
                } else {
                    // Either internal node, or terminal with longer extensions (next byte handles epsilon-pop)
                    out.push_back(std::move(nxt));
                }
            }
            break;
        }
        case FrameKind::JsonString: {
            const int min_l = (top.id >= 0) ? g.nodes[size_t(top.id)].min_len : 0;
            const int max_l = (top.id >= 0) ? g.nodes[size_t(top.id)].max_len : -1;
            const bool track_len = (min_l > 0 || max_l >= 0);
            if (top.sub == 0) {
                if (is_json_ws(b) && cur.ws_cnt < kMaxWsCount && allows_val_leading_ws(cur)) {
                    PdaThread nxt = cur;
                    ++nxt.ws_cnt;
                    out.push_back(std::move(nxt));
                    break;
                }
                if (b == '"') {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 1;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 1) {
                if (top.aux0 > 0) {
                    // UTF-8 continuation byte
                    if (b >= top.aux1 && b <= top.aux2) {
                        PdaThread nxt = cur;
                        auto& nf = nxt.stack.back();
                        --nf.aux0;
                        nf.aux1 = 0x80u;
                        nf.aux2 = 0xBFu;
                        if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back(char(b));
                        if (nf.aux0 == 0 && track_len) {
                            if (max_l >= 0 || int(nf.pos) < min_l) ++nf.pos;
                        }
                        out.push_back(std::move(nxt));
                    }
                } else {
                    if (b == '"') {
                        if (int(top.pos) >= min_l) {
                            bool forbidden = false;
                            if (top.active_idx >= 0) {
                                forbidden = json_unescape_simple_matches(
                                    top.key_buf, g.nodes[size_t(top.active_idx)].declared_names);
                            }
                            if (!forbidden) {
                                PdaThread nxt = cur;
                                nxt.stack.pop_back();
                                on_child_done(g, std::move(nxt), -1, out);
                            }
                        }
                    } else if (b == '\\') {
                        if (max_l < 0 || int(top.pos) < max_l) {
                            PdaThread nxt = cur;
                            auto& nf = nxt.stack.back();
                            nf.sub = 2;
                            if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back('\\');
                            out.push_back(std::move(nxt));
                        }
                    } else if (b >= 0x20u && b <= 0x7Eu) {
                        if (max_l < 0 || int(top.pos) < max_l) {
                            PdaThread nxt = cur;
                            auto& nf = nxt.stack.back();
                            if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back(char(b));
                            if (track_len && (max_l >= 0 || int(nf.pos) < min_l)) ++nf.pos;
                            out.push_back(std::move(nxt));
                        }
                    } else if (b >= 0xC2u && b <= 0xF4u) {
                        uint8_t need = 0, lo = 0, hi = 0;
                        if ((max_l < 0 || int(top.pos) < max_l) && advance_utf8_lead(b, need, lo, hi)) {
                            PdaThread nxt = cur;
                            auto& nf = nxt.stack.back();
                            nf.aux0 = need;
                            nf.aux1 = lo;
                            nf.aux2 = hi;
                            if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back(char(b));
                            out.push_back(std::move(nxt));
                        }
                    }
                }
            } else if (top.sub == 2) {
                // Escape char after '\\'
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    PdaThread nxt = cur;
                    auto& nf = nxt.stack.back();
                    nf.sub = 1;
                    if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back(char(b));
                    if (track_len && (max_l >= 0 || int(nf.pos) < min_l)) ++nf.pos;
                    out.push_back(std::move(nxt));
                } else if (b == 'u') {
                    PdaThread nxt = cur;
                    auto& nf = nxt.stack.back();
                    nf.sub = 3;
                    nf.aux1 = 4;  // 4 hex digits
                    if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back('u');
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 3) {
                if (is_hex_digit(b)) {
                    PdaThread nxt = cur;
                    auto& nf = nxt.stack.back();
                    --nf.aux1;
                    if (nf.active_idx >= 0 && nf.key_buf.size() < 128) nf.key_buf.push_back(char(b));
                    if (nf.aux1 == 0) {
                        nf.sub = 1;
                        if (track_len && (max_l >= 0 || int(nf.pos) < min_l)) ++nf.pos;
                    }
                    out.push_back(std::move(nxt));
                }
            }
            break;
        }
        case FrameKind::JsonNumber: {
            const bool is_int = (top.aux0 != 0);
            const bool can_finish = (top.sub == 2 || top.sub == 3 || top.sub == 5 || top.sub == 8);
            if (can_finish) {
                PdaThread fin = cur;
                fin.stack.pop_back();
                std::vector<PdaThread> popped;
                on_child_done(g, std::move(fin), 0, popped);
                for (const auto& pt : popped) {
                    step_thread_byte(g, pt, b, out, eps_depth + 1);
                }
            }
            if (top.sub == 0 && is_json_ws(b) && cur.ws_cnt < kMaxWsCount && allows_val_leading_ws(cur)) {
                PdaThread nxt = cur;
                ++nxt.ws_cnt;
                out.push_back(std::move(nxt));
                break;
            }
            if (top.aux1 >= kMaxNumLen) break;
            auto emit_num = [&](uint8_t next_sub) {
                PdaThread nxt = cur;
                nxt.ws_cnt = 0;
                nxt.stack.back().sub = next_sub;
                if (nxt.stack.back().aux1 < kMaxNumLen) ++nxt.stack.back().aux1;
                out.push_back(std::move(nxt));
            };
            // Ensure non-finishing transitions ('-', '.', 'e'/'E', exponent sign) ALWAYS retain enough
            // kMaxNumLen budget to emit at least one finishing digit (prevents dead-end truncated numbers!).
            const bool can_need1 = (int(top.aux1) + 1 < int(kMaxNumLen));
            const bool can_need2 = (int(top.aux1) + 2 < int(kMaxNumLen));
            if (top.sub == 0) {
                if (b == '-' && can_need1) emit_num(1);
                else if (b == '0') emit_num(2);
                else if (b >= '1' && b <= '9') emit_num(3);
            } else if (top.sub == 1) {
                if (b == '0') emit_num(2);
                else if (b >= '1' && b <= '9') emit_num(3);
            } else if (top.sub == 2) {
                if (!is_int && b == '.' && can_need1) emit_num(4);
                else if (!is_int && (b == 'e' || b == 'E') && can_need2) emit_num(6);
            } else if (top.sub == 3) {
                if (b >= '0' && b <= '9') emit_num(3);
                else if (!is_int && b == '.' && can_need1) emit_num(4);
                else if (!is_int && (b == 'e' || b == 'E') && can_need2) emit_num(6);
            } else if (top.sub == 4) {
                if (b >= '0' && b <= '9') emit_num(5);
            } else if (top.sub == 5) {
                if (b >= '0' && b <= '9') emit_num(5);
                else if ((b == 'e' || b == 'E') && can_need2) emit_num(6);
            } else if (top.sub == 6) {
                if ((b == '+' || b == '-') && can_need1) emit_num(7);
                else if (b >= '0' && b <= '9') emit_num(8);
            } else if (top.sub == 7) {
                if (b >= '0' && b <= '9') emit_num(8);
            } else if (top.sub == 8) {
                if (b >= '0' && b <= '9') emit_num(8);
            }
            break;
        }
        case FrameKind::JsonArray: {
            const int item_node = (top.id >= 0) ? g.nodes[size_t(top.id)].item_node : g.any_json_node;
            const int min_it = (top.id >= 0) ? g.nodes[size_t(top.id)].min_items : 0;
            const int max_it = (top.id >= 0) ? g.nodes[size_t(top.id)].max_items : -1;
            if (is_json_ws(b)) {
                if (cur.ws_cnt < kMaxWsCount) {
                    PdaThread nxt = cur;
                    ++nxt.ws_cnt;
                    out.push_back(std::move(nxt));
                }
                break;
            }
            if (top.sub == 0) {
                if (b == '[') {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 1;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 1) {
                if (b == ']' && min_it == 0) {
                    PdaThread nxt = cur;
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), 0, out);
                }
                if (max_it < 0 || int(top.pos) < max_it) {
                    PdaThread base = cur;
                    base.ws_cnt = 0;
                    base.stack.back().sub = 2;
                    const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                    std::vector<PdaThread> expanded;
                    expand_value_node(g, base, item_node, child_depth, expanded);
                    for (const auto& et : expanded) {
                        step_thread_byte(g, et, b, out, eps_depth + 1);
                    }
                }
            } else if (top.sub == 3) {
                if (b == ']' && int(top.pos) >= min_it) {
                    PdaThread nxt = cur;
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), 0, out);
                } else if (b == ',' && (max_it < 0 || int(top.pos) < max_it)) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 4;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 4) {
                PdaThread base = cur;
                base.ws_cnt = 0;
                base.stack.back().sub = 2;
                const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                std::vector<PdaThread> expanded;
                expand_value_node(g, base, item_node, child_depth, expanded);
                for (const auto& et : expanded) {
                    step_thread_byte(g, et, b, out, eps_depth + 1);
                }
            }
            break;
        }
        case FrameKind::JsonObject: {
            const auto& sn = g.nodes[size_t(top.id)];
            if (is_json_ws(b)) {
                if (cur.ws_cnt < kMaxWsCount) {
                    PdaThread nxt = cur;
                    ++nxt.ws_cnt;
                    out.push_back(std::move(nxt));
                }
                break;
            }
            auto start_key = [&]() {
                // 1. Declared unseen properties via deterministic ByteTrie
                if (sn.key_trie_id >= 0 && sn.all_props_mask.has_unseen(top.seen)) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 2;
                    nxt.stack.push_back(make_trie_frame(sn.key_trie_id, top.seen));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
                // 2. Arbitrary additional property key string (if additionalProperties allowed)
                if (sn.allow_additional) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 2;
                    const int forbid_node = sn.props.empty() ? -1 : top.id;
                    nxt.stack.push_back(make_str_frame(-1, forbid_node));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
            };
            if (top.sub == 0) {
                if (b == '{') {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 1;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 1) {
                if (b == '}' && top.seen.contains_all(sn.required_mask)) {
                    PdaThread nxt = cur;
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), 0, out);
                }
                if (b == '"') start_key();
            } else if (top.sub == 3) {
                if (b == ':') {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 4;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 4) {
                const int vnode = (top.active_idx >= 0) ? sn.props[size_t(top.active_idx)].val_node : sn.additional_node;
                PdaThread base = cur;
                base.ws_cnt = 0;
                base.stack.back().sub = 5;
                const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                std::vector<PdaThread> expanded;
                expand_value_node(g, base, vnode, child_depth, expanded);
                for (const auto& et : expanded) {
                    step_thread_byte(g, et, b, out, eps_depth + 1);
                }
            } else if (top.sub == 6) {
                if (b == '}' && top.seen.contains_all(sn.required_mask)) {
                    PdaThread nxt = cur;
                    nxt.stack.pop_back();
                    on_child_done(g, std::move(nxt), 0, out);
                } else if (b == ',' && (sn.allow_additional || sn.all_props_mask.has_unseen(top.seen))) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 7;
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 7) {
                if (b == '"') start_key();
            }
            break;
        }
        case FrameKind::DsmlCalls: {
            if (is_json_ws(b)) {
                if (cur.ws_cnt < 4) {
                    PdaThread nxt = cur;
                    ++nxt.ws_cnt;
                    out.push_back(std::move(nxt));
                }
                break;
            }
            if (top.sub == 0) {
                PdaThread nxt = cur;
                nxt.ws_cnt = 0;
                nxt.stack.back().sub = 1;
                nxt.stack.push_back(make_lit_frame(g.lit_calls_open));
                step_thread_byte(g, nxt, b, out, eps_depth + 1);
            } else if (top.sub == 2) {
                if (top.aux0 == 0 || g.parallel_tool_calls) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 3;
                    nxt.stack.push_back(make_trie_frame(g.tool_open_trie_id));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
                if (top.aux0 >= 1) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 5;
                    nxt.stack.push_back(make_lit_frame(g.lit_calls_close));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
            }
            break;
        }
        case FrameKind::DsmlInvoke: {
            const auto& td = g.tools[size_t(top.id)];
            if (is_json_ws(b)) {
                if (cur.ws_cnt < 4) {
                    PdaThread nxt = cur;
                    ++nxt.ws_cnt;
                    out.push_back(std::move(nxt));
                }
                break;
            }
            if (top.sub == 0) {
                if (td.param_open_trie_id >= 0 && td.all_params_mask.has_unseen(top.seen)) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 1;
                    nxt.stack.push_back(make_trie_frame(td.param_open_trie_id, top.seen));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
                if (td.allow_additional) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 6;
                    PdaFrame dp;
                    dp.kind = FrameKind::DsmlDynParamOpen;
                    dp.id = top.id;
                    nxt.stack.push_back(std::move(dp));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
                if (top.seen.contains_all(td.required_mask)) {
                    PdaThread nxt = cur;
                    nxt.ws_cnt = 0;
                    nxt.stack.back().sub = 4;
                    nxt.stack.push_back(make_lit_frame(g.lit_invoke_close));
                    step_thread_byte(g, nxt, b, out, eps_depth + 1);
                }
            } else if (top.sub == 3) {
                // Match `</｜DSML｜ parameter>`
                PdaThread nxt = cur;
                nxt.ws_cnt = 0;
                nxt.stack.push_back(make_lit_frame(g.lit_param_close));
                step_thread_byte(g, nxt, b, out, eps_depth + 1);
            }
            break;
        }
        case FrameKind::DsmlDynParamOpen: {
            // Matches `<｜DSML｜ parameter name="<NAME>" string="true|false">`
            static constexpr std::string_view kPfx = "<｜DSML｜ parameter name=\"";
            static constexpr std::string_view kMidT = "\" string=\"true\">";
            static constexpr std::string_view kMidF = "\" string=\"false\">";
            if (top.sub == 0) {
                if (top.pos < kPfx.size() && b == static_cast<uint8_t>(kPfx[top.pos])) {
                    PdaThread nxt = cur;
                    ++nxt.stack.back().pos;
                    if (nxt.stack.back().pos == kPfx.size()) {
                        nxt.stack.back().sub = 1;
                        nxt.stack.back().pos = 0;
                    }
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 1) {
                // Parameter name chars (1..64 printable ASCII excluding '"' '<' '>')
                if (b == '"' && top.pos >= 1) {
                    const auto& td = g.tools[size_t(top.id)];
                    if (td.declared_param_names.count(top.key_buf) == 0) {
                        // Branch to string="true"> and string="false">
                        for (int is_str = 0; is_str <= 1; ++is_str) {
                            PdaThread nxt = cur;
                            nxt.stack.back().sub = 2;
                            nxt.stack.back().aux2 = uint8_t(is_str);
                            nxt.stack.back().pos = 1;  // already matched '"'
                            nxt.stack.back().key_buf.clear();
                            out.push_back(std::move(nxt));
                        }
                    }
                } else if (b >= 0x21u && b <= 0x7Eu && b != '"' && b != '<' && b != '>' && top.pos < 64) {
                    PdaThread nxt = cur;
                    ++nxt.stack.back().pos;
                    nxt.stack.back().key_buf.push_back(char(b));
                    out.push_back(std::move(nxt));
                }
            } else if (top.sub == 2) {
                const std::string_view tail = (top.aux2 != 0) ? kMidT : kMidF;
                if (top.pos < tail.size() && b == static_cast<uint8_t>(tail[top.pos])) {
                    PdaThread nxt = cur;
                    ++nxt.stack.back().pos;
                    if (nxt.stack.back().pos == tail.size()) {
                        const int res = int(nxt.stack.back().aux2);
                        nxt.stack.pop_back();
                        on_child_done(g, std::move(nxt), res, out);
                    } else {
                        out.push_back(std::move(nxt));
                    }
                }
            }
            break;
        }
        case FrameKind::DsmlRawStr: {
            // Raw UTF-8 text inside `<｜DSML｜ parameter string="true">...</｜DSML｜ parameter>`.
            // KMP progress `aux0` matches `kDsmlParamClose` (`</｜DSML｜ parameter>`).
            const uint8_t m = top.aux0;
            const uint8_t u_need = top.sub;  // reuse sub for utf8_need in DsmlRawStr
            if (u_need > 0) {
                if (b < top.aux1 || b > top.aux2) break;
                PdaThread nxt = cur;
                auto& nf = nxt.stack.back();
                --nf.sub;
                nf.aux1 = 0x80u;
                nf.aux2 = 0xBFu;
                uint8_t nm = (m < kDsmlParamClose.size() && b == static_cast<uint8_t>(kDsmlParamClose[m]))
                                 ? uint8_t(m + 1)
                                 : 0;
                nf.aux0 = nm;
                out.push_back(std::move(nxt));
                break;
            }
            // Start of UTF-8 codepoint
            if (b == 0x00u) break;
            uint8_t need = 0, lo = 0, hi = 0;
            if (b >= 0x80u) {
                if (!advance_utf8_lead(b, need, lo, hi)) break;
            }
            uint8_t nm = 0;
            if (m < kDsmlParamClose.size() && b == static_cast<uint8_t>(kDsmlParamClose[m])) {
                nm = uint8_t(m + 1);
            } else if (b == static_cast<uint8_t>(kDsmlParamClose[0])) {
                nm = 1;
            }
            if (nm == kDsmlParamClose.size()) {
                PdaThread nxt = cur;
                nxt.stack.pop_back();
                on_child_done(g, std::move(nxt), 0, out);
            } else {
                PdaThread nxt = cur;
                auto& nf = nxt.stack.back();
                nf.aux0 = nm;
                nf.sub = need;
                nf.aux1 = lo;
                nf.aux2 = hi;
                out.push_back(std::move(nxt));
            }
            break;
        }
    }
}

bool thread_can_accept_eos(const GImpl& g, const PdaThread& t) noexcept {
    if (t.mode == TopMode::Done) return true;
    if (t.mode == TopMode::DsmlAutoFree) return true;
    if (t.mode == TopMode::Thinking) return !g.require_structured;
    if (t.stack.empty()) return true;
    // Check if popping accepting JsonNumber / terminal Trie reaches empty stack!
    if (t.stack.size() == 1) {
        const auto& f = t.stack[0];
        if (f.kind == FrameKind::JsonNumber &&
            (f.sub == 2 || f.sub == 3 || f.sub == 5 || f.sub == 8)) {
            return true;
        }
        if (f.kind == FrameKind::Trie &&
            g.tries[size_t(f.id)].can_terminate(f.pos, f.seen)) {
            return true;
        }
    }
    return false;
}

// Compute exact 256-bit bitmap of legal first bytes for one thread (for fast bucket iteration!).
// Sets `ws_consumes_payload = true` whenever any active thread accepts whitespace as a structural/payload byte
// (as opposed to pure skip-whitespace that only increments ws_cnt without changing expected non-ws bytes).
void collect_thread_first_bytes(const GImpl& g, const PdaThread& t, uint64_t bm[4],
                                bool* ws_consumes_payload = nullptr, int eps_depth = 0) {
    if (eps_depth > 16) return;
    if (t.mode == TopMode::Thinking || t.mode == TopMode::DsmlAutoFree) {
        bm[0] = bm[1] = bm[2] = bm[3] = ~0ull;
        if (ws_consumes_payload) *ws_consumes_payload = true;
        return;
    }
    if (t.mode == TopMode::Done) {
        if (t.ws_cnt < 2) set_ws_bits(bm);
        return;
    }
    if (t.stack.empty()) return;
    const auto& top = t.stack.back();
    switch (top.kind) {
        case FrameKind::Literal: {
            if (top.pos == 0 && t.ws_cnt < kMaxWsCount && allows_val_leading_ws(t)) set_ws_bits(bm);
            const auto& lit = g.literals[size_t(top.id)];
            if (top.pos < lit.size()) {
                const uint8_t ch = static_cast<uint8_t>(lit[top.pos]);
                set_byte_bit(bm, ch);
                if (ws_consumes_payload && is_json_ws(ch)) *ws_consumes_payload = true;
            }
            break;
        }
        case FrameKind::Trie: {
            const auto& tr = g.tries[size_t(top.id)];
            if (top.pos == 0 && !tr.use_mask_pruning && t.ws_cnt < kMaxWsCount && allows_val_leading_ws(t)) {
                set_ws_bits(bm);
            }
            uint64_t edge_bm[4] = {0, 0, 0, 0};
            tr.collect_next_bytes(top.pos, top.seen, edge_bm);
            for (int w = 0; w < 4; ++w) bm[w] |= edge_bm[w];
            if (ws_consumes_payload) {
                constexpr uint64_t kWsMaskLo =
                    (1ull << uint8_t(' ')) | (1ull << uint8_t('\t')) |
                    (1ull << uint8_t('\n')) | (1ull << uint8_t('\r'));
                if ((edge_bm[0] & kWsMaskLo) != 0ull) *ws_consumes_payload = true;
            }
            if (tr.can_terminate(top.pos, top.seen)) {
                PdaThread fin = t;
                fin.stack.pop_back();
                std::vector<PdaThread> popped;
                on_child_done(g, std::move(fin), tr.nodes[top.pos].terminal_id, popped);
                for (const auto& pt : popped) collect_thread_first_bytes(g, pt, bm, ws_consumes_payload, eps_depth + 1);
            }
            break;
        }
        case FrameKind::JsonString: {
            if (top.sub == 0) {
                if (t.ws_cnt < kMaxWsCount && top.active_idx < 0 && allows_val_leading_ws(t)) set_ws_bits(bm);
                set_byte_bit(bm, '"');
            } else if (top.sub == 1) {
                if (top.aux0 > 0) {
                    for (uint32_t c = top.aux1; c <= top.aux2; ++c) set_byte_bit(bm, uint8_t(c));
                } else {
                    const int min_l = (top.id >= 0) ? g.nodes[size_t(top.id)].min_len : 0;
                    const int max_l = (top.id >= 0) ? g.nodes[size_t(top.id)].max_len : -1;
                    if (int(top.pos) >= min_l) set_byte_bit(bm, '"');
                    if (max_l < 0 || int(top.pos) < max_l) {
                        set_utf8_lead_and_ascii_bits(bm, /*quote=*/false, /*bslash=*/true, /*ctrl_ws=*/false);
                        if (ws_consumes_payload) *ws_consumes_payload = true;
                    }
                }
            } else if (top.sub == 2) {
                for (char c : std::string_view("\"\\/bfnrtu")) set_byte_bit(bm, uint8_t(c));
            } else if (top.sub == 3) {
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
                for (int c = 'a'; c <= 'f'; ++c) set_byte_bit(bm, uint8_t(c));
                for (int c = 'A'; c <= 'F'; ++c) set_byte_bit(bm, uint8_t(c));
            }
            break;
        }
        case FrameKind::JsonNumber: {
            const bool is_int = (top.aux0 != 0);
            const bool can_finish = (top.sub == 2 || top.sub == 3 || top.sub == 5 || top.sub == 8);
            if (can_finish) {
                PdaThread fin = t;
                fin.stack.pop_back();
                std::vector<PdaThread> popped;
                on_child_done(g, std::move(fin), 0, popped);
                for (const auto& pt : popped) collect_thread_first_bytes(g, pt, bm, ws_consumes_payload, eps_depth + 1);
            }
            if (top.sub == 0 && t.ws_cnt < kMaxWsCount && allows_val_leading_ws(t)) set_ws_bits(bm);
            if (top.aux1 >= kMaxNumLen) break;
            const bool can_need1 = (int(top.aux1) + 1 < int(kMaxNumLen));
            const bool can_need2 = (int(top.aux1) + 2 < int(kMaxNumLen));
            if (top.sub == 0) {
                if (can_need1) set_byte_bit(bm, '-');
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
            } else if (top.sub == 1 || top.sub == 4 || top.sub == 7) {
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
            } else if (top.sub == 2) {
                if (!is_int && can_need1) set_byte_bit(bm, '.');
                if (!is_int && can_need2) { set_byte_bit(bm, 'e'); set_byte_bit(bm, 'E'); }
            } else if (top.sub == 3) {
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
                if (!is_int && can_need1) set_byte_bit(bm, '.');
                if (!is_int && can_need2) { set_byte_bit(bm, 'e'); set_byte_bit(bm, 'E'); }
            } else if (top.sub == 5) {
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
                if (can_need2) { set_byte_bit(bm, 'e'); set_byte_bit(bm, 'E'); }
            } else if (top.sub == 6) {
                if (can_need1) { set_byte_bit(bm, '+'); set_byte_bit(bm, '-'); }
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
            } else if (top.sub == 8) {
                for (int c = '0'; c <= '9'; ++c) set_byte_bit(bm, uint8_t(c));
            }
            break;
        }
        case FrameKind::JsonArray: {
            const int item_node = (top.id >= 0) ? g.nodes[size_t(top.id)].item_node : g.any_json_node;
            const int min_it = (top.id >= 0) ? g.nodes[size_t(top.id)].min_items : 0;
            const int max_it = (top.id >= 0) ? g.nodes[size_t(top.id)].max_items : -1;
            if (t.ws_cnt < kMaxWsCount) set_ws_bits(bm);
            if (top.sub == 0) {
                set_byte_bit(bm, '[');
            } else if (top.sub == 1) {
                if (min_it == 0) set_byte_bit(bm, ']');
                if (max_it < 0 || int(top.pos) < max_it) {
                    PdaThread base = t;
                    base.ws_cnt = 0;
                    base.stack.back().sub = 2;
                    const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                    std::vector<PdaThread> exp;
                    expand_value_node(g, base, item_node, child_depth, exp);
                    for (const auto& et : exp) collect_thread_first_bytes(g, et, bm, ws_consumes_payload, eps_depth + 1);
                }
            } else if (top.sub == 3) {
                if (int(top.pos) >= min_it) set_byte_bit(bm, ']');
                if (max_it < 0 || int(top.pos) < max_it) set_byte_bit(bm, ',');
            } else if (top.sub == 4) {
                PdaThread base = t;
                base.ws_cnt = 0;
                base.stack.back().sub = 2;
                const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                std::vector<PdaThread> exp;
                expand_value_node(g, base, item_node, child_depth, exp);
                for (const auto& et : exp) collect_thread_first_bytes(g, et, bm, ws_consumes_payload, eps_depth + 1);
            }
            break;
        }
        case FrameKind::JsonObject: {
            const auto& sn = g.nodes[size_t(top.id)];
            if (t.ws_cnt < kMaxWsCount) set_ws_bits(bm);
            if (top.sub == 0) {
                set_byte_bit(bm, '{');
            } else if (top.sub == 1) {
                if (top.seen.contains_all(sn.required_mask)) set_byte_bit(bm, '}');
                if (sn.allow_additional || sn.all_props_mask.has_unseen(top.seen)) set_byte_bit(bm, '"');
            } else if (top.sub == 3) {
                set_byte_bit(bm, ':');
            } else if (top.sub == 4) {
                const int vnode = (top.active_idx >= 0) ? sn.props[size_t(top.active_idx)].val_node : sn.additional_node;
                PdaThread base = t;
                base.ws_cnt = 0;
                base.stack.back().sub = 5;
                const uint8_t child_depth = uint8_t(std::min<int>(int(top.depth) + 1, 255));
                std::vector<PdaThread> exp;
                expand_value_node(g, base, vnode, child_depth, exp);
                for (const auto& et : exp) collect_thread_first_bytes(g, et, bm, ws_consumes_payload, eps_depth + 1);
            } else if (top.sub == 6) {
                if (top.seen.contains_all(sn.required_mask)) set_byte_bit(bm, '}');
                if (sn.allow_additional || sn.all_props_mask.has_unseen(top.seen)) set_byte_bit(bm, ',');
            } else if (top.sub == 7) {
                set_byte_bit(bm, '"');
            }
            break;
        }
        case FrameKind::DsmlCalls: {
            if (t.ws_cnt < 4) set_ws_bits(bm);
            set_byte_bit(bm, '<');
            break;
        }
        case FrameKind::DsmlInvoke: {
            if (t.ws_cnt < 4) set_ws_bits(bm);
            set_byte_bit(bm, '<');
            break;
        }
        case FrameKind::DsmlDynParamOpen: {
            static constexpr std::string_view kPfx = "<｜DSML｜ parameter name=\"";
            static constexpr std::string_view kMidT = "\" string=\"true\">";
            static constexpr std::string_view kMidF = "\" string=\"false\">";
            if (top.sub == 0) {
                if (top.pos < kPfx.size()) {
                    const uint8_t ch = static_cast<uint8_t>(kPfx[top.pos]);
                    set_byte_bit(bm, ch);
                    if (ws_consumes_payload && is_json_ws(ch)) *ws_consumes_payload = true;
                }
            } else if (top.sub == 1) {
                if (top.pos >= 1) set_byte_bit(bm, '"');
                for (int c = 0x21; c <= 0x7E; ++c) {
                    if (c != '"' && c != '<' && c != '>') set_byte_bit(bm, uint8_t(c));
                }
            } else if (top.sub == 2) {
                const std::string_view tail = (top.aux2 != 0) ? kMidT : kMidF;
                if (top.pos < tail.size()) {
                    const uint8_t ch = static_cast<uint8_t>(tail[top.pos]);
                    set_byte_bit(bm, ch);
                    if (ws_consumes_payload && is_json_ws(ch)) *ws_consumes_payload = true;
                }
            }
            break;
        }
        case FrameKind::DsmlRawStr: {
            if (top.sub > 0) {
                for (uint32_t c = top.aux1; c <= top.aux2; ++c) set_byte_bit(bm, uint8_t(c));
            } else {
                for (int c = 1; c <= 0x7F; ++c) set_byte_bit(bm, uint8_t(c));
                for (int c = 0xC2; c <= 0xF4; ++c) set_byte_bit(bm, uint8_t(c));
                if (ws_consumes_payload) *ws_consumes_payload = true;
            }
            break;
        }
    }
}

}  // namespace

// ============================================================================
// GuidedDecoder
// ============================================================================

struct GuidedDecoder::StateSet {
    std::vector<PdaThread> threads;
};

GuidedDecoder::GuidedDecoder() = default;

GuidedDecoder::GuidedDecoder(const GuidedVocabIndex* vocab, CompiledGuidedGrammar grammar)
    : vocab_(vocab), grammar_(std::move(grammar)), state_(std::make_unique<StateSet>()) {
    if (!vocab_ || !grammar_.valid()) return;
    const auto& g = *grammar_.impl;
    if (g.enable_thinking) {
        PdaThread t;
        t.mode = TopMode::Thinking;
        state_->threads.push_back(std::move(t));
    } else {
        push_initial_after_think(g, state_->threads);
        dedup_threads(state_->threads);
    }
}

GuidedDecoder::GuidedDecoder(const GuidedDecoder& o)
    : vocab_(o.vocab_), grammar_(o.grammar_),
      state_(o.state_ ? std::make_unique<StateSet>(*o.state_) : nullptr) {}

GuidedDecoder& GuidedDecoder::operator=(const GuidedDecoder& o) {
    if (this != &o) {
        vocab_ = o.vocab_;
        grammar_ = o.grammar_;
        state_ = o.state_ ? std::make_unique<StateSet>(*o.state_) : nullptr;
    }
    return *this;
}

GuidedDecoder::GuidedDecoder(GuidedDecoder&& o) noexcept = default;
GuidedDecoder& GuidedDecoder::operator=(GuidedDecoder&& o) noexcept = default;
GuidedDecoder::~GuidedDecoder() = default;

bool GuidedDecoder::is_unconstrained() const noexcept {
    if (!active() || !state_ || state_->threads.empty()) return true;
    if (state_->threads.size() != 1) return false;
    const auto& t = state_->threads[0];
    if (t.mode == TopMode::DsmlAutoFree && t.auto_match == 0) return true;
    if (t.mode == TopMode::Thinking && !grammar_.impl->require_structured) return true;
    return false;
}

bool GuidedDecoder::is_thinking_specials_only() const noexcept {
    if (!active() || !state_ || state_->threads.size() != 1) return false;
    return state_->threads[0].mode == TopMode::Thinking && grammar_.impl->require_structured;
}

bool GuidedDecoder::can_accept_eos() const noexcept {
    if (!active() || !state_) return true;
    const auto& g = *grammar_.impl;
    for (const auto& t : state_->threads) {
        if (thread_can_accept_eos(g, t)) return true;
    }
    return false;
}

namespace {

bool advance_state_by_token(const GImpl& g, const GuidedVocabIndex& vocab,
                            const std::vector<PdaThread>& cur_threads,
                            int32_t tok,
                            std::vector<PdaThread>* out_threads) {
    if (tok < 0 || size_t(tok) >= vocab.vocab_size()) return false;
    if (vocab.is_stop_token(tok)) {
        for (const auto& t : cur_threads) {
            if (thread_can_accept_eos(g, t)) {
                if (out_threads) *out_threads = cur_threads;
                return true;
            }
        }
        return false;
    }
    if (vocab.think_end_id() >= 0 && tok == vocab.think_end_id()) {
        bool any_thinking = false;
        std::vector<PdaThread> next_t;
        for (const auto& t : cur_threads) {
            if (t.mode == TopMode::Thinking) {
                any_thinking = true;
            }
        }
        if (any_thinking) {
            if (out_threads) {
                push_initial_after_think(g, next_t);
                dedup_threads(next_t);
                *out_threads = std::move(next_t);
            }
            return true;
        }
        // Outside Thinking mode, fall through (will be rejected if special or invalid bytes)
    }
    if (vocab.is_special(tok)) return false;

    const std::string& bytes = vocab.token_bytes(tok);
    if (bytes.empty()) return false;

    // O(1) fast paths avoiding vector allocations on hot free-text / string-body states!
    if (cur_threads.size() == 1) {
        const auto& t0 = cur_threads[0];
        if (t0.mode == TopMode::Thinking) {
            if (out_threads) *out_threads = cur_threads;
            return true;
        }
        if (t0.mode == TopMode::DsmlAutoFree && t0.auto_match == 0 && bytes.find('<') == std::string::npos) {
            if (out_threads) *out_threads = cur_threads;
            return true;
        }
        if (t0.mode == TopMode::ActivePda && !t0.stack.empty()) {
            const auto& top = t0.stack.back();
            if (top.kind == FrameKind::DsmlRawStr && top.sub == 0 && top.aux0 == 0 &&
                vocab.is_dsml_raw_str_safe(tok)) {
                if (out_threads) *out_threads = cur_threads;
                return true;
            }
            if (top.kind == FrameKind::JsonString && top.sub == 1 && top.aux0 == 0 && top.active_idx < 0 &&
                vocab.is_pure_ascii_str(tok)) {
                const int min_l = (top.id >= 0) ? g.nodes[size_t(top.id)].min_len : 0;
                const int max_l = (top.id >= 0) ? g.nodes[size_t(top.id)].max_len : -1;
                if (max_l < 0 && (min_l == 0 || int(top.pos) >= min_l)) {
                    if (out_threads) *out_threads = cur_threads;
                    return true;
                }
            }
        }
    }

    std::vector<PdaThread> a = cur_threads;
    std::vector<PdaThread> b_buf;
    b_buf.reserve(std::min<size_t>(cur_threads.size() * 2 + 4, kMaxActiveThreads));
    for (char ch : bytes) {
        b_buf.clear();
        const uint8_t byte = static_cast<uint8_t>(ch);
        for (const auto& th : a) {
            step_thread_byte(g, th, byte, b_buf);
        }
        if (b_buf.empty()) return false;
        dedup_threads(b_buf);
        a.swap(b_buf);
    }
    if (out_threads) *out_threads = std::move(a);
    return true;
}

}  // namespace

bool GuidedDecoder::is_token_allowed(int32_t tok) const {
    if (!active() || !state_ || state_->threads.empty()) return true;
    return advance_state_by_token(*grammar_.impl, *vocab_, state_->threads, tok, nullptr);
}

bool GuidedDecoder::advance(int32_t tok) {
    if (!active() || !state_ || state_->threads.empty()) return true;
    std::vector<PdaThread> next_threads;
    if (!advance_state_by_token(*grammar_.impl, *vocab_, state_->threads, tok, &next_threads)) {
        return false;
    }
    state_->threads.swap(next_threads);
    return true;
}

GuidedMaskCache::Key GuidedDecoder::state_hash() const {
    if (!active() || !state_) return {0ull, 0ull};
    uint64_t h1 = grammar_.grammar_hash ^ 0x47324d5354415445ull;
    uint64_t h2 = 0x243f6a8885a308d3ull ^ uint64_t(state_->threads.size());
    std::vector<GuidedMaskCache::Key> ks;
    ks.reserve(state_->threads.size());
    for (const auto& t : state_->threads) ks.push_back(t.hash());
    std::sort(ks.begin(), ks.end(), [](const auto& x, const auto& y) {
        return (x.h1 != y.h1) ? (x.h1 < y.h1) : (x.h2 < y.h2);
    });
    for (const auto& k : ks) {
        hash_combine(h1, h2, k.h1);
        hash_combine(h1, h2, k.h2);
    }
    return {h1, h2};
}

GuidedMaskCache::MaskPtr GuidedDecoder::get_allowed_mask(GuidedMaskStats* stats) const {
    if (!active() || !state_) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const auto key = state_hash();
    if (grammar_.mask_cache) {
        if (auto cached = grammar_.mask_cache->find(key)) {
            if (stats) {
                ++stats->cache_hits;
                stats->total_mask_ns += uint64_t(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            }
            return cached;
        }
    }

    const auto& g = *grammar_.impl;
    const size_t n_words = vocab_->bitset_words();
    auto mask = std::make_shared<std::vector<uint64_t>>(n_words, 0ull);
    auto set_bit = [&](int32_t id) {
        (*mask)[size_t(id) >> 6] |= (1ull << (uint32_t(id) & 63u));
    };

    // Fast case 1: Thinking mode (O(1) 16 KiB memcpy of precomputed thinking_base_mask + optional EOS)
    if (state_->threads.size() == 1 && state_->threads[0].mode == TopMode::Thinking) {
        const auto& tm = vocab_->thinking_base_mask();
        std::memcpy(mask->data(), tm.data(), n_words * sizeof(uint64_t));
        if (can_accept_eos()) {
            const auto& em = vocab_->eos_mask();
            for (size_t w = 0; w < n_words; ++w) (*mask)[w] |= em[w];
        }
    } else if (state_->threads.size() == 1 && state_->threads[0].mode == TopMode::DsmlAutoFree) {
        const uint8_t am = state_->threads[0].auto_match;
        const auto& sm = vocab_->dsml_raw_str_safe_mask();
        std::memcpy(mask->data(), sm.data(), n_words * sizeof(uint64_t));
        if (am > 0 && am < kDsmlCallsOpen.size()) {
            // Only tokens starting with kDsmlCallsOpen[am] could complete `<｜DSML｜ calls>` with an illegal suffix
            const uint8_t next_b = static_cast<uint8_t>(kDsmlCallsOpen[am]);
            for (int32_t id : vocab_->bucket_for_first_byte(next_b)) {
                (*mask)[size_t(id) >> 6] &= ~(1ull << (uint32_t(id) & 63u));
                if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                    set_bit(id);
                }
            }
        }
        for (int32_t id : vocab_->dsml_raw_str_complex_tokens()) {
            if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                set_bit(id);
            }
        }
        const auto& em = vocab_->eos_mask();
        for (size_t w = 0; w < n_words; ++w) (*mask)[w] |= em[w];
    } else {
        // Check bulk fast-paths (unbounded/bounded JSON string body or DSML raw string body)
        bool bulk_json_str = false;
        bool bulk_json_str_bounded = false;
        int bounded_str_rem = 0;
        bool bulk_dsml_raw = false;
        uint8_t bulk_dsml_raw_aux0 = 0;
        if (state_->threads.size() == 1 && state_->threads[0].mode == TopMode::ActivePda &&
            !state_->threads[0].stack.empty()) {
            const auto& top = state_->threads[0].stack.back();
            if (top.kind == FrameKind::JsonString && top.sub == 1 && top.aux0 == 0 && top.active_idx < 0) {
                const int max_l = (top.id >= 0) ? g.nodes[size_t(top.id)].max_len : -1;
                if (max_l < 0) {
                    bulk_json_str = true;
                } else {
                    bulk_json_str_bounded = true;
                    bounded_str_rem = std::max(0, max_l - int(top.pos));
                }
            } else if (top.kind == FrameKind::DsmlRawStr && top.sub == 0) {
                bulk_dsml_raw = true;
                bulk_dsml_raw_aux0 = top.aux0;
            }
        }

        if (bulk_dsml_raw) {
            const auto& sm = vocab_->dsml_raw_str_safe_mask();
            std::memcpy(mask->data(), sm.data(), n_words * sizeof(uint64_t));
            if (bulk_dsml_raw_aux0 > 0 && bulk_dsml_raw_aux0 < kDsmlParamClose.size()) {
                // Any safe token whose first byte != kDsmlParamClose[aux0] resets KMP to 0 and is 100% legal.
                // Re-verify ONLY tokens starting with kDsmlParamClose[aux0] + complex tokens!
                const uint8_t next_b = static_cast<uint8_t>(kDsmlParamClose[bulk_dsml_raw_aux0]);
                for (int32_t id : vocab_->bucket_for_first_byte(next_b)) {
                    (*mask)[size_t(id) >> 6] &= ~(1ull << (uint32_t(id) & 63u));
                    if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                        set_bit(id);
                    }
                }
            }
            for (int32_t id : vocab_->dsml_raw_str_complex_tokens()) {
                if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                    set_bit(id);
                }
            }
        } else if (bulk_json_str) {
            const auto& pm = vocab_->pure_ascii_str_mask();
            for (size_t w = 0; w < n_words; ++w) (*mask)[w] |= pm[w];
            for (int32_t id : vocab_->str_complex_tokens()) {
                if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                    set_bit(id);
                }
            }
        } else if (bulk_json_str_bounded) {
            if (bounded_str_rem > 0) {
                const auto& pm = vocab_->pure_ascii_str_mask();
                for (size_t w = 0; w < n_words; ++w) {
                    uint64_t bits = pm[w];
                    uint64_t out_w = 0ull;
                    const size_t base = w << 6;
                    while (bits != 0ull) {
                        const int b = __builtin_ctzll(bits);
                        bits &= (bits - 1ull);
                        const int32_t id = int32_t(base + size_t(b));
                        if (int(vocab_->clean_str_cp_len(id)) <= bounded_str_rem) {
                            out_w |= (1ull << uint32_t(b));
                        }
                    }
                    (*mask)[w] |= out_w;
                }
            }
            for (int32_t id : vocab_->str_complex_tokens()) {
                if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                    set_bit(id);
                }
            }
        } else {
            uint64_t first_bm[4] = {0, 0, 0, 0};
            bool ws_consumes_payload = false;
            for (const auto& t : state_->threads) {
                collect_thread_first_bytes(g, t, first_bm, &ws_consumes_payload);
            }
            constexpr uint64_t kWsMaskLo =
                (1ull << uint8_t(' ')) | (1ull << uint8_t('\t')) |
                (1ull << uint8_t('\n')) | (1ull << uint8_t('\r'));
            const bool skip_ws_opt = !ws_consumes_payload && ((first_bm[0] & kWsMaskLo) != 0ull);
            if (skip_ws_opt) {
                // Structural skip-whitespace optimization: avoids scanning ~40K space-prefixed prose tokens!
                for (int32_t id : vocab_->pure_ws_tokens()) {
                    if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                        set_bit(id);
                    }
                }
                first_bm[0] &= ~kWsMaskLo;
            }
            for (int w = 0; w < 4; ++w) {
                uint64_t bits = first_bm[w];
                while (bits != 0ull) {
                    const int bit = __builtin_ctzll(bits);
                    bits &= (bits - 1ull);
                    const uint8_t b = uint8_t((w << 6) | bit);
                    for (int32_t id : vocab_->bucket_for_first_byte(b)) {
                        if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                            set_bit(id);
                        }
                    }
                    if (skip_ws_opt) {
                        for (int32_t id : vocab_->ws_then_byte_bucket(b)) {
                            if (advance_state_by_token(g, *vocab_, state_->threads, id, nullptr)) {
                                set_bit(id);
                            }
                        }
                    }
                }
            }
        }

        if (can_accept_eos()) {
            const auto& em = vocab_->eos_mask();
            for (size_t w = 0; w < n_words; ++w) (*mask)[w] |= em[w];
        }
    }

    // Fail-safe guarantee: never return an all-zero dead-end mask
    bool any_set = false;
    for (uint64_t w : *mask) {
        if (w != 0ull) { any_set = true; break; }
    }
    if (!any_set) {
        const auto& em = vocab_->eos_mask();
        for (size_t w = 0; w < n_words; ++w) (*mask)[w] |= em[w];
    }

    if (grammar_.mask_cache) {
        grammar_.mask_cache->insert(key, mask);
    }
    if (stats) {
        ++stats->cache_misses;
        stats->total_mask_ns += uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return mask;
}

void GuidedDecoder::prefetch_mask(GuidedMaskStats* stats) const {
    if (!active() || is_unconstrained() || is_thinking_specials_only()) return;
    (void)get_allowed_mask(stats);
}

GuidedSampleFilterResult GuidedDecoder::try_collect_sampling_candidates(
    const float* logits, size_t vocab_size, float temperature, float top_p,
    std::vector<std::pair<float, int32_t>>& out_probs, double& out_sum,
    GuidedMaskStats* stats) const {
    if (!active() || !logits || vocab_size == 0) return GuidedSampleFilterResult::Unconstrained;
    if (is_unconstrained()) {
        if (stats) ++stats->fast_accepts;
        return GuidedSampleFilterResult::Unconstrained;
    }
    if (temperature <= 1e-4f) {
        return GuidedSampleFilterResult::NeedFullMask;
    }

    const size_t n = std::min(vocab_size, vocab_->vocab_size());
    int32_t best_id = -1;
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > mx && std::isfinite(v)) {
            mx = v;
            best_id = int32_t(i);
        }
    }
    if (best_id < 0 || !std::isfinite(mx)) {
        return GuidedSampleFilterResult::NeedFullMask;
    }

    // If raw argmax violates the grammar, max_allowed_logit < mx -> genuine grammar intervention!
    if (!is_token_allowed(best_id)) {
        if (stats) ++stats->interventions;
        return GuidedSampleFilterResult::NeedFullMask;
    }

    // Theorem: since argmax is allowed, max_{i in Allowed} logits[i] == mx.
    // Checking only the sparse fast-tier candidates [mx - 14*T, mx] with is_token_allowed()
    // produces the exact same probability support as full 16 KiB masking whenever the
    // conservative tail bound (mid_cnt * exp(-14)) is negligible!
    constexpr float kFastZ = 14.0f;
    constexpr double kExpNegFastZ = 8.315287191035679e-7;
    constexpr size_t kMaxInlineChecks = 512u;
    const float inv_t = 1.0f / temperature;
    const float fast_thresh = mx - kFastZ * temperature;
    const float full_thresh = mx - 20.0f * temperature;

    out_probs.clear();
    double sum = 0.0;
    size_t raw_fast_cnt = 0;
    size_t mid_cnt = 0;

    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= fast_thresh) {
            if (std::isfinite(v)) {
                ++raw_fast_cnt;
                if (raw_fast_cnt > kMaxInlineChecks) {
                    out_probs.clear();
                    out_sum = 0.0;
                    return GuidedSampleFilterResult::NeedFullMask;
                }
                if (is_token_allowed(int32_t(i))) {
                    const float p = std::exp((v - mx) * inv_t);
                    sum += p;
                    out_probs.emplace_back(p, int32_t(i));
                }
            }
        } else if (v >= full_thresh) {
            ++mid_cnt;
        }
    }

    const double omitted_ub = double(mid_cnt) * kExpNegFastZ;
    const bool tail_negligible = (sum > 0.0) && (omitted_ub <= 5.0e-4 * sum) &&
                                 (top_p >= 1.0f || omitted_ub < 0.25 * (1.0 - double(top_p)) * sum);
    if (!tail_negligible || out_probs.empty()) {
        out_probs.clear();
        out_sum = 0.0;
        return GuidedSampleFilterResult::NeedFullMask;
    }

    out_sum = sum;
    if (stats) ++stats->fast_accepts;
    return GuidedSampleFilterResult::FastCandidatesReady;
}

size_t GuidedDecoder::apply_mask_to_logits(float* logits, size_t vocab_size, GuidedMaskStats* stats) const {
    if (!active() || !logits || vocab_size == 0 || is_unconstrained()) return vocab_size;
    const size_t n = std::min(vocab_size, vocab_->vocab_size());
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // O(|specials|) sparse logit mask during <think> when structured output is required (~30 writes, 0 mask build!)
    if (is_thinking_specials_only()) {
        size_t disallowed = 0;
        for (int32_t id : vocab_->thinking_disallowed_tokens()) {
            if (id >= 0 && size_t(id) < n) {
                logits[size_t(id)] = neg_inf;
                ++disallowed;
            }
        }
        for (size_t i = n; i < vocab_size; ++i) logits[i] = neg_inf;
        return (n > disallowed) ? (n - disallowed) : 0u;
    }
    auto mask = get_allowed_mask(stats);
    if (!mask) return vocab_size;
    size_t allowed = 0;
    const size_t n_words = mask->size();
    for (size_t w = 0; w < n_words; ++w) {
        const uint64_t bits = (*mask)[w];
        const size_t base = w << 6;
        const size_t lim = std::min(base + 64u, n);
        if (bits == 0ull) {
            for (size_t i = base; i < lim; ++i) logits[i] = neg_inf;
        } else if (bits == ~0ull) {
            allowed += (lim - base);
        } else {
            for (size_t i = base; i < lim; ++i) {
                if ((bits >> (i - base)) & 1ull) {
                    ++allowed;
                } else {
                    logits[i] = neg_inf;
                }
            }
        }
    }
    for (size_t i = n; i < vocab_size; ++i) logits[i] = neg_inf;
    return allowed;
}

int32_t GuidedDecoder::argmax_allowed_logits(const float* logits, size_t vocab_size, GuidedMaskStats* stats) const {
    if (!logits || vocab_size == 0) return 0;
    if (!active() || is_unconstrained()) {
        int32_t best = 0;
        float best_v = logits[0];
        for (size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = int32_t(i); }
        }
        return best;
    }
    auto mask = get_allowed_mask(stats);
    if (!mask) return 0;
    const size_t n = std::min(vocab_size, vocab_->vocab_size());
    int32_t best = -1;
    float best_v = -std::numeric_limits<float>::infinity();
    const size_t n_words = mask->size();
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t bits = (*mask)[w];
        const size_t base = w << 6;
        while (bits != 0ull) {
            const int b = __builtin_ctzll(bits);
            bits &= (bits - 1ull);
            const size_t idx = base + size_t(b);
            if (idx >= n) break;
            if (best < 0 || logits[idx] > best_v) {
                best_v = logits[idx];
                best = int32_t(idx);
            }
        }
    }
    if (best < 0) return (vocab_->eos_id() >= 0) ? vocab_->eos_id() : 0;
    return best;
}

std::string GuidedDecoder::forced_literal_prefix(size_t max_bytes) const {
    if (!active() || !state_ || state_->threads.empty() || is_unconstrained()) return {};
    const auto& g = *grammar_.impl;
    std::vector<PdaThread> cur = state_->threads;
    std::string out;
    out.reserve(std::min<size_t>(max_bytes, 64));
    for (size_t step = 0; step < max_bytes; ++step) {
        // Stop if EOS is allowed
        for (const auto& t : cur) {
            if (thread_can_accept_eos(g, t)) return out;
        }
        uint64_t bm[4] = {0, 0, 0, 0};
        for (const auto& t : cur) collect_thread_first_bytes(g, t, bm);
        // Ignore optional whitespace ONLY if there is a unique non-whitespace byte? No: stay strictly forced!
        int non_ws_cnt = 0;
        uint8_t forced_b = 0;
        for (int w = 0; w < 4; ++w) {
            uint64_t bits = bm[w];
            while (bits != 0ull) {
                const int b = __builtin_ctzll(bits);
                bits &= (bits - 1ull);
                const uint8_t byte = uint8_t((w << 6) | b);
                if (is_json_ws(byte)) continue;
                ++non_ws_cnt;
                forced_b = byte;
                if (non_ws_cnt > 1) return out;
            }
        }
        if (non_ws_cnt != 1) return out;
        std::vector<PdaThread> nxt;
        for (const auto& t : cur) step_thread_byte(g, t, forced_b, nxt);
        if (nxt.empty()) return out;
        dedup_threads(nxt);
        out.push_back(char(forced_b));
        cur.swap(nxt);
    }
    return out;
}

}  // namespace g2m
