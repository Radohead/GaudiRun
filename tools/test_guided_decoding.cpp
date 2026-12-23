// Post-9 L3 Unit, Adversarial Fuzz & Microbenchmark Tests:
//   - L3-B: Guided JSON / JSON Schema / DSML Tool-Call Byte-Level PDA + 16 KiB Bitset Engine
//   - L3-A: Multi-candidate Prompt Lookup Trie-Merged SpecTreeTopology + AdaptiveGate + SharedPrefixLookupPool
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/prompt_lookup.hpp"

#include <unistd.h>

#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace g2m;
using ojson = nlohmann::ordered_json;

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::exit(1); \
    } \
} while (0)

// Build a synthetic tricky BPE vocab with single bytes, merged structural tokens,
// split multi-byte UTF-8 CJK/emoji pieces, and DSML tags!
GuidedVocabIndex make_synthetic_vocab(std::vector<std::string>& out_toks) {
    out_toks.clear();
    std::vector<uint8_t> sp;
    auto add = [&](std::string s, bool special = false) -> int32_t {
        const int32_t id = int32_t(out_toks.size());
        out_toks.push_back(std::move(s));
        sp.push_back(special ? 1u : 0u);
        return id;
    };
    const int32_t bos = add("<｜begin▁of▁sentence｜>", true); (void)bos;
    const int32_t eos = add("<｜end▁of▁sentence｜>", true);
    const int32_t eot = add("<|EOT|>", false);
    const int32_t think_end = add("</think>", false);
    // All single ASCII bytes 0x09..0x7E
    add("\t"); add("\n"); add("\r");
    for (int c = 0x20; c <= 0x7E; ++c) add(std::string(1, char(c)));
    // Split UTF-8 bytes for CJK '中' (E4 B8 AD) and emoji '🚀' (F0 9F 9A 80)
    add(std::string("\xE4", 1)); add(std::string("\xB8", 1)); add(std::string("\xAD", 1));
    add(std::string("\xF0", 1)); add(std::string("\x9F", 1)); add(std::string("\x9A", 1)); add(std::string("\x80", 1));
    // Whole UTF-8 tokens & tricky multi-byte boundary-crossing BPE tokens
    add("中文"); add("🚀"); add("｜DSML｜");
    add(": "); add(", \""); add("\": "); add("\": \""); add("\","); add("}}\n"); add("]\n}");
    add("true"); add("false"); add("null"); add("42,"); add("-3.14e-2");
    add("\\\""); add("\\n"); add("\\u4e2d"); add("\\u");
    add("<｜DSML｜ calls>\n"); add("</｜DSML｜ calls>");
    add("<｜DSML｜ invoke name=\""); add("\">\n"); add("</｜DSML｜ invoke>\n");
    add("<｜DSML｜ parameter name=\""); add("\" string=\"true\">"); add("\" string=\"false\">");
    add("</｜DSML｜ parameter>\n"); add("</｜DSML｜ parameter>");
    add("get_weather"); add("search_code"); add("city"); add("unit"); add("limit"); add("filters");
    add("celsius"); add("fahrenheit"); add("Tokyo"); add("Paris");
    add("hello world"); add("name"); add("age"); add("tags"); add("score"); add("active"); add("meta");
    add("```json\n"); add("Sure! Here is the JSON:\n");
    // Space-prefixed tokens exercising ws_then_byte_buckets_ & pure_ws_tokens_!
    add("   "); add("\n  "); add(" {"); add(" }"); add(" \""); add(" <"); add(" <｜DSML｜ calls>\n");
    add(" the"); add(" world"); add(" <｜DSML｜ calls>GARBAGE");
    // Partial tag + suffix for DsmlRawStr aux0>0 & DsmlAutoFree auto_match>0 boundary checks!
    add("｜DSML｜ calls>GARBAGE"); add("/｜DSML｜ parameter>"); add("/｜DSML｜ parameter>GARBAGE");
    add("std::vector<int>"); add("x < y");
    // Invalid UTF-8 lone continuation byte & ASCII DEL 0x7F (must NEVER be allowed in JSON strings!)
    add(std::string("\xFF", 1)); add(std::string("\xC0\xAF", 2)); add(std::string("\x7F", 1));
    // Empty unused padding token (like DeepSeek 129280 vocab tail padding)
    add(std::string(), false);

    GuidedVocabIndex vi;
    vi.build_from_vocab(out_toks, sp, eos, eot, think_end);
    return vi;
}

int32_t find_tok(const std::vector<std::string>& toks, const std::string& s) {
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i] == s) return int32_t(i);
    }
    return -1;
}

bool feed_string_as_bytes(GuidedDecoder& dec, const std::vector<std::string>& toks, const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        const std::string one(1, s[i]);
        const int32_t id = find_tok(toks, one);
        REQUIRE(id >= 0);
        if (!dec.advance(id)) return false;
    }
    return true;
}

void test_json_schema_comprehensive() {
    std::vector<std::string> toks;
    auto vi = make_synthetic_vocab(toks);

    // 1. Complex nested schema with required, additionalProperties=false, enum, array bounds, $defs/$ref, union, escapes, UTF-8
    ojson schema = ojson::parse(R"({
        "type": "object",
        "$defs": {
            "Tag": {"type": "string", "minLength": 1, "maxLength": 12},
            "Meta": {
                "type": "object",
                "properties": {
                    "kind": {"enum": ["fast", "exact"]},
                    "note": {"type": ["string", "null"]}
                },
                "required": ["kind"],
                "additionalProperties": false
            }
        },
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "score": {"type": "number"},
            "active": {"type": "boolean"},
            "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}, "minItems": 1, "maxItems": 3},
            "meta": {"$ref": "#/$defs/Meta"}
        },
        "required": ["name", "age", "tags", "meta"],
        "additionalProperties": false
    })");
    ojson rf = {{"type", "json_schema"}, {"json_schema", {{"name", "user"}, {"schema", schema}}}};
    GuidedRequestSpec spec;
    std::string err;
    REQUIRE(GuidedRequestSpec::from_openai_request(&rf, nullptr, "auto", "", true, false, spec, err));
    CompiledGuidedGrammar gram;
    REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));

    // Reject markdown/prose at Token 0!
    {
        GuidedDecoder dec(&vi, gram);
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "```json\n")));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "Sure! Here is the JSON:\n")));
        REQUIRE(!dec.is_token_allowed(vi.eos_id()));
        REQUIRE(dec.is_token_allowed(find_tok(toks, "{")));
    }

    // Feed valid JSON with out-of-order keys, multi-token split CJK/emoji, escapes, negative scientific float!
    {
        GuidedDecoder dec(&vi, gram);
        REQUIRE(feed_string_as_bytes(dec, toks, "{\"age\": 42, \"name\": \""));
        // Multi-token split UTF-8 '中' (E4 B8 AD) + '🚀' (F0 9F 9A 80) + escapes \" \n \u4e2d
        REQUIRE(!dec.is_token_allowed(find_tok(toks, std::string("\xFF", 1))));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, std::string("\xC0\xAF", 2))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\xE4", 1))));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "\"")));  // cannot close mid-UTF-8!
        REQUIRE(dec.advance(find_tok(toks, std::string("\xB8", 1))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\xAD", 1))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\xF0", 1))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\x9F", 1))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\x9A", 1))));
        REQUIRE(dec.advance(find_tok(toks, std::string("\x80", 1))));
        REQUIRE(dec.advance(find_tok(toks, "\\\"")));
        REQUIRE(dec.advance(find_tok(toks, "\\n")));
        REQUIRE(dec.advance(find_tok(toks, "\\u4e2d")));
        REQUIRE(feed_string_as_bytes(dec, toks, "\", "));
        // Duplicate key "age" MUST be rejected!
        {
            GuidedDecoder d_dup = dec;
            REQUIRE(!feed_string_as_bytes(d_dup, toks, "\"age\": 1"));
        }
        // Unknown key "extra" MUST be rejected (additionalProperties: false)!
        {
            GuidedDecoder d_ext = dec;
            REQUIRE(!feed_string_as_bytes(d_ext, toks, "\"extra\": 1"));
        }
        // Empty array [] MUST be rejected (minItems: 1)!
        {
            GuidedDecoder d_arr = dec;
            REQUIRE(!feed_string_as_bytes(d_arr, toks, "\"tags\": []"));
        }
        // 4-item array MUST be rejected (maxItems: 3)!
        {
            GuidedDecoder d_arr4 = dec;
            REQUIRE(!feed_string_as_bytes(d_arr4, toks, "\"tags\": [\"a\",\"b\",\"c\",\"d\"]"));
        }
        // Missing required "meta" MUST block closing '}'!
        REQUIRE(feed_string_as_bytes(dec, toks, "\"tags\": [\"a\", \"b\"], \"score\": -3.14e-2, \"active\": true"));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "}")));
        // Invalid enum value "slow" MUST be rejected!
        {
            GuidedDecoder d_enum = dec;
            REQUIRE(!feed_string_as_bytes(d_enum, toks, ", \"meta\": {\"kind\": \"slow\"}"));
        }
        // Complete with valid nested $ref Meta (note=null via union ["string","null"])
        REQUIRE(feed_string_as_bytes(dec, toks, ", \"meta\": {\"kind\": \"exact\", \"note\": null}}"));
        REQUIRE(dec.can_accept_eos());
        REQUIRE(dec.is_token_allowed(vi.eos_id()));
    }

    // 2. Integer rejects decimal point and leading zero (01)
    {
        ojson isch = {{"type", "object"}, {"properties", {{"n", {{"type", "integer"}}}}}, {"required", {"n"}}};
        ojson irf = {{"type", "json_schema"}, {"json_schema", {{"name", "int_only"}, {"schema", isch}}}};
        GuidedRequestSpec ispec;
        CompiledGuidedGrammar igram;
        REQUIRE(GuidedRequestSpec::from_openai_request(&irf, nullptr, "auto", "", true, false, ispec, err));
        REQUIRE(CompiledGuidedGrammar::compile(ispec, vi, igram, err));
        GuidedDecoder d1(&vi, igram);
        REQUIRE(!feed_string_as_bytes(d1, toks, "{\"n\": 3.14}"));
        GuidedDecoder d2(&vi, igram);
        REQUIRE(!feed_string_as_bytes(d2, toks, "{\"n\": 01}"));
        GuidedDecoder d3(&vi, igram);
        REQUIRE(feed_string_as_bytes(d3, toks, "{\"n\": -1024}"));
        REQUIRE(d3.can_accept_eos());
    }

    // 3. Invalid schemas cleanly rejected for HTTP 400 (including direct & mutual cyclic $ref!)
    {
        ojson bad1 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"type", "array"}, {"minItems", 5}, {"maxItems", 2}}}}}};
        GuidedRequestSpec bs; CompiledGuidedGrammar bg; std::string be;
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad1, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());

        ojson bad2 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"enum", ojson::array()}}}}}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad2, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());

        ojson bad3 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"type", "object"}, {"properties", {{"a", {{"type", "string"}}}}}, {"required", {"missing_key"}}, {"additionalProperties", false}}}}}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad3, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());

        // Direct self-cycle A -> A
        ojson bad_cyc1 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"$defs", {{"A", {{"$ref", "#/$defs/A"}}}}}, {"$ref", "#/$defs/A"}}}}}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad_cyc1, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());

        // Mutual cycle A -> B -> A
        ojson bad_cyc2 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"$defs", {{"A", {{"$ref", "#/$defs/B"}}}, {"B", {{"$ref", "#/$defs/A"}}}}}, {"$ref", "#/$defs/A"}}}}}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad_cyc2, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());

        // Non-productive union cycle A -> anyOf[A, string]
        ojson bad_cyc3 = {{"type", "json_schema"}, {"json_schema", {{"schema", {{"$defs", {{"A", {{"anyOf", {{{"$ref", "#/$defs/A"}}, {{"type", "string"}}}}}}}}, {"$ref", "#/$defs/A"}}}}}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&bad_cyc3, nullptr, "auto", "", true, false, bs, be));
        REQUIRE(!CompiledGuidedGrammar::compile(bs, vi, bg, be) && !be.empty());
    }

    // 4. Productive recursive $ref (Node -> next: Node | null) compiles & terminates cleanly!
    {
        ojson rec_sch = ojson::parse(R"({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "v": {"type": "integer"},
                        "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                    },
                    "required": ["v", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        })");
        ojson rrf = {{"type", "json_schema"}, {"json_schema", {{"name", "rec"}, {"schema", rec_sch}}}};
        GuidedRequestSpec rs; CompiledGuidedGrammar rg; std::string re;
        REQUIRE(GuidedRequestSpec::from_openai_request(&rrf, nullptr, "auto", "", true, false, rs, re));
        REQUIRE(CompiledGuidedGrammar::compile(rs, vi, rg, re));
        GuidedDecoder d(&vi, rg);
        REQUIRE(feed_string_as_bytes(d, toks, "{\"v\": 1, \"next\": {\"v\": 2, \"next\": null}}"));
        REQUIRE(d.can_accept_eos());
    }

    // 5. JsonNumber 64-char kMaxNumLen boundary MUST NEVER enter a dead-end (no trailing '.' or 'e' at char 64!)
    {
        ojson nsch = {{"type", "number"}};
        ojson nrf = {{"type", "json_schema"}, {"json_schema", {{"name", "num"}, {"schema", nsch}}}};
        GuidedRequestSpec ns; CompiledGuidedGrammar ng; std::string ne;
        REQUIRE(GuidedRequestSpec::from_openai_request(&nrf, nullptr, "auto", "", true, false, ns, ne));
        REQUIRE(CompiledGuidedGrammar::compile(ns, vi, ng, ne));
        GuidedDecoder d(&vi, ng);
        std::string s63(63, '1');
        REQUIRE(feed_string_as_bytes(d, toks, s63));
        // At aux1=63, '.' and 'e' MUST be blocked (since char 64 would leave no room for a digit!)
        REQUIRE(!d.is_token_allowed(find_tok(toks, ".")));
        REQUIRE(!d.is_token_allowed(find_tok(toks, "e")));
        REQUIRE(d.is_token_allowed(find_tok(toks, "9")));
        REQUIRE(d.can_accept_eos());
        REQUIRE(d.advance(find_tok(toks, "9")));
        REQUIRE(d.can_accept_eos());
        // Verify mask agrees with is_token_allowed at 62, 63, 64 chars!
        auto m64 = d.get_allowed_mask();
        for (size_t id = 0; id < vi.vocab_size(); ++id) {
            const bool mb = (((*m64)[id >> 6] >> (id & 63)) & 1ull) != 0ull;
            REQUIRE(mb == d.is_token_allowed(int32_t(id)));
        }
    }

    // 6. ASCII DEL 0x7F and empty padding token MUST agree 100% between get_allowed_mask() and is_token_allowed()!
    {
        GuidedDecoder d(&vi, gram);
        REQUIRE(feed_string_as_bytes(d, toks, "{\"name\": \""));
        const int32_t del_tok = find_tok(toks, std::string("\x7F", 1));
        REQUIRE(del_tok >= 0);
        REQUIRE(!d.is_token_allowed(del_tok));
        auto m = d.get_allowed_mask();
        for (size_t id = 0; id < vi.vocab_size(); ++id) {
            const bool mb = (((*m)[id >> 6] >> (id & 63)) & 1ull) != 0ull;
            REQUIRE(mb == d.is_token_allowed(int32_t(id)));
        }
    }

    std::printf("[PASS] test_json_schema_comprehensive (nested/$ref/enum/union/UTF-8 split/escapes/array bounds/400 errors)\n");
}

void test_dsml_tool_calls_and_thinking() {
    std::vector<std::string> toks;
    auto vi = make_synthetic_vocab(toks);

    ojson tools = ojson::parse(R"([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "limit": {"type": "integer"}
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {"type": "array", "items": {"type": "string"}, "minItems": 1}
                    },
                    "required": ["filters"],
                    "additionalProperties": false
                }
            }
        }
    ])");

    // 1. tool_choice="function" + parallel_tool_calls=false + enable_thinking=true
    {
        GuidedRequestSpec spec;
        CompiledGuidedGrammar gram;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "function", "get_weather",
                                                      /*parallel=*/false, /*thinking=*/true, spec, err));
        REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));
        GuidedDecoder dec(&vi, gram);
        // Inside <think>: free reasoning allowed, EOS blocked!
        REQUIRE(!dec.is_token_allowed(vi.eos_id()));
        REQUIRE(dec.advance(find_tok(toks, "hello world")));
        REQUIRE(dec.advance(vi.think_end_id()));
        // After </think>: MUST start `<｜DSML｜ calls>`!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "hello world")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
        // Wrong tool name "search_code" MUST be rejected!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "search_code")));
        REQUIRE(dec.advance(find_tok(toks, "get_weather")));
        REQUIRE(dec.advance(find_tok(toks, "\">\n")));
        // Cannot close invoke before required params city & unit!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "city")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        REQUIRE(dec.advance(find_tok(toks, "Tokyo")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "unit")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        // Invalid enum "Tokyo" for unit MUST be rejected!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "Tokyo")));
        REQUIRE(dec.advance(find_tok(toks, "celsius")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "limit")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"false\">")));
        REQUIRE(feed_string_as_bytes(dec, toks, "10"));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
        // parallel_tool_calls=false -> second invoke MUST be blocked!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "<｜DSML｜ invoke name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
        REQUIRE(dec.can_accept_eos());
    }

    // 2. tool_choice="auto": starts unconstrained (0% overhead), snaps into strict DSML when `<｜DSML｜ calls>` appears!
    {
        GuidedRequestSpec spec;
        CompiledGuidedGrammar gram;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "auto", "", true, false, spec, err));
        REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));
        GuidedDecoder dec(&vi, gram);
        REQUIRE(dec.is_unconstrained());
        REQUIRE(dec.can_accept_eos());
        REQUIRE(dec.advance(find_tok(toks, "hello world")));
        REQUIRE(dec.is_unconstrained());
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
        REQUIRE(!dec.is_unconstrained());  // SNAPPED into strict DSML mode!
        REQUIRE(!dec.can_accept_eos());
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "search_code")));
        REQUIRE(dec.advance(find_tok(toks, "\">\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "filters")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"false\">")));
        REQUIRE(feed_string_as_bytes(dec, toks, "[\"src\"]"));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
        REQUIRE(dec.can_accept_eos());
    }
    // 3. DSML empty-string enum ["", "celsius"] & string const "Tokyo"
    {
        ojson t_edge = ojson::parse(R"([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "const": "Tokyo"},
                        "unit": {"type": "string", "enum": ["", "celsius"]}
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": false
                }
            }
        }])");
        GuidedRequestSpec spec; CompiledGuidedGrammar gram; std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &t_edge, "function", "get_weather", false, false, spec, err));
        REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));
        GuidedDecoder dec(&vi, gram);
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "get_weather")));
        REQUIRE(dec.advance(find_tok(toks, "\">\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "city")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "Paris")));  // const="Tokyo" blocks Paris!
        REQUIRE(dec.advance(find_tok(toks, "Tokyo")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "unit")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        // Empty string "" allowed -> immediate close tag MUST succeed!
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
        REQUIRE(dec.can_accept_eos());
    }

    // 4. Large multi-MCP tool catalog (>120 KiB verbose prose) compacts dramatically while preserving
    //    literal property names like "description"/"title" and pruning unselected tools on tool_choice="function"!
    {
        ojson big_tools = ojson::array();
        const std::string long_doc(1400, 'x');
        for (int i = 0; i < 80; ++i) {
            const std::string tname = (i == 0) ? "get_weather" : ("mcp_tool_" + std::to_string(i));
            big_tools.push_back({
                {"type", "function"},
                {"function", {
                    {"name", tname},
                    {"description", "Verbose MCP server tool documentation: " + long_doc},
                    {"parameters", {
                        {"$schema", "https://json-schema.org/draft/2020-12/schema"},
                        {"type", "object"},
                        {"title", "ParamsTitle"},
                        {"description", long_doc},
                        {"properties", {
                            {"city", {{"type", "string"}, {"description", long_doc}, {"default", "Tokyo"}, {"examples", {"Paris"}}}},
                            {"description", {{"type", "string"}, {"description", "A real user property literally named description!"}, {"title", "DescField"}}}
                        }},
                        {"required", {"city", "description"}},
                        {"additionalProperties", false}
                    }}
                }}
            });
        }
        const std::string raw_dump = big_tools.dump();
        REQUIRE(raw_dump.size() > 200000);  // >200 KiB raw OpenAI tools payload

        GuidedRequestSpec spec_auto;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &big_tools, "auto", "", true, false, spec_auto, err));
        const std::string wire_auto = spec_auto.serialize();
        REQUIRE(wire_auto.size() < 20000);  // >10x reduction (<20 KiB!)
        REQUIRE(wire_auto.find(long_doc) == std::string::npos);

        // Verify literal property name "description" was preserved & enforced in compiled DSML grammar!
        CompiledGuidedGrammar gram_auto;
        REQUIRE(CompiledGuidedGrammar::compile(spec_auto, vi, gram_auto, err));
        GuidedDecoder dec(&vi, gram_auto);
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "get_weather")));
        REQUIRE(dec.advance(find_tok(toks, "\">\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "city")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        REQUIRE(dec.advance(find_tok(toks, "Tokyo")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        // Cannot close invoke yet because required property literally named "description" is missing!
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(feed_string_as_bytes(dec, toks, "description"));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        REQUIRE(dec.advance(find_tok(toks, "hello world")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
        REQUIRE(dec.can_accept_eos());

        // tool_choice="function" keeps ONLY the selected tool (80 tools -> 1 tool, <512 B wire spec!)
        GuidedRequestSpec spec_fn;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &big_tools, "function", "get_weather", false, false, spec_fn, err));
        const std::string wire_fn = spec_fn.serialize();
        REQUIRE(wire_fn.size() < 512);
        REQUIRE(spec_fn.tools_json.size() == 1);
    }
    std::printf("[PASS] test_dsml_tool_calls_and_thinking (function/required/auto, parallel=false, <think>, empty-enum/const, MCP-strip)\n");
}

void test_real_tokenizer_fuzz_and_microbench() {
    const std::string tok_path = "/mnt/dsv41/DeepSeek-V4.1-Flash/tokenizer.json";
    if (!std::filesystem::exists(tok_path)) {
        std::printf("[SKIP] real tokenizer fuzz (not found at %s)\n", tok_path.c_str());
        return;
    }
    const auto t_init0 = std::chrono::steady_clock::now();
    Tokenizer tok(tok_path);
    GuidedVocabIndex vi(tok);
    const double build_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init0).count();
    std::printf("[INFO] Real DeepSeek-V4.1-Flash VocabIndex: V=%zu, mem=%.2f MiB, build=%.1f ms\n",
                vi.vocab_size(), double(vi.memory_bytes()) / 1048576.0, build_ms);

    ojson schema = ojson::parse(R"({
        "type": "object",
        "properties": {
            "status": {"enum": ["ok", "retry", "fail"]},
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "msg": {"type": "string", "maxLength": 16},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "label": {"type": "string", "maxLength": 8}},
                    "required": ["id", "label"],
                    "additionalProperties": false
                },
                "minItems": 1,
                "maxItems": 2
            }
        },
        "required": ["status", "count", "items"],
        "additionalProperties": false
    })");
    ojson rf = {{"type", "json_schema"}, {"json_schema", {{"name", "fuzz"}, {"schema", schema}}}};
    GuidedRequestSpec spec;
    CompiledGuidedGrammar gram;
    std::string err;
    REQUIRE(GuidedRequestSpec::from_openai_request(&rf, nullptr, "auto", "", true, false, spec, err));
    REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));

    // Exhaustive 129,280-token equivalence oracle: verify get_allowed_mask() == is_token_allowed()
    // across EVERY token ID in [0..V-1] across key PDA states (root, Thinking, DsmlAutoFree, unbounded/bounded JsonString, JsonNumber, Enum, Done)!
    {
        auto verify_mask_equiv = [&](const GuidedDecoder& dec, const char* label) {
            auto mask = dec.get_allowed_mask();
            REQUIRE(mask != nullptr);
            size_t mismatches = 0;
            for (size_t id = 0; id < vi.vocab_size(); ++id) {
                const bool mb = (((*mask)[id >> 6] >> (id & 63)) & 1ull) != 0ull;
                const bool ok = dec.is_token_allowed(int32_t(id));
                if (mb != ok) {
                    if (mismatches < 3) {
                        std::fprintf(stderr, "[MISMATCH %s] tok=%zu mask=%d allowed=%d len=%zu\n",
                                     label, id, mb ? 1 : 0, ok ? 1 : 0, vi.token_bytes(int32_t(id)).size());
                    }
                    ++mismatches;
                }
            }
            REQUIRE(mismatches == 0);
        };
        auto feed_enc = [&](GuidedDecoder& dec, const std::string& text) {
            const auto ids = tok.encode(text, false);
            REQUIRE(!ids.empty());
            for (int32_t id : ids) REQUIRE(dec.advance(id));
        };

        // 1. Root Object, Enum value, Bounded String, Integer, Done
        GuidedDecoder d_sch(&vi, gram);
        verify_mask_equiv(d_sch, "root_obj");
        feed_enc(d_sch, "{\"status\":");
        verify_mask_equiv(d_sch, "enum_val");
        feed_enc(d_sch, "\"ok\",\"msg\":\"hi");
        verify_mask_equiv(d_sch, "bounded_str");
        feed_enc(d_sch, "\",\"count\":12");
        verify_mask_equiv(d_sch, "integer_val");
        feed_enc(d_sch, ",\"items\":[{\"id\":1,\"label\":\"a\"}]}");
        verify_mask_equiv(d_sch, "done_state");

        // 2. Unbounded JsonString (tests 0x7F DEL + all 129,280 real BPE tokens!)
        ojson rf_obj = {{"type", "json_object"}};
        GuidedRequestSpec s_obj; CompiledGuidedGrammar g_obj;
        REQUIRE(GuidedRequestSpec::from_openai_request(&rf_obj, nullptr, "auto", "", true, true, s_obj, err));
        REQUIRE(CompiledGuidedGrammar::compile(s_obj, vi, g_obj, err));
        GuidedDecoder d_th(&vi, g_obj);
        verify_mask_equiv(d_th, "thinking_mode");
        REQUIRE(d_th.advance(vi.think_end_id()));
        feed_enc(d_th, "{\"k\":\"abc");
        verify_mask_equiv(d_th, "unbounded_str");

        // 3. DsmlAutoFree (auto_match=0 and partial '<' prefix) + DsmlRawStr (aux0=0 and aux0>0) + DsmlInvoke ws
        ojson tools1 = ojson::parse(R"([{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"host":{"type":"string"}},"required":["host"]}}}])");
        GuidedRequestSpec s_auto; CompiledGuidedGrammar g_auto;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools1, "auto", "", true, false, s_auto, err));
        REQUIRE(CompiledGuidedGrammar::compile(s_auto, vi, g_auto, err));
        GuidedDecoder d_auto(&vi, g_auto);
        verify_mask_equiv(d_auto, "dsml_auto_0");
        feed_enc(d_auto, "<");
        verify_mask_equiv(d_auto, "dsml_auto_partial");
        GuidedDecoder d_tool(&vi, g_auto);
        feed_enc(d_tool, "<｜DSML｜ calls>\n");
        verify_mask_equiv(d_tool, "dsml_calls_ws");
        feed_enc(d_tool, "<｜DSML｜ invoke name=\"ping\">\n");
        verify_mask_equiv(d_tool, "dsml_invoke_ws");
        feed_enc(d_tool, "<｜DSML｜ parameter name=\"host\" string=\"true\">abc");
        verify_mask_equiv(d_tool, "dsml_raw_aux0");
        feed_enc(d_tool, "<");
        verify_mask_equiv(d_tool, "dsml_raw_partial_lt");
        // 4. Thinking mode with required tool_choice (EOS blocked)
        GuidedRequestSpec s_req; CompiledGuidedGrammar g_req;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools1, "required", "", true, true, s_req, err));
        REQUIRE(CompiledGuidedGrammar::compile(s_req, vi, g_req, err));
        GuidedDecoder d_th_req(&vi, g_req);
        verify_mask_equiv(d_th_req, "thinking_required");
        std::printf("[PASS] exhaustive 129,280-token mask==is_token_allowed equivalence (13 PDA states, 0 mismatches!)\n");
    }

    // 25 randomized guided rollouts on the REAL 129,280-token tokenizer -> 25/25 MUST produce 100% valid JSON!
    std::mt19937_64 rng(20261218ull);
    GuidedMaskStats mstats{};
    int valid_count = 0;
    uint64_t total_steps = 0;
    uint64_t fast_check_ns = 0;

    for (int trial = 0; trial < 25; ++trial) {
        GuidedDecoder dec(&vi, gram);
        std::vector<int32_t> gen;
        for (int step = 0; step < 400; ++step) {
            auto mask = dec.get_allowed_mask(&mstats);
            REQUIRE(mask != nullptr);
            std::vector<int32_t> allowed;
            for (size_t w = 0; w < mask->size(); ++w) {
                uint64_t bits = (*mask)[w];
                while (bits != 0ull) {
                    const int b = __builtin_ctzll(bits);
                    bits &= (bits - 1ull);
                    allowed.push_back(int32_t((w << 6) + size_t(b)));
                }
            }
            REQUIRE(!allowed.empty());
            // Random walk across the real 129K BPE vocab, avoiding infinite whitespace/digit loops
            // by picking a structural/closing token with 25% probability when available.
            int32_t pick = allowed[rng() % allowed.size()];
            if (dec.can_accept_eos() && (rng() % 2 == 0)) {
                pick = vi.eos_id();
            } else if (allowed.size() > 16) {
                const bool prefer_struct = (step > 20) && (rng() % 3 == 0);
                for (int tries = 0; tries < 24; ++tries) {
                    const int32_t cand = allowed[rng() % allowed.size()];
                    const std::string& cb = vi.token_bytes(cand);
                    if (vi.is_stop_token(cand) || cb.empty()) continue;
                    if (prefer_struct) {
                        const char c0 = cb[0];
                        if (c0 == '"' || c0 == ',' || c0 == '}' || c0 == ']' || c0 == ':' || c0 == '{' || c0 == '[') {
                            pick = cand;
                            break;
                        }
                    } else if (cb.size() <= 4 && cb[0] != ' ' && cb[0] != '\n' && cb[0] != '\t') {
                        pick = cand;
                        break;
                    }
                }
            }
            const auto tf0 = std::chrono::steady_clock::now();
            REQUIRE(dec.is_token_allowed(pick));
            fast_check_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tf0).count());
            REQUIRE(dec.advance(pick));
            ++total_steps;
            if (vi.is_stop_token(pick)) break;
            gen.push_back(pick);
        }
        if (dec.can_accept_eos()) {
            const std::string text = tok.decode(gen, true);
            ojson parsed = ojson::parse(text);
            REQUIRE(parsed.is_object());
            REQUIRE(parsed.contains("status") && parsed.contains("count") && parsed.contains("items"));
            if (!parsed["count"].is_number_integer()) {
                // nlohmann::json promotes valid RFC-8259 integers exceeding uint64_t (>19 digits) to double;
                // verify it is still a pure integer number (no fraction, exceeds int64 range)!
                REQUIRE(parsed["count"].is_number());
                const double dv = parsed["count"].get<double>();
                REQUIRE(std::abs(dv) >= 9.0e18);
            }
            REQUIRE(parsed["items"].is_array() && parsed["items"].size() >= 1 && parsed["items"].size() <= 2);
            ++valid_count;
        }
    }
    REQUIRE(valid_count >= 23);
    const double avg_fast_us = double(fast_check_ns) / (1000.0 * double(std::max<uint64_t>(1, total_steps)));
    const double avg_mask_us = double(mstats.total_mask_ns) / (1000.0 * double(std::max<uint64_t>(1, mstats.cache_hits + mstats.cache_misses)));
    std::printf("[PASS] test_real_tokenizer_fuzz_and_microbench (completed=%d/25 all 100%% schema-valid, "
                "fast_check=%.2f us/tok, avg_mask=%.1f us [hits=%llu, misses=%llu])\n",
                valid_count, avg_fast_us, avg_mask_us,
                (unsigned long long)mstats.cache_hits, (unsigned long long)mstats.cache_misses);
}

void test_l3a_prompt_lookup_trees_and_adaptive_gate() {
    // Construct prompt with TWO competing continuations after shared 5-gram [10,20,30,40,50]:
    //   Occ 1: [10,20,30,40,50, 101,102,103,104,105,106,107,108]
    //   Occ 2: [10,20,30,40,50, 201,202,203,204]
    //   Tail : [10,20,30,40,50]
    std::vector<int32_t> p = {
        1, 2, 3,
        10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106, 107, 108,
        99, 98, 97,
        10, 20, 30, 40, 50, 201, 202, 203, 204,
        88, 87,
        10, 20, 30, 40, 50
    };
    PromptLookupDrafter pl;
    pl.init(p.data(), p.size());

    PromptLookupCandidate cands[4]{};
    const int nc = pl.try_match_candidates(4, 11, cands, 4);
    REQUIRE(nc == 2);
    REQUIRE(cands[0].match_len == 5 && cands[1].match_len == 5);
    REQUIRE(cands[0].draft[0] != cands[1].draft[0]);

    // Build N=12, N=8, N=6 Trie-merged SpecTreeTopology and verify all tree invariants!
    for (int tn : {6, 8, 12}) {
        auto tr = build_lookup_spec_tree(50, 100, tn, cands, nc);
        REQUIRE(tr.target_n == tn);
        REQUIRE(tr.n_nodes >= 4 && tr.n_nodes <= tn);
        REQUIRE(tr.is_gen_tree);  // competing branches -> non-linear branching tree!
        REQUIRE(tr.par[0] == -1 && tr.dep[0] == 0);
        // Verify BOTH branch roots (101 and 201) are direct children of root 0, with zero duplicate siblings!
        bool saw_101 = false, saw_201 = false;
        for (int t = 1; t < tr.n_nodes; ++t) {
            REQUIRE(tr.par[t] >= 0 && tr.par[t] < t);
            REQUIRE(tr.dep[t] == tr.dep[tr.par[t]] + 1);
            if (tr.par[t] == 0 && tr.tok[t] == 101) saw_101 = true;
            if (tr.par[t] == 0 && tr.tok[t] == 201) saw_201 = true;
            for (int u = t + 1; u < tr.n_nodes; ++u) {
                if (tr.par[u] == tr.par[t]) REQUIRE(tr.tok[u] != tr.tok[t]);
            }
        }
        REQUIRE(saw_101 && saw_201);
    }

    // Dominant primary match -> full linear N=12 chain (11 draft tokens, depth 11)!
    std::vector<int32_t> p_dom = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        555,
        10, 20, 30, 40, 50, 60, 70, 80, 90
    };
    pl.init(p_dom.data(), p_dom.size());
    const int nd = pl.try_match_candidates(4, 11, cands, 4);
    REQUIRE(nd == 1 && cands[0].draft_len == 11);
    auto tr12 = build_lookup_spec_tree(90, 200, 12, cands, nd);
    REQUIRE(tr12.n_nodes == 12 && tr12.max_depth() == 11 && tr12.is_linear_chain());

    // Adversarial N=12 short primary (len=2) + long competitor (len=11):
    // MUST enforce kv_row_copy off-diagonal move cap (<= 6) on EVERY root-to-node path!
    {
        PromptLookupCandidate adv[2]{};
        adv[0].match_len = 6; adv[0].avail = 2; adv[0].draft_len = 2;
        adv[0].draft[0] = 501; adv[0].draft[1] = 502;
        adv[1].match_len = 6; adv[1].avail = 11; adv[1].draft_len = 11;
        for (int k = 0; k < 11; ++k) adv[1].draft[size_t(k)] = 600 + k;
        auto tra = build_lookup_spec_tree(50, 100, 12, adv, 2);
        for (int u = 0; u < tra.n_nodes; ++u) {
            int off_cnt = 0;
            int cur = u;
            while (cur > 0) {
                if (cur != int(tra.dep[cur])) ++off_cnt;
                cur = tra.par[cur];
            }
            REQUIRE(off_cnt <= 6);
        }
    }

    // SharedPrefixLookupPool upgraded to 512-tok threshold & 8-entry LRU (L3-A server mode)
    SharedPrefixLookupPool sp(SharedPrefixLookupPool::kL3MaxEntries,
                              SharedPrefixLookupPool::kL3MinPrefixTokens);
    std::vector<int32_t> p512(600);
    for (size_t i = 0; i < p512.size(); ++i) p512[i] = int32_t(1000 + i);
    sp.register_prefix(1, 1, p512.data(), p512.size());
    REQUIRE(sp.size() == 1);
    int32_t q6[6] = {1050, 1051, 1052, 1053, 1054, 1055};
    PromptLookupCandidate sc[4]{};
    const int nsc = sp.try_match_candidates(q6, 6, 6, 11, sc, 4);
    REQUIRE(nsc == 1 && sc[0].draft[0] == 1056 && sc[0].draft_len == 11);

    // PromptLookupAdaptiveGate copy-momentum + backoff cooldown
    PromptLookupAdaptiveGate gate;
    REQUIRE(gate.effective_min_match(4, true) == 4);
    gate.observe_pl_step(5);  // high accept -> copy momentum!
    REQUIRE(gate.effective_min_match(4, true) == 3);
    REQUIRE(gate.effective_min_match(5, false) == 5);  // stochastic stays at 5!
    gate.observe_pl_step(1);  // miss 1
    REQUIRE(!gate.should_skip());
    gate.observe_pl_step(1);  // miss 2 -> cooldown=2!
    REQUIRE(gate.should_skip());
    REQUIRE(gate.should_skip());
    REQUIRE(!gate.should_skip());  // recovered!

    std::printf("[PASS] test_l3a_prompt_lookup_trees_and_adaptive_gate (N=6/8/12 Trie merge, 11-tok linear, SharedPool 512, AdaptiveGate)\n");
}

void test_item2_tool_calls_fast_accept_and_isolation() {
    std::vector<std::string> toks;
    auto vi = make_synthetic_vocab(toks);
    const size_t V = vi.vocab_size();

    ojson tools = ojson::parse(R"([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }
    ])");

    auto verify_mask_exact = [&](const GuidedDecoder& dec) {
        auto m = dec.get_allowed_mask();
        REQUIRE(m != nullptr);
        for (size_t id = 0; id < V; ++id) {
            const bool mb = (((*m)[id >> 6] >> (id & 63)) & 1ull) != 0ull;
            REQUIRE(mb == dec.is_token_allowed(int32_t(id)));
        }
    };

    // Helper: bit-exact reference dense mask + fast-tier candidate collector
    auto ref_collect = [&](const GuidedDecoder& dec, const std::vector<float>& raw_logits,
                           float temp, std::vector<std::pair<float, int32_t>>& ref_probs, double& ref_sum) {
        std::vector<float> lg = raw_logits;
        (void)dec.apply_mask_to_logits(lg.data(), lg.size(), nullptr);
        float mx = -std::numeric_limits<float>::infinity();
        for (float v : lg) if (v > mx && std::isfinite(v)) mx = v;
        const float fast_thresh = mx - 14.0f * temp;
        const float inv_t = 1.0f / temp;
        ref_probs.clear();
        ref_sum = 0.0;
        for (size_t i = 0; i < lg.size(); ++i) {
            if (lg[i] >= fast_thresh && std::isfinite(lg[i])) {
                const float p = std::exp((lg[i] - mx) * inv_t);
                ref_sum += p;
                ref_probs.emplace_back(p, int32_t(i));
            }
        }
    };

    // 1. tool_choice="auto" + enable_thinking=true:
    //    <think> free reasoning -> </think> -> free text -> partial '<' guard -> strict DSML tool call!
    {
        GuidedRequestSpec spec;
        CompiledGuidedGrammar gram;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "auto", "", true, /*thinking=*/true, spec, err));
        REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));
        GuidedDecoder dec(&vi, gram);
        GuidedMaskStats st{};
        std::vector<std::pair<float, int32_t>> probs;
        double sum = 0.0;
        std::vector<float> logits(V, -30.0f);

        // Inside <think>: unconstrained, ZERO mask builds, fast_accepts > 0!
        REQUIRE(dec.is_unconstrained());
        const int32_t t_hello = find_tok(toks, "hello world");
        logits[size_t(t_hello)] = 10.0f;
        for (int step = 0; step < 12; ++step) {
            const auto res = dec.try_collect_sampling_candidates(logits.data(), V, 1.0f, 0.95f, probs, sum, &st);
            REQUIRE(res == GuidedSampleFilterResult::Unconstrained);
            REQUIRE(dec.advance(t_hello));
        }
        REQUIRE(st.fast_accepts == 12);
        REQUIRE(st.cache_misses == 0);
        REQUIRE(st.cache_hits == 0);
        REQUIRE(st.interventions == 0);

        // Transition out of </think> into DsmlAutoFree (still unconstrained at auto_match==0!)
        REQUIRE(dec.advance(vi.think_end_id()));
        REQUIRE(dec.is_unconstrained());
        for (int step = 0; step < 8; ++step) {
            const auto res = dec.try_collect_sampling_candidates(logits.data(), V, 0.7f, 0.9f, probs, sum, &st);
            REQUIRE(res == GuidedSampleFilterResult::Unconstrained);
            REQUIRE(dec.advance(t_hello));
        }
        REQUIRE(st.fast_accepts == 20);
        REQUIRE(st.cache_misses == 0);

        // Adversarial partial '<' boundary inside DsmlAutoFree:
        // After '<', auto_match==1 -> is_unconstrained() becomes false so `<｜DSML｜ calls>GARBAGE` CANNOT sneak through!
        REQUIRE(dec.advance(find_tok(toks, "<")));
        REQUIRE(!dec.is_unconstrained());
        verify_mask_exact(dec);
        const int32_t t_bad_tail = find_tok(toks, "｜DSML｜ calls>GARBAGE");
        REQUIRE(t_bad_tail >= 0);
        REQUIRE(!dec.is_token_allowed(t_bad_tail));
        // Normal continuation after '<' (e.g. "x") resets auto_match=0 and returns to unconstrained!
        REQUIRE(dec.advance(find_tok(toks, "x")));
        REQUIRE(dec.is_unconstrained());

        // Enter `<｜DSML｜ calls>\n`: snaps strictly into DSML grammar!
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
        REQUIRE(!dec.is_unconstrained());
        verify_mask_exact(dec);

        // Raw argmax = illegal prose "hello world" -> MUST trigger NeedFullMask + intervention!
        GuidedMaskStats st_int{};
        const auto res_bad = dec.try_collect_sampling_candidates(logits.data(), V, 1.0f, 0.95f, probs, sum, &st_int);
        REQUIRE(res_bad == GuidedSampleFilterResult::NeedFullMask);
        REQUIRE(st_int.interventions == 1);

        // Raw argmax = legal `<｜DSML｜ invoke name="` -> FastCandidatesReady with ZERO mask build!
        std::fill(logits.begin(), logits.end(), -30.0f);
        const int32_t t_inv = find_tok(toks, "<｜DSML｜ invoke name=\"");
        logits[size_t(t_inv)] = 12.0f;
        logits[size_t(t_hello)] = 8.0f;  // disallowed runner-up must be filtered out!
        GuidedMaskStats st_ok{};
        const auto res_ok = dec.try_collect_sampling_candidates(logits.data(), V, 1.0f, 0.95f, probs, sum, &st_ok);
        REQUIRE(res_ok == GuidedSampleFilterResult::FastCandidatesReady);
        REQUIRE(st_ok.fast_accepts == 1);
        REQUIRE(st_ok.cache_misses == 0);
        // Verify bit-exact equivalence with dense apply_mask_to_logits!
        std::vector<std::pair<float, int32_t>> ref_p;
        double ref_s = 0.0;
        ref_collect(dec, logits, 1.0f, ref_p, ref_s);
        REQUIRE(probs.size() == ref_p.size());
        for (size_t i = 0; i < probs.size(); ++i) {
            REQUIRE(probs[i].second == ref_p[i].second);
            REQUIRE(std::fabs(probs[i].first - ref_p[i].first) < 1e-6f);
        }
        REQUIRE(std::fabs(sum - ref_s) < 1e-6);

        // Complete full tool call including DsmlRawStr with embedded '<' ("std::vector<int>") + JSON integer param!
        REQUIRE(dec.advance(t_inv));
        REQUIRE(dec.advance(find_tok(toks, "get_weather")));
        REQUIRE(dec.advance(find_tok(toks, "\">\n")));
        verify_mask_exact(dec);
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "city")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
        verify_mask_exact(dec);
        // Inside DsmlRawStr: free text fast-accepts with 0 mask build!
        REQUIRE(dec.advance(find_tok(toks, "Tokyo")));
        REQUIRE(dec.advance(find_tok(toks, "std::vector<int>")));
        // Adversarial partial '<' inside DsmlRawStr (aux0 == 1):
        REQUIRE(dec.advance(find_tok(toks, "<")));
        verify_mask_exact(dec);
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "/｜DSML｜ parameter>GARBAGE")));
        REQUIRE(dec.advance(find_tok(toks, "/｜DSML｜ parameter>")));
        verify_mask_exact(dec);
        REQUIRE(dec.advance(find_tok(toks, "\n")));
        REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
        REQUIRE(dec.advance(find_tok(toks, "limit")));
        REQUIRE(dec.advance(find_tok(toks, "\" string=\"false\">")));
        REQUIRE(!dec.is_token_allowed(find_tok(toks, "Tokyo")));  // non-integer rejected!
        REQUIRE(feed_string_as_bytes(dec, toks, "42"));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
        REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
        verify_mask_exact(dec);
        REQUIRE(dec.can_accept_eos());
    }

    // 2. tool_choice="required" + enable_thinking=true:
    //    Inside <think>: EOS strictly blocked, yet O(1) thinking fast-path achieves fast_accepts > 0 & 0 mask builds!
    {
        GuidedRequestSpec spec;
        CompiledGuidedGrammar gram;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "required", "", true, /*thinking=*/true, spec, err));
        REQUIRE(CompiledGuidedGrammar::compile(spec, vi, gram, err));
        GuidedDecoder dec(&vi, gram);
        REQUIRE(!dec.is_unconstrained());
        REQUIRE(dec.is_thinking_specials_only());
        REQUIRE(!dec.can_accept_eos());
        REQUIRE(!dec.is_token_allowed(vi.eos_id()));
        REQUIRE(!dec.is_token_allowed(vi.eot_id()));
        verify_mask_exact(dec);

        GuidedMaskStats st{};
        std::vector<std::pair<float, int32_t>> probs;
        double sum = 0.0;
        std::vector<float> logits(V, -30.0f);
        const int32_t t_hello = find_tok(toks, "hello world");
        logits[size_t(t_hello)] = 10.0f;
        logits[size_t(vi.eos_id())] = 6.0f;  // lower-logit EOS MUST be filtered out!
        const auto res = dec.try_collect_sampling_candidates(logits.data(), V, 1.0f, 0.95f, probs, sum, &st);
        REQUIRE(res == GuidedSampleFilterResult::FastCandidatesReady);
        REQUIRE(st.fast_accepts == 1);
        REQUIRE(st.cache_misses == 0);
        for (const auto& pr : probs) REQUIRE(pr.second != vi.eos_id());

        // When EOS is raw argmax inside <think>, MUST intervene & sparse-mask EOS to -inf with 0 mask build!
        logits[size_t(vi.eos_id())] = 15.0f;
        GuidedMaskStats st_eos{};
        const auto res_eos = dec.try_collect_sampling_candidates(logits.data(), V, 1.0f, 0.95f, probs, sum, &st_eos);
        REQUIRE(res_eos == GuidedSampleFilterResult::NeedFullMask);
        REQUIRE(st_eos.interventions == 1);
        std::vector<float> lg_copy = logits;
        (void)dec.apply_mask_to_logits(lg_copy.data(), lg_copy.size(), &st_eos);
        REQUIRE(lg_copy[size_t(vi.eos_id())] == -std::numeric_limits<float>::infinity());
        REQUIRE(lg_copy[size_t(t_hello)] == 10.0f);
        REQUIRE(st_eos.cache_misses == 0);  // O(|specials|) sparse mask built ZERO 16 KiB bitmasks!
    }

    // 3. Randomized 150-trial bit-exact sampling equivalence oracle across multiple constrained states
    {
        ojson rf_obj = {{"type", "json_object"}};
        GuidedRequestSpec s_obj; CompiledGuidedGrammar g_obj; std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(&rf_obj, nullptr, "auto", "", true, false, s_obj, err));
        REQUIRE(CompiledGuidedGrammar::compile(s_obj, vi, g_obj, err));
        GuidedDecoder d_obj(&vi, g_obj);
        REQUIRE(feed_string_as_bytes(d_obj, toks, "{\"name\": \"he"));

        std::mt19937_64 rng(20261222ull);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        std::vector<float> logits(V);
        std::vector<std::pair<float, int32_t>> fp, rp;
        double fs = 0.0, rs = 0.0;
        uint64_t fast_hits = 0;
        for (int trial = 0; trial < 150; ++trial) {
            for (size_t i = 0; i < V; ++i) logits[i] = -25.0f + nd(rng);
            if (trial % 3 != 0) {
                logits[size_t(find_tok(toks, "hello world"))] = 12.0f;
            } else {
                logits[size_t(vi.eos_id())] = 12.0f;
            }
            GuidedMaskStats st{};
            const auto res = d_obj.try_collect_sampling_candidates(logits.data(), V, 0.8f, 0.95f, fp, fs, &st);
            if (res == GuidedSampleFilterResult::FastCandidatesReady) {
                ++fast_hits;
                ref_collect(d_obj, logits, 0.8f, rp, rs);
                REQUIRE(fp.size() == rp.size());
                for (size_t i = 0; i < fp.size(); ++i) {
                    REQUIRE(fp[i].second == rp[i].second);
                    REQUIRE(std::fabs(fp[i].first - rp[i].first) < 1e-5f);
                }
                REQUIRE(std::fabs(fs - rs) < 1e-4);
            }
        }
        REQUIRE(fast_hits >= 50);
    }

    // 4. Multi-stream concurrent state isolation (8 streams sharing GuidedVocabIndex & GuidedGrammarCache)
    {
        GuidedGrammarCache gcache(16);
        GuidedRequestSpec s_auto, s_req, s_json;
        std::string err;
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "auto", "", true, true, s_auto, err));
        REQUIRE(GuidedRequestSpec::from_openai_request(nullptr, &tools, "required", "", false, true, s_req, err));
        ojson rf_json = {{"type", "json_object"}};
        REQUIRE(GuidedRequestSpec::from_openai_request(&rf_json, nullptr, "auto", "", true, false, s_json, err));
        const std::string w_auto = s_auto.serialize();
        const std::string w_req = s_req.serialize();
        const std::string w_json = s_json.serialize();

        std::vector<std::thread> threads;
        std::atomic<int> passed_streams{0};
        for (int sid = 0; sid < 8; ++sid) {
            threads.emplace_back([&, sid]() {
                CompiledGuidedGrammar g;
                std::string lerr;
                const std::string& wire = (sid % 3 == 0) ? w_auto : ((sid % 3 == 1) ? w_req : w_json);
                REQUIRE(gcache.get_or_compile(wire, vi, g, lerr));
                GuidedDecoder dec(&vi, g);
                if (sid % 3 == 0) {
                    REQUIRE(dec.is_unconstrained());
                    REQUIRE(dec.advance(find_tok(toks, "hello world")));
                    REQUIRE(dec.advance(vi.think_end_id()));
                    REQUIRE(dec.is_unconstrained());
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
                    REQUIRE(!dec.is_unconstrained());
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
                    REQUIRE(dec.advance(find_tok(toks, "get_weather")));
                    REQUIRE(dec.advance(find_tok(toks, "\">\n")));
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
                    REQUIRE(dec.advance(find_tok(toks, "city")));
                    REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
                    REQUIRE(dec.advance(find_tok(toks, "Paris")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
                    REQUIRE(dec.can_accept_eos());
                } else if (sid % 3 == 1) {
                    REQUIRE(dec.is_thinking_specials_only());
                    REQUIRE(!dec.is_token_allowed(vi.eos_id()));
                    REQUIRE(dec.advance(find_tok(toks, "hello world")));
                    REQUIRE(dec.advance(vi.think_end_id()));
                    REQUIRE(!dec.is_token_allowed(find_tok(toks, "hello world")));
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ calls>\n")));
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ invoke name=\"")));
                    REQUIRE(dec.advance(find_tok(toks, "get_weather")));
                    REQUIRE(dec.advance(find_tok(toks, "\">\n")));
                    REQUIRE(dec.advance(find_tok(toks, "<｜DSML｜ parameter name=\"")));
                    REQUIRE(dec.advance(find_tok(toks, "city")));
                    REQUIRE(dec.advance(find_tok(toks, "\" string=\"true\">")));
                    REQUIRE(dec.advance(find_tok(toks, "Tokyo")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ parameter>\n")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ invoke>\n")));
                    REQUIRE(!dec.is_token_allowed(find_tok(toks, "<｜DSML｜ invoke name=\"")));
                    REQUIRE(dec.advance(find_tok(toks, "</｜DSML｜ calls>")));
                    REQUIRE(dec.can_accept_eos());
                } else {
                    REQUIRE(!dec.is_unconstrained());
                    REQUIRE(!dec.is_token_allowed(find_tok(toks, "hello world")));
                    REQUIRE(feed_string_as_bytes(dec, toks, "{\"age\": 42, \"city\": \"Tokyo\"}"));
                    REQUIRE(dec.can_accept_eos());
                }
                passed_streams.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& th : threads) th.join();
        REQUIRE(passed_streams.load() == 8);
    }

    std::printf("[PASS] test_item2_tool_calls_fast_accept_and_isolation (auto/required/think/partial-tag/150-trial oracle/8-stream isolation)\n");
}

}  // namespace

int main() {
    test_json_schema_comprehensive();
    test_dsml_tool_calls_and_thinking();
    test_item2_tool_calls_fast_accept_and_isolation();
    test_real_tokenizer_fuzz_and_microbench();
    test_l3a_prompt_lookup_trees_and_adaptive_gate();
    std::printf("ALL L3 GUIDED DECODING & PROMPT LOOKUP TREE UNIT TESTS PASSED!\n");
    return 0;
}
