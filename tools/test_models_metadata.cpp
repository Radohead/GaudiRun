// SPDX-License-Identifier: Apache-2.0
// CPU-only contract test for GET /v1/models capability metadata (dual-model V2 contract).
#include "g2m/models_metadata.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using g2m::ModelsMetadata;
using g2m::build_models_response;
using ojson = nlohmann::ordered_json;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

// Mirror OpenAI-compatible client context-limit extraction priority.
int client_extract_limit(const ojson& m) {
    for (const char* key : {"max_model_len", "max_context_tokens", "context_length", "context_window"}) {
        if (m.contains(key) && m[key].is_number_integer() && m[key].get<int64_t>() > 0) {
            return m[key].get<int>();
        }
    }
    return 0;
}

bool has_modality(const ojson& m, const char* target) {
    if (!m.contains("input_modalities") || !m["input_modalities"].is_array()) return false;
    for (const auto& v : m["input_modalities"]) {
        if (v.is_string() && v.get<std::string>() == target) return true;
    }
    return false;
}

void test_dsv41_full_multimodal() {
    ModelsMetadata meta;
    meta.served_name = "DeepSeek-V4.1-Flash";
    meta.ckpt_dir = "/models/DeepSeek-V4.1-Flash";
    meta.max_seq_len = 524288;
    meta.default_max_tokens = 32768;
    meta.supports_vision = true;
    meta.supports_video = true;
    meta.supports_reasoning = true;
    meta.thinking_levels = {"low", "medium", "high", "xhigh", "max"};
    meta.supports_prompt_caching = true;
    meta.supports_function_calling = true;
    meta.supports_prompt_logprobs = true;
    meta.spec_decoding = true;
    meta.default_temperature = 0.0f;
    meta.default_top_p = 1.0f;

    const ojson resp = build_models_response(meta, 1700000000);
    check(resp.value("object", "") == "list", "dsv41: top-level object is list");
    check(resp.contains("data") && resp["data"].is_array() && resp["data"].size() == 1,
          "dsv41: data has 1 entry");
    const auto& m = resp["data"][0];
    check(m.value("id", "") == "DeepSeek-V4.1-Flash", "dsv41: id preserved");
    check(m.value("object", "") == "model", "dsv41: object is model");
    check(m.value("created", int64_t(0)) == 1700000000, "dsv41: created preserved");
    check(m.value("owned_by", "") == "g2m", "dsv41: owned_by is g2m");
    check(m.value("root", "") == "/models/DeepSeek-V4.1-Flash", "dsv41: root preserved");
    check(m.value("max_model_len", 0) == 524288, "dsv41: max_model_len");
    check(m.value("max_context_tokens", 0) == 524288, "dsv41: max_context_tokens");
    check(m.value("default_max_tokens", 0) == 32768, "dsv41: default_max_tokens");
    check(m.value("supports_vision", false) == true, "dsv41: supports_vision");
    check(has_modality(m, "text") && has_modality(m, "image") && has_modality(m, "video"),
          "dsv41: input_modalities has text, image, video");
    check(m["input_modalities"].size() == 3, "dsv41: input_modalities size == 3");
    check(m["output_modalities"].size() == 1 && m["output_modalities"][0] == "text",
          "dsv41: output_modalities == [text]");
    check(m.value("supports_prompt_caching", false) == true, "dsv41: supports_prompt_caching");
    check(m.value("supports_function_calling", false) == true, "dsv41: supports_function_calling");
    check(m.value("supports_reasoning", false) == true, "dsv41: supports_reasoning");
    check(m["thinking_levels"].is_array() && m["thinking_levels"].size() == 5,
          "dsv41: thinking_levels has 5 tiers");
    check(m["thinking_levels"][0] == "low" && m["thinking_levels"][4] == "max",
          "dsv41: thinking_levels low..max");
    check(m.value("supports_prompt_logprobs", false) == true, "dsv41: supports_prompt_logprobs");
    check(m.value("spec_decoding", false) == true, "dsv41: spec_decoding");
    check(m.value("supports_speculative_decoding", false) == true,
          "dsv41: supports_speculative_decoding");
    check(client_extract_limit(m) == 524288, "dsv41: client limit extractor");
}

void test_mistral5_image_only_vision() {
    ModelsMetadata meta;
    meta.served_name = "NemoChonk-Nano-95B-A7B-Preview";
    meta.ckpt_dir = "/models/NemoChonk-Nano-95B-A7B-Preview";
    meta.max_seq_len = 262144;
    meta.default_max_tokens = 32768;
    meta.supports_vision = true;
    meta.supports_video = false;
    meta.supports_reasoning = true;
    meta.thinking_levels = {};  // boolean think mode
    meta.supports_prompt_caching = true;
    meta.spec_decoding = true;

    const ojson resp = build_models_response(meta, 1700000001);
    const auto& m = resp["data"][0];
    check(m.value("supports_vision", false) == true, "image-only: supports_vision true");
    check(has_modality(m, "text") && has_modality(m, "image") && !has_modality(m, "video"),
          "image-only: input_modalities is [text, image] without video");
    check(m["input_modalities"].size() == 2, "image-only: input_modalities size == 2");
    check(m.value("supports_reasoning", false) == true, "image-only: supports_reasoning true");
    check(m["thinking_levels"].is_array() && m["thinking_levels"].empty(),
          "image-only: thinking_levels empty for boolean think mode");
    check(m.value("spec_decoding", false) == true && m.value("supports_speculative_decoding", false) == true,
          "image-only: speculative decoding true");
}

void test_text_only_non_reasoning() {
    ModelsMetadata meta;
    meta.served_name = "text-only";
    meta.max_seq_len = 32768;
    meta.default_max_tokens = 4096;
    meta.supports_vision = false;
    meta.supports_video = true;  // ignored when supports_vision == false
    meta.supports_reasoning = false;
    meta.thinking_levels = {"low", "high"};  // suppressed when supports_reasoning == false
    meta.supports_prompt_caching = false;
    meta.spec_decoding = false;

    const ojson resp = build_models_response(meta, 1700000002);
    const auto& m = resp["data"][0];
    check(m["input_modalities"].size() == 1 && m["input_modalities"][0] == "text",
          "text-only: input_modalities == [text]");
    check(m.value("supports_vision", true) == false, "text-only: supports_vision false");
    check(m.value("supports_reasoning", true) == false, "text-only: supports_reasoning false");
    check(m["thinking_levels"].is_array() && m["thinking_levels"].empty(),
          "text-only: thinking_levels suppressed");
    check(m.value("supports_prompt_caching", true) == false, "text-only: prompt caching false");
    check(m.value("spec_decoding", true) == false, "text-only: spec_decoding false");
}

void test_float_precision_defaults() {
    ModelsMetadata meta;
    meta.served_name = "float-test";
    meta.max_seq_len = 4096;
    meta.default_max_tokens = 1024;
    meta.default_temperature = 0.7f;
    meta.default_top_p = 0.95f;

    const ojson resp = build_models_response(meta, 1700000003);
    const std::string dumped = resp.dump();
    check(dumped.find("\"default_temperature\":0.7,") != std::string::npos,
          "float: default_temperature serializes as exact 0.7");
    check(dumped.find("\"default_top_p\":0.95}") != std::string::npos,
          "float: default_top_p serializes as exact 0.95");
    check(dumped.find("0.6999999") == std::string::npos,
          "float: no double-widening noise for 0.7f");
    check(dumped.find("0.9499999") == std::string::npos,
          "float: no double-widening noise for 0.95f");
}

}  // namespace

int main() {
    test_dsv41_full_multimodal();
    test_mistral5_image_only_vision();
    test_text_only_non_reasoning();
    test_float_precision_defaults();
    if (g_failures > 0) {
        std::fprintf(stderr, "[FAIL] test_models_metadata: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_models_metadata: ALL checks passed.\n");
    return 0;
}
