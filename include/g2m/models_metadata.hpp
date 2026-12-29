// SPDX-License-Identifier: Apache-2.0
// Layer 2c: Model-agnostic OpenAI /v1/models metadata contract and JSON serializer.
// Every capability flag is supplied by the active ServingBackend through ModelsMetadata,
// so this header keeps ZERO model-specific dependencies and can be shared by any
// Layer-2 / Layer-2c archive (g2m_serving, g2m_server_frontend, tests).
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace g2m {

// Guarded so that including both this header and g2m/serving_frontend.hpp is safe.
#ifndef G2M_OJSON_DEFINED
#define G2M_OJSON_DEFINED
using ojson = nlohmann::ordered_json;
#endif

// Rewrites a float through its shortest decimal spelling ("%.7g") before widening it to
// nlohmann::json's internal number_float_t (double). A plain double(0.7f) serializes as
// 0.699999988079071, which breaks clients that expect the advertised 0.7 / 0.95 defaults.
inline double clean_float_to_double(float v) noexcept {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%.7g", static_cast<double>(v));
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) return static_cast<double>(v);
    char* end = nullptr;
    const double d = std::strtod(buf, &end);
    if (end == buf) return static_cast<double>(v);
    return d;
}

// Advertised capabilities of the model currently served by a ServingBackend.
struct ModelsMetadata {
    std::string served_name;
    std::string ckpt_dir;
    int max_seq_len = 0;
    int default_max_tokens = 0;
    bool supports_vision = false;
    bool supports_video = false;
    bool supports_reasoning = false;
    std::vector<std::string> thinking_levels;
    bool supports_prompt_caching = false;
    bool supports_function_calling = true;
    bool supports_prompt_logprobs = true;
    bool spec_decoding = false;
    float default_temperature = 0.0f;
    float default_top_p = 1.0f;
};

// Builds the /v1/models payload: {"object":"list","data":[<model card>]}.
inline nlohmann::ordered_json build_models_response(const ModelsMetadata& meta, int64_t created_unix) {
    nlohmann::ordered_json m = nlohmann::ordered_json::object();
    m["id"] = meta.served_name;
    m["object"] = "model";
    m["created"] = created_unix;
    m["owned_by"] = "g2m";
    m["max_model_len"] = meta.max_seq_len;
    m["root"] = meta.ckpt_dir;
    m["max_context_tokens"] = meta.max_seq_len;
    m["default_max_tokens"] = meta.default_max_tokens;
    m["supports_vision"] = meta.supports_vision;

    nlohmann::ordered_json input_modalities = nlohmann::ordered_json::array();
    input_modalities.push_back("text");
    if (meta.supports_vision) {
        input_modalities.push_back("image");
        if (meta.supports_video) input_modalities.push_back("video");
    }
    m["input_modalities"] = std::move(input_modalities);

    nlohmann::ordered_json output_modalities = nlohmann::ordered_json::array();
    output_modalities.push_back("text");
    m["output_modalities"] = std::move(output_modalities);

    m["supports_prompt_caching"] = meta.supports_prompt_caching;
    m["supports_function_calling"] = meta.supports_function_calling;
    m["supports_reasoning"] = meta.supports_reasoning;

    nlohmann::ordered_json levels = nlohmann::ordered_json::array();
    if (meta.supports_reasoning) {
        for (const std::string& lv : meta.thinking_levels) levels.push_back(lv);
    }
    m["thinking_levels"] = std::move(levels);

    m["supports_prompt_logprobs"] = meta.supports_prompt_logprobs;
    m["spec_decoding"] = meta.spec_decoding;
    m["supports_speculative_decoding"] = meta.spec_decoding;
    m["default_temperature"] = clean_float_to_double(meta.default_temperature);
    m["default_top_p"] = clean_float_to_double(meta.default_top_p);

    nlohmann::ordered_json data = nlohmann::ordered_json::array();
    data.push_back(std::move(m));

    nlohmann::ordered_json j = nlohmann::ordered_json::object();
    j["object"] = "list";
    j["data"] = std::move(data);
    return j;
}

}  // namespace g2m
