use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::protocol::{ProtocolError, Utf8SseLineBuffer};

/// Validates and translates an Anthropic Messages API request (`POST /v1/messages`)
/// into an OpenAI Chat Completions payload. Fail-closed on malformed inputs.
pub fn translate_anthropic_request(body: &Value) -> Result<Value, ProtocolError> {
    let Some(obj) = body.as_object() else {
        return Err(ProtocolError::bad_request(
            "invalid_request_body",
            "Anthropic request body must be a JSON object",
        ));
    };

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProtocolError::bad_request("missing_model", "Field 'model' must be a non-empty string")
        })?;

    let max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|&v| v >= 1)
        .ok_or_else(|| {
            ProtocolError::bad_request(
                "invalid_max_tokens",
                "Field 'max_tokens' is required and must be a positive integer",
            )
        })?;

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| {
            ProtocolError::bad_request(
                "missing_messages",
                "Field 'messages' is required and must be a non-empty array",
            )
        })?;

    let mut out_messages: Vec<Value> = Vec::with_capacity(raw_messages.len() + 1);

    // Optional top-level `system` (string or array of text blocks)
    if let Some(sys) = obj.get("system") {
        if !sys.is_null() {
            let sys_text = extract_anthropic_system(sys)?;
            if !sys_text.is_empty() {
                out_messages.push(json!({ "role": "system", "content": sys_text }));
            }
        }
    }

    for (idx, msg) in raw_messages.iter().enumerate() {
        translate_anthropic_message(msg, idx, &mut out_messages)?;
    }

    let mut out = Map::new();
    out.insert("model".into(), Value::String(model.to_string()));
    out.insert("max_tokens".into(), Value::Number(max_tokens.into()));
    out.insert("messages".into(), Value::Array(out_messages));

    // Stream flag
    let is_stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(ProtocolError::bad_request(
                "invalid_stream",
                "Field 'stream' must be a boolean",
            ));
        }
    };
    out.insert("stream".into(), Value::Bool(is_stream));
    if is_stream {
        out.insert("stream_options".into(), json!({ "include_usage": true }));
    }

    // Sampling & stop parameters
    if let Some(t) = obj.get("temperature") {
        if !t.is_null() {
            let Some(tv) = t.as_f64() else {
                return Err(ProtocolError::bad_request(
                    "invalid_temperature",
                    "Field 'temperature' must be a number",
                ));
            };
            if !tv.is_finite() || tv < 0.0 {
                return Err(ProtocolError::bad_request(
                    "invalid_temperature",
                    "Field 'temperature' must be a non-negative finite number",
                ));
            }
            out.insert("temperature".into(), t.clone());
        }
    }
    if let Some(tp) = obj.get("top_p") {
        if !tp.is_null() {
            let Some(pv) = tp.as_f64() else {
                return Err(ProtocolError::bad_request(
                    "invalid_top_p",
                    "Field 'top_p' must be a number",
                ));
            };
            if !pv.is_finite() || !(0.0..=1.0).contains(&pv) {
                return Err(ProtocolError::bad_request(
                    "invalid_top_p",
                    "Field 'top_p' must be within [0.0, 1.0]",
                ));
            }
            out.insert("top_p".into(), tp.clone());
        }
    }
    if let Some(tk) = obj.get("top_k") {
        if !tk.is_null() {
            if !tk.is_u64() {
                return Err(ProtocolError::bad_request(
                    "invalid_top_k",
                    "Field 'top_k' must be a non-negative integer",
                ));
            }
            out.insert("top_k".into(), tk.clone());
        }
    }
    if let Some(stops) = obj.get("stop_sequences") {
        if !stops.is_null() {
            let Some(arr) = stops.as_array() else {
                return Err(ProtocolError::bad_request(
                    "invalid_stop_sequences",
                    "Field 'stop_sequences' must be an array of strings",
                ));
            };
            if !arr.iter().all(Value::is_string) {
                return Err(ProtocolError::bad_request(
                    "invalid_stop_sequences",
                    "All entries in 'stop_sequences' must be strings",
                ));
            }
            if !arr.is_empty() {
                out.insert("stop".into(), Value::Array(arr.clone()));
            }
        }
    }

    // Extended thinking mapping (`enabled` / `adaptive` / `disabled`) + optional `output_config.effort`
    let mut budget_effort: Option<&'static str> = None;
    let mut thinking_disabled = false;
    if let Some(thinking) = obj.get("thinking") {
        if !thinking.is_null() {
            let Some(tobj) = thinking.as_object() else {
                return Err(ProtocolError::bad_request(
                    "invalid_thinking",
                    "Field 'thinking' must be an object",
                ));
            };
            match tobj.get("type").and_then(Value::as_str) {
                Some("enabled") => {
                    if let Some(budget) = tobj.get("budget_tokens") {
                        let Some(b) = budget.as_u64() else {
                            return Err(ProtocolError::bad_request(
                                "invalid_budget_tokens",
                                "Field 'thinking.budget_tokens' must be a positive integer",
                            ));
                        };
                        if b == 0 || b >= max_tokens {
                            return Err(ProtocolError::bad_request(
                                "invalid_budget_tokens",
                                "Field 'thinking.budget_tokens' must be >= 1 and < max_tokens",
                            ));
                        }
                        budget_effort = Some(map_budget_tokens_to_effort(b));
                    }
                    out.insert("enable_thinking".into(), Value::Bool(true));
                }
                Some("adaptive") => {
                    out.insert("enable_thinking".into(), Value::Bool(true));
                }
                Some("disabled") => {
                    thinking_disabled = true;
                    out.insert("enable_thinking".into(), Value::Bool(false));
                }
                _ => {
                    return Err(ProtocolError::bad_request(
                        "invalid_thinking_type",
                        "Field 'thinking.type' must be 'enabled', 'adaptive', or 'disabled'",
                    ));
                }
            }
        }
    }

    // Anthropic `output_config.effort` takes precedence over `budget_tokens` tier mapping.
    let mut explicit_effort: Option<String> = None;
    if let Some(oc) = obj.get("output_config") {
        if !oc.is_null() {
            let Some(oc_obj) = oc.as_object() else {
                return Err(ProtocolError::bad_request(
                    "invalid_output_config",
                    "Field 'output_config' must be a JSON object",
                ));
            };
            if let Some(eff_v) = oc_obj.get("effort") {
                if !eff_v.is_null() {
                    let Some(eff_s) = eff_v.as_str() else {
                        return Err(ProtocolError::bad_request(
                            "invalid_output_config_effort",
                            "Field 'output_config.effort' must be a string",
                        ));
                    };
                    if !matches!(eff_s, "low" | "medium" | "high" | "xhigh" | "max") {
                        return Err(ProtocolError::bad_request(
                            "invalid_output_config_effort",
                            format!("Unsupported output_config.effort '{eff_s}'"),
                        ));
                    }
                    explicit_effort = Some(eff_s.to_string());
                }
            }
        }
    }
    if !thinking_disabled {
        if let Some(eff) = explicit_effort {
            out.insert("reasoning_effort".into(), Value::String(eff));
        } else if let Some(eff) = budget_effort {
            out.insert("reasoning_effort".into(), Value::String(eff.to_string()));
        }
    }

    // Tools translation
    if let Some(tools) = obj.get("tools") {
        if !tools.is_null() {
            let Some(arr) = tools.as_array() else {
                return Err(ProtocolError::bad_request(
                    "invalid_tools",
                    "Field 'tools' must be an array",
                ));
            };
            let mut oa_tools = Vec::with_capacity(arr.len());
            for (i, t) in arr.iter().enumerate() {
                let Some(tobj) = t.as_object() else {
                    return Err(ProtocolError::bad_request(
                        "invalid_tool",
                        format!("tools[{i}] must be an object"),
                    ));
                };
                let name = tobj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ProtocolError::bad_request(
                            "invalid_tool",
                            format!("tools[{i}].name must be a non-empty string"),
                        )
                    })?;
                let params = match tobj.get("input_schema") {
                    Some(v) if v.is_object() => v.clone(),
                    Some(_) => {
                        return Err(ProtocolError::bad_request(
                            "invalid_tool_schema",
                            format!("tools[{i}].input_schema must be a JSON object"),
                        ));
                    }
                    None => json!({"type": "object", "properties": {}}),
                };
                let mut fn_obj = Map::new();
                fn_obj.insert("name".into(), Value::String(name.to_string()));
                if let Some(desc) = tobj.get("description").and_then(Value::as_str) {
                    fn_obj.insert("description".into(), Value::String(desc.to_string()));
                }
                fn_obj.insert("parameters".into(), params);
                oa_tools.push(json!({ "type": "function", "function": Value::Object(fn_obj) }));
            }
            if !oa_tools.is_empty() {
                out.insert("tools".into(), Value::Array(oa_tools));
            }
        }
    }

    // tool_choice translation (including optional disable_parallel_tool_use)
    if let Some(tc) = obj.get("tool_choice") {
        if !tc.is_null() {
            let (oa_tc, disable_parallel) = translate_anthropic_tool_choice(tc)?;
            out.insert("tool_choice".into(), oa_tc);
            if let Some(true) = disable_parallel {
                out.insert("parallel_tool_calls".into(), Value::Bool(false));
            }
        }
    }

    // Metadata user_id -> W4.8 user bucket isolation (fail-closed on malformed metadata)
    if let Some(meta) = obj.get("metadata") {
        if !meta.is_null() {
            let Some(mobj) = meta.as_object() else {
                return Err(ProtocolError::bad_request(
                    "invalid_metadata",
                    "Field 'metadata' must be a JSON object",
                ));
            };
            if let Some(uid_val) = mobj.get("user_id") {
                if !uid_val.is_null() {
                    let Some(user_id) = uid_val.as_str() else {
                        return Err(ProtocolError::bad_request(
                            "invalid_metadata",
                            "Field 'metadata.user_id' must be a string",
                        ));
                    };
                    let trimmed = user_id.trim();
                    if !trimmed.is_empty() {
                        out.insert("user".into(), Value::String(trimmed.to_string()));
                    }
                }
            }
        }
    }

    Ok(Value::Object(out))
}

fn map_budget_tokens_to_effort(budget_tokens: u64) -> &'static str {
    match budget_tokens {
        0..=2_048 => "low",
        2_049..=8_192 => "medium",
        8_193..=16_384 => "high",
        16_385..=32_768 => "xhigh",
        _ => "max",
    }
}

fn extract_anthropic_system(sys: &Value) -> Result<String, ProtocolError> {
    match sys {
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut joined = String::new();
            for (i, b) in blocks.iter().enumerate() {
                let Some(bobj) = b.as_object() else {
                    return Err(ProtocolError::bad_request(
                        "invalid_system_block",
                        format!("system[{i}] must be an object"),
                    ));
                };
                if bobj.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(ProtocolError::bad_request(
                        "invalid_system_block",
                        format!("system[{i}].type must be 'text'"),
                    ));
                }
                let text = bobj
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::bad_request(
                            "invalid_system_block",
                            format!("system[{i}].text must be a string"),
                        )
                    })?;
                if !joined.is_empty() {
                    joined.push('\n');
                }
                joined.push_str(text);
            }
            Ok(joined)
        }
        _ => Err(ProtocolError::bad_request(
            "invalid_system",
            "Field 'system' must be a string or an array of text blocks",
        )),
    }
}

fn translate_anthropic_tool_choice(tc: &Value) -> Result<(Value, Option<bool>), ProtocolError> {
    let Some(obj) = tc.as_object() else {
        return Err(ProtocolError::bad_request(
            "invalid_tool_choice",
            "Field 'tool_choice' must be an object",
        ));
    };
    let disable_parallel = match obj.get("disable_parallel_tool_use") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => {
            return Err(ProtocolError::bad_request(
                "invalid_tool_choice",
                "tool_choice.disable_parallel_tool_use must be a boolean",
            ));
        }
    };
    let choice = match obj.get("type").and_then(Value::as_str) {
        Some("auto") => Value::String("auto".into()),
        Some("any") => Value::String("required".into()),
        Some("none") => Value::String("none".into()),
        Some("tool") => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_tool_choice",
                        "tool_choice.type='tool' requires a non-empty 'name'",
                    )
                })?;
            json!({"type": "function", "function": {"name": name}})
        }
        _ => {
            return Err(ProtocolError::bad_request(
                "invalid_tool_choice",
                "tool_choice.type must be 'auto', 'any', 'none', or 'tool'",
            ));
        }
    };
    Ok((choice, disable_parallel))
}

fn translate_anthropic_message(
    msg: &Value,
    idx: usize,
    out: &mut Vec<Value>,
) -> Result<(), ProtocolError> {
    let Some(obj) = msg.as_object() else {
        return Err(ProtocolError::bad_request(
            "invalid_message",
            format!("messages[{idx}] must be an object"),
        ));
    };
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ProtocolError::bad_request(
                "invalid_message_role",
                format!("messages[{idx}].role must be a string"),
            )
        })?;
    if role != "user" && role != "assistant" {
        return Err(ProtocolError::bad_request(
            "invalid_message_role",
            format!("messages[{idx}].role must be 'user' or 'assistant', got '{role}'"),
        ));
    }

    let content = obj.get("content").ok_or_else(|| {
        ProtocolError::bad_request(
            "missing_message_content",
            format!("messages[{idx}].content is required"),
        )
    })?;

    match content {
        Value::String(s) => {
            out.push(json!({"role": role, "content": s}));
            Ok(())
        }
        Value::Array(blocks) => {
            if blocks.is_empty() {
                return Err(ProtocolError::bad_request(
                    "empty_message_content",
                    format!("messages[{idx}].content array must not be empty"),
                ));
            }
            if role == "user" {
                let mut user_parts: Vec<Value> = Vec::new();
                let mut has_image = false;
                let mut plain_text = String::new();
                for (bi, blk) in blocks.iter().enumerate() {
                    let Some(bobj) = blk.as_object() else {
                        return Err(ProtocolError::bad_request(
                            "invalid_content_block",
                            format!("messages[{idx}].content[{bi}] must be an object"),
                        ));
                    };
                    match bobj.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            let t = bobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                                ProtocolError::bad_request(
                                    "invalid_content_block",
                                    format!("messages[{idx}].content[{bi}].text must be a string"),
                                )
                            })?;
                            if !plain_text.is_empty() {
                                plain_text.push('\n');
                            }
                            plain_text.push_str(t);
                            user_parts.push(json!({"type": "text", "text": t}));
                        }
                        Some("image") => {
                            has_image = true;
                            let url = extract_anthropic_image_url(bobj, idx, bi)?;
                            user_parts
                                .push(json!({"type": "image_url", "image_url": {"url": url}}));
                        }
                        Some("tool_result") => {
                            let tool_use_id = bobj
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .ok_or_else(|| {
                                    ProtocolError::bad_request(
                                        "invalid_tool_result",
                                        format!(
                                            "messages[{idx}].content[{bi}].tool_use_id is required"
                                        ),
                                    )
                                })?;
                            if let Some(ie) = bobj.get("is_error") {
                                if !ie.is_null() && !ie.is_boolean() {
                                    return Err(ProtocolError::bad_request(
                                        "invalid_tool_result",
                                        format!(
                                            "messages[{idx}].content[{bi}].is_error must be a boolean"
                                        ),
                                    ));
                                }
                            }
                            let res_content = extract_tool_result_text(bobj.get("content"))?;
                            out.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": res_content
                            }));
                        }
                        other => {
                            return Err(ProtocolError::bad_request(
                                "unsupported_content_block",
                                format!(
                                    "messages[{idx}].content[{bi}] has unsupported user block type {other:?}"
                                ),
                            ));
                        }
                    }
                }
                if !user_parts.is_empty() {
                    if has_image {
                        out.push(json!({"role": "user", "content": user_parts}));
                    } else {
                        out.push(json!({"role": "user", "content": plain_text}));
                    }
                }
                Ok(())
            } else {
                // Assistant message blocks: thinking, text, tool_use
                let mut thinking_text = String::new();
                let mut text_content = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                for (bi, blk) in blocks.iter().enumerate() {
                    let Some(bobj) = blk.as_object() else {
                        return Err(ProtocolError::bad_request(
                            "invalid_content_block",
                            format!("messages[{idx}].content[{bi}] must be an object"),
                        ));
                    };
                    match bobj.get("type").and_then(Value::as_str) {
                        Some("thinking") => {
                            let th = bobj.get("thinking").and_then(Value::as_str).ok_or_else(
                                || {
                                    ProtocolError::bad_request(
                                        "invalid_content_block",
                                        format!(
                                            "messages[{idx}].content[{bi}].thinking must be a string"
                                        ),
                                    )
                                },
                            )?;
                            thinking_text.push_str(th);
                        }
                        Some("redacted_thinking") => {}
                        Some("text") => {
                            let t = bobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                                ProtocolError::bad_request(
                                    "invalid_content_block",
                                    format!("messages[{idx}].content[{bi}].text must be a string"),
                                )
                            })?;
                            text_content.push_str(t);
                        }
                        Some("tool_use") => {
                            let id = bobj
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .ok_or_else(|| {
                                    ProtocolError::bad_request(
                                        "invalid_tool_use",
                                        format!("messages[{idx}].content[{bi}].id is required"),
                                    )
                                })?;
                            let name = bobj
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .ok_or_else(|| {
                                    ProtocolError::bad_request(
                                        "invalid_tool_use",
                                        format!("messages[{idx}].content[{bi}].name is required"),
                                    )
                                })?;
                            let input_val = bobj.get("input").ok_or_else(|| {
                                ProtocolError::bad_request(
                                    "invalid_tool_use",
                                    format!("messages[{idx}].content[{bi}].input is required"),
                                )
                            })?;
                            if !input_val.is_object() {
                                return Err(ProtocolError::bad_request(
                                    "invalid_tool_use",
                                    format!(
                                        "messages[{idx}].content[{bi}].input must be a JSON object"
                                    ),
                                ));
                            }
                            let args_str = serde_json::to_string(input_val).unwrap_or_else(|_| "{}".into());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args_str
                                }
                            }));
                        }
                        other => {
                            return Err(ProtocolError::bad_request(
                                "unsupported_content_block",
                                format!(
                                    "messages[{idx}].content[{bi}] has unsupported assistant block type {other:?}"
                                ),
                            ));
                        }
                    }
                }
                let mut amsg = Map::new();
                amsg.insert("role".into(), Value::String("assistant".into()));
                if text_content.is_empty() && !tool_calls.is_empty() {
                    amsg.insert("content".into(), Value::Null);
                } else {
                    amsg.insert("content".into(), Value::String(text_content));
                }
                if !thinking_text.is_empty() {
                    amsg.insert("reasoning_content".into(), Value::String(thinking_text));
                }
                if !tool_calls.is_empty() {
                    amsg.insert("tool_calls".into(), Value::Array(tool_calls));
                }
                out.push(Value::Object(amsg));
                Ok(())
            }
        }
        _ => Err(ProtocolError::bad_request(
            "invalid_message_content",
            format!("messages[{idx}].content must be a string or an array"),
        )),
    }
}

fn extract_anthropic_image_url(
    bobj: &Map<String, Value>,
    msg_idx: usize,
    blk_idx: usize,
) -> Result<String, ProtocolError> {
    let Some(src) = bobj.get("source").and_then(Value::as_object) else {
        return Err(ProtocolError::bad_request(
            "invalid_image_block",
            format!("messages[{msg_idx}].content[{blk_idx}].source is required"),
        ));
    };
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media_type = src
                .get("media_type")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_image_block",
                        "base64 image requires media_type",
                    )
                })?;
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request("invalid_image_block", "base64 image requires data")
                })?;
            Ok(format!("data:{media_type};base64,{data}"))
        }
        Some("url") => src
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or_else(|| {
                ProtocolError::bad_request("invalid_image_block", "url image requires url")
            }),
        _ => Err(ProtocolError::bad_request(
            "invalid_image_block",
            "image.source.type must be 'base64' or 'url'",
        )),
    }
}

fn extract_tool_result_text(val: Option<&Value>) -> Result<String, ProtocolError> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(items)) => {
            let mut buf = String::new();
            for (i, item) in items.iter().enumerate() {
                let Some(iobj) = item.as_object() else {
                    return Err(ProtocolError::bad_request(
                        "invalid_tool_result_content",
                        format!("tool_result.content[{i}] must be an object"),
                    ));
                };
                match iobj.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let t = iobj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ProtocolError::bad_request(
                                "invalid_tool_result_content",
                                format!("tool_result.content[{i}].text must be a string"),
                            )
                        })?;
                        if !buf.is_empty() {
                            buf.push('\n');
                        }
                        buf.push_str(t);
                    }
                    other => {
                        return Err(ProtocolError::bad_request(
                            "unsupported_tool_result_block",
                            format!("tool_result.content[{i}] has unsupported block type {other:?}"),
                        ));
                    }
                }
            }
            Ok(buf)
        }
        Some(_) => Err(ProtocolError::bad_request(
            "invalid_tool_result_content",
            "tool_result.content must be a string or an array of content blocks",
        )),
    }
}

pub fn map_openai_finish_reason_to_anthropic(
    finish_reason: Option<&str>,
    has_tool_use: bool,
) -> &'static str {
    match finish_reason {
        Some("tool_calls" | "function_call") => "tool_use",
        Some("length") => "max_tokens",
        Some("content_filter") => "refusal",
        Some("stop") => {
            if has_tool_use {
                "tool_use"
            } else {
                "end_turn"
            }
        }
        _ => {
            if has_tool_use {
                "tool_use"
            } else {
                "end_turn"
            }
        }
    }
}

/// Translates a non-streaming OpenAI Chat Completions JSON response into an Anthropic Messages JSON response.
pub fn translate_openai_to_anthropic_response(
    oa: &Value,
    requested_model: &str,
) -> Result<Value, ProtocolError> {
    let choice = oa
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .ok_or_else(|| {
            ProtocolError::bad_gateway(
                "missing_upstream_choice",
                "Upstream response missing choices[0]",
            )
        })?;
    let msg = choice.get("message").ok_or_else(|| {
        ProtocolError::bad_gateway(
            "missing_upstream_message",
            "Upstream response missing choices[0].message",
        )
    })?;

    let mut content_blocks: Vec<Value> = Vec::new();
    if let Some(thinking) = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        content_blocks.push(json!({
            "type": "thinking",
            "thinking": thinking
        }));
    }
    if let Some(text) = msg
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        content_blocks.push(json!({
            "type": "text",
            "text": text
        }));
    }
    let mut has_tool_use = false;
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for (i, tc) in tcs.iter().enumerate() {
            has_tool_use = true;
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("toolu_{i}"));
            let fn_obj = tc.get("function");
            let name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let args_raw = fn_obj
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let parsed_input = if args_raw.trim().is_empty() {
                json!({})
            } else {
                match serde_json::from_str::<Value>(args_raw) {
                    Ok(v) if v.is_object() => v,
                    _ => {
                        return Err(ProtocolError::bad_gateway(
                            "invalid_tool_arguments",
                            format!(
                                "Upstream tool_calls[{i}] ('{name}') returned non-object or malformed JSON arguments"
                            ),
                        ));
                    }
                }
            };
            content_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": parsed_input
            }));
        }
    }
    if content_blocks.is_empty() {
        content_blocks.push(json!({"type": "text", "text": ""}));
    }

    let stop_reason = map_openai_finish_reason_to_anthropic(
        choice.get("finish_reason").and_then(Value::as_str),
        has_tool_use,
    );
    let raw_id = oa
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("msg_g2m");
    let msg_id = if raw_id.starts_with("msg_") {
        raw_id.to_string()
    } else {
        format!("msg_{raw_id}")
    };
    let model = oa
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(requested_model);

    let usage = oa.get("usage");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_tokens = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    // Per Anthropic Messages spec, `usage.input_tokens` counts ONLY uncached tokens
    // (`total_input = input_tokens + cache_read_input_tokens + cache_creation_input_tokens`).
    let uncached_input_tokens = prompt_tokens.saturating_sub(cached_tokens.unwrap_or(0));
    let mut usage_obj = Map::new();
    usage_obj.insert("input_tokens".into(), uncached_input_tokens.into());
    usage_obj.insert("output_tokens".into(), output_tokens.into());
    if let Some(cached) = cached_tokens {
        usage_obj.insert("cache_read_input_tokens".into(), cached.into());
    }

    Ok(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": Value::Object(usage_obj),
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ActiveAnthropicBlock {
    Thinking(usize),
    Text(usize),
    ToolUse {
        block_index: usize,
        openai_tc_index: usize,
        call_id: Option<String>,
        name: Option<String>,
        start_emitted: bool,
    },
}

#[derive(Debug, Default, Clone)]
struct BufferedToolCall {
    call_id: Option<String>,
    name: Option<String>,
    arg_chunks: Vec<String>,
}

/// Stateful, byte-safe SSE translator: OpenAI Chat Completions SSE -> Anthropic Messages SSE.
pub struct AnthropicSseTranslator {
    line_buf: Utf8SseLineBuffer,
    msg_id: String,
    model: String,
    started: bool,
    finished: bool,
    next_block_idx: usize,
    active_block: Option<ActiveAnthropicBlock>,
    buffered_tools: BTreeMap<usize, BufferedToolCall>,
    has_tool_use: bool,
    finish_reason: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: Option<u64>,
}

impl AnthropicSseTranslator {
    pub fn new(req_id: &str, model: &str) -> Self {
        Self {
            line_buf: Utf8SseLineBuffer::default(),
            msg_id: format!("msg_{req_id}"),
            model: model.to_string(),
            started: false,
            finished: false,
            next_block_idx: 0,
            active_block: None,
            buffered_tools: BTreeMap::new(),
            has_tool_use: false,
            finish_reason: None,
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: None,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn push_chunk(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut out = String::new();
        for line in self.line_buf.push_bytes(bytes) {
            self.process_line(&line, &mut out);
        }
        out.into_bytes()
    }

    pub fn finish_eof(&mut self, premature: bool, error_message: Option<&str>) -> Vec<u8> {
        let mut out = String::new();
        if let Some(rem) = self.line_buf.flush() {
            self.process_line(&rem, &mut out);
        }
        if !self.finished {
            if premature {
                let msg = error_message.unwrap_or("upstream stream terminated prematurely");
                self.emit_sse_event(
                    &mut out,
                    "error",
                    &json!({
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": msg
                        }
                    }),
                );
                self.finished = true;
            } else {
                self.emit_terminal(&mut out);
            }
        }
        out.into_bytes()
    }

    fn process_line(&mut self, line: &str, out: &mut String) {
        if self.finished || line.is_empty() || line.starts_with(':') {
            return;
        }
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let payload = data.trim();
        if payload == "[DONE]" {
            self.emit_terminal(out);
            return;
        }
        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            return;
        };

        // Propagate mid-stream upstream SSE error payloads immediately (never fake message_stop).
        if let Some(err_obj) = val.get("error").and_then(Value::as_object) {
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream stream error");
            let etype = err_obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("api_error");
            let mapped = match etype {
                "invalid_request_error" => "invalid_request_error",
                "rate_limit_error" => "rate_limit_error",
                "overloaded_error" => "overloaded_error",
                _ => "api_error",
            };
            self.emit_sse_event(
                out,
                "error",
                &json!({
                    "type": "error",
                    "error": {
                        "type": mapped,
                        "message": msg
                    }
                }),
            );
            self.finished = true;
            return;
        }

        if let Some(id) = val.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            if !self.started {
                self.msg_id = if id.starts_with("msg_") {
                    id.to_string()
                } else {
                    format!("msg_{id}")
                };
            }
        }
        if let Some(m) = val.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            if !self.started {
                self.model = m.to_string();
            }
        }

        // Capture usage whenever upstream sends it (often in final chunk before [DONE])
        if let Some(usage) = val.get("usage").and_then(Value::as_object) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.input_tokens = pt;
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.output_tokens = ct;
            }
            if let Some(cached) = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
            {
                self.cache_read_tokens = Some(cached);
            }
        }

        let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            return;
        };

        let chunk_fr = choice.get("finish_reason").and_then(Value::as_str);
        if let Some(fr) = chunk_fr {
            self.finish_reason = Some(fr.to_string());
        }

        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            let reasoning = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let text = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let tool_calls = delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty());

            if reasoning.is_some() || text.is_some() || tool_calls.is_some() {
                self.ensure_message_start(out);
            }

            if let Some(th) = reasoning {
                let idx = self.ensure_thinking_block(out);
                self.emit_sse_event(
                    out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": th
                        }
                    }),
                );
            }

            if let Some(t) = text {
                let idx = self.ensure_text_block(out);
                self.emit_sse_event(
                    out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "text_delta",
                            "text": t
                        }
                    }),
                );
            }

            if let Some(tcs) = tool_calls {
                for tc in tcs {
                    self.has_tool_use = true;
                    let oa_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let tc_id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let fn_obj = tc.get("function");
                    let fn_name = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let fn_args = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());

                    self.handle_tool_delta(out, oa_idx, tc_id, fn_name, fn_args);
                }
            }
        }
        // Flush active/buffered blocks immediately once finish_reason arrives so zero-arg
        // tool calls emit start+stop promptly before any delayed usage/[DONE] frame.
        if chunk_fr.is_some() {
            self.close_active_block(out);
        }
    }

    fn ensure_message_start(&mut self, out: &mut String) {
        if self.started {
            return;
        }
        self.started = true;
        self.emit_sse_event(
            out,
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": self.input_tokens.saturating_sub(self.cache_read_tokens.unwrap_or(0)),
                        "output_tokens": 0
                    }
                }
            }),
        );
    }

    fn emit_tool_start(
        &self,
        out: &mut String,
        block_index: usize,
        openai_tc_index: usize,
        call_id: Option<&str>,
        name: Option<&str>,
    ) {
        let cid = call_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("toolu_{openai_tc_index}"));
        let tname = name.unwrap_or("unknown");
        self.emit_sse_event(
            out,
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": cid,
                    "name": tname,
                    "input": {}
                }
            }),
        );
    }

    fn close_active_block(&mut self, out: &mut String) {
        if let Some(active) = self.active_block.take() {
            match active {
                ActiveAnthropicBlock::Thinking(idx) | ActiveAnthropicBlock::Text(idx) => {
                    self.emit_sse_event(
                        out,
                        "content_block_stop",
                        &json!({
                            "type": "content_block_stop",
                            "index": idx
                        }),
                    );
                }
                ActiveAnthropicBlock::ToolUse {
                    block_index,
                    openai_tc_index,
                    call_id,
                    name,
                    start_emitted,
                } => {
                    if !start_emitted {
                        self.emit_tool_start(
                            out,
                            block_index,
                            openai_tc_index,
                            call_id.as_deref(),
                            name.as_deref(),
                        );
                    }
                    self.emit_sse_event(
                        out,
                        "content_block_stop",
                        &json!({
                            "type": "content_block_stop",
                            "index": block_index
                        }),
                    );
                }
            }
        }
        // Flush any buffered parallel tool calls in deterministic index order so Anthropic
        // SSE blocks remain strictly sequential with zero post-stop deltas.
        let buffered = std::mem::take(&mut self.buffered_tools);
        for (oa_idx, bt) in buffered {
            let block_index = self.next_block_idx;
            self.next_block_idx += 1;
            self.emit_tool_start(
                out,
                block_index,
                oa_idx,
                bt.call_id.as_deref(),
                bt.name.as_deref(),
            );
            for partial in bt.arg_chunks {
                self.emit_sse_event(
                    out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": partial
                        }
                    }),
                );
            }
            self.emit_sse_event(
                out,
                "content_block_stop",
                &json!({
                    "type": "content_block_stop",
                    "index": block_index
                }),
            );
        }
    }

    fn ensure_thinking_block(&mut self, out: &mut String) -> usize {
        if let Some(ActiveAnthropicBlock::Thinking(i)) = self.active_block {
            return i;
        }
        self.close_active_block(out);
        let idx = self.next_block_idx;
        self.next_block_idx += 1;
        self.active_block = Some(ActiveAnthropicBlock::Thinking(idx));
        self.emit_sse_event(
            out,
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "thinking",
                    "thinking": ""
                }
            }),
        );
        idx
    }

    fn ensure_text_block(&mut self, out: &mut String) -> usize {
        if let Some(ActiveAnthropicBlock::Text(i)) = self.active_block {
            return i;
        }
        self.close_active_block(out);
        let idx = self.next_block_idx;
        self.next_block_idx += 1;
        self.active_block = Some(ActiveAnthropicBlock::Text(idx));
        self.emit_sse_event(
            out,
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "text",
                    "text": ""
                }
            }),
        );
        idx
    }

    fn handle_tool_delta(
        &mut self,
        out: &mut String,
        openai_tc_index: usize,
        id: Option<&str>,
        name: Option<&str>,
        args: Option<&str>,
    ) {
        // Case 1: Active block is already a ToolUse for a DIFFERENT openai_tc_index -> buffer
        // so interleaved parallel tool calls never emit deltas after content_block_stop.
        if let Some(ActiveAnthropicBlock::ToolUse {
            openai_tc_index: cur_oa,
            ..
        }) = self.active_block
        {
            if cur_oa != openai_tc_index {
                let entry = self.buffered_tools.entry(openai_tc_index).or_default();
                if let Some(cid) = id {
                    entry.call_id = Some(cid.to_string());
                }
                if let Some(n) = name {
                    entry.name.get_or_insert_with(String::new).push_str(n);
                }
                if let Some(partial) = args {
                    entry.arg_chunks.push(partial.to_string());
                }
                return;
            }
        } else {
            // Transitioning from None / Thinking / Text -> open this tool as the live stream.
            self.close_active_block(out);
            let block_index = self.next_block_idx;
            self.next_block_idx += 1;
            self.active_block = Some(ActiveAnthropicBlock::ToolUse {
                block_index,
                openai_tc_index,
                call_id: None,
                name: None,
                start_emitted: false,
            });
        }

        // Now active_block is ToolUse for `openai_tc_index`. Merge split id/name and defer
        // `content_block_start` until `name` is known (or first arguments arrive).
        let emit_start_params = if let Some(ActiveAnthropicBlock::ToolUse {
            block_index,
            openai_tc_index: oa,
            call_id,
            name: cur_name,
            start_emitted,
        }) = self.active_block.as_mut()
        {
            if let Some(cid) = id {
                *call_id = Some(cid.to_string());
            }
            if let Some(n) = name {
                if !*start_emitted {
                    cur_name.get_or_insert_with(String::new).push_str(n);
                }
            }
            // Defer `content_block_start` until first non-empty `arguments` arrives
            // (or `close_active_block` on block/stream end) so `function.name` split across
            // multiple SSE frames (e.g. "get_" + "weather") is never truncated.
            if !*start_emitted && args.is_some() {
                *start_emitted = true;
                Some((*block_index, *oa, call_id.clone(), cur_name.clone()))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((bidx, oa, cid, nm)) = emit_start_params {
            self.emit_tool_start(out, bidx, oa, cid.as_deref(), nm.as_deref());
        }

        if let Some(partial) = args {
            if let Some(ActiveAnthropicBlock::ToolUse { block_index, .. }) = self.active_block {
                self.emit_sse_event(
                    out,
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": partial
                        }
                    }),
                );
            }
        }
    }

    fn emit_terminal(&mut self, out: &mut String) {
        if self.finished {
            return;
        }
        self.ensure_message_start(out);
        self.close_active_block(out);
        let stop_reason =
            map_openai_finish_reason_to_anthropic(self.finish_reason.as_deref(), self.has_tool_use);
        let mut usage_obj = Map::new();
        usage_obj.insert("output_tokens".into(), self.output_tokens.into());
        if self.input_tokens > 0 || self.cache_read_tokens.is_some() {
            let uncached_input = self
                .input_tokens
                .saturating_sub(self.cache_read_tokens.unwrap_or(0));
            usage_obj.insert("input_tokens".into(), uncached_input.into());
        }
        if let Some(c) = self.cache_read_tokens {
            usage_obj.insert("cache_read_input_tokens".into(), c.into());
        }
        self.emit_sse_event(
            out,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null
                },
                "usage": Value::Object(usage_obj)
            }),
        );
        self.emit_sse_event(out, "message_stop", &json!({"type": "message_stop"}));
        self.finished = true;
    }

    fn emit_sse_event(&self, out: &mut String, event: &str, payload: &Value) {
        out.push_str("event: ");
        out.push_str(event);
        out.push_str("\ndata: ");
        out.push_str(&payload.to_string());
        out.push_str("\n\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_full_anthropic_request_with_thinking_tools_and_tool_result() {
        let req = json!({
            "model": "dsv41",
            "max_tokens": 2048,
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "tools": [{
                "name": "get_weather",
                "description": "Lookup weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": {"type": "auto"},
            "stop_sequences": ["END"],
            "metadata": {"user_id": "u-42"},
            "stream": true,
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Need tool"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "15C sunny"}
                ]}
            ]
        });

        let oa = translate_anthropic_request(&req).unwrap();
        assert_eq!(oa["model"], json!("dsv41"));
        assert_eq!(oa["enable_thinking"], json!(true));
        assert_eq!(oa["user"], json!("u-42"));
        assert_eq!(oa["stop"], json!(["END"]));
        assert_eq!(oa["stream_options"]["include_usage"], json!(true));
        let msgs = oa["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], json!("system"));
        assert_eq!(msgs[2]["reasoning_content"], json!("Need tool"));
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], json!("get_weather"));
        assert_eq!(msgs[3]["role"], json!("tool"));
        assert_eq!(msgs[3]["tool_call_id"], json!("toolu_1"));
    }

    #[test]
    fn anthropic_request_fails_closed_on_malformed_inputs() {
        assert!(translate_anthropic_request(&json!({})).is_err());
        assert!(translate_anthropic_request(&json!({"model": "dsv41", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]})).is_err());
        assert!(translate_anthropic_request(&json!({"model": "dsv41", "max_tokens": 100, "messages": []})).is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41",
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 200},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41",
            "max_tokens": 100,
            "messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": "not-an-object"}]}]
        }))
        .is_err());
    }

    #[test]
    fn anthropic_sse_translator_handles_thinking_text_tool_calls_and_one_byte_utf8_splits() {
        let mut tr = AnthropicSseTranslator::new("req1", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"cmpl-1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"reasoning_content\":\"思考中\"}}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":35,\"prompt_tokens_details\":{\"cached_tokens\":64}}}\n\n",
            "data: [DONE]\n\n"
        );
        // Feed 1 byte at a time to stress chunk boundaries & multi-byte Chinese UTF-8
        let mut out_bytes = Vec::new();
        for b in raw_sse.as_bytes() {
            out_bytes.extend(tr.push_chunk(&[*b]));
        }
        let out = String::from_utf8(out_bytes).unwrap();
        assert!(out.contains("event: message_start"));
        assert!(out.contains("\"thinking\":\"思考中\""));
        assert!(out.contains("\"text\":\"你好\""));
        assert!(out.contains("\"type\":\"tool_use\""));
        assert!(out.contains("\"name\":\"get_weather\""));
        assert!(out.contains("\"partial_json\":\"{\\\"city\\\":\""));
        assert!(out.contains("\"stop_reason\":\"tool_use\""));
        assert!(out.contains("\"output_tokens\":35"));
        assert!(out.contains("\"input_tokens\":56"));
        assert!(out.contains("\"cache_read_input_tokens\":64"));
        assert!(out.contains("event: message_stop"));
        assert!(tr.is_finished());
    }

    #[test]
    fn anthropic_sse_handles_split_id_name_interleaved_tools_and_midstream_error() {
        // 1. Split id/name across frames + interleaved parallel tool_calls (0 -> 1 -> 0 -> 1)
        let mut tr = AnthropicSseTranslator::new("req_split", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"c1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"UTC\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out = String::from_utf8(tr.push_chunk(raw_sse.as_bytes())).unwrap();
        assert!(!out.contains("\"name\":\"unknown\""), "must defer start until name arrives: {out}");

        // Parse every SSE event and enforce strict Anthropic block lifecycle invariants:
        // zero content_block_delta after content_block_stop for the same index!
        let mut stopped = std::collections::HashSet::new();
        let mut names_by_idx = std::collections::BTreeMap::new();
        let mut json_by_idx: std::collections::BTreeMap<u64, String> =
            std::collections::BTreeMap::new();
        for line in out.lines() {
            if let Some(d) = line.strip_prefix("data: ") {
                let v: Value = serde_json::from_str(d).unwrap();
                match v["type"].as_str().unwrap_or("") {
                    "content_block_start" => {
                        let idx = v["index"].as_u64().unwrap();
                        names_by_idx.insert(idx, v["content_block"]["name"].as_str().unwrap().to_string());
                    }
                    "content_block_delta" => {
                        let idx = v["index"].as_u64().unwrap();
                        assert!(
                            !stopped.contains(&idx),
                            "protocol violation: delta emitted after stop for block {idx}"
                        );
                        if let Some(p) = v["delta"]["partial_json"].as_str() {
                            json_by_idx.entry(idx).or_default().push_str(p);
                        }
                    }
                    "content_block_stop" => {
                        let idx = v["index"].as_u64().unwrap();
                        stopped.insert(idx);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(names_by_idx.get(&0).map(String::as_str), Some("get_weather"));
        assert_eq!(names_by_idx.get(&1).map(String::as_str), Some("get_time"));
        assert_eq!(
            serde_json::from_str::<Value>(json_by_idx.get(&0).unwrap()).unwrap(),
            json!({"city": "Tokyo"})
        );
        assert_eq!(
            serde_json::from_str::<Value>(json_by_idx.get(&1).unwrap()).unwrap(),
            json!({"tz": "UTC"})
        );

        // 2. Mid-stream upstream error frame followed by [DONE] MUST emit error, NEVER message_stop
        let mut tr_err = AnthropicSseTranslator::new("req_err", "dsv41");
        let err_sse = concat!(
            "data: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"kv pool exhausted\",\"type\":\"server_error\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let err_out = String::from_utf8(tr_err.push_chunk(err_sse.as_bytes())).unwrap();
        assert!(err_out.contains("event: error"));
        assert!(err_out.contains("kv pool exhausted"));
        assert!(!err_out.contains("event: message_stop"));
    }

    #[test]
    fn anthropic_non_stream_rejects_malformed_tool_arguments_and_strict_inputs() {
        // Non-streaming corrupt tool arguments fail closed (502), never silently become {}
        let bad_oa = json!({
            "id": "cmpl-bad",
            "model": "dsv41",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo"}
                    }]
                },
                "finish_reason": "length"
            }]
        });
        let err = translate_openai_to_anthropic_response(&bad_oa, "dsv41").unwrap_err();
        assert_eq!(err.code, "invalid_tool_arguments");

        // Empty arguments string "" cleanly maps to {}
        let empty_oa = json!({
            "id": "cmpl-empty",
            "model": "dsv41",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_time", "arguments": ""}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let ok = translate_openai_to_anthropic_response(&empty_oa, "dsv41").unwrap();
        assert_eq!(ok["content"][0]["input"], json!({}));

        // Strict fail-closed request checks
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64, "messages": [{"role": "user", "content": []}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64, "metadata": "not-an-object",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64, "temperature": -0.5,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64, "top_p": 1.5,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": "yes", "content": "x"}]}]
        }))
        .is_err());
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [123]}]}]
        }))
        .is_err());

        // disable_parallel_tool_use -> parallel_tool_calls: false
        let tc_req = translate_anthropic_request(&json!({
            "model": "dsv41",
            "max_tokens": 64,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(tc_req["parallel_tool_calls"], json!(false));
    }

    #[test]
    fn anthropic_sse_accumulates_split_function_name_across_frames() {
        // Case A: split function.name across multiple frames for both live & buffered parallel tools
        let mut tr = AnthropicSseTranslator::new("req_split_name", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"cn1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_w\",\"type\":\"function\",\"function\":{\"name\":\"get_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_t\",\"type\":\"function\",\"function\":{\"name\":\"get_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"weather\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"local_time\",\"arguments\":\"{\\\"tz\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"UTC\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out = String::from_utf8(tr.push_chunk(raw_sse.as_bytes())).unwrap();
        let mut names_by_idx = std::collections::BTreeMap::new();
        let mut json_by_idx: std::collections::BTreeMap<u64, String> =
            std::collections::BTreeMap::new();
        let mut stopped = std::collections::HashSet::new();
        for line in out.lines() {
            if let Some(d) = line.strip_prefix("data: ") {
                let v: Value = serde_json::from_str(d).unwrap();
                match v["type"].as_str().unwrap_or("") {
                    "content_block_start" => {
                        let idx = v["index"].as_u64().unwrap();
                        names_by_idx.insert(
                            idx,
                            v["content_block"]["name"].as_str().unwrap().to_string(),
                        );
                    }
                    "content_block_delta" => {
                        let idx = v["index"].as_u64().unwrap();
                        assert!(!stopped.contains(&idx));
                        if let Some(p) = v["delta"]["partial_json"].as_str() {
                            json_by_idx.entry(idx).or_default().push_str(p);
                        }
                    }
                    "content_block_stop" => {
                        stopped.insert(v["index"].as_u64().unwrap());
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(names_by_idx.get(&0).map(String::as_str), Some("get_weather"));
        assert_eq!(names_by_idx.get(&1).map(String::as_str), Some("get_local_time"));
        assert_eq!(
            serde_json::from_str::<Value>(json_by_idx.get(&0).unwrap()).unwrap(),
            json!({"city": "Tokyo"})
        );
        assert_eq!(
            serde_json::from_str::<Value>(json_by_idx.get(&1).unwrap()).unwrap(),
            json!({"tz": "UTC"})
        );

        // Case B: zero-argument tool call with split name flushes immediately on finish_reason BEFORE [DONE]
        let mut tr_noargs = AnthropicSseTranslator::new("req_split_noargs", "dsv41");
        let noargs_pre_done = concat!(
            "data: {\"id\":\"cn2\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_p\",\"type\":\"function\",\"function\":{\"name\":\"ping_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn2\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"health\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
        );
        let pre2 = String::from_utf8(tr_noargs.push_chunk(noargs_pre_done.as_bytes())).unwrap();
        assert!(
            pre2.contains("\"name\":\"ping_health\"") && pre2.contains("event: content_block_stop"),
            "zero-arg tool must flush start+stop immediately on finish_reason before [DONE]: {pre2}"
        );
        let post2 = String::from_utf8(tr_noargs.push_chunk(b"data: [DONE]\n\n")).unwrap();
        assert!(post2.contains("event: message_stop"));

        // Case C: malformed non-string thinking block in assistant history fails closed
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": 42}]}
            ]
        }))
        .is_err());

        // Case D: thinking.budget_tokens -> reasoning_effort tiers, thinking.type = "adaptive",
        // and explicit output_config.effort precedence + fail-closed validation.
        let low_b = translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(low_b["enable_thinking"], json!(true));
        assert_eq!(low_b["reasoning_effort"], json!("low"));

        let max_b = translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 65536,
            "thinking": {"type": "enabled", "budget_tokens": 40000},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(max_b["reasoning_effort"], json!("max"));

        let adaptive_oc = translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 8192,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "xhigh"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(adaptive_oc["enable_thinking"], json!(true));
        assert_eq!(adaptive_oc["reasoning_effort"], json!("xhigh"));

        // output_config.effort overrides budget_tokens tier
        let override_oc = translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "output_config": {"effort": "max"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(override_oc["reasoning_effort"], json!("max"));

        // Invalid output_config fails closed
        assert!(translate_anthropic_request(&json!({
            "model": "dsv41", "max_tokens": 64,
            "output_config": {"effort": "turbo"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_err());
    }
}
