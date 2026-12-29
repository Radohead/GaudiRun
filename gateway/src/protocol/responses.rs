use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::protocol::{ProtocolError, Utf8SseLineBuffer};

const VALID_REASONING_EFFORTS: &[&str] = &[
    "none", "minimal", "low", "medium", "high", "xhigh", "max",
];

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Validates and translates an OpenAI Responses API request (`POST /v1/responses`)
/// into an OpenAI Chat Completions payload. Fail-closed on malformed inputs.
pub fn translate_responses_request(body: &Value) -> Result<Value, ProtocolError> {
    let Some(obj) = body.as_object() else {
        return Err(ProtocolError::bad_request(
            "invalid_request_body",
            "Responses request body must be a JSON object",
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

    // Fail closed on stateful / async features not supported by stateless gateway translation
    // (never silently strip conversation history or turn async background jobs synchronous).
    if let Some(prev) = obj.get("previous_response_id") {
        if !prev.is_null() {
            return Err(ProtocolError::bad_request(
                "unsupported_previous_response_id",
                "Stateful 'previous_response_id' chaining is not supported by stateless g2m-gateway; pass full conversation items in 'input'",
            ));
        }
    }
    if let Some(bg) = obj.get("background") {
        if !bg.is_null() {
            match bg.as_bool() {
                Some(false) => {}
                Some(true) => {
                    return Err(ProtocolError::bad_request(
                        "unsupported_background_mode",
                        "Async 'background: true' execution is not supported by g2m-gateway",
                    ));
                }
                None => {
                    return Err(ProtocolError::bad_request(
                        "invalid_background",
                        "Field 'background' must be a boolean",
                    ));
                }
            }
        }
    }

    let mut messages: Vec<Value> = Vec::new();
    if let Some(inst) = obj.get("instructions") {
        if !inst.is_null() {
            let Some(s) = inst.as_str() else {
                return Err(ProtocolError::bad_request(
                    "invalid_instructions",
                    "Field 'instructions' must be a string",
                ));
            };
            if !s.is_empty() {
                messages.push(json!({"role": "system", "content": s}));
            }
        }
    }

    let input = obj.get("input").ok_or_else(|| {
        ProtocolError::bad_request(
            "missing_input",
            "Field 'input' is required (string or non-empty array of input items)",
        )
    })?;
    match input {
        Value::String(s) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Value::Array(items) if !items.is_empty() => {
            for (idx, item) in items.iter().enumerate() {
                translate_responses_input_item(item, idx, &mut messages)?;
            }
        }
        _ => {
            return Err(ProtocolError::bad_request(
                "invalid_input",
                "Field 'input' must be a string or a non-empty array of items",
            ));
        }
    }

    if messages.is_empty() {
        return Err(ProtocolError::bad_request(
            "empty_input",
            "Translated input produced zero messages",
        ));
    }

    let mut out = Map::new();
    out.insert("model".into(), Value::String(model.to_string()));
    out.insert("messages".into(), Value::Array(messages));

    if let Some(max_out) = obj.get("max_output_tokens") {
        if !max_out.is_null() {
            let Some(v) = max_out.as_u64().filter(|&n| n >= 1) else {
                return Err(ProtocolError::bad_request(
                    "invalid_max_output_tokens",
                    "Field 'max_output_tokens' must be a positive integer",
                ));
            };
            out.insert("max_tokens".into(), Value::Number(v.into()));
        }
    }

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
        out.insert("stream_options".into(), json!({"include_usage": true}));
    }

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

    // Reasoning effort mapping
    if let Some(reasoning) = obj.get("reasoning") {
        if !reasoning.is_null() {
            let Some(robj) = reasoning.as_object() else {
                return Err(ProtocolError::bad_request(
                    "invalid_reasoning",
                    "Field 'reasoning' must be an object",
                ));
            };
            if let Some(effort_v) = robj.get("effort") {
                if !effort_v.is_null() {
                    let Some(eff) = effort_v.as_str() else {
                        return Err(ProtocolError::bad_request(
                            "invalid_reasoning_effort",
                            "Field 'reasoning.effort' must be a string",
                        ));
                    };
                    if !VALID_REASONING_EFFORTS.contains(&eff) {
                        return Err(ProtocolError::bad_request(
                            "invalid_reasoning_effort",
                            format!("Unsupported reasoning.effort '{eff}'"),
                        ));
                    }
                    if eff == "none" {
                        out.insert("enable_thinking".into(), Value::Bool(false));
                    } else {
                        // Map OpenAI Responses "minimal" to portable "low" so G2M/vLLM/SGLang
                        // backends that recognize low..max never fail with 400.
                        let mapped_eff = if eff == "minimal" { "low" } else { eff };
                        out.insert("enable_thinking".into(), Value::Bool(true));
                        out.insert("reasoning_effort".into(), Value::String(mapped_eff.to_string()));
                    }
                }
            }
        }
    }

    // Tools translation (Responses flat function tool -> Chat Completions nested function tool)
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
                if tobj.get("type").and_then(Value::as_str) != Some("function") {
                    return Err(ProtocolError::bad_request(
                        "unsupported_tool_type",
                        format!("tools[{i}].type must be 'function'"),
                    ));
                }
                if let Some(nested) = tobj.get("function").and_then(Value::as_object) {
                    let _ = nested
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            ProtocolError::bad_request(
                                "invalid_tool",
                                format!("tools[{i}].function.name must be non-empty"),
                            )
                        })?;
                    oa_tools.push(Value::Object(tobj.clone()));
                } else {
                    let name = tobj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            ProtocolError::bad_request(
                                "invalid_tool",
                                format!("tools[{i}].name must be non-empty"),
                            )
                        })?;
                    let mut fn_obj = Map::new();
                    fn_obj.insert("name".into(), Value::String(name.to_string()));
                    if let Some(desc) = tobj.get("description") {
                        fn_obj.insert("description".into(), desc.clone());
                    }
                    if let Some(params) = tobj.get("parameters") {
                        fn_obj.insert("parameters".into(), params.clone());
                    }
                    if let Some(strict) = tobj.get("strict") {
                        fn_obj.insert("strict".into(), strict.clone());
                    }
                    oa_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
                }
            }
            if !oa_tools.is_empty() {
                out.insert("tools".into(), Value::Array(oa_tools));
            }
        }
    }

    // tool_choice translation
    if let Some(tc) = obj.get("tool_choice") {
        if !tc.is_null() {
            match tc {
                Value::String(s) if matches!(s.as_str(), "auto" | "none" | "required") => {
                    out.insert("tool_choice".into(), Value::String(s.clone()));
                }
                Value::Object(tobj) if tobj.get("type").and_then(Value::as_str) == Some("function") => {
                    let name = tobj
                        .get("name")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            tobj.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                        })
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            ProtocolError::bad_request(
                                "invalid_tool_choice",
                                "tool_choice function requires non-empty name",
                            )
                        })?;
                    out.insert(
                        "tool_choice".into(),
                        json!({"type": "function", "function": {"name": name}}),
                    );
                }
                _ => {
                    return Err(ProtocolError::bad_request(
                        "invalid_tool_choice",
                        "Unsupported tool_choice format",
                    ));
                }
            }
        }
    }

    // parallel_tool_calls translation (fail-closed on non-bool)
    if let Some(ptc) = obj.get("parallel_tool_calls") {
        if !ptc.is_null() {
            let Some(b) = ptc.as_bool() else {
                return Err(ProtocolError::bad_request(
                    "invalid_parallel_tool_calls",
                    "Field 'parallel_tool_calls' must be a boolean",
                ));
            };
            out.insert("parallel_tool_calls".into(), Value::Bool(b));
        }
    }

    // Structured output `text.format` -> `response_format` (fail-closed on malformed `text`)
    if let Some(text_v) = obj.get("text") {
        if !text_v.is_null() {
            let Some(tobj) = text_v.as_object() else {
                return Err(ProtocolError::bad_request(
                    "invalid_text",
                    "Field 'text' must be a JSON object",
                ));
            };
            if let Some(fmt) = tobj.get("format") {
                if !fmt.is_null() {
                    if let Some(fobj) = fmt.as_object() {
                        match fobj.get("type").and_then(Value::as_str) {
                            Some("text") => {}
                            Some("json_object") => {
                                out.insert(
                                    "response_format".into(),
                                    json!({"type": "json_object"}),
                                );
                            }
                            Some("json_schema") => {
                                let name = fobj
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("response_schema");
                                let schema = fobj.get("schema").cloned().ok_or_else(|| {
                                    ProtocolError::bad_request(
                                        "invalid_text_format",
                                        "text.format json_schema requires 'schema'",
                                    )
                                })?;
                                let strict =
                                    fobj.get("strict").and_then(Value::as_bool).unwrap_or(false);
                                out.insert(
                                    "response_format".into(),
                                    json!({
                                        "type": "json_schema",
                                        "json_schema": {
                                            "name": name,
                                            "schema": schema,
                                            "strict": strict
                                        }
                                    }),
                                );
                            }
                            other => {
                                return Err(ProtocolError::bad_request(
                                    "invalid_text_format",
                                    format!("Unsupported text.format.type {other:?}"),
                                ));
                            }
                        }
                    } else {
                        return Err(ProtocolError::bad_request(
                            "invalid_text_format",
                            "Field 'text.format' must be an object",
                        ));
                    }
                }
            }
        }
    }

    if let Some(user) = obj.get("user").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.insert("user".into(), Value::String(user.to_string()));
    }

    // Extended sampling & control parameters (strict fail-closed validation, matching G2M/OpenAI)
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
    if let Some(seed) = obj.get("seed") {
        if !seed.is_null() {
            if !seed.is_i64() {
                return Err(ProtocolError::bad_request(
                    "invalid_seed",
                    "Field 'seed' must be an integer",
                ));
            }
            out.insert("seed".into(), seed.clone());
        }
    }
    if let Some(stop) = obj.get("stop") {
        if !stop.is_null() {
            match stop {
                Value::String(s) => {
                    if !s.is_empty() {
                        out.insert("stop".into(), Value::String(s.clone()));
                    }
                }
                Value::Array(arr) => {
                    if !arr.iter().all(Value::is_string) {
                        return Err(ProtocolError::bad_request(
                            "invalid_stop",
                            "All entries in 'stop' array must be strings",
                        ));
                    }
                    if !arr.is_empty() {
                        out.insert("stop".into(), Value::Array(arr.clone()));
                    }
                }
                _ => {
                    return Err(ProtocolError::bad_request(
                        "invalid_stop",
                        "Field 'stop' must be a string or an array of strings",
                    ));
                }
            }
        }
    }
    for (field, code) in [
        ("presence_penalty", "invalid_presence_penalty"),
        ("frequency_penalty", "invalid_frequency_penalty"),
    ] {
        if let Some(v) = obj.get(field) {
            if !v.is_null() {
                let Some(fv) = v.as_f64() else {
                    return Err(ProtocolError::bad_request(
                        code,
                        format!("Field '{field}' must be a number"),
                    ));
                };
                if !fv.is_finite() || !(-2.0..=2.0).contains(&fv) {
                    return Err(ProtocolError::bad_request(
                        code,
                        format!("Field '{field}' must be within [-2.0, 2.0]"),
                    ));
                }
                out.insert(field.into(), v.clone());
            }
        }
    }
    if let Some(rp) = obj.get("repetition_penalty") {
        if !rp.is_null() {
            let Some(rv) = rp.as_f64() else {
                return Err(ProtocolError::bad_request(
                    "invalid_repetition_penalty",
                    "Field 'repetition_penalty' must be a number",
                ));
            };
            if !rv.is_finite() || rv <= 0.0 {
                return Err(ProtocolError::bad_request(
                    "invalid_repetition_penalty",
                    "Field 'repetition_penalty' must be a positive finite number",
                ));
            }
            out.insert("repetition_penalty".into(), rp.clone());
        }
    }
    if let Some(ie) = obj.get("ignore_eos") {
        if !ie.is_null() {
            let Some(b) = ie.as_bool() else {
                return Err(ProtocolError::bad_request(
                    "invalid_ignore_eos",
                    "Field 'ignore_eos' must be a boolean",
                ));
            };
            out.insert("ignore_eos".into(), Value::Bool(b));
        }
    }

    Ok(Value::Object(out))
}

fn translate_responses_input_item(
    item: &Value,
    idx: usize,
    out: &mut Vec<Value>,
) -> Result<(), ProtocolError> {
    let Some(obj) = item.as_object() else {
        return Err(ProtocolError::bad_request(
            "invalid_input_item",
            format!("input[{idx}] must be an object"),
        ));
    };

    let item_type = obj.get("type").and_then(Value::as_str);
    match item_type {
        Some("function_call") => {
            let call_id = obj
                .get("call_id")
                .or_else(|| obj.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_function_call",
                        format!("input[{idx}] function_call requires call_id"),
                    )
                })?;
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_function_call",
                        format!("input[{idx}] function_call requires name"),
                    )
                })?;
            let arguments = obj
                .get("arguments")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_function_call",
                        format!("input[{idx}] function_call requires string arguments"),
                    )
                })?;
            let tc = json!({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments}
            });
            if let Some(last) = out.last_mut().and_then(Value::as_object_mut) {
                if last.get("role").and_then(Value::as_str) == Some("assistant") {
                    let arr = last
                        .entry("tool_calls".to_string())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    if let Some(a) = arr.as_array_mut() {
                        a.push(tc);
                        return Ok(());
                    }
                }
            }
            out.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [tc]
            }));
            Ok(())
        }
        Some("function_call_output") => {
            let call_id = obj
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "invalid_function_call_output",
                        format!("input[{idx}] function_call_output requires call_id"),
                    )
                })?;
            let output_str = match obj.get("output") {
                Some(Value::String(s)) => s.clone(),
                Some(v) if !v.is_null() => v.to_string(),
                _ => {
                    return Err(ProtocolError::bad_request(
                        "invalid_function_call_output",
                        format!("input[{idx}] function_call_output requires output"),
                    ));
                }
            };
            out.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": output_str
            }));
            Ok(())
        }
        Some("reasoning") => {
            let extract_parts = |field: &str| -> String {
                let mut buf = String::new();
                if let Some(arr) = obj.get(field).and_then(Value::as_array) {
                    for part in arr {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            buf.push_str(t);
                        }
                    }
                }
                buf
            };
            // Prefer canonical `content` (`reasoning_text`) when present and fall back to
            // `summary` (`summary_text`) only when `content` is empty/absent so round-tripping
            // our own `output` items (which carry both fields) never duplicates reasoning.
            let content_txt = extract_parts("content");
            let reasoning_txt = if !content_txt.is_empty() {
                content_txt
            } else {
                extract_parts("summary")
            };
            if !reasoning_txt.is_empty() {
                out.push(json!({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": reasoning_txt
                }));
            }
            Ok(())
        }
        Some("message") | None => {
            let raw_role = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
                ProtocolError::bad_request(
                    "invalid_input_item",
                    format!("input[{idx}] requires 'role' or recognized 'type'"),
                )
            })?;
            let role = match raw_role {
                "developer" | "system" => "system",
                "user" => "user",
                "assistant" => "assistant",
                other => {
                    return Err(ProtocolError::bad_request(
                        "invalid_role",
                        format!("input[{idx}] unsupported role '{other}'"),
                    ));
                }
            };
            let content = obj.get("content").ok_or_else(|| {
                ProtocolError::bad_request(
                    "missing_content",
                    format!("input[{idx}].content is required"),
                )
            })?;
            let oa_content = match content {
                Value::String(s) => Value::String(s.clone()),
                Value::Array(parts) => {
                    if parts.is_empty() {
                        return Err(ProtocolError::bad_request(
                            "empty_content",
                            format!("input[{idx}].content array must not be empty"),
                        ));
                    }
                    let mut oa_parts = Vec::with_capacity(parts.len());
                    let mut has_media = false;
                    let mut plain = String::new();
                    for (pi, p) in parts.iter().enumerate() {
                        let Some(pobj) = p.as_object() else {
                            return Err(ProtocolError::bad_request(
                                "invalid_content_part",
                                format!("input[{idx}].content[{pi}] must be an object"),
                            ));
                        };
                        match pobj.get("type").and_then(Value::as_str) {
                            Some("input_text" | "output_text" | "text") => {
                                let t = pobj.get("text").and_then(Value::as_str).ok_or_else(
                                    || {
                                        ProtocolError::bad_request(
                                            "invalid_content_part",
                                            format!(
                                                "input[{idx}].content[{pi}].text must be a string"
                                            ),
                                        )
                                    },
                                )?;
                                if !plain.is_empty() {
                                    plain.push('\n');
                                }
                                plain.push_str(t);
                                oa_parts.push(json!({"type": "text", "text": t}));
                            }
                            Some("input_image" | "image_url") => {
                                has_media = true;
                                let url = pobj
                                    .get("image_url")
                                    .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| {
                                        ProtocolError::bad_request(
                                            "invalid_image_part",
                                            format!("input[{idx}].content[{pi}] missing image_url"),
                                        )
                                    })?;
                                oa_parts.push(
                                    json!({"type": "image_url", "image_url": {"url": url}}),
                                );
                            }
                            other => {
                                return Err(ProtocolError::bad_request(
                                    "unsupported_content_part",
                                    format!(
                                        "input[{idx}].content[{pi}] unsupported part type {other:?}"
                                    ),
                                ));
                            }
                        }
                    }
                    if has_media {
                        Value::Array(oa_parts)
                    } else {
                        Value::String(plain)
                    }
                }
                _ => {
                    return Err(ProtocolError::bad_request(
                        "invalid_content",
                        format!("input[{idx}].content must be a string or an array"),
                    ));
                }
            };
            // Merge an assistant message into a directly preceding reasoning-only assistant item
            // so strict alternating-role chat templates never receive back-to-back assistant turns.
            if role == "assistant" {
                if let Some(last) = out.last_mut().and_then(Value::as_object_mut) {
                    if last.get("role").and_then(Value::as_str) == Some("assistant")
                        && last.contains_key("reasoning_content")
                        && last.get("content").and_then(Value::as_str) == Some("")
                        && !last.contains_key("tool_calls")
                    {
                        last.insert("content".into(), oa_content);
                        return Ok(());
                    }
                }
            }
            out.push(json!({"role": role, "content": oa_content}));
            Ok(())
        }
        Some(other) => Err(ProtocolError::bad_request(
            "unsupported_input_type",
            format!("input[{idx}] has unsupported type '{other}'"),
        )),
    }
}

/// Translates a non-streaming OpenAI Chat Completions JSON response into an OpenAI Responses JSON object.
pub fn translate_openai_to_responses_response(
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

    let finish_reason = choice.get("finish_reason").and_then(Value::as_str);
    let (status, incomplete_details) = match finish_reason {
        Some("length") => ("incomplete", json!({"reason": "max_output_tokens"})),
        Some("content_filter") => ("incomplete", json!({"reason": "content_filter"})),
        _ => ("completed", Value::Null),
    };

    let mut output_items: Vec<Value> = Vec::new();
    let mut output_text = String::new();

    if let Some(reasoning) = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        output_items.push(json!({
            "id": "rs_0",
            "type": "reasoning",
            "status": status,
            "summary": [{"type": "summary_text", "text": reasoning}],
            "content": [{"type": "reasoning_text", "text": reasoning}]
        }));
    }

    let text = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let tcs = msg.get("tool_calls").and_then(Value::as_array);
    let has_tcs = tcs.is_some_and(|a| !a.is_empty());

    if !text.is_empty() || !has_tcs {
        output_text.push_str(text);
        output_items.push(json!({
            "id": "msg_0",
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }

    if let Some(calls) = tcs {
        for (i, tc) in calls.iter().enumerate() {
            let call_id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{i}"));
            let fn_obj = tc.get("function");
            let name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let args = fn_obj
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("{}");
            output_items.push(json!({
                "id": format!("fc_{i}"),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": args
            }));
        }
    }

    let raw_id = oa
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("resp_g2m");
    let resp_id = if raw_id.starts_with("resp_") {
        raw_id.to_string()
    } else {
        format!("resp_{raw_id}")
    };
    let model = oa
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(requested_model);

    let usage_json = build_responses_usage(oa.get("usage"));

    Ok(json!({
        "id": resp_id,
        "object": "response",
        "created_at": oa.get("created").and_then(Value::as_u64).unwrap_or_else(now_epoch_secs),
        "status": status,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output_items,
        "output_text": output_text,
        "usage": usage_json,
    }))
}

fn build_responses_usage(usage: Option<&Value>) -> Value {
    let input_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total_tokens = usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(input_tokens + output_tokens);
    let cached_tokens = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .and_then(|u| u.get("completion_tokens_details"))
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    json!({
        "input_tokens": input_tokens,
        "input_tokens_details": { "cached_tokens": cached_tokens },
        "output_tokens": output_tokens,
        "output_tokens_details": { "reasoning_tokens": reasoning_tokens },
        "total_tokens": total_tokens
    })
}

#[derive(Debug, Clone)]
enum ActiveResponseItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        accumulated: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        accumulated: String,
    },
}

#[derive(Debug, Clone)]
struct OpenResponseTool {
    output_index: Option<usize>,
    item_id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
    added_emitted: bool,
}

/// Stateful, byte-safe SSE translator: OpenAI Chat Completions SSE -> OpenAI Responses SSE.
pub struct ResponsesSseTranslator {
    line_buf: Utf8SseLineBuffer,
    resp_id: String,
    model: String,
    created_at: u64,
    seq: u64,
    started: bool,
    finished: bool,
    next_output_idx: usize,
    active_item: Option<ActiveResponseItem>,
    open_tools: BTreeMap<usize, OpenResponseTool>,
    completed_items: Vec<Value>,
    accumulated_output_text: String,
    finish_reason: Option<String>,
    usage_val: Option<Value>,
}

impl ResponsesSseTranslator {
    pub fn new(req_id: &str, model: &str) -> Self {
        Self {
            line_buf: Utf8SseLineBuffer::default(),
            resp_id: format!("resp_{req_id}"),
            model: model.to_string(),
            created_at: now_epoch_secs(),
            seq: 0,
            started: false,
            finished: false,
            next_output_idx: 0,
            active_item: None,
            open_tools: BTreeMap::new(),
            completed_items: Vec::new(),
            accumulated_output_text: String::new(),
            finish_reason: None,
            usage_val: None,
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

    pub fn finish_eof(&mut self, premature: bool, error_code: &str, error_msg: &str) -> Vec<u8> {
        let mut out = String::new();
        if let Some(rem) = self.line_buf.flush() {
            self.process_line(&rem, &mut out);
        }
        if !self.finished {
            if premature {
                self.ensure_started(&mut out);
                let seq = self.next_seq();
                self.emit_sse_event(
                    &mut out,
                    "response.failed",
                    &json!({
                        "type": "response.failed",
                        "sequence_number": seq,
                        "response": {
                            "id": self.resp_id,
                            "object": "response",
                            "created_at": self.created_at,
                            "status": "failed",
                            "model": self.model,
                            "error": {
                                "code": error_code,
                                "message": error_msg
                            },
                            "output": self.completed_items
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

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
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

        // Propagate mid-stream upstream SSE errors immediately as response.failed.
        if let Some(err_obj) = val.get("error").and_then(Value::as_object) {
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream stream error");
            let code = err_obj
                .get("code")
                .or_else(|| err_obj.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("upstream_error");
            self.ensure_started(out);
            let seq = self.next_seq();
            self.emit_sse_event(
                out,
                "response.failed",
                &json!({
                    "type": "response.failed",
                    "sequence_number": seq,
                    "response": {
                        "id": self.resp_id,
                        "object": "response",
                        "created_at": self.created_at,
                        "status": "failed",
                        "model": self.model,
                        "error": {
                            "code": code,
                            "message": msg
                        },
                        "output": self.completed_items
                    }
                }),
            );
            self.finished = true;
            return;
        }

        if !self.started {
            if let Some(id) = val.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                self.resp_id = if id.starts_with("resp_") {
                    id.to_string()
                } else {
                    format!("resp_{id}")
                };
            }
            if let Some(m) = val.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                self.model = m.to_string();
            }
        }
        if let Some(u) = val.get("usage") {
            if u.is_object() {
                self.usage_val = Some(u.clone());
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
                self.ensure_started(out);
            }

            if let Some(r) = reasoning {
                self.handle_reasoning_delta(out, r);
            }
            if let Some(t) = text {
                self.handle_text_delta(out, t);
            }
            if let Some(tcs) = tool_calls {
                for tc in tcs {
                    let oa_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let call_id = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty());
                    let fn_obj = tc.get("function");
                    let name = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let args = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    self.handle_tool_delta(out, oa_idx, call_id, name, args);
                }
            }
        }
        // Once finish_reason arrives, no further content/tool deltas will follow for this choice;
        // flush open items immediately so zero-argument tool calls never stall waiting for [DONE].
        if chunk_fr.is_some() {
            self.close_active_item(out);
        }
    }

    fn ensure_started(&mut self, out: &mut String) {
        if self.started {
            return;
        }
        self.started = true;
        let base_resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": self.model,
            "output": []
        });
        let s0 = self.next_seq();
        self.emit_sse_event(
            out,
            "response.created",
            &json!({
                "type": "response.created",
                "sequence_number": s0,
                "response": base_resp
            }),
        );
        let s1 = self.next_seq();
        self.emit_sse_event(
            out,
            "response.in_progress",
            &json!({
                "type": "response.in_progress",
                "sequence_number": s1,
                "response": base_resp
            }),
        );
    }

    fn close_open_tools(&mut self, out: &mut String) {
        let open = std::mem::take(&mut self.open_tools);
        if open.is_empty() {
            return;
        }
        // Partition into already-added tools (sorted by their emitted output_index) and
        // deferred tools (assigned strictly sequential output_index values on flush) so
        // `output_index` never has gaps/reordering and `completed_items[i]` matches `output_index == i`.
        let mut emitted: Vec<(usize, OpenResponseTool)> = Vec::new();
        let mut deferred: Vec<(usize, OpenResponseTool)> = Vec::new();
        for (oa_idx, tool) in open {
            if tool.added_emitted {
                emitted.push((oa_idx, tool));
            } else {
                deferred.push((oa_idx, tool));
            }
        }
        emitted.sort_by_key(|(_, t)| t.output_index.unwrap_or(usize::MAX));

        for (oa_idx, tool) in emitted {
            let output_index = tool.output_index.unwrap_or_else(|| {
                let idx = self.next_output_idx;
                self.next_output_idx += 1;
                idx
            });
            let item_id = tool
                .item_id
                .unwrap_or_else(|| format!("fc_{output_index}"));
            let cid = tool.call_id.unwrap_or_else(|| format!("call_{oa_idx}"));
            let fname = tool.name.unwrap_or_else(|| "unknown".to_string());
            let final_args = if tool.arguments.trim().is_empty() {
                "{}".to_string()
            } else {
                tool.arguments
            };
            let s1 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.function_call_arguments.done",
                &json!({
                    "type": "response.function_call_arguments.done",
                    "sequence_number": s1,
                    "item_id": item_id,
                    "output_index": output_index,
                    "arguments": final_args
                }),
            );
            let item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": cid,
                "name": fname,
                "arguments": final_args
            });
            let s2 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.done",
                &json!({
                    "type": "response.output_item.done",
                    "sequence_number": s2,
                    "output_index": output_index,
                    "item": item
                }),
            );
            self.completed_items.push(item);
        }

        for (oa_idx, tool) in deferred {
            let output_index = self.next_output_idx;
            self.next_output_idx += 1;
            let item_id = format!("fc_{output_index}");
            let cid = tool.call_id.unwrap_or_else(|| format!("call_{oa_idx}"));
            let fname = tool.name.unwrap_or_else(|| "unknown".to_string());
            let final_args = if tool.arguments.trim().is_empty() {
                "{}".to_string()
            } else {
                tool.arguments
            };
            let s0 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": s0,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": cid,
                        "name": fname,
                        "arguments": ""
                    }
                }),
            );
            let sd = self.next_seq();
            self.emit_sse_event(
                out,
                "response.function_call_arguments.delta",
                &json!({
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": sd,
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": final_args
                }),
            );
            let s1 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.function_call_arguments.done",
                &json!({
                    "type": "response.function_call_arguments.done",
                    "sequence_number": s1,
                    "item_id": item_id,
                    "output_index": output_index,
                    "arguments": final_args
                }),
            );
            let item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": cid,
                "name": fname,
                "arguments": final_args
            });
            let s2 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.done",
                &json!({
                    "type": "response.output_item.done",
                    "sequence_number": s2,
                    "output_index": output_index,
                    "item": item
                }),
            );
            self.completed_items.push(item);
        }
    }

    fn close_active_item(&mut self, out: &mut String) {
        self.close_open_tools(out);
        let Some(active) = self.active_item.take() else {
            return;
        };
        match active {
            ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                accumulated,
            } => {
                let s1 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.reasoning_text.done",
                    &json!({
                        "type": "response.reasoning_text.done",
                        "sequence_number": s1,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": accumulated
                    }),
                );
                let part = json!({"type": "reasoning_text", "text": accumulated});
                let s2 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.content_part.done",
                    &json!({
                        "type": "response.content_part.done",
                        "sequence_number": s2,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part
                    }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": accumulated}],
                    "content": [{"type": "reasoning_text", "text": accumulated}]
                });
                let s3 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "sequence_number": s3,
                        "output_index": output_index,
                        "item": item
                    }),
                );
                self.completed_items.push(item);
            }
            ActiveResponseItem::Message {
                output_index,
                item_id,
                accumulated,
            } => {
                self.accumulated_output_text.push_str(&accumulated);
                let s1 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.output_text.done",
                    &json!({
                        "type": "response.output_text.done",
                        "sequence_number": s1,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": accumulated,
                        "logprobs": []
                    }),
                );
                let part = json!({"type": "output_text", "text": accumulated, "annotations": []});
                let s2 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.content_part.done",
                    &json!({
                        "type": "response.content_part.done",
                        "sequence_number": s2,
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part
                    }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part]
                });
                let s3 = self.next_seq();
                self.emit_sse_event(
                    out,
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "sequence_number": s3,
                        "output_index": output_index,
                        "item": item
                    }),
                );
                self.completed_items.push(item);
            }
        }
    }

    fn handle_reasoning_delta(&mut self, out: &mut String, delta: &str) {
        if !matches!(self.active_item, Some(ActiveResponseItem::Reasoning { .. })) {
            self.close_active_item(out);
            let output_index = self.next_output_idx;
            self.next_output_idx += 1;
            let item_id = format!("rs_{output_index}");
            let s1 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": s1,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                        "content": []
                    }
                }),
            );
            let s2 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.content_part.added",
                &json!({
                    "type": "response.content_part.added",
                    "sequence_number": s2,
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "reasoning_text", "text": ""}
                }),
            );
            self.active_item = Some(ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                accumulated: String::new(),
            });
        }
        let (output_index, item_id) = match self.active_item.as_mut() {
            Some(ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                accumulated,
            }) => {
                accumulated.push_str(delta);
                (*output_index, item_id.clone())
            }
            _ => return,
        };
        let seq = self.next_seq();
        self.emit_sse_event(
            out,
            "response.reasoning_text.delta",
            &json!({
                "type": "response.reasoning_text.delta",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta
            }),
        );
    }

    fn handle_text_delta(&mut self, out: &mut String, delta: &str) {
        if !matches!(self.active_item, Some(ActiveResponseItem::Message { .. })) {
            self.close_active_item(out);
            let output_index = self.next_output_idx;
            self.next_output_idx += 1;
            let item_id = format!("msg_{output_index}");
            let s1 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": s1,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                }),
            );
            let s2 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.content_part.added",
                &json!({
                    "type": "response.content_part.added",
                    "sequence_number": s2,
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}
                }),
            );
            self.active_item = Some(ActiveResponseItem::Message {
                output_index,
                item_id,
                accumulated: String::new(),
            });
        }
        let (output_index, item_id) = match self.active_item.as_mut() {
            Some(ActiveResponseItem::Message {
                output_index,
                item_id,
                accumulated,
            }) => {
                accumulated.push_str(delta);
                (*output_index, item_id.clone())
            }
            _ => return,
        };
        let seq = self.next_seq();
        self.emit_sse_event(
            out,
            "response.output_text.delta",
            &json!({
                "type": "response.output_text.delta",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta,
                "logprobs": []
            }),
        );
    }

    fn handle_tool_delta(
        &mut self,
        out: &mut String,
        openai_tc_index: usize,
        call_id: Option<&str>,
        name: Option<&str>,
        args: Option<&str>,
    ) {
        // Close non-tool active item (reasoning/message) before opening/continuing tool calls.
        if self.active_item.is_some() {
            self.close_active_item(out);
        }

        // Support concurrent interleaved parallel tool calls AND split id/name frames.
        // Assign `output_index` lazily upon emitting `response.output_item.added` so
        // deferred zero-arg tool calls never cause out-of-order/gapped `output_index` events.
        let tool = self
            .open_tools
            .entry(openai_tc_index)
            .or_insert_with(|| OpenResponseTool {
                output_index: None,
                item_id: None,
                call_id: None,
                name: None,
                arguments: String::new(),
                added_emitted: false,
            });
        if let Some(cid) = call_id {
            tool.call_id = Some(cid.to_string());
        }
        if let Some(n) = name {
            if !tool.added_emitted {
                tool.name.get_or_insert_with(String::new).push_str(n);
            }
        }

        // Defer `response.output_item.added` until first non-empty `arguments` arrives
        // (or `close_open_tools` on block/finish_reason/stream end) so `function.name` split
        // across multiple SSE frames (e.g. "get_" + "weather") is never truncated.
        let should_emit_added = !tool.added_emitted && args.is_some();
        let added_payload = if should_emit_added {
            let output_index = self.next_output_idx;
            self.next_output_idx += 1;
            let item_id = format!("fc_{output_index}");
            tool.output_index = Some(output_index);
            tool.item_id = Some(item_id.clone());
            tool.added_emitted = true;
            Some((
                output_index,
                item_id,
                tool.call_id
                    .clone()
                    .unwrap_or_else(|| format!("call_{openai_tc_index}")),
                tool.name.clone().unwrap_or_else(|| "unknown".to_string()),
            ))
        } else {
            None
        };

        let delta_payload = if let Some(arg_delta) = args {
            tool.arguments.push_str(arg_delta);
            if let (Some(output_index), Some(item_id)) = (tool.output_index, tool.item_id.clone()) {
                Some((output_index, item_id, arg_delta))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((output_index, item_id, cid, fname)) = added_payload {
            let s1 = self.next_seq();
            self.emit_sse_event(
                out,
                "response.output_item.added",
                &json!({
                    "type": "response.output_item.added",
                    "sequence_number": s1,
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": cid,
                        "name": fname,
                        "arguments": ""
                    }
                }),
            );
        }

        if let Some((output_index, item_id, arg_delta)) = delta_payload {
            let seq = self.next_seq();
            self.emit_sse_event(
                out,
                "response.function_call_arguments.delta",
                &json!({
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": seq,
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": arg_delta
                }),
            );
        }
    }

    fn emit_terminal(&mut self, out: &mut String) {
        if self.finished {
            return;
        }
        self.ensure_started(out);
        self.close_active_item(out);

        let (event_name, status, incomplete_details) = match self.finish_reason.as_deref() {
            Some("length") => (
                "response.incomplete",
                "incomplete",
                json!({"reason": "max_output_tokens"}),
            ),
            Some("content_filter") => (
                "response.incomplete",
                "incomplete",
                json!({"reason": "content_filter"}),
            ),
            _ => ("response.completed", "completed", Value::Null),
        };
        let usage = build_responses_usage(self.usage_val.as_ref());
        let seq = self.next_seq();
        self.emit_sse_event(
            out,
            event_name,
            &json!({
                "type": event_name,
                "sequence_number": seq,
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": status,
                    "incomplete_details": incomplete_details,
                    "model": self.model,
                    "output": self.completed_items,
                    "output_text": self.accumulated_output_text,
                    "usage": usage
                }
            }),
        );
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
    fn translates_responses_request_with_instructions_tools_reasoning_and_tool_outputs() {
        let req = json!({
            "model": "dsv41",
            "instructions": "Use tools carefully.",
            "max_output_tokens": 1024,
            "reasoning": {"effort": "high"},
            "stream": true,
            "text": {"format": {"type": "json_object"}},
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Lookup key",
                "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}
            }],
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Find alpha"}]},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"k\":\"alpha\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "42"}
            ]
        });

        let oa = translate_responses_request(&req).unwrap();
        assert_eq!(oa["model"], json!("dsv41"));
        assert_eq!(oa["max_tokens"], json!(1024));
        assert_eq!(oa["enable_thinking"], json!(true));
        assert_eq!(oa["reasoning_effort"], json!("high"));
        assert_eq!(oa["response_format"]["type"], json!("json_object"));
        assert_eq!(oa["tools"][0]["function"]["name"], json!("lookup"));
        let msgs = oa["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], json!("system"));
        assert_eq!(msgs[2]["role"], json!("assistant"));
        assert_eq!(msgs[2]["tool_calls"][0]["id"], json!("call_1"));
        assert_eq!(msgs[3]["role"], json!("tool"));
        assert_eq!(msgs[3]["tool_call_id"], json!("call_1"));
    }

    #[test]
    fn responses_request_fails_closed_on_malformed_inputs() {
        assert!(translate_responses_request(&json!({})).is_err());
        assert!(translate_responses_request(&json!({"model": "dsv41"})).is_err());
        assert!(translate_responses_request(&json!({"model": "dsv41", "input": 123})).is_err());
        assert!(translate_responses_request(&json!({"model": "dsv41", "input": []})).is_err());
        assert!(translate_responses_request(&json!({
            "model": "dsv41",
            "input": "hi",
            "reasoning": {"effort": "bogus"}
        }))
        .is_err());
        assert!(translate_responses_request(&json!({
            "model": "dsv41",
            "input": [{"type": "function_call_output", "output": "missing call_id"}]
        }))
        .is_err());
    }

    #[test]
    fn responses_sse_translator_handles_reasoning_text_tool_calls_and_one_byte_splits() {
        let mut tr = ResponsesSseTranslator::new("req2", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"cmpl-2\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"reasoning_content\":\"推理\"}}]}\n\n",
            "data: {\"id\":\"cmpl-2\",\"choices\":[{\"delta\":{\"content\":\"答案\"}}]}\n\n",
            "data: {\"id\":\"cmpl-2\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_9\",\"type\":\"function\",\"function\":{\"name\":\"calc\",\"arguments\":\"{\\\"x\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"cmpl-2\",\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":20,\"total_tokens\":70}}\n\n",
            "data: [DONE]\n\n"
        );
        let mut out_bytes = Vec::new();
        for b in raw_sse.as_bytes() {
            out_bytes.extend(tr.push_chunk(&[*b]));
        }
        let out = String::from_utf8(out_bytes).unwrap();
        assert!(out.contains("event: response.created"));
        assert!(out.contains("event: response.reasoning_text.delta"));
        assert!(out.contains("\"delta\":\"推理\""));
        assert!(out.contains("event: response.output_text.delta"));
        assert!(out.contains("\"delta\":\"答案\""));
        assert!(out.contains("event: response.function_call_arguments.delta"));
        assert!(out.contains("event: response.completed"));
        assert!(out.contains("\"total_tokens\":70"));
        assert!(out.contains("\"output_text\":\"答案\""));
        assert!(tr.is_finished());
    }

    #[test]
    fn responses_fails_closed_on_stateful_features_and_merges_reasoning_turns() {
        let e1 = translate_responses_request(&json!({
            "model": "dsv41",
            "previous_response_id": "resp_prev",
            "input": "continue"
        }))
        .unwrap_err();
        assert_eq!(e1.code, "unsupported_previous_response_id");

        let e2 = translate_responses_request(&json!({
            "model": "dsv41",
            "background": true,
            "input": "run async"
        }))
        .unwrap_err();
        assert_eq!(e2.code, "unsupported_background_mode");

        let e3 = translate_responses_request(&json!({
            "model": "dsv41",
            "text": "invalid-string",
            "input": "hi"
        }))
        .unwrap_err();
        assert_eq!(e3.code, "invalid_text");

        // Reasoning + assistant message merge into a single assistant turn
        let merged = translate_responses_request(&json!({
            "model": "dsv41",
            "input": [
                {"role": "user", "content": "2+2?"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "easy arithmetic"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "4"}]},
                {"role": "user", "content": "and +1?"}
            ]
        }))
        .unwrap();
        let msgs = merged["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3, "reasoning + assistant message must merge into one turn");
        assert_eq!(msgs[1]["role"], json!("assistant"));
        assert_eq!(msgs[1]["reasoning_content"], json!("easy arithmetic"));
        assert_eq!(msgs[1]["content"], json!("4"));

        // content_filter finish_reason maps to incomplete
        let cf = translate_openai_to_responses_response(
            &json!({
                "id": "cmpl-cf",
                "model": "dsv41",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}]
            }),
            "dsv41",
        )
        .unwrap();
        assert_eq!(cf["status"], json!("incomplete"));
        assert_eq!(cf["incomplete_details"]["reason"], json!("content_filter"));
    }

    #[test]
    fn responses_sse_handles_split_id_name_interleaved_tools_and_midstream_error() {
        let mut tr = ResponsesSseTranslator::new("req_inter", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"c1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"fn_alpha\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"fn_beta\",\"arguments\":\"{\\\"b\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"10}\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"20}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out = String::from_utf8(tr.push_chunk(raw_sse.as_bytes())).unwrap();
        assert!(!out.contains("\"name\":\"unknown\""), "must defer output_item.added until name arrives: {out}");

        // Verify final response.completed output contains BOTH full function calls intact
        let completed_line = out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v["type"] == "response.completed")
            .expect("must emit response.completed");
        let items = completed_line["response"]["output"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["name"], json!("fn_alpha"));
        assert_eq!(items[0]["arguments"], json!("{\"a\":10}"));
        assert_eq!(items[1]["name"], json!("fn_beta"));
        assert_eq!(items[1]["arguments"], json!("{\"b\":20}"));

        // Mid-stream upstream error frame -> response.failed (never response.completed)
        let mut tr_err = ResponsesSseTranslator::new("req_err", "dsv41");
        let err_sse = concat!(
            "data: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"backend oom\",\"code\":\"oom\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let err_out = String::from_utf8(tr_err.push_chunk(err_sse.as_bytes())).unwrap();
        assert!(err_out.contains("event: response.failed"));
        assert!(err_out.contains("backend oom"));
        assert!(!err_out.contains("event: response.completed"));
    }

    #[test]
    fn responses_reasoning_multi_turn_round_trip_does_not_duplicate() {
        // 1. Non-streaming round-trip: response.output carries both `summary` and `content`
        let oa_turn1 = json!({
            "id": "cmpl-rt1",
            "model": "dsv41",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "step 1 -> step 2",
                    "content": "The answer is 42.",
                    "tool_calls": [{
                        "id": "call_rt",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"k\":\"v\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
        });
        let resp_turn1 = translate_openai_to_responses_response(&oa_turn1, "dsv41").unwrap();
        let mut turn2_input = vec![json!({"role": "user", "content": "Compute answer"})];
        turn2_input.extend(resp_turn1["output"].as_array().unwrap().iter().cloned());
        turn2_input.push(json!({"type": "function_call_output", "call_id": "call_rt", "output": "ok"}));

        let oa_turn2 = translate_responses_request(&json!({
            "model": "dsv41",
            "input": turn2_input
        }))
        .unwrap();
        let msgs = oa_turn2["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1]["role"], json!("assistant"));
        assert_eq!(
            msgs[1]["reasoning_content"],
            json!("step 1 -> step 2"),
            "round-tripped reasoning must not duplicate content + summary"
        );
        assert_eq!(msgs[1]["content"], json!("The answer is 42."));
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["name"], json!("lookup"));

        // 2. Streaming round-trip: extract response.completed output and feed back into turn 2
        let mut tr = ResponsesSseTranslator::new("rt_stream", "dsv41");
        let sse = concat!(
            "data: {\"id\":\"c_rt\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"reasoning_content\":\"流式思考\"}}]}\n\n",
            "data: {\"id\":\"c_rt\",\"choices\":[{\"delta\":{\"content\":\"最终回复\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out = String::from_utf8(tr.push_chunk(sse.as_bytes())).unwrap();
        let completed = out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v["type"] == "response.completed")
            .expect("must emit response.completed");
        let mut s_input = vec![json!({"role": "user", "content": "问1"})];
        s_input.extend(completed["response"]["output"].as_array().unwrap().iter().cloned());
        s_input.push(json!({"role": "user", "content": "问2"}));
        let oa_s2 = translate_responses_request(&json!({
            "model": "dsv41",
            "input": s_input
        }))
        .unwrap();
        let smsgs = oa_s2["messages"].as_array().unwrap();
        assert_eq!(smsgs.len(), 3);
        assert_eq!(smsgs[1]["reasoning_content"], json!("流式思考"));
        assert_eq!(smsgs[1]["content"], json!("最终回复"));

        // 3. When both content and a shorter summary are supplied, prefer full content only
        let pref = translate_responses_request(&json!({
            "model": "dsv41",
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "short"}],
                    "content": [{"type": "reasoning_text", "text": "full chain of thought"}]
                },
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]}
            ]
        }))
        .unwrap();
        assert_eq!(
            pref["messages"][1]["reasoning_content"],
            json!("full chain of thought")
        );
    }

    #[test]
    fn responses_sse_accumulates_split_function_name_across_frames() {
        // Case A: function.name split across 3 frames before arguments arrive
        let mut tr = ResponsesSseTranslator::new("req_split_name", "dsv41");
        let raw_sse = concat!(
            "data: {\"id\":\"cn1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_w\",\"type\":\"function\",\"function\":{\"name\":\"get_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"weather\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"_now\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            "data: {\"id\":\"cn1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out = String::from_utf8(tr.push_chunk(raw_sse.as_bytes())).unwrap();
        let events: Vec<Value> = out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let added = events
            .iter()
            .find(|v| v["type"] == "response.output_item.added")
            .expect("must emit output_item.added");
        assert_eq!(added["item"]["name"], json!("get_weather_now"));
        assert_eq!(added["item"]["call_id"], json!("call_w"));
        let done = events
            .iter()
            .find(|v| v["type"] == "response.output_item.done")
            .expect("must emit output_item.done");
        assert_eq!(done["item"]["name"], json!("get_weather_now"));
        assert_eq!(done["item"]["arguments"], json!("{\"city\":\"Tokyo\"}"));
        let completed = events
            .iter()
            .find(|v| v["type"] == "response.completed")
            .expect("must emit response.completed");
        assert_eq!(completed["response"]["output"][0]["name"], json!("get_weather_now"));

        // Case B: zero-argument tool call with split function.name and no arguments chunks
        let mut tr_noargs = ResponsesSseTranslator::new("req_split_noargs", "dsv41");
        let noargs_sse = concat!(
            "data: {\"id\":\"cn2\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_t\",\"type\":\"function\",\"function\":{\"name\":\"get_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn2\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"time\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let out2 = String::from_utf8(tr_noargs.push_chunk(noargs_sse.as_bytes())).unwrap();
        let ev2: Vec<Value> = out2
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let added2 = ev2
            .iter()
            .find(|v| v["type"] == "response.output_item.added")
            .expect("must emit output_item.added on close");
        assert_eq!(added2["item"]["name"], json!("get_time"));
        let comp2 = ev2
            .iter()
            .find(|v| v["type"] == "response.completed")
            .expect("must emit response.completed");
        assert_eq!(comp2["response"]["output"][0]["name"], json!("get_time"));
        assert_eq!(comp2["response"]["output"][0]["arguments"], json!("{}"));

        // Case C: Zero-arg tool (index=0) + parallel arg-bearing tool (index=1) MUST emit
        // strictly sequential output_index = [0, 1] (never 1 before 0!), match response.output[i],
        // and flush immediately on finish_reason BEFORE [DONE] arrives.
        let mut tr_par = ResponsesSseTranslator::new("req_par_zero", "dsv41");
        let chunk_pre_done = concat!(
            "data: {\"id\":\"cn3\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_z\",\"type\":\"function\",\"function\":{\"name\":\"ping_\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"id\":\"cn3\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_w\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"NYC\\\"}\"}}]}}]}\n\n",
            "data: {\"id\":\"cn3\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"now\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
        );
        let pre_out = String::from_utf8(tr_par.push_chunk(chunk_pre_done.as_bytes())).unwrap();
        assert!(
            pre_out.contains("\"name\":\"ping_now\""),
            "zero-arg tool must flush immediately upon finish_reason before [DONE]: {pre_out}"
        );
        let post_out = String::from_utf8(tr_par.push_chunk(b"data: [DONE]\n\n")).unwrap();
        let full_out = format!("{pre_out}{post_out}");
        let all_ev: Vec<Value> = full_out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let added_indices: Vec<u64> = all_ev
            .iter()
            .filter(|v| v["type"] == "response.output_item.added")
            .map(|v| v["output_index"].as_u64().unwrap())
            .collect();
        assert_eq!(
            added_indices,
            vec![0, 1],
            "response.output_item.added output_index must be strictly sequential 0, 1 without gaps"
        );
        let done_indices: Vec<u64> = all_ev
            .iter()
            .filter(|v| v["type"] == "response.output_item.done")
            .map(|v| v["output_index"].as_u64().unwrap())
            .collect();
        assert_eq!(done_indices, vec![0, 1]);
        let comp3 = all_ev
            .iter()
            .find(|v| v["type"] == "response.completed")
            .expect("must emit response.completed");
        let items3 = comp3["response"]["output"].as_array().unwrap();
        assert_eq!(items3.len(), 2);
        assert_eq!(items3[0]["id"], json!("fc_0"));
        assert_eq!(items3[0]["name"], json!("get_weather"));
        assert_eq!(items3[0]["arguments"], json!("{\"city\":\"NYC\"}"));
        assert_eq!(items3[1]["id"], json!("fc_1"));
        assert_eq!(items3[1]["name"], json!("ping_now"));
        assert_eq!(items3[1]["arguments"], json!("{}"));

        // Case D: parallel_tool_calls translation & fail-closed validation
        let ptc_ok = translate_responses_request(&json!({
            "model": "dsv41",
            "input": "hi",
            "parallel_tool_calls": false
        }))
        .unwrap();
        assert_eq!(ptc_ok["parallel_tool_calls"], json!(false));
        assert!(translate_responses_request(&json!({
            "model": "dsv41",
            "input": "hi",
            "parallel_tool_calls": "no"
        }))
        .is_err());

        // Case E: reasoning.effort = "minimal" maps portably to "low", and extended inference
        // sampling/control parameters pass through with fail-closed validation.
        let ext_ok = translate_responses_request(&json!({
            "model": "dsv41",
            "input": "hi",
            "reasoning": {"effort": "minimal"},
            "top_k": 40,
            "seed": 42,
            "stop": ["END", "STOP"],
            "presence_penalty": 0.25,
            "frequency_penalty": -0.5,
            "repetition_penalty": 1.05,
            "ignore_eos": true
        }))
        .unwrap();
        assert_eq!(ext_ok["enable_thinking"], json!(true));
        assert_eq!(ext_ok["reasoning_effort"], json!("low"));
        assert_eq!(ext_ok["top_k"], json!(40));
        assert_eq!(ext_ok["seed"], json!(42));
        assert_eq!(ext_ok["stop"], json!(["END", "STOP"]));
        assert_eq!(ext_ok["presence_penalty"], json!(0.25));
        assert_eq!(ext_ok["frequency_penalty"], json!(-0.5));
        assert_eq!(ext_ok["repetition_penalty"], json!(1.05));
        assert_eq!(ext_ok["ignore_eos"], json!(true));

        assert!(translate_responses_request(&json!({
            "model": "dsv41", "input": "hi", "presence_penalty": 9.9
        }))
        .is_err());
        assert!(translate_responses_request(&json!({
            "model": "dsv41", "input": "hi", "repetition_penalty": 0.0
        }))
        .is_err());
        assert!(translate_responses_request(&json!({
            "model": "dsv41", "input": "hi", "seed": "bad"
        }))
        .is_err());
        assert!(translate_responses_request(&json!({
            "model": "dsv41", "input": "hi", "ignore_eos": 1
        }))
        .is_err());
    }
}
