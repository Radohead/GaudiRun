use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use lru::LruCache;
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::{PrefixConfig, Priority};
use crate::discovery::BackendSnapshot;

pub const BLOCK_EQUIV_TOKENS: usize = 256;
pub const MAX_PROBE_STEPS: usize = 32;
pub const TAIL_PROBE_BLOCKS: usize = 24;

/// Canonical wire keyspace identifiers for `/v1/radix_digest` version negotiation.
pub const HASH_SCHEME_TOKEN_SPLITMIX64_V1: &str = "token_splitmix64_b256_v1";
pub const HASH_SCHEME_UTF8_CANON_V2: &str = "utf8_canon_sha256_b256_v2";
pub const GATEWAY_PREFIX_HASH_SCHEME: &str = HASH_SCHEME_UTF8_CANON_V2;
pub const RADIX_DIGEST_SCHEMA_V1: u64 = 1;
pub const RADIX_DIGEST_SCHEMA_V2: u64 = 2;
pub const CANON_SPEC_VERSION_V2: u64 = 2;
/// Integer-only unit budget per canonical v2 block (`unit(b) = 1 + (b >> 7)`).
pub const CANON_BLOCK_UNITS_V2: u64 = 1024;

/// Builds a strictly descending, deduplicated probe schedule of at most `MAX_PROBE_STEPS` (32)
/// block indices over `0..len` (zero heap allocation):
/// - When `len <= MAX_PROBE_STEPS`, probes every index from `len - 1` down to `0`.
/// - When `len > MAX_PROBE_STEPS`, probes the deepest `TAIL_PROBE_BLOCKS` (24) blocks first,
///   then spreads the remaining 8 stride anchors evenly across `0..(len - 24)` ending strictly
///   at index `0` so large jumps (40+, 100+, 512+ blocks) still hit shallow cached prefixes.
pub fn build_probe_indices(len: usize, out: &mut [usize; MAX_PROBE_STEPS]) -> usize {
    if len == 0 {
        return 0;
    }
    if len <= MAX_PROBE_STEPS {
        for (i, slot) in out.iter_mut().take(len).enumerate() {
            *slot = len - 1 - i;
        }
        return len;
    }
    let mut count = 0usize;
    for k in 0..TAIL_PROBE_BLOCKS {
        out[count] = len - 1 - k;
        count += 1;
    }
    let head_len = len - TAIL_PROBE_BLOCKS;
    let anchor_budget = MAX_PROBE_STEPS - TAIL_PROBE_BLOCKS;
    let max_head_idx = head_len - 1;
    let denom = (anchor_budget - 1) as u128;
    for k in 0..anchor_budget {
        let idx = ((max_head_idx as u128 * (denom - k as u128)) / denom) as usize;
        if idx < out[count - 1] {
            out[count] = idx;
            count += 1;
        }
    }
    count
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteReason {
    RadixDigestHit,
    StickyHit,
    WrHash,
    KvOverflow,
    ReadyOverflow,
    QueueOverflow,
    PeerShmSpill,
    ColdSpill,
    Failover,
    CloudFallback,
}

impl RouteReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RadixDigestHit => "radix_digest_hit",
            Self::StickyHit => "sticky_hit",
            Self::WrHash => "wrh",
            Self::KvOverflow => "kv_overflow",
            Self::ReadyOverflow => "ready_overflow",
            Self::QueueOverflow => "queue_overflow",
            Self::PeerShmSpill => "peer_shm_spill",
            Self::ColdSpill => "cold_spill",
            Self::Failover => "failover",
            Self::CloudFallback => "cloud_fallback",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub backend_id: String,
    pub reason: RouteReason,
    pub matched_blocks: usize,
    pub est_prompt_tokens: usize,
    pub est_new_tokens: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RequestFeatures {
    pub model: String,
    pub requested_max_tokens: usize,
    pub est_prompt_tokens: usize,
    pub needs_vision: bool,
    pub needs_video: bool,
    pub needs_tools: bool,
    pub needs_guided: bool,
    pub enable_thinking: Option<bool>,
    /// Normalized reasoning effort (`1..=100`, aligned with engine `parse_thinking_and_effort`).
    pub reasoning_effort: Option<u8>,
    /// Canonicalized `tool_choice` mode: `"auto"`, `"none"`, `"required"`, or `"function"`.
    pub tool_choice_mode: String,
    pub forced_tool_name: Option<String>,
    /// Defaults to `true` when omitted (`None` == `Some(true)`).
    pub parallel_tool_calls: Option<bool>,
    pub canonical_tools_hash: [u8; 32],
    pub response_format_hash: [u8; 32],
    /// Normalized message segments: `(canonical_text, media_salts)`.
    pub segments: Vec<(String, Vec<[u8; 32]>)>,
}

#[derive(Debug, Clone)]
pub struct PrefixSignature {
    /// Raw canonical `utf8_canon_sha256_b256_v2` block hashes (model-alias & tenant agnostic),
    /// ordered from shallowest (`B_0`) to deepest (`B_k`). Matches engine `/v1/radix_digest`.
    pub blocks: Vec<u128>,
    /// W4.8 tenant-domain-separated block hashes (`apply_radix_tenant_domain_v2`).
    /// Used strictly for gateway-local `PrefixAffinityTable` isolation and WRH `anchor_key`.
    pub tenant_blocks: Vec<u128>,
    /// Cumulative estimated prompt tokens covered through each block index (`len == blocks.len()`).
    pub block_cum_tokens: Vec<usize>,
    pub anchor_key: u128,
}

/// Tokenizer-free equivalent token estimator from raw ASCII / non-ASCII byte counts.
fn estimate_tokens_counts(ascii: usize, non_ascii: usize) -> usize {
    ((ascii as f64 / 3.8) + (non_ascii as f64 / 2.2)).ceil() as usize
}

/// Tokenizer-free equivalent token estimator (`ascii / 3.8 + non_ascii / 2.2`).
pub fn estimate_tokens_bytes(bytes: &[u8]) -> usize {
    let mut ascii = 0usize;
    let mut non_ascii = 0usize;
    for &b in bytes {
        if b < 0x80 {
            ascii += 1;
        } else {
            non_ascii += 1;
        }
    }
    estimate_tokens_counts(ascii, non_ascii)
}

/// Trims strictly ASCII whitespace (` `, `\t`, `\r`, `\n`, `\f`) — never `\v` or Unicode whitespace —
/// matching C++ `canon_v2_detail::trim_ascii_ws` and Python oracle bit-for-bit.
fn trim_ascii_ws(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut end = bytes.len();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &s[start..end]
}

/// Deterministic RFC-8785 (JCS / ECMAScript `Number::toString`) finite IEEE-754 formatter.
/// Eliminates cross-language scientific-notation divergence (`1e-06`/`1e+20`/`1e-05`/`-0.0` vs
/// `1e-6`/`1e20`/`0.00001`/`0`) between Rust (`serde_json`/Ryu), C++20 (`std::to_chars`/Ryu),
/// and Python (`repr`/Gay dtoa).
pub fn format_jcs_f64(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let neg = x < 0.0;
    let abs_x = x.abs();
    let raw = serde_json::to_string(&abs_x).unwrap_or_else(|_| "0".to_string());
    let (mantissa, exp_part) = match raw.find(['e', 'E']) {
        Some(idx) => (&raw[..idx], raw[idx + 1..].parse::<i32>().unwrap_or(0)),
        None => (raw.as_str(), 0i32),
    };
    let mut digits = String::with_capacity(mantissa.len());
    let mut frac_digits = 0i32;
    let mut after_dot = false;
    for b in mantissa.bytes() {
        if b == b'.' {
            after_dot = true;
        } else if b.is_ascii_digit() {
            digits.push(b as char);
            if after_dot {
                frac_digits += 1;
            }
        }
    }
    let lead_zeros = digits.bytes().take_while(|&b| b == b'0').count();
    if lead_zeros == digits.len() {
        return "0".to_string();
    }
    let trimmed = &digits[lead_zeros..];
    let trail_zeros = trimmed.bytes().rev().take_while(|&b| b == b'0').count();
    let sig = &trimmed[..trimmed.len() - trail_zeros];
    let k = sig.len() as i32;
    let n = exp_part - frac_digits + (trail_zeros as i32) + k;

    let mut out = String::with_capacity(32);
    if neg {
        out.push('-');
    }
    if k <= n && n <= 21 {
        out.push_str(sig);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.push_str(&sig[..split]);
        out.push('.');
        out.push_str(&sig[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        out.push_str(sig);
    } else {
        out.push_str(&sig[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&sig[1..]);
        }
        out.push('e');
        let e = n - 1;
        if e >= 0 {
            out.push('+');
        }
        out.push_str(&e.to_string());
    }
    out
}

/// Tokenizer-free equivalent token estimator (`ascii / 3.8 + non_ascii / 2.2`).
pub fn estimate_tokens(text: &str) -> usize {
    estimate_tokens_bytes(text.as_bytes())
}

fn sha256_bytes_slice(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

fn normalize_thinking_and_effort(body: &Value) -> (Option<bool>, Option<u8>) {
    let mut has_explicit = false;
    let mut enable_thinking = body.get("enable_thinking").and_then(Value::as_bool);
    if enable_thinking.is_some() {
        has_explicit = true;
    } else if let Some(ctk) = body.get("chat_template_kwargs").and_then(Value::as_object) {
        if let Some(b) = ctk.get("enable_thinking").and_then(Value::as_bool) {
            enable_thinking = Some(b);
            has_explicit = true;
        } else if let Some(b) = ctk.get("thinking").and_then(Value::as_bool) {
            enable_thinking = Some(b);
            has_explicit = true;
        }
    }

    let mut effort: Option<u8> = None;
    if let Some(raw) = body.get("reasoning_effort") {
        if let Some(s) = raw.as_str() {
            match trim_ascii_ws(s).to_ascii_lowercase().as_str() {
                "low" => {
                    effort = Some(50);
                    if !has_explicit {
                        enable_thinking = Some(true);
                    }
                }
                "medium" => {
                    effort = Some(65);
                    if !has_explicit {
                        enable_thinking = Some(true);
                    }
                }
                "high" => {
                    effort = Some(75);
                    if !has_explicit {
                        enable_thinking = Some(true);
                    }
                }
                "xhigh" => {
                    effort = Some(90);
                    if !has_explicit {
                        enable_thinking = Some(true);
                    }
                }
                "max" => {
                    effort = Some(100);
                    if !has_explicit {
                        enable_thinking = Some(true);
                    }
                }
                "none" | "off" => {
                    enable_thinking = Some(false);
                }
                _ => {}
            }
        } else if let Some(n) = raw.as_i64() {
            if (1..=100).contains(&n) {
                effort = Some(n as u8);
                if !has_explicit {
                    enable_thinking = Some(true);
                }
            }
        }
    }
    (enable_thinking, effort)
}

fn normalize_tool_choice(body: &Value) -> (String, Option<String>, Option<bool>) {
    let mut mode = "auto".to_string();
    let mut forced_name = None;
    if let Some(tc) = body.get("tool_choice") {
        if let Some(s) = tc.as_str() {
            let low = trim_ascii_ws(s).to_ascii_lowercase();
            if matches!(low.as_str(), "auto" | "none" | "required") {
                mode = low;
            }
        } else if let Some(obj) = tc.as_object() {
            match obj.get("type").and_then(Value::as_str) {
                Some("function") => {
                    if let Some(name) = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(trim_ascii_ws)
                        .filter(|s| !s.is_empty())
                    {
                        mode = "function".to_string();
                        forced_name = Some(name.to_string());
                    }
                }
                Some(t @ ("auto" | "none" | "required")) => {
                    mode = t.to_string();
                }
                _ => {}
            }
        }
    }
    let parallel = body.get("parallel_tool_calls").and_then(Value::as_bool);
    (mode, forced_name, parallel)
}

/// Only hashes effective tool definitions into the seed. Non-`none` `tool_choice` and
/// `parallel_tool_calls=false` are appended at the final tail block so cached system
/// prompts survive Turn-2 forced tool invocations.
fn canonical_tools_hash(tools: Option<&Value>, tool_choice_mode: &str) -> [u8; 32] {
    if tool_choice_mode == "none" {
        return [0u8; 32];
    }
    let Some(Value::Array(arr)) = tools else {
        return [0u8; 32];
    };
    if arr.is_empty() {
        return [0u8; 32];
    }
    sha256_bytes_slice(canonicalize_json(tools.unwrap()).as_bytes())
}

fn canonicalize_json(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonicalize_json(&map[*k]));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonicalize_json(item));
            }
            out.push(']');
            out
        }
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                i.to_string()
            } else if let Some(u) = num.as_u64() {
                u.to_string()
            } else if let Some(f) = num.as_f64() {
                format_jcs_f64(f)
            } else {
                "null".to_string()
            }
        }
        _ => serde_json::to_string(val).unwrap_or_default(),
    }
}

fn canonicalize_tool_calls(tool_calls: &Value) -> String {
    let Value::Array(items) = tool_calls else {
        return canonicalize_json(tool_calls);
    };
    let mut normalized = Vec::with_capacity(items.len());
    for item in items {
        if let Some(obj) = item.as_object() {
            let mut cp = obj.clone();
            if let Some(fn_obj) = cp.get_mut("function").and_then(Value::as_object_mut) {
                if let Some(args_str) = fn_obj.get("arguments").and_then(Value::as_str) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(args_str) {
                        fn_obj.insert("arguments".to_string(), Value::String(canonicalize_json(&parsed)));
                    }
                }
            }
            normalized.push(Value::Object(cp));
        } else {
            normalized.push(item.clone());
        }
    }
    canonicalize_json(&Value::Array(normalized))
}

fn canonical_json_hash(val: Option<&Value>) -> [u8; 32] {
    let Some(v) = val else {
        return [0u8; 32];
    };
    if v.is_null() || v.as_object().is_some_and(|m| m.is_empty()) {
        return [0u8; 32];
    }
    let s = canonicalize_json(v);
    sha256_bytes_slice(s.as_bytes())
}

fn b64_decode_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Zero-allocation streaming RFC 4648 base64 decoder straight into SHA-256.
/// Returns `None` on malformed length/alphabet/padding so callers fall back safely.
fn sha256_base64_stream(tag: &[u8], payload: &str) -> Option<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(tag);
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut saw_pad = false;
    let mut decoded = [0u8; 3];

    for b in payload.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if saw_pad {
            return None;
        }
        quad[qlen] = b;
        qlen += 1;
        if qlen == 4 {
            let a = b64_decode_val(quad[0])?;
            let b1 = b64_decode_val(quad[1])?;
            decoded[0] = (a << 2) | (b1 >> 4);
            if quad[2] != b'=' {
                let c = b64_decode_val(quad[2])?;
                decoded[1] = (b1 << 4) | (c >> 2);
                if quad[3] != b'=' {
                    let d = b64_decode_val(quad[3])?;
                    decoded[2] = (c << 6) | d;
                    h.update(&decoded[..3]);
                } else {
                    h.update(&decoded[..2]);
                    saw_pad = true;
                }
            } else {
                if quad[3] != b'=' {
                    return None;
                }
                h.update(&decoded[..1]);
                saw_pad = true;
            }
            qlen = 0;
        }
    }
    if qlen != 0 {
        return None;
    }
    Some(h.finalize().into())
}

fn compute_media_salt(is_video: bool, uri: &str) -> [u8; 32] {
    let trimmed = trim_ascii_ws(uri);
    if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some(comma) = rest.find(',') {
            let meta = &rest[..comma];
            let payload = &rest[comma + 1..];
            if meta.to_ascii_lowercase().contains(";base64") {
                let tag = if is_video { b"vid_b64\0" } else { b"img_b64\0" };
                if let Some(digest) = sha256_base64_stream(tag, payload) {
                    return digest;
                }
            }
        }
        let mut h = Sha256::new();
        h.update(if is_video { b"vid_raw\0" } else { b"img_raw\0" });
        h.update(trimmed.as_bytes());
        return h.finalize().into();
    }
    let mut h = Sha256::new();
    h.update(if is_video { b"vid_url\0" } else { b"img_url\0" });
    h.update(trimmed.as_bytes());
    h.finalize().into()
}

pub fn extract_request_features(body: &Value) -> RequestFeatures {
    let (enable_thinking, reasoning_effort) = normalize_thinking_and_effort(body);
    let (tool_choice_mode, forced_tool_name, parallel_tool_calls) = normalize_tool_choice(body);
    let canonical_tools_hash = canonical_tools_hash(body.get("tools"), &tool_choice_mode);

    let mut f = RequestFeatures {
        model: body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        requested_max_tokens: body
            .get("max_completion_tokens")
            .or_else(|| body.get("max_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(512) as usize,
        needs_tools: body
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        needs_guided: body.get("response_format").is_some_and(|v| !v.is_null()),
        enable_thinking,
        reasoning_effort,
        tool_choice_mode,
        forced_tool_name,
        parallel_tool_calls,
        canonical_tools_hash,
        response_format_hash: canonical_json_hash(body.get("response_format")),
        ..Default::default()
    };

    let mut total_tokens = 0usize;
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        for msg in messages {
            if !msg.is_object() {
                continue;
            }
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let mut text = format!("role:{role}\n");
            let mut media_salts = Vec::new();
            if let Some(name) = msg.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                text.push_str("\x1ename:");
                text.push_str(name);
                text.push('\n');
            }
            if let Some(tc_id) = msg
                .get("tool_call_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                text.push_str("\x1etool_call_id:");
                text.push_str(tc_id);
                text.push('\n');
            }
            let reasoning = msg
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    msg.get("reasoning")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                });
            if let Some(rtxt) = reasoning {
                text.push_str("\x1ereasoning:");
                text.push_str(rtxt);
                text.push('\n');
            }
            match msg.get("content") {
                Some(Value::String(s)) => {
                    text.push_str(s);
                }
                Some(Value::Array(parts)) => {
                    for part in parts {
                        let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                        match ptype {
                            "text" => {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                            "image_url" | "input_image" => {
                                f.needs_vision = true;
                                text.push_str("\x1eimg\n");
                                if let Some(url) = part
                                    .get("image_url")
                                    .and_then(|u| u.get("url"))
                                    .or_else(|| part.get("image_url"))
                                    .and_then(Value::as_str)
                                {
                                    media_salts.push(compute_media_salt(false, url));
                                }
                            }
                            "video_url" | "input_video" => {
                                f.needs_video = true;
                                text.push_str("\x1evid\n");
                                if let Some(url) = part
                                    .get("video_url")
                                    .and_then(|u| u.get("url"))
                                    .or_else(|| part.get("video_url"))
                                    .and_then(Value::as_str)
                                {
                                    media_salts.push(compute_media_salt(true, url));
                                }
                            }
                            _ => {
                                text.push_str(&canonicalize_json(part));
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some(tcs) = msg.get("tool_calls") {
                if tcs.as_array().is_some_and(|a| !a.is_empty()) {
                    text.push_str("\x1etool_calls:");
                    text.push_str(&canonicalize_tool_calls(tcs));
                }
            }
            total_tokens += estimate_tokens(&text) + media_salts.len() * 256;
            f.segments.push((text, media_salts));
        }
    } else if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
        total_tokens += estimate_tokens(prompt);
        f.segments.push((prompt.to_string(), Vec::new()));
    }
    f.est_prompt_tokens = total_tokens;
    f
}

fn digest_to_u128(digest: [u8; 32]) -> u128 {
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    u128::from_be_bytes(b)
}

fn chain_hash_v2(prev: u128, chunk: &[u8], salts: &[[u8; 32]]) -> u128 {
    let mut h = Sha256::new();
    h.update(b"g2m_blk_v2\0");
    h.update(prev.to_be_bytes());
    h.update((chunk.len() as u32).to_be_bytes());
    h.update(chunk);
    h.update((salts.len() as u32).to_be_bytes());
    for s in salts {
        h.update(s);
    }
    digest_to_u128(h.finalize().into())
}

/// W4.8 post-hoc tenant domain separator aligned with `docs/radix_digest_contract.md` v2.
pub fn apply_radix_tenant_domain_v2(key: u128, sanitized_tenant: &str) -> u128 {
    if sanitized_tenant.is_empty() {
        return key;
    }
    let mut h = Sha256::new();
    h.update(b"g2m_radix_tenant_v2\0");
    h.update(sanitized_tenant.as_bytes());
    h.update([0u8]);
    h.update(key.to_be_bytes());
    digest_to_u128(h.finalize().into())
}

/// Full canonical v2 prefix summary exposed for cross-language differential fuzzing.
#[derive(Debug, Clone)]
pub struct CanonPrefixSummaryV2 {
    pub seed: u128,
    pub blocks: Vec<u128>,
    pub block_cum_tokens: Vec<usize>,
    pub tail_markers: String,
}

/// Computes canonical `utf8_canon_sha256_b256_v2` seed, block hashes, `block_cum_tokens`,
/// and normalized tail markers (single SSOT shared by routing and differential fuzzing).
pub fn compute_canon_prefix_summary_v2(features: &RequestFeatures) -> CanonPrefixSummaryV2 {
    let mut seed_h = Sha256::new();
    seed_h.update(b"g2m_canon_v2\0");
    seed_h.update(features.canonical_tools_hash);
    seed_h.update([
        match features.enable_thinking {
            Some(true) => 1u8,
            Some(false) => 2u8,
            None => 0u8,
        },
        features.reasoning_effort.unwrap_or(255u8),
    ]);
    seed_h.update(features.response_format_hash);
    let seed = digest_to_u128(seed_h.finalize().into());

    let mut blocks = Vec::new();
    let mut block_cum_tokens = Vec::new();
    let mut prev = seed;
    let mut chunk_buf = Vec::with_capacity(CANON_BLOCK_UNITS_V2 as usize);
    let mut chunk_units = 0u64;
    let mut base_tokens = 0usize;

    for (seg_text, salts) in &features.segments {
        let mut emitted_salt = false;
        let mut seg_ascii = 0usize;
        let mut seg_non_ascii = 0usize;
        let mut seg_media_toks = 0usize;
        for &b in seg_text.as_bytes() {
            chunk_buf.push(b);
            if b < 0x80 {
                seg_ascii += 1;
            } else {
                seg_non_ascii += 1;
            }
            chunk_units += 1u64 + u64::from(b >> 7);
            if chunk_units >= CANON_BLOCK_UNITS_V2 {
                let s = if !emitted_salt { salts.as_slice() } else { &[] };
                if !emitted_salt {
                    seg_media_toks = salts.len() * BLOCK_EQUIV_TOKENS;
                    emitted_salt = true;
                }
                let cum_tokens =
                    base_tokens + estimate_tokens_counts(seg_ascii, seg_non_ascii) + seg_media_toks;
                prev = chain_hash_v2(prev, &chunk_buf, s);
                blocks.push(prev);
                block_cum_tokens.push(cum_tokens.min(features.est_prompt_tokens));
                chunk_buf.clear();
                chunk_units = 0;
            }
        }
        // Always emit message-boundary anchor for multi-turn prefix alignment.
        let s = if !emitted_salt { salts.as_slice() } else { &[] };
        if !emitted_salt {
            seg_media_toks = salts.len() * BLOCK_EQUIV_TOKENS;
        }
        base_tokens += estimate_tokens_counts(seg_ascii, seg_non_ascii) + seg_media_toks;
        prev = chain_hash_v2(prev, &chunk_buf, s);
        blocks.push(prev);
        block_cum_tokens.push(base_tokens.min(features.est_prompt_tokens));
        chunk_buf.clear();
        chunk_units = 0;
    }

    if blocks.is_empty() {
        blocks.push(seed);
        block_cum_tokens.push(features.est_prompt_tokens);
    }

    // Append turn-local tool_choice / parallel_tool_calls constraints AFTER the final message
    // anchor so changing tool_choice ("auto" -> "required") preserves all cached prefix blocks.
    let tc_mode = if features.tool_choice_mode.is_empty() {
        "auto"
    } else {
        features.tool_choice_mode.as_str()
    };
    let mut tail = String::new();
    if tc_mode == "required" {
        tail.push_str("\x1etc:required");
    } else if tc_mode == "function" {
        if let Some(ref fname) = features.forced_tool_name {
            if !fname.is_empty() {
                tail.push_str("\x1etc:function:");
                tail.push_str(fname);
            }
        }
    }
    if features.parallel_tool_calls == Some(false) && tc_mode != "none" {
        tail.push_str("\x1eptc:false");
    }
    if !tail.is_empty() {
        prev = chain_hash_v2(prev, tail.as_bytes(), &[]);
        blocks.push(prev);
        block_cum_tokens.push(features.est_prompt_tokens);
    }

    CanonPrefixSummaryV2 {
        seed,
        blocks,
        block_cum_tokens,
        tail_markers: tail,
    }
}

/// Computes raw canonical `utf8_canon_sha256_b256_v2` block hashes (zero floating-point math,
/// model-alias & tenant agnostic) plus monotonically increasing `block_cum_tokens`.
pub fn compute_canon_prefix_blocks_v2(features: &RequestFeatures) -> (Vec<u128>, Vec<usize>) {
    let summary = compute_canon_prefix_summary_v2(features);
    (summary.blocks, summary.block_cum_tokens)
}

/// Computes canonical v2 prefix blocks (`blocks` for engine `/v1/radix_digest` matching)
/// plus post-hoc tenant-separated `tenant_blocks` (for local LRU & WRH `anchor_key`).
pub fn compute_prefix_blocks(
    tenant_namespace: &str,
    _model_family: &str,
    features: &RequestFeatures,
) -> PrefixSignature {
    let (blocks, block_cum_tokens) = compute_canon_prefix_blocks_v2(features);
    let tenant_blocks: Vec<u128> = blocks
        .iter()
        .map(|&k| apply_radix_tenant_domain_v2(k, tenant_namespace))
        .collect();
    let anchor_key = tenant_blocks[0];
    PrefixSignature {
        blocks,
        tenant_blocks,
        block_cum_tokens,
        anchor_key,
    }
}

/// Weighted Rendezvous Hashing score: `-w / ln(u)` with deterministic `u in (0, 1)`.
pub fn wrh_score(key: u128, backend_id: &str, weight: f64) -> f64 {
    let mut h = Sha256::new();
    h.update(key.to_be_bytes());
    h.update(backend_id.as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&digest[..8]);
    let val = u64::from_be_bytes(raw);
    let u = ((val as f64) + 0.5) / ((u64::MAX as f64) + 1.0);
    let w = weight.max(0.01);
    -w / u.ln()
}

#[derive(Debug, Clone)]
pub struct AffinityEntry {
    pub backend_id: String,
    pub last_seen: Instant,
    pub ema_cached_ratio: f64,
    pub low_hit_streak: u8,
}

#[derive(Debug, Clone)]
pub struct AffinityHit {
    pub backend_id: String,
    pub matched_blocks: usize,
}

pub struct PrefixAffinityTable {
    cache: Mutex<LruCache<u128, Vec<AffinityEntry>>>,
    ttl: Duration,
}

impl PrefixAffinityTable {
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        let cap = NonZeroUsize::new(max_entries.max(1)).expect("non-zero");
        Self {
            cache: Mutex::new(LruCache::new(cap)),
            ttl,
        }
    }

    /// Returns the longest matching block count for a specific backend (0 if not present or expired).
    pub fn lookup_backend_blocks(
        &self,
        blocks: &[u128],
        backend_id: &str,
        now: Instant,
    ) -> usize {
        let mut probes = [0usize; MAX_PROBE_STEPS];
        let n_probes = build_probe_indices(blocks.len(), &mut probes);
        let mut cache = self.cache.lock();
        for &idx in &probes[..n_probes] {
            let key = &blocks[idx];
            if let Some(entries) = cache.get(key) {
                let hit = entries.iter().any(|e| {
                    e.backend_id == backend_id
                        && now.duration_since(e.last_seen) <= self.ttl
                        && e.low_hit_streak < 2
                });
                if hit {
                    return idx + 1;
                }
            }
        }
        0
    }

    pub fn lookup_longest(
        &self,
        blocks: &[u128],
        now: Instant,
        eligible_ids: &HashSet<&str>,
    ) -> Option<AffinityHit> {
        let mut probes = [0usize; MAX_PROBE_STEPS];
        let n_probes = build_probe_indices(blocks.len(), &mut probes);
        let mut cache = self.cache.lock();
        for &idx in &probes[..n_probes] {
            let key = &blocks[idx];
            if let Some(entries) = cache.get(key) {
                let best = entries
                    .iter()
                    .filter(|e| {
                        now.duration_since(e.last_seen) <= self.ttl
                            && eligible_ids.contains(e.backend_id.as_str())
                            && e.low_hit_streak < 2
                    })
                    .max_by_key(|e| e.last_seen);
                if let Some(e) = best {
                    return Some(AffinityHit {
                        backend_id: e.backend_id.clone(),
                        matched_blocks: idx + 1,
                    });
                }
            }
        }
        None
    }

    pub fn record_affinity(
        &self,
        blocks: &[u128],
        backend_id: &str,
        now: Instant,
        cached_ratio: Option<f64>,
    ) {
        let mut cache = self.cache.lock();
        for key in blocks {
            if let Some(entries) = cache.get_mut(key) {
                entries.retain(|e| now.duration_since(e.last_seen) <= self.ttl);
                if let Some(existing) = entries.iter_mut().find(|e| e.backend_id == backend_id) {
                    existing.last_seen = now;
                    if let Some(r) = cached_ratio {
                        existing.ema_cached_ratio = existing.ema_cached_ratio * 0.6 + r * 0.4;
                        if r < 0.1 {
                            existing.low_hit_streak = existing.low_hit_streak.saturating_add(1);
                        } else {
                            existing.low_hit_streak = 0;
                        }
                    }
                } else {
                    if entries.len() >= 3 {
                        if let Some(oldest_idx) = entries
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| e.last_seen)
                            .map(|(i, _)| i)
                        {
                            entries.remove(oldest_idx);
                        }
                    }
                    entries.push(AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: cached_ratio.unwrap_or(0.5),
                        low_hit_streak: 0,
                    });
                }
            } else {
                cache.put(
                    *key,
                    vec![AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: cached_ratio.unwrap_or(0.5),
                        low_hit_streak: 0,
                    }],
                );
            }
        }
    }

    /// Records affinity at streaming first-token commit and returns per-block whether
    /// `backend_id` ALREADY held a live entry prior to this request. This lets EOF
    /// `record_affinity_feedback` match non-streaming semantics: cold Request 1 with
    /// `cached_tokens = 0` starts at `low_hit_streak = 0`, and only 2 consecutive warm
    /// misses trigger eviction decay.
    pub fn record_affinity_commit(
        &self,
        blocks: &[u128],
        backend_id: &str,
        now: Instant,
    ) -> Vec<bool> {
        let mut existed_before = Vec::with_capacity(blocks.len());
        let mut cache = self.cache.lock();
        for key in blocks {
            if let Some(entries) = cache.get_mut(key) {
                entries.retain(|e| now.duration_since(e.last_seen) <= self.ttl);
                if let Some(existing) = entries.iter_mut().find(|e| e.backend_id == backend_id) {
                    existed_before.push(true);
                    existing.last_seen = now;
                } else {
                    existed_before.push(false);
                    if entries.len() >= 3 {
                        if let Some(oldest_idx) = entries
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| e.last_seen)
                            .map(|(i, _)| i)
                        {
                            entries.remove(oldest_idx);
                        }
                    }
                    entries.push(AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: 0.5,
                        low_hit_streak: 0,
                    });
                }
            } else {
                existed_before.push(false);
                cache.put(
                    *key,
                    vec![AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: 0.5,
                        low_hit_streak: 0,
                    }],
                );
            }
        }
        existed_before
    }

    /// Applies terminal streaming `cached_ratio` feedback without double-penalizing blocks
    /// that were newly inserted on a cold first streaming request.
    pub fn record_affinity_feedback(
        &self,
        blocks: &[u128],
        existed_before: &[bool],
        backend_id: &str,
        now: Instant,
        cached_ratio: f64,
    ) {
        let mut cache = self.cache.lock();
        for (i, key) in blocks.iter().enumerate() {
            let was_warm = existed_before.get(i).copied().unwrap_or(false);
            if let Some(entries) = cache.get_mut(key) {
                entries.retain(|e| now.duration_since(e.last_seen) <= self.ttl);
                if let Some(existing) = entries.iter_mut().find(|e| e.backend_id == backend_id) {
                    existing.last_seen = now;
                    existing.ema_cached_ratio = if was_warm {
                        existing.ema_cached_ratio * 0.6 + cached_ratio * 0.4
                    } else {
                        cached_ratio
                    };
                    if cached_ratio < 0.1 {
                        if was_warm {
                            existing.low_hit_streak = existing.low_hit_streak.saturating_add(1);
                        }
                    } else {
                        existing.low_hit_streak = 0;
                    }
                } else {
                    if entries.len() >= 3 {
                        if let Some(oldest_idx) = entries
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| e.last_seen)
                            .map(|(i, _)| i)
                        {
                            entries.remove(oldest_idx);
                        }
                    }
                    entries.push(AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: cached_ratio,
                        low_hit_streak: 0,
                    });
                }
            } else {
                cache.put(
                    *key,
                    vec![AffinityEntry {
                        backend_id: backend_id.to_string(),
                        last_seen: now,
                        ema_cached_ratio: cached_ratio,
                        low_hit_streak: 0,
                    }],
                );
            }
        }
    }
}

/// Pure Step 1–4 routing decision (capability filter -> affinity -> spillover -> WRH -> cloud fallback).
#[allow(clippy::too_many_arguments)]
pub fn select_route(
    features: &RequestFeatures,
    signature: &PrefixSignature,
    priority: Priority,
    candidates: &[BackendSnapshot],
    affinity_hit: Option<&AffinityHit>,
    cfg: &PrefixConfig,
    allow_cloud: bool,
    exclude_ids: &HashSet<String>,
    is_failover: bool,
) -> Option<RouteDecision> {
    let needed_ctx = features.est_prompt_tokens + features.requested_max_tokens + 16;

    let meets_caps = |b: &BackendSnapshot| -> bool {
        if exclude_ids.contains(&b.id) {
            return false;
        }
        if !b.healthy || b.draining || b.stalled {
            return false;
        }
        if !b.supports_model(&features.model) {
            return false;
        }
        if features.needs_vision && !b.supports_vision {
            return false;
        }
        if features.needs_video && !b.supports_video {
            return false;
        }
        if features.needs_tools && !b.supports_function_calling {
            return false;
        }
        if features.needs_guided && !b.supports_guided_decoding {
            return false;
        }
        if b.max_model_len < needed_ctx {
            return false;
        }
        true
    };

    let all_local: Vec<&BackendSnapshot> = candidates
        .iter()
        .filter(|b| !b.remote && meets_caps(b))
        .collect();

    // Avoid roce_degraded peers when non-degraded local peers exist.
    let clean_local: Vec<&BackendSnapshot> = all_local
        .iter()
        .copied()
        .filter(|b| !b.roce_degraded)
        .collect();
    let local_pool = if !clean_local.is_empty() {
        clean_local
    } else {
        all_local
    };

    if local_pool.is_empty() {
        if allow_cloud {
            let cloud_best = candidates
                .iter()
                .filter(|b| b.remote && meets_caps(b))
                .max_by(|a, b| {
                    wrh_score(signature.anchor_key, &a.id, a.sweet_cap as f64)
                        .total_cmp(&wrh_score(signature.anchor_key, &b.id, b.sweet_cap as f64))
                })?;
            return Some(RouteDecision {
                backend_id: cloud_best.id.clone(),
                reason: RouteReason::CloudFallback,
                matched_blocks: 0,
                est_prompt_tokens: features.est_prompt_tokens,
                est_new_tokens: features.est_prompt_tokens,
            });
        }
        return None;
    }

    let overflow_threshold = if priority == Priority::Batch {
        cfg.overflow_threshold_batch
    } else {
        cfg.overflow_threshold_interactive
    };

    if let Some(hit) = affinity_hit {
        if let Some(primary) = local_pool.iter().copied().find(|b| b.id == hit.backend_id) {
            let est_cached = (hit.matched_blocks * BLOCK_EQUIV_TOKENS).min(features.est_prompt_tokens);
            let est_new = features.est_prompt_tokens.saturating_sub(est_cached);
            if primary.pressure < overflow_threshold {
                return Some(RouteDecision {
                    backend_id: primary.id.clone(),
                    reason: if is_failover {
                        RouteReason::Failover
                    } else {
                        RouteReason::StickyHit
                    },
                    matched_blocks: hit.matched_blocks,
                    est_prompt_tokens: features.est_prompt_tokens,
                    est_new_tokens: est_new,
                });
            }

            // Primary is over overflow threshold — evaluate peer_shm_group vs cold spill.
            let best_peer = local_pool
                .iter()
                .copied()
                .filter(|b| b.id != primary.id)
                .min_by(|a, b| a.pressure.total_cmp(&b.pressure));

            if let Some(peer) = best_peer {
                let same_shm = primary.peer_shm_group.is_some()
                    && primary.peer_shm_group == peer.peer_shm_group;
                let pressure_gap = primary.pressure - peer.pressure;
                if same_shm && pressure_gap >= cfg.hysteresis_delta {
                    return Some(RouteDecision {
                        backend_id: peer.id.clone(),
                        reason: RouteReason::PeerShmSpill,
                        matched_blocks: hit.matched_blocks,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: est_new,
                    });
                }
                let est_recompute_ms = (est_cached as f64 / peer.prefill_tps.max(100.0)) * 1000.0;
                let est_wait_ms =
                    ((primary.pressure - overflow_threshold).max(0.0) * 10_000.0).min(15_000.0);
                if pressure_gap >= cfg.hysteresis_delta
                    && est_wait_ms > cfg.sticky_wait_budget_ms.min(est_recompute_ms)
                {
                    return Some(RouteDecision {
                        backend_id: peer.id.clone(),
                        reason: RouteReason::ColdSpill,
                        matched_blocks: 0,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: features.est_prompt_tokens,
                    });
                }
            }

            // Wait on sticky primary to preserve prefix cache.
            return Some(RouteDecision {
                backend_id: primary.id.clone(),
                reason: if is_failover {
                    RouteReason::Failover
                } else {
                    RouteReason::StickyHit
                },
                matched_blocks: hit.matched_blocks,
                est_prompt_tokens: features.est_prompt_tokens,
                est_new_tokens: est_new,
            });
        }
    }

    // WRH fallback
    let chosen = local_pool.iter().copied().max_by(|a, b| {
        wrh_score(signature.anchor_key, &a.id, a.sweet_cap as f64)
            .total_cmp(&wrh_score(signature.anchor_key, &b.id, b.sweet_cap as f64))
    })?;

    Some(RouteDecision {
        backend_id: chosen.id.clone(),
        reason: if is_failover {
            RouteReason::Failover
        } else {
            RouteReason::WrHash
        },
        matched_blocks: 0,
        est_prompt_tokens: features.est_prompt_tokens,
        est_new_tokens: features.est_prompt_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendConfig, BackendKind, ThinkingParamStyle};
    use serde_json::json;

    fn mk_snap(id: &str, pressure: f64, shm: Option<&str>, remote: bool) -> BackendSnapshot {
        let cfg = BackendConfig {
            id: id.into(),
            base_url: format!("http://127.0.0.1:{}", 18080 + id.len()),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec!["deepseek-auto".into()],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: Some(10),
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(true),
            supports_video: Some(true),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: shm.map(str::to_string),
            prefill_tps: Some(16_000.0),
            remote,
            api_key_env: None,
        };
        let mut s = BackendSnapshot::from_config(&cfg);
        s.pressure = pressure;
        s
    }

    #[test]
    fn tenant_isolation_in_prefix_hashes() {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "shared prefix ".repeat(40)}]
        });
        let feat = extract_request_features(&body);
        let sig_a = compute_prefix_blocks("alice", "dsv41", &feat);
        let sig_b = compute_prefix_blocks("bob", "dsv41", &feat);
        // Raw canonical v2 blocks match across tenants/aliases for shared-tree /v1/radix_digest.
        assert_eq!(sig_a.blocks, sig_b.blocks);
        // Post-hoc W4.8 domain-separated tenant blocks and WRH anchor_key remain strictly disjoint.
        assert_ne!(sig_a.tenant_blocks[0], sig_b.tenant_blocks[0]);
        assert_ne!(sig_a.anchor_key, sig_b.anchor_key);
    }

    #[test]
    fn sticky_hit_and_peer_shm_spill_and_cloud_isolation() {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "hello world"}]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("alice", "dsv41", &feat);
        let cfg = PrefixConfig::default();

        let b1 = mk_snap("b1", 0.30, Some("g1"), false);
        let b2 = mk_snap("b2", 0.10, Some("g1"), false);
        let cloud = mk_snap("cloud", 0.0, None, true);
        let hit = AffinityHit {
            backend_id: "b1".into(),
            matched_blocks: 4,
        };

        // Sticky hit under threshold
        let d = select_route(&feat, &sig, Priority::Interactive, &[b1.clone(), b2.clone(), cloud.clone()], Some(&hit), &cfg, false, &HashSet::new(), false).unwrap();
        assert_eq!(d.backend_id, "b1");
        assert_eq!(d.reason, RouteReason::StickyHit);

        // Overloaded primary with same peer_shm_group spills to b2
        let b1_hot = mk_snap("b1", 0.95, Some("g1"), false);
        let d = select_route(&feat, &sig, Priority::Interactive, &[b1_hot, b2, cloud.clone()], Some(&hit), &cfg, false, &HashSet::new(), false).unwrap();
        assert_eq!(d.backend_id, "b2");
        assert_eq!(d.reason, RouteReason::PeerShmSpill);

        // All local excluded: cloud blocked when allow_cloud=false, allowed when true
        let mut ex = HashSet::new();
        ex.insert("b1".to_string());
        ex.insert("b2".to_string());
        assert!(select_route(&feat, &sig, Priority::Interactive, std::slice::from_ref(&cloud), None, &cfg, false, &ex, false).is_none());
        let dc = select_route(&feat, &sig, Priority::Interactive, &[cloud], None, &cfg, true, &ex, false).unwrap();
        assert_eq!(dc.backend_id, "cloud");
        assert_eq!(dc.reason, RouteReason::CloudFallback);
    }

    #[test]
    fn multimodal_salt_changes_prefix_hash() {
        let b1 = json!({"model": "dsv41", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}]});
        let b2 = json!({"model": "dsv41", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}]}]});
        let f1 = extract_request_features(&b1);
        let f2 = extract_request_features(&b2);
        assert!(f1.needs_vision);
        assert_ne!(
            compute_prefix_blocks("t", "dsv41", &f1).anchor_key,
            compute_prefix_blocks("t", "dsv41", &f2).anchor_key
        );
    }

    #[test]
    fn streaming_commit_and_feedback_matches_non_streaming_cold_decay_symmetry() {
        let tbl = PrefixAffinityTable::new(128, Duration::from_secs(60));
        let blocks = vec![101u128, 202u128];
        let now = Instant::now();

        // Request 1 (cold stream): commit creates entry, EOF reports cached_tokens=0 -> streak stays 0
        let existed1 = tbl.record_affinity_commit(&blocks, "b1", now);
        assert_eq!(existed1, vec![false, false]);
        tbl.record_affinity_feedback(&blocks, &existed1, "b1", now, 0.0);
        assert_eq!(tbl.lookup_backend_blocks(&blocks, "b1", now), 2);

        // Request 2 (1st warm miss): streak becomes 1 -> still sticky (< 2)
        let existed2 = tbl.record_affinity_commit(&blocks, "b1", now);
        assert_eq!(existed2, vec![true, true]);
        tbl.record_affinity_feedback(&blocks, &existed2, "b1", now, 0.0);
        assert_eq!(
            tbl.lookup_backend_blocks(&blocks, "b1", now),
            2,
            "cold stream + 1 warm miss must remain sticky (symmetric with non-streaming)"
        );

        // Request 3 (2nd consecutive warm miss): streak becomes 2 -> decayed/evicted!
        let existed3 = tbl.record_affinity_commit(&blocks, "b1", now);
        assert_eq!(existed3, vec![true, true]);
        tbl.record_affinity_feedback(&blocks, &existed3, "b1", now, 0.0);
        assert_eq!(
            tbl.lookup_backend_blocks(&blocks, "b1", now),
            0,
            "2 consecutive warm misses must decay affinity"
        );
    }

    fn make_chain(seed: u128, n: usize) -> Vec<u128> {
        (0..n).map(|i| seed.wrapping_add((i as u128) * 1009 + 1)).collect()
    }

    #[test]
    fn large_jump_40_100_512_hits_shallow_prefix_instead_of_wrh() {
        let now = Instant::now();
        let cfg = PrefixConfig::default();
        let mut b1 = mk_snap("b1", 0.10, None, false);
        let mut b2 = mk_snap("b2", 0.10, None, false);
        b1.max_model_len = 262_144;
        b2.max_model_len = 262_144;
        let eligible: HashSet<&str> = ["b1", "b2"].into_iter().collect();

        // Cases: (cached_prefix_blocks, jump_new_blocks, min_expected_match)
        let cases = [
            (4usize, 40usize, 1usize),
            (12usize, 100usize, 1usize),
            (20usize, 512usize, 1usize),
            (100usize, 512usize, 50usize),
            (32usize, 0usize, 32usize),
            (36usize, 12usize, 36usize),
        ];

        for (prefix_len, jump_blocks, min_match) in cases {
            let tbl = PrefixAffinityTable::new(4096, Duration::from_secs(60));
            let full = make_chain(0x10_0000 + (jump_blocks as u128) * 100_000, prefix_len + jump_blocks);
            tbl.record_affinity(&full[..prefix_len], "b1", now, Some(1.0));

            let got_backend = tbl.lookup_backend_blocks(&full, "b1", now);
            assert!(
                got_backend >= min_match && got_backend <= prefix_len,
                "prefix={prefix_len} jump={jump_blocks}: expected match in [{min_match}, {prefix_len}], got {got_backend}"
            );
            assert_eq!(tbl.lookup_backend_blocks(&full, "b2", now), 0);

            let hit = tbl
                .lookup_longest(&full, now, &eligible)
                .unwrap_or_else(|| panic!("prefix={prefix_len} jump={jump_blocks}: expected hit, got None (would fall into WRH)"));
            assert_eq!(hit.backend_id, "b1");
            assert!(hit.matched_blocks >= min_match && hit.matched_blocks <= prefix_len);

            let feat = RequestFeatures {
                model: "dsv41".into(),
                requested_max_tokens: 128,
                est_prompt_tokens: full.len() * BLOCK_EQUIV_TOKENS,
                ..Default::default()
            };
            let sig = PrefixSignature {
                blocks: full.clone(),
                tenant_blocks: full.clone(),
                block_cum_tokens: (1..=full.len()).map(|i| i * BLOCK_EQUIV_TOKENS).collect(),
                anchor_key: full[0],
            };
            let dec = select_route(
                &feat,
                &sig,
                Priority::Interactive,
                &[b1.clone(), b2.clone()],
                Some(&hit),
                &cfg,
                false,
                &HashSet::new(),
                false,
            )
            .unwrap();
            assert_eq!(dec.backend_id, "b1");
            assert_eq!(dec.reason, RouteReason::StickyHit);
        }
    }

    #[test]
    fn large_jump_degenerate_bounds_and_multi_tenant_isolation() {
        let now = Instant::now();
        let tbl = PrefixAffinityTable::new(4096, Duration::from_secs(60));
        let eligible: HashSet<&str> = ["b1", "b2"].into_iter().collect();

        // Empty & uncached
        assert_eq!(tbl.lookup_backend_blocks(&[], "b1", now), 0);
        assert!(tbl.lookup_longest(&[], now, &eligible).is_none());
        let cold = make_chain(0x99_0000, 60);
        assert_eq!(tbl.lookup_backend_blocks(&cold, "b1", now), 0);

        // Single block, exact 32, and 33 boundary
        for n in [1usize, 32usize, 33usize] {
            let chain = make_chain(0x20_0000 + (n as u128) * 10_000, n);
            tbl.record_affinity(&chain[..1], "b1", now, Some(1.0));
            assert_eq!(tbl.lookup_backend_blocks(&chain, "b1", now), 1);
            let h = tbl.lookup_longest(&chain, now, &eligible).unwrap();
            assert_eq!(h.backend_id, "b1");
            assert_eq!(h.matched_blocks, 1);
        }

        // Expired TTL and low_hit_streak >= 2 remain excluded on stride hits
        let expiring = make_chain(0x30_0000, 80);
        tbl.record_affinity(&expiring[..8], "b1", now, Some(1.0));
        assert_eq!(
            tbl.lookup_backend_blocks(&expiring, "b1", now + Duration::from_secs(61)),
            0
        );
        tbl.record_affinity(&expiring[..8], "b1", now, Some(0.0));
        tbl.record_affinity(&expiring[..8], "b1", now, Some(0.0));
        assert_eq!(tbl.lookup_backend_blocks(&expiring, "b1", now), 0);

        // Multi-tenant isolation on large 50-block shared prompts
        let shared = "context-token-chunk ".repeat(3500);
        let feat = extract_request_features(&json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": shared}]
        }));
        let sig_a = compute_prefix_blocks("tenant-alpha", "dsv41", &feat);
        let sig_b = compute_prefix_blocks("tenant-beta", "dsv41", &feat);
        assert!(sig_a.blocks.len() > 40, "expected >40 blocks, got {}", sig_a.blocks.len());
        assert_eq!(sig_a.blocks.len(), sig_a.block_cum_tokens.len());
        assert!(sig_a.block_cum_tokens.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(*sig_a.block_cum_tokens.last().unwrap(), feat.est_prompt_tokens);

        tbl.record_affinity(&sig_a.tenant_blocks[..4], "b1", now, Some(1.0));
        assert!(tbl.lookup_backend_blocks(&sig_a.tenant_blocks, "b1", now) >= 1);
        assert_eq!(tbl.lookup_backend_blocks(&sig_b.tenant_blocks, "b1", now), 0);
        assert!(tbl.lookup_longest(&sig_b.tenant_blocks, now, &eligible).is_none());
    }

    #[test]
    fn radix_digest_cross_language_fixed_vectors_bit_exact() {
        use crate::discovery::{
            parse_radix_digest_json, parse_radix_digest_outcome, RadixBloomFilter,
            RadixDigestParseOutcome,
        };

        let keys: [u128; 3] = [
            0x0000000000000000_000000000000000a,
            0x0123456789abcdef_fedcba9876543210,
            0xdeadbeefcafebabe_0123456789abcdef,
        ];
        let hex_keys: Vec<String> = keys.iter().map(|k| format!("{k:032x}")).collect();
        assert_eq!(
            hex_keys,
            vec![
                "0000000000000000000000000000000a",
                "0123456789abcdeffedcba9876543210",
                "deadbeefcafebabe0123456789abcdef",
            ]
        );

        let payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "canon_spec_version": 2,
            "block_tokens": 256,
            "epoch": 42,
            "total_cached_blocks": 3,
            "prefix_hashes": hex_keys,
            "bloom_filter": {
                "bits_base64": "AgAAAAAACIgCIAAAAAEAAAAAAAQAAAAAFQBAAAAAAAA=",
                "num_bits": 256,
                "num_hashes": 4,
                "hash_alg": "sha256_double_hash"
            }
        });
        let parsed = parse_radix_digest_json(&payload, 10_000).unwrap();
        assert_eq!(parsed.schema_version, 2);
        assert_eq!(parsed.hash_scheme, HASH_SCHEME_UTF8_CANON_V2);
        assert_eq!(parsed.epoch, 42);
        assert_eq!(parsed.block_tokens, 256);
        assert_eq!(parsed.total_cached_blocks, 3);
        let bf = parsed.bloom.as_ref().unwrap();
        for &k in &keys {
            assert!(parsed.exact_hashes.contains(&k));
            assert!(bf.contains(k));
        }

        // Cross-language parity check: freshly built Bloom filter matches exact oracle bytes & Base64
        let mut built = RadixBloomFilter::new(256, 4).unwrap();
        for &k in &keys {
            built.insert(k);
        }
        assert_eq!(built.bits, bf.bits);

        // Non-byte-aligned 130-bit / 7-hash vector (tests '=' Base64 padding + LSB bit order)
        let pad_payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 43,
            "total_cached_blocks": 3,
            "bloom_filter": {
                "bits_base64": "AMAxAghAgAACAQAslEAAGAI=",
                "num_bits": 130,
                "num_hashes": 7,
                "hash_alg": "sha256_double_hash"
            }
        });
        let pad_parsed = parse_radix_digest_json(&pad_payload, 10_000).unwrap();
        let mut built130 = RadixBloomFilter::new(130, 7).unwrap();
        for &k in &keys {
            built130.insert(k);
        }
        assert_eq!(built130.bits, pad_parsed.bloom.as_ref().unwrap().bits);

        // Zero-key 64-bit / 3-hash vector
        let zero_payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 1,
            "bloom_filter": {
                "bits_base64": "AAAgAIAAAEA=",
                "num_bits": 64,
                "num_hashes": 3,
                "hash_alg": "sha256_double_hash"
            }
        });
        let zero_parsed = parse_radix_digest_json(&zero_payload, 10_000).unwrap();
        let mut built0 = RadixBloomFilter::new(64, 3).unwrap();
        built0.insert(0u128);
        assert_eq!(built0.bits, zero_parsed.bloom.as_ref().unwrap().bits);

        // Tenant-separated vectors (must match Python SHA-256 oracle and remain disjoint)
        let alpha_payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 9,
            "total_cached_blocks": 3,
            "prefix_hashes": [
                "c1ee9751f12cf27784643e5fd8b520b9",
                "cb02b61070798af1e770a3eda273f929",
                "bd00ebfb09c3f391c7ad36a525c98f74"
            ],
            "bloom_filter": {
                "bits_base64": "AAAAgCQBAAAEAAABAAAAAAAAAIAAAAAgAAAAACAACBA=",
                "num_bits": 256,
                "num_hashes": 4,
                "hash_alg": "sha256_double_hash"
            }
        });
        let beta_payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 9,
            "total_cached_blocks": 3,
            "prefix_hashes": [
                "88220f46a479520c19dce32d55c4f0d5",
                "6ad75efcf52f20d1343443d96f661222",
                "48bda91c800361f8034350b4a9b6df55"
            ],
            "bloom_filter": {
                "bits_base64": "AAAAgAAEAAAQIACAAAIAAACAAAAAAAAAIABAAAABEAQ=",
                "num_bits": 256,
                "num_hashes": 4,
                "hash_alg": "sha256_double_hash"
            }
        });
        let alpha = parse_radix_digest_json(&alpha_payload, 10_000).unwrap();
        let beta = parse_radix_digest_json(&beta_payload, 10_000).unwrap();
        assert!(alpha.exact_hashes.is_disjoint(&beta.exact_hashes));
        let mut built_alpha = RadixBloomFilter::new(256, 4).unwrap();
        for &k in &alpha.exact_hashes {
            built_alpha.insert(k);
        }
        assert_eq!(built_alpha.bits, alpha.bloom.as_ref().unwrap().bits);
        let mut built_beta = RadixBloomFilter::new(256, 4).unwrap();
        for &k in &beta.exact_hashes {
            built_beta.insert(k);
        }
        assert_eq!(built_beta.bits, beta.bloom.as_ref().unwrap().bits);

        // Empty v2 cache succeeds; legacy v1 fails closed as KeyspaceMismatch; missing/v3 fails Invalid.
        let empty = parse_radix_digest_json(
            &json!({
                "schema_version": 2,
                "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
                "block_tokens": 256,
                "epoch": 0,
                "total_cached_blocks": 0,
                "prefix_hashes": []
            }),
            10_000,
        )
        .unwrap();
        assert_eq!(empty.total_cached_blocks, 0);
        assert!(empty.exact_hashes.is_empty());

        let legacy_v1 = json!({"schema_version": 1, "block_tokens": 256, "epoch": 0});
        assert!(parse_radix_digest_json(&legacy_v1, 10_000).is_none());
        assert!(matches!(
            parse_radix_digest_outcome(&legacy_v1, None, 10_000),
            RadixDigestParseOutcome::KeyspaceMismatch {
                schema_version: 1,
                expected_scheme: HASH_SCHEME_UTF8_CANON_V2,
                ref actual_scheme,
            } if actual_scheme == HASH_SCHEME_TOKEN_SPLITMIX64_V1
        ));
        assert!(matches!(
            parse_radix_digest_outcome(&json!({"block_tokens": 256, "epoch": 0}), None, 10_000),
            RadixDigestParseOutcome::Invalid
        ));
        assert!(matches!(
            parse_radix_digest_outcome(
                &json!({"schema_version": 2, "block_tokens": 256, "epoch": 0}),
                None,
                10_000
            ),
            RadixDigestParseOutcome::Invalid
        ));
        assert!(matches!(
            parse_radix_digest_outcome(
                &json!({"schema_version": 3, "hash_scheme": HASH_SCHEME_UTF8_CANON_V2, "block_tokens": 256, "epoch": 0}),
                None,
                10_000
            ),
            RadixDigestParseOutcome::Invalid
        ));
    }

    #[test]
    fn canon_v2_non_synthetic_multi_turn_vectors_match_python_oracle() {
        use crate::discovery::{
            decode_base64_standard, parse_radix_digest_outcome, RadixBloomFilter,
            RadixDigestParseOutcome,
        };
        use crate::protocol::anthropic::translate_anthropic_request;
        use std::path::Path;

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("gateway crate parent repo root")
            .join("tests/fixtures/radix_canon_v2_vectors.json");
        let raw = std::fs::read_to_string(&path).expect("read radix_canon_v2_vectors.json");
        let fx: Value = serde_json::from_str(&raw).expect("parse fixture JSON");

        assert_eq!(fx["hash_scheme"], json!(HASH_SCHEME_UTF8_CANON_V2));
        assert_eq!(fx["canon_spec_version"], json!(CANON_SPEC_VERSION_V2));
        assert_eq!(fx["canon_block_units"], json!(CANON_BLOCK_UNITS_V2));

        let to_hex = |v: &[u128]| -> Vec<String> { v.iter().map(|k| format!("{k:032x}")).collect() };
        let to_str_vec = |arr: &Value| -> Vec<String> {
            arr.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().to_string())
                .collect()
        };

        let cases = &fx["cases"];
        // 1. OpenAI Turn 1 + tenant domain separation + Bloom filter parity
        let t1_feat = extract_request_features(&cases["openai_turn1"]["request"]);
        let t1_alpha = compute_prefix_blocks("tenant-alpha", "deepseek-auto", &t1_feat);
        let t1_beta = compute_prefix_blocks("tenant-beta", "mistral5", &t1_feat);
        assert_eq!(to_hex(&t1_alpha.blocks), to_str_vec(&cases["openai_turn1"]["expected_blocks"]));
        assert_eq!(t1_alpha.blocks, t1_beta.blocks);
        assert_eq!(
            to_hex(&t1_alpha.tenant_blocks),
            to_str_vec(&cases["openai_turn1"]["expected_tenant_alpha"])
        );
        assert_eq!(
            to_hex(&t1_beta.tenant_blocks),
            to_str_vec(&cases["openai_turn1"]["expected_tenant_beta"])
        );

        let mut bf = RadixBloomFilter::new(512, 4).unwrap();
        for &k in &t1_alpha.blocks {
            bf.insert(k);
        }
        let oracle_bits =
            decode_base64_standard(cases["openai_turn1"]["expected_bloom_512_h4"].as_str().unwrap())
                .unwrap();
        assert_eq!(bf.bits, oracle_bits);

        // 2. OpenAI Turn 2 (reordered tools + tool_choice=required + parallel_tool_calls=false + tool history)
        let t2_case = &cases["openai_turn2_reordered_tools_required"];
        let t2_feat = extract_request_features(&t2_case["request"]);
        let t2_sig = compute_prefix_blocks("tenant-alpha", "deepseek-v4.1-flash-g2m-8c", &t2_feat);
        assert_eq!(to_hex(&t2_sig.blocks), to_str_vec(&t2_case["expected_blocks"]));
        let shared_len = t2_case["shared_prefix_len"].as_u64().unwrap() as usize;
        assert_eq!(&t2_sig.blocks[..shared_len], t1_alpha.blocks.as_slice());

        // 3. tool_choice="none" strips tools -> diverges at seed block 0
        let tnone_case = &cases["openai_turn1_tool_choice_none"];
        let tnone_feat = extract_request_features(&tnone_case["request"]);
        let tnone_sig = compute_prefix_blocks("tenant-alpha", "deepseek-auto", &tnone_feat);
        assert_eq!(to_hex(&tnone_sig.blocks), to_str_vec(&tnone_case["expected_blocks"]));
        assert_ne!(tnone_sig.blocks[0], t1_alpha.blocks[0]);

        // 4. Anthropic /v1/messages Turn 1 matches OpenAI Turn 1 bit-for-bit after translation
        let anth_oa =
            translate_anthropic_request(&cases["anthropic_turn1_equivalent"]["request"]).unwrap();
        let anth_feat = extract_request_features(&anth_oa);
        let anth_sig = compute_prefix_blocks("tenant-alpha", "deepseek-auto", &anth_feat);
        assert_eq!(
            to_hex(&anth_sig.blocks),
            to_str_vec(&cases["anthropic_turn1_equivalent"]["expected_blocks"])
        );
        assert_eq!(anth_sig.blocks, t1_alpha.blocks);

        // 5. Multimodal: base64 whitespace invariance, alias invariance, Anthropic parity, alt divergence
        let mm_c = compute_prefix_blocks(
            "t",
            "deepseek-auto",
            &extract_request_features(&cases["multimodal_openai_compact"]["request"]),
        );
        let mm_w = compute_prefix_blocks(
            "t",
            "mistral5",
            &extract_request_features(&cases["multimodal_openai_wrapped_alias"]["request"]),
        );
        let mm_alt = compute_prefix_blocks(
            "t",
            "deepseek-auto",
            &extract_request_features(&cases["multimodal_openai_different_image"]["request"]),
        );
        let mm_anth_oa =
            translate_anthropic_request(&cases["multimodal_anthropic_equivalent"]["request"])
                .unwrap();
        let mm_anth =
            compute_prefix_blocks("t", "deepseek-auto", &extract_request_features(&mm_anth_oa));
        assert_eq!(
            to_hex(&mm_c.blocks),
            to_str_vec(&cases["multimodal_openai_compact"]["expected_blocks"])
        );
        assert_eq!(mm_c.blocks, mm_w.blocks);
        assert_eq!(mm_c.blocks, mm_anth.blocks);
        assert_ne!(mm_c.blocks, mm_alt.blocks);

        // 6. Long 91K-equiv prompt parity (head, mid[180], tail)
        let long = &cases["long_91k_equiv"];
        let sys_91k = long["system_unit"]
            .as_str()
            .unwrap()
            .repeat(long["system_repeat"].as_u64().unwrap() as usize);
        let long_req = json!({
            "model": "deepseek-auto",
            "messages": [
                {"role": "system", "content": sys_91k},
                {"role": "user", "content": long["user_turn1"].as_str().unwrap()}
            ]
        });
        let long_sig = compute_prefix_blocks("t", "deepseek-auto", &extract_request_features(&long_req));
        assert_eq!(
            long_sig.blocks.len(),
            long["expected_block_count"].as_u64().unwrap() as usize
        );
        assert_eq!(
            format!("{:032x}", long_sig.blocks[0]),
            long["expected_head_block"].as_str().unwrap()
        );
        let mid_idx = long["expected_mid_block_index"].as_u64().unwrap() as usize;
        assert_eq!(
            format!("{:032x}", long_sig.blocks[mid_idx]),
            long["expected_mid_block"].as_str().unwrap()
        );
        assert_eq!(
            format!("{:032x}", *long_sig.blocks.last().unwrap()),
            long["expected_tail_block"].as_str().unwrap()
        );

        // 6b. P1-12 scientific floats / -0.0 & ASCII ws / non-bool parallel_tool_calls parity
        for cname in [
            "p1_12_scientific_floats_and_neg_zero",
            "p1_12_ws_vtab_nbsp_and_nonbool_ptc",
        ] {
            let c = &cases[cname];
            let sig = compute_prefix_blocks(
                "t",
                "deepseek-auto",
                &extract_request_features(&c["request"]),
            );
            let got: Vec<String> = sig.blocks.iter().map(|k| format!("{k:032x}")).collect();
            let exp: Vec<String> = c["expected_blocks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            assert_eq!(got, exp, "fixture case {cname} mismatch");
        }

        // 6c. P1-13 large CJK (> 4,500 canon blocks) parity
        let cjk = &cases["p1_13_cjk_over_4096_blocks"];
        let cjk_sys = cjk["system_unit"]
            .as_str()
            .unwrap()
            .repeat(cjk["system_repeat"].as_u64().unwrap() as usize);
        let cjk_req = json!({
            "model": "deepseek-auto",
            "messages": [
                {"role": "system", "content": cjk_sys},
                {"role": "user", "content": cjk["user_turn1"].as_str().unwrap()}
            ]
        });
        let cjk_sig = compute_prefix_blocks("t", "deepseek-auto", &extract_request_features(&cjk_req));
        assert_eq!(
            cjk_sig.blocks.len(),
            cjk["expected_block_count"].as_u64().unwrap() as usize
        );
        assert_eq!(
            format!("{:032x}", cjk_sig.blocks[0]),
            cjk["expected_head_block"].as_str().unwrap()
        );
        assert_eq!(
            format!("{:032x}", cjk_sig.blocks[4095]),
            cjk["expected_block_4095"].as_str().unwrap()
        );
        assert_eq!(
            format!("{:032x}", cjk_sig.blocks[4096]),
            cjk["expected_block_4096"].as_str().unwrap()
        );
        assert_eq!(
            format!("{:032x}", *cjk_sig.blocks.last().unwrap()),
            cjk["expected_tail_block"].as_str().unwrap()
        );

        // 7. Red-first: legacy v1 payloads MUST fail closed as KeyspaceMismatch
        let legacy = &fx["legacy_v1_mismatch_payloads"];
        assert!(matches!(
            parse_radix_digest_outcome(&legacy["implicit_v1_no_scheme"], None, 10_000),
            RadixDigestParseOutcome::KeyspaceMismatch {
                schema_version: 1,
                expected_scheme: HASH_SCHEME_UTF8_CANON_V2,
                ref actual_scheme,
            } if actual_scheme == HASH_SCHEME_TOKEN_SPLITMIX64_V1
        ));
        assert!(matches!(
            parse_radix_digest_outcome(
                &legacy["explicit_v1_token_splitmix64"],
                Some(HASH_SCHEME_TOKEN_SPLITMIX64_V1),
                10_000
            ),
            RadixDigestParseOutcome::KeyspaceMismatch {
                schema_version: 2,
                expected_scheme: HASH_SCHEME_UTF8_CANON_V2,
                ref actual_scheme,
            } if actual_scheme == HASH_SCHEME_TOKEN_SPLITMIX64_V1
        ));
    }

    #[test]
    fn build_probe_indices_invariants() {
        let mut out = [0usize; MAX_PROBE_STEPS];
        assert_eq!(build_probe_indices(0, &mut out), 0);
        for len in [1usize, 2, 24, 31, 32, 33, 44, 128, 560, 2048] {
            let n = build_probe_indices(len, &mut out);
            assert!((1..=MAX_PROBE_STEPS).contains(&n));
            assert_eq!(n, len.min(MAX_PROBE_STEPS));
            let s = &out[..n];
            assert_eq!(s[0], len - 1);
            assert_eq!(s[n - 1], 0);
            assert!(s.windows(2).all(|w| w[0] > w[1]), "len={len}: not strictly descending: {s:?}");
            if len > MAX_PROBE_STEPS {
                for (k, &v) in s.iter().take(TAIL_PROBE_BLOCKS).enumerate() {
                    assert_eq!(v, len - 1 - k);
                }
            }
        }
    }

    #[test]
    fn p1_12_jcs_float_and_ascii_trim_canonicalization() {
        // P1-12 prove-red/prove-green: deterministic RFC-8785 (JCS) float formatting + ASCII-only trim.
        assert_eq!(canonicalize_json(&json!(1e-6)), "0.000001");
        assert_eq!(canonicalize_json(&json!(1e-5)), "0.00001");
        assert_eq!(canonicalize_json(&json!(1e-7)), "1e-7");
        assert_eq!(canonicalize_json(&json!(1e20)), "100000000000000000000");
        assert_eq!(canonicalize_json(&json!(1e21)), "1e+21");
        assert_eq!(canonicalize_json(&json!(-0.0)), "0");
        assert_eq!(canonicalize_json(&json!(0.0)), "0");
        assert_eq!(canonicalize_json(&json!(1.0)), "1");
        assert_eq!(canonicalize_json(&json!(-1.0)), "-1");
        assert_eq!(canonicalize_json(&json!(1.5e-6)), "0.0000015");
        assert_eq!(canonicalize_json(&json!(5e-324)), "5e-324");
        assert_eq!(canonicalize_json(&json!(1.25e25)), "1.25e+25");
        assert_eq!(
            canonicalize_json(&json!(5.663581924267653e-08)),
            "5.663581924267653e-8"
        );
        assert_eq!(
            canonicalize_json(&json!(-2.2051910833019602e-05)),
            "-0.000022051910833019602"
        );
        assert_eq!(
            canonicalize_json(&json!(8.491843887126773e-301)),
            "8.491843887126773e-301"
        );
        // Regression guard for `serde_json` `float_roundtrip` feature: parsing from wire JSON text
        // MUST preserve exact IEEE-754 bit patterns for |exp| > 22 (zero 1-ULP fast-path drift).
        let parsed_wire: Value = serde_json::from_str(
            r#"{"a":1.25e+25,"b":5.663581924267653e-08,"c":8.491843887126773e-301}"#,
        )
        .unwrap();
        assert_eq!(
            canonicalize_json(&parsed_wire),
            r#"{"a":1.25e+25,"b":5.663581924267653e-8,"c":8.491843887126773e-301}"#
        );

        // ASCII-only URI trim: NBSP (\u{00A0}) and vertical tab (\x0b) MUST NOT be stripped.
        let s_plain = compute_media_salt(false, "https://example.com/a.png");
        let s_ascii_ws = compute_media_salt(false, " \t\r\n\x0chttps://example.com/a.png \n");
        let s_vtab = compute_media_salt(false, "\x0bhttps://example.com/a.png");
        let s_nbsp = compute_media_salt(false, "\u{00A0}https://example.com/a.png");
        assert_eq!(s_plain, s_ascii_ws);
        assert_ne!(s_plain, s_vtab, "vertical tab must not be trimmed as ASCII ws");
        assert_ne!(s_plain, s_nbsp, "Unicode NBSP must not be trimmed by URI ASCII trim");

        // Non-object entries in `messages` MUST be skipped to match C++ `extract_segments_v2`
        // and Python oracle bit-for-bit.
        let req_clean = json!({
            "model": "deepseek-auto",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let req_with_non_obj = json!({
            "model": "deepseek-auto",
            "messages": [123, null, "str", {"role": "user", "content": "hello"}]
        });
        let sig_clean = compute_prefix_blocks("t", "m", &extract_request_features(&req_clean));
        let sig_mixed =
            compute_prefix_blocks("t", "m", &extract_request_features(&req_with_non_obj));
        assert_eq!(sig_clean.blocks, sig_mixed.blocks);
    }
}
