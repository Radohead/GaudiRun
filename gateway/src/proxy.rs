use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::{Body, HttpBody};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::Stream;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::Request;
use serde_json::{json, Value};

use crate::auth::{
    authenticate_request_with_api_key, generate_request_id, precheck_credentials,
    sanitize_request_id, AuthContext,
};
use crate::config::{Priority, ThinkingParamStyle};
use crate::discovery::{now_epoch_ms, CircuitState};
use crate::metrics::{
    ClientDisconnectLabels, InflightLabels, OverflowLabels, PrefixLookupModeLabels,
    PrematureEofLabels, PriorityLabels, ProtocolErrorLabels, ProtocolReqLabels, ReasonLabels,
    ReqLabels, RetryLabels, ShedLabels, StreamTimeoutLabels, TtftLabels,
};
use crate::prefix_index::{
    compute_prefix_blocks, extract_request_features, RouteReason,
};
use crate::protocol::anthropic::{
    translate_anthropic_request, translate_openai_to_anthropic_response, AnthropicSseTranslator,
};
use crate::protocol::responses::{
    translate_openai_to_responses_response, translate_responses_request, ResponsesSseTranslator,
};
use crate::protocol::{
    format_protocol_error_response, FrontendProtocol, Utf8SseLineBuffer,
};
use crate::routing_policy::{decide_route, BackendRouteView};
use crate::scheduler::{classify_priority, DispatchPermit, GlobalInflightGuard};
use crate::AppState;

pub const PREMATURE_EOF_SSE_FRAME: &str =
    "data: {\"error\":{\"message\":\"upstream stream terminated prematurely\",\"type\":\"upstream_stream_truncated\",\"code\":\"premature_eof\"}}\n\n";

pub const STREAM_IDLE_TIMEOUT_SSE_FRAME: &str =
    "data: {\"error\":{\"message\":\"upstream stream stalled without token progress\",\"type\":\"upstream_timeout\",\"code\":\"stream_idle_timeout\"}}\n\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseEventKind {
    Keepalive,
    NonSubstantive,
    SubstantiveDelta,
    ErrorFrame,
    Done,
}

impl SseEventKind {
    pub fn is_progress(self) -> bool {
        matches!(
            self,
            Self::SubstantiveDelta | Self::Done | Self::ErrorFrame
        )
    }
}

/// Pure classifier implementing Commit-on-First-Substantive-Delta semantics.
pub fn classify_sse_line(raw_line: &str) -> SseEventKind {
    let line = raw_line.trim_end_matches('\r');
    if line.is_empty() || line.starts_with(':') {
        return SseEventKind::Keepalive;
    }
    let Some(data) = line.strip_prefix("data:") else {
        return SseEventKind::Keepalive;
    };
    let payload = data.trim();
    if payload == "[DONE]" {
        return SseEventKind::Done;
    }
    let Ok(val) = serde_json::from_str::<Value>(payload) else {
        return SseEventKind::NonSubstantive;
    };
    if val.get("error").is_some_and(Value::is_object) && val.get("choices").is_none() {
        return SseEventKind::ErrorFrame;
    }
    if let Some(choices) = val.get("choices").and_then(Value::as_array) {
        for ch in choices {
            if let Some(fr) = ch.get("finish_reason") {
                if !fr.is_null() {
                    return SseEventKind::SubstantiveDelta;
                }
            }
            if let Some(delta) = ch.get("delta") {
                if has_non_empty_str(delta.get("content"))
                    || has_non_empty_str(delta.get("reasoning_content"))
                    || has_non_empty_str(delta.get("reasoning"))
                {
                    return SseEventKind::SubstantiveDelta;
                }
                if delta
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
                {
                    return SseEventKind::SubstantiveDelta;
                }
            }
            if has_non_empty_str(ch.get("text")) {
                return SseEventKind::SubstantiveDelta;
            }
        }
    }
    SseEventKind::NonSubstantive
}

fn has_non_empty_str(val: Option<&Value>) -> bool {
    val.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

/// Byte-safe SSE line scanner (never corrupts multi-byte UTF-8 split across chunks).
#[derive(Debug, Default)]
pub struct SseLineScanner {
    line_buf: Utf8SseLineBuffer,
    pub saw_substantive: bool,
    pub saw_terminal: bool,
    pub saw_error: bool,
    pub error_message: Option<String>,
    pub cached_ratio: Option<f64>,
}

impl SseLineScanner {
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Vec<SseEventKind> {
        let mut events = Vec::new();
        for line in self.line_buf.push_bytes(chunk) {
            if let Some(ev) = self.handle_line(&line) {
                events.push(ev);
            }
        }
        events
    }

    pub fn flush_remaining(&mut self) -> Vec<SseEventKind> {
        let Some(line) = self.line_buf.flush() else {
            return Vec::new();
        };
        self.handle_line(&line).into_iter().collect()
    }

    fn handle_line(&mut self, line: &str) -> Option<SseEventKind> {
        let kind = classify_sse_line(line);
        match kind {
            SseEventKind::SubstantiveDelta => self.saw_substantive = true,
            SseEventKind::Done => self.saw_terminal = true,
            SseEventKind::ErrorFrame => {
                self.saw_error = true;
                self.saw_terminal = true;
            }
            _ => {}
        }
        if let Some(data) = line.strip_prefix("data:") {
            if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                if let Some(ratio) = extract_cached_ratio_from_value(&v) {
                    self.cached_ratio = Some(ratio);
                }
                if kind == SseEventKind::ErrorFrame {
                    self.error_message = v
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
                if v.get("choices")
                    .and_then(Value::as_array)
                    .is_some_and(|cs| {
                        cs.iter()
                            .any(|c| c.get("finish_reason").is_some_and(|f| !f.is_null()))
                    })
                {
                    self.saw_terminal = true;
                }
            }
        }
        if kind == SseEventKind::Keepalive {
            None
        } else {
            Some(kind)
        }
    }
}

/// Global bounded pool for pre-commit retry body buffers (prevents OOM on large base64 requests).
pub struct RetryBufferPool {
    max_per_req: usize,
    max_global: usize,
    used: Arc<AtomicUsize>,
}

pub struct RetryBufLease {
    size: usize,
    used: Arc<AtomicUsize>,
}

impl Drop for RetryBufLease {
    fn drop(&mut self) {
        self.used.fetch_sub(self.size, Ordering::AcqRel);
    }
}

impl RetryBufferPool {
    pub fn new(max_per_req: usize, max_global: usize) -> Self {
        Self {
            max_per_req,
            max_global,
            used: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn try_acquire(&self, bytes_len: usize) -> Option<RetryBufLease> {
        if bytes_len > self.max_per_req {
            return None;
        }
        let mut cur = self.used.load(Ordering::Acquire);
        loop {
            if cur.saturating_add(bytes_len) > self.max_global {
                return None;
            }
            match self.used.compare_exchange_weak(
                cur,
                cur + bytes_len,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(RetryBufLease {
                        size: bytes_len,
                        used: Arc::clone(&self.used),
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }
}

/// Rewrites `enable_thinking` dialect according to target backend engine.
pub fn adapt_dialect(body: &mut Value, style: ThinkingParamStyle) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let thinking_val = obj
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .or_else(|| {
            obj.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(Value::as_bool)
        });

    match style {
        ThinkingParamStyle::G2m => {
            if let Some(flag) = thinking_val {
                obj.insert("enable_thinking".to_string(), Value::Bool(flag));
                if let Some(kwargs) = obj
                    .get_mut("chat_template_kwargs")
                    .and_then(Value::as_object_mut)
                {
                    kwargs.remove("enable_thinking");
                    if kwargs.is_empty() {
                        obj.remove("chat_template_kwargs");
                    }
                }
            }
        }
        ThinkingParamStyle::ChatTemplateKwargs => {
            if let Some(flag) = thinking_val {
                obj.remove("enable_thinking");
                let kwargs = obj
                    .entry("chat_template_kwargs".to_string())
                    .or_insert_with(|| json!({}));
                if let Some(kw_obj) = kwargs.as_object_mut() {
                    kw_obj.insert("enable_thinking".to_string(), Value::Bool(flag));
                }
            }
        }
        ThinkingParamStyle::None => {
            obj.remove("enable_thinking");
            if let Some(kwargs) = obj
                .get_mut("chat_template_kwargs")
                .and_then(Value::as_object_mut)
            {
                kwargs.remove("enable_thinking");
                if kwargs.is_empty() {
                    obj.remove("chat_template_kwargs");
                }
            }
        }
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn parse_optional_u64_header(headers: &HeaderMap, name: &str) -> Option<u64> {
    header_str(headers, name).and_then(|s| s.trim().parse::<u64>().ok())
}

#[allow(clippy::too_many_arguments)]
fn record_request_outcome(
    state: &AppState,
    protocol: FrontendProtocol,
    stream_label: &str,
    model: &str,
    backend: &str,
    tenant: &str,
    priority: &str,
    status: u16,
) {
    let status_s = status.to_string();
    state
        .metrics
        .requests_total
        .get_or_create(&ReqLabels {
            model: model.to_string(),
            backend: backend.to_string(),
            tenant: tenant.to_string(),
            priority: priority.to_string(),
            status: status_s.clone(),
        })
        .inc();
    state
        .metrics
        .protocol_requests_total
        .get_or_create(&ProtocolReqLabels {
            protocol: protocol.as_str().to_string(),
            stream: stream_label.to_string(),
            status: status_s,
        })
        .inc();
}

pub async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    handle_generation(state, headers, body, FrontendProtocol::OpenAiChat).await
}

pub async fn completions_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    handle_generation(state, headers, body, FrontendProtocol::OpenAiCompletions).await
}

pub async fn anthropic_messages_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    handle_generation(state, headers, body, FrontendProtocol::AnthropicMessages).await
}

pub async fn openai_responses_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    handle_generation(state, headers, body, FrontendProtocol::OpenAiResponses).await
}

async fn handle_generation(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Body,
    protocol: FrontendProtocol,
) -> Response {
    let req_start = Instant::now();
    let req_id = header_str(&headers, "x-request-id")
        .and_then(sanitize_request_id)
        .unwrap_or_else(|| {
            let seq = state.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
            generate_request_id(seq)
        });

    if state.is_draining() {
        record_request_outcome(
            &state,
            protocol,
            "unknown",
            "",
            "none",
            "_other",
            "pre_admission",
            503,
        );
        return format_protocol_error_response(
            protocol,
            StatusCode::SERVICE_UNAVAILABLE,
            &req_id,
            "server_shutting_down",
            "gateway_draining",
            "Gateway is shutting down",
            &[("retry-after", "2".to_string())],
        );
    }

    // Fast sub-millisecond global concurrency pre-admission backpressure gate.
    let global_guard = match state.scheduler.try_acquire_global_inflight() {
        Ok(g) => g,
        Err(shed) => {
            state
                .metrics
                .shed_429_total
                .get_or_create(&ShedLabels {
                    priority: "pre_admission".to_string(),
                    reason: shed.reason.to_string(),
                })
                .inc();
            record_request_outcome(
                &state,
                protocol,
                "unknown",
                "",
                "none",
                "_other",
                "pre_admission",
                429,
            );
            return format_protocol_error_response(
                protocol,
                StatusCode::TOO_MANY_REQUESTS,
                &req_id,
                "rate_limit_error",
                shed.reason,
                &shed.message,
                &[
                    ("retry-after", shed.retry_after_secs.to_string()),
                    ("x-g2m-queue-depth", shed.queue_depth.to_string()),
                    ("x-g2m-retry-reason", shed.reason.to_string()),
                ],
            );
        }
    };

    // Auth credential pre-check BEFORE reading/parsing body so unauthenticated callers
    // receive 401/403 instead of probing schema validation (400) or burning body RAM.
    if let Err(err) = precheck_credentials(
        &state.tenants,
        &state.config.auth,
        header_str(&headers, "authorization"),
        header_str(&headers, "x-api-key"),
        header_str(&headers, "x-g2m-tenant"),
    ) {
        let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::FORBIDDEN);
        record_request_outcome(
            &state,
            protocol,
            "unknown",
            "",
            "none",
            "_other",
            "pre_auth",
            status.as_u16(),
        );
        return format_protocol_error_response(
            protocol,
            status,
            &req_id,
            err.error_type,
            err.code,
            &err.message,
            &[],
        );
    }

    // Bounded read honoring configurable server.max_body_bytes (default 32 MiB, never
    // truncated at Axum's 2 MiB default) while capping RAM usage against oversized payloads.
    let raw_body = match axum::body::to_bytes(body, state.config.server.max_body_bytes).await {
        Ok(b) => b,
        Err(_) => {
            record_request_outcome(
                &state,
                protocol,
                "unknown",
                "",
                "none",
                "_other",
                "pre_parse",
                413,
            );
            return format_protocol_error_response(
                protocol,
                StatusCode::PAYLOAD_TOO_LARGE,
                &req_id,
                "invalid_request_error",
                "payload_too_large",
                "Request body exceeds gateway max_body_bytes",
                &[],
            );
        }
    };

    let raw_json: Value = match serde_json::from_slice::<Value>(&raw_body) {
        Ok(v) if v.is_object() => v,
        _ => {
            state
                .metrics
                .protocol_translation_errors_total
                .get_or_create(&ProtocolErrorLabels {
                    protocol: protocol.as_str().to_string(),
                    stage: "request_parse".to_string(),
                })
                .inc();
            record_request_outcome(
                &state,
                protocol,
                "unknown",
                "",
                "none",
                "_other",
                "pre_parse",
                400,
            );
            return format_protocol_error_response(
                protocol,
                StatusCode::BAD_REQUEST,
                &req_id,
                "invalid_request_error",
                "invalid_json",
                "Request body must be a valid JSON object",
                &[],
            );
        }
    };

    let body_json: Value = match protocol {
        FrontendProtocol::OpenAiChat | FrontendProtocol::OpenAiCompletions => raw_json,
        FrontendProtocol::AnthropicMessages => match translate_anthropic_request(&raw_json) {
            Ok(v) => v,
            Err(err) => {
                state
                    .metrics
                    .protocol_translation_errors_total
                    .get_or_create(&ProtocolErrorLabels {
                        protocol: protocol.as_str().to_string(),
                        stage: "request_parse".to_string(),
                    })
                    .inc();
                record_request_outcome(
                    &state,
                    protocol,
                    "unknown",
                    "",
                    "none",
                    "_other",
                    "pre_parse",
                    err.status.as_u16(),
                );
                return format_protocol_error_response(
                    protocol,
                    err.status,
                    &req_id,
                    err.error_type,
                    err.code,
                    &err.message,
                    &[],
                );
            }
        },
        FrontendProtocol::OpenAiResponses => match translate_responses_request(&raw_json) {
            Ok(v) => v,
            Err(err) => {
                state
                    .metrics
                    .protocol_translation_errors_total
                    .get_or_create(&ProtocolErrorLabels {
                        protocol: protocol.as_str().to_string(),
                        stage: "request_parse".to_string(),
                    })
                    .inc();
                record_request_outcome(
                    &state,
                    protocol,
                    "unknown",
                    "",
                    "none",
                    "_other",
                    "pre_parse",
                    err.status.as_u16(),
                );
                return format_protocol_error_response(
                    protocol,
                    err.status,
                    &req_id,
                    err.error_type,
                    err.code,
                    &err.message,
                    &[],
                );
            }
        },
    };

    let model = body_json
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let stream_req = body_json
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let stream_label = if stream_req { "true" } else { "false" };
    let body_user = body_json.get("user").and_then(Value::as_str);
    let requested_prio = header_str(&headers, "x-g2m-priority")
        .and_then(Priority::parse_header)
        .unwrap_or(Priority::Interactive);

    let auth_ctx: AuthContext = match authenticate_request_with_api_key(
        &state.tenants,
        &state.config.auth,
        header_str(&headers, "authorization"),
        header_str(&headers, "x-api-key"),
        header_str(&headers, "x-g2m-tenant"),
        body_user,
        &model,
        requested_prio,
        state.config.scheduler.max_tenant_queue,
    ) {
        Ok(ctx) => ctx,
        Err(err) => {
            let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::FORBIDDEN);
            record_request_outcome(
                &state,
                protocol,
                if stream_req { "true" } else { "false" },
                &model,
                "none",
                "_other",
                requested_prio.as_str(),
                status.as_u16(),
            );
            return format_protocol_error_response(
                protocol,
                status,
                &req_id,
                err.error_type,
                err.code,
                &err.message,
                &[],
            );
        }
    };

    // Progress-Aware timeouts (client may shorten via header, never exceed gateway cap).
    let ttft_timeout = Duration::from_millis(
        parse_optional_u64_header(&headers, "x-g2m-ttft-timeout-ms")
            .map(|v| v.clamp(10, state.config.timeouts.ttft_timeout_ms))
            .unwrap_or(state.config.timeouts.ttft_timeout_ms),
    );
    let stream_idle_timeout = Duration::from_millis(
        parse_optional_u64_header(&headers, "x-g2m-idle-timeout-ms")
            .map(|v| v.clamp(10, state.config.timeouts.stream_idle_timeout_ms))
            .unwrap_or(state.config.timeouts.stream_idle_timeout_ms),
    );
    let non_stream_timeout = Duration::from_millis(state.config.timeouts.non_stream_timeout_ms);

    let features = extract_request_features(&body_json);
    let signature = compute_prefix_blocks(&auth_ctx.prefix_namespace, &model, &features);
    let session_key = header_str(&headers, "x-g2m-session")
        .and_then(sanitize_request_id)
        .unwrap_or_else(|| format!("{}:{}", auth_ctx.tenant_id, signature.anchor_key));

    let retry_lease = state.retry_pool.try_acquire(raw_body.len());
    let can_retry = retry_lease.is_some();
    let deadline = Instant::now() + Duration::from_millis(state.config.retry.restart_buffer_max_ms);
    let max_wait_override = parse_optional_u64_header(&headers, "x-g2m-max-queue-ms");

    let mut excluded: HashSet<String> = HashSet::new();
    let mut attempt: usize = 0;
    let mut last_backend_id: Option<String> = None;
    let metric_tenant = state.tenants.metric_tenant_label(&auth_ctx.tenant_id);
    let upstream_path = protocol.upstream_path();
    let mut global_guard_opt = Some(global_guard);

    loop {
        let now_ms = now_epoch_ms();
        let now_inst = Instant::now();
        let candidates = state.registry.snapshots(now_ms);
        let views: Vec<BackendRouteView<'_>> = candidates
            .iter()
            .map(|snap| {
                let (_, _, radix_blocks) =
                    state
                        .registry
                        .match_radix_blocks(&snap.id, &signature.blocks, now_ms);
                let lru_blocks = state.prefix_table.lookup_backend_blocks(
                    &signature.tenant_blocks,
                    &snap.id,
                    now_inst,
                );
                BackendRouteView {
                    snap,
                    radix_matched_blocks: radix_blocks,
                    local_lru_matched_blocks: lru_blocks,
                }
            })
            .collect();

        let decision = decide_route(
            &features,
            &signature,
            auth_ctx.effective_priority,
            &views,
            &state.config.prefix,
            auth_ctx.allow_cloud,
            &excluded,
            attempt > 0,
            now_ms,
        );

        let (
            backend_id,
            route_reason,
            prefix_source,
            overflow_from,
            est_new_tokens,
            direct_retry_override,
        ) = match decision {
            Some(d) => {
                state
                    .metrics
                    .prefix_lookup_mode_total
                    .get_or_create(&PrefixLookupModeLabels {
                        mode: d.prefix_source.as_str().to_string(),
                    })
                    .inc();
                if d.overflow_trigger.is_overflow() {
                    let from_b = d
                        .overflowed_from
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string());
                    state
                        .metrics
                        .route_overflow_total
                        .get_or_create(&OverflowLabels {
                            reason: d.overflow_trigger.as_str().to_string(),
                            from_backend: from_b,
                            to_backend: d.backend_id.clone(),
                        })
                        .inc();
                }
                for cool_id in &d.cooldown_backends {
                    state.registry.set_overflow_cooldown(
                        cool_id,
                        now_ms.saturating_add(state.config.prefix.anti_oscillation_cooldown_ms),
                    );
                }
                (
                    d.backend_id,
                    d.reason,
                    d.prefix_source,
                    d.overflowed_from,
                    d.est_new_tokens,
                    false,
                )
            }
            None => {
                if can_retry && Instant::now() < deadline {
                    if let Some(ref prev_id) = last_backend_id {
                        let backoff_ms = pick_backoff_ms(&state.config.retry.backoff_ms, attempt);
                        let remain = deadline.saturating_duration_since(Instant::now());
                        if remain.is_zero() {
                            return no_backend_response(
                                protocol,
                                stream_label,
                                &model,
                                &req_id,
                                &state,
                                &auth_ctx,
                                &metric_tenant,
                            );
                        }
                        tokio::time::sleep(Duration::from_millis(backoff_ms).min(remain)).await;
                        attempt += 1;
                        excluded.clear();
                        (
                            prev_id.clone(),
                            RouteReason::Failover,
                            crate::routing_policy::PrefixLookupMode::None,
                            None,
                            features.est_prompt_tokens,
                            true,
                        )
                    } else {
                        return no_backend_response(
                            protocol,
                            stream_label,
                            &model,
                            &req_id,
                            &state,
                            &auth_ctx,
                            &metric_tenant,
                        );
                    }
                } else {
                    return no_backend_response(
                        protocol,
                        stream_label,
                        &model,
                        &req_id,
                        &state,
                        &auth_ctx,
                        &metric_tenant,
                    );
                }
            }
        };

        last_backend_id = Some(backend_id.clone());
        let prio = classify_priority(
            auth_ctx.effective_priority,
            auth_ctx.max_priority,
            est_new_tokens,
            None,
            &state.config.scheduler,
        );

        let permit = if direct_retry_override {
            match state.scheduler.try_acquire_retry(
                &state.registry,
                &backend_id,
                prio,
                est_new_tokens,
            ) {
                Ok(p) => p,
                Err(shed) => {
                    if shed.status == 429 {
                        state
                            .metrics
                            .shed_429_total
                            .get_or_create(&ShedLabels {
                                priority: prio.as_str().to_string(),
                                reason: shed.reason.to_string(),
                            })
                            .inc();
                    }
                    record_request_outcome(
                        &state,
                        protocol,
                        stream_label,
                        &model,
                        &backend_id,
                        &metric_tenant,
                        prio.as_str(),
                        shed.status,
                    );
                    let status =
                        StatusCode::from_u16(shed.status).unwrap_or(StatusCode::TOO_MANY_REQUESTS);
                    return format_protocol_error_response(
                        protocol,
                        status,
                        &req_id,
                        if shed.status == 429 {
                            "rate_limit_error"
                        } else {
                            "server_shutting_down"
                        },
                        shed.reason,
                        &shed.message,
                        &[
                            ("retry-after", shed.retry_after_secs.to_string()),
                            ("x-g2m-queue-depth", shed.queue_depth.to_string()),
                            ("x-g2m-retry-reason", shed.reason.to_string()),
                        ],
                    );
                }
            }
        } else {
            match state
                .scheduler
                .acquire(
                    &state.registry,
                    &backend_id,
                    &auth_ctx.tenant_id,
                    &session_key,
                    prio,
                    est_new_tokens,
                    auth_ctx.max_queue,
                    max_wait_override,
                )
                .await
            {
                Ok(p) => p,
                Err(shed) => {
                    if shed.status == 503 && can_retry && Instant::now() < deadline {
                        excluded.insert(backend_id.clone());
                        state
                            .metrics
                            .restart_retries_total
                            .get_or_create(&RetryLabels {
                                backend: backend_id,
                                outcome: "draining_failover".to_string(),
                            })
                            .inc();
                        attempt += 1;
                        continue;
                    }
                    if shed.status == 429 {
                        state
                            .metrics
                            .shed_429_total
                            .get_or_create(&ShedLabels {
                                priority: prio.as_str().to_string(),
                                reason: shed.reason.to_string(),
                            })
                            .inc();
                    }
                    record_request_outcome(
                        &state,
                        protocol,
                        stream_label,
                        &model,
                        &backend_id,
                        &metric_tenant,
                        prio.as_str(),
                        shed.status,
                    );
                    let status =
                        StatusCode::from_u16(shed.status).unwrap_or(StatusCode::TOO_MANY_REQUESTS);
                    return format_protocol_error_response(
                        protocol,
                        status,
                        &req_id,
                        if shed.status == 429 {
                            "rate_limit_error"
                        } else {
                            "server_shutting_down"
                        },
                        shed.reason,
                        &shed.message,
                        &[
                            ("retry-after", shed.retry_after_secs.to_string()),
                            ("x-g2m-queue-depth", shed.queue_depth.to_string()),
                            ("x-g2m-retry-reason", shed.reason.to_string()),
                        ],
                    );
                }
            }
        };

        state
            .metrics
            .queue_wait_seconds
            .get_or_create(&PriorityLabels {
                priority: prio.as_str().to_string(),
            })
            .observe(permit.waited.as_secs_f64());

        state
            .metrics
            .prefix_route_decisions_total
            .get_or_create(&ReasonLabels {
                reason: route_reason.as_str().to_string(),
            })
            .inc();

        let Some(rt) = state.registry.get(&backend_id) else {
            return no_backend_response(
                protocol,
                stream_label,
                &model,
                &req_id,
                &state,
                &auth_ctx,
                &metric_tenant,
            );
        };

        let mut out_body = body_json.clone();
        adapt_dialect(&mut out_body, rt.config.thinking_param_style);
        let serialized = match serde_json::to_vec(&out_body) {
            Ok(v) => v,
            Err(_) => {
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    500,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &req_id,
                    "internal_error",
                    "serialize_failed",
                    "Failed to serialize adapted request body",
                    &[],
                );
            }
        };

        let target_url = format!("{}{upstream_path}", rt.config.base_url.trim_end_matches('/'));
        let mut req_builder = Request::builder()
            .method("POST")
            .uri(&target_url)
            .header("content-type", "application/json")
            .header("x-request-id", &req_id);

        if let Some(ref tenant_hdr) = auth_ctx.outgoing_tenant_header {
            req_builder = req_builder.header("x-g2m-tenant", tenant_hdr);
        }
        if let Some(ref env_name) = rt.config.api_key_env {
            if let Ok(key) = std::env::var(env_name) {
                let k = key.trim();
                if !k.is_empty() {
                    req_builder = req_builder.header("authorization", format!("Bearer {k}"));
                }
            }
        }

        let upstream_req = match req_builder.body(Full::new(Bytes::from(serialized))) {
            Ok(r) => r,
            Err(_) => {
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    500,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &req_id,
                    "internal_error",
                    "build_request_failed",
                    "Failed to build upstream HTTP request",
                    &[],
                );
            }
        };

        let inflight_lbl = InflightLabels {
            backend: backend_id.clone(),
            priority: prio.as_str().to_string(),
        };
        let metric_inflight = MetricInflightGuard::acquire(Arc::clone(&state), inflight_lbl);
        let mut pre_commit_disconnect =
            PreCommitDisconnectGuard::arm(Arc::clone(&state), protocol, backend_id.clone());

        let dispatch_start = Instant::now();
        let req_timeout = if stream_req {
            ttft_timeout
        } else {
            non_stream_timeout
        };
        let upstream_res = tokio::time::timeout(req_timeout, state.http_client.request(upstream_req)).await;

        let resp = match upstream_res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                pre_commit_disconnect.disarm();
                drop(metric_inflight);
                drop(permit);
                state.registry.mark_transport_failure(&backend_id);
                state.scheduler.notify_waiters();
                if can_retry && Instant::now() < deadline {
                    state
                        .metrics
                        .restart_retries_total
                        .get_or_create(&RetryLabels {
                            backend: backend_id.clone(),
                            outcome: "transport_retry".to_string(),
                        })
                        .inc();
                    excluded.insert(backend_id);
                    attempt += 1;
                    tracing::warn!(request_id = %req_id, error = %e, "upstream transport failure; retrying");
                    continue;
                }
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    502,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::BAD_GATEWAY,
                    &req_id,
                    "upstream_error",
                    "upstream_connect_failed",
                    "Upstream backend unreachable",
                    &[],
                );
            }
            Err(_) => {
                pre_commit_disconnect.disarm();
                drop(metric_inflight);
                drop(permit);
                let stage = if stream_req { "ttft" } else { "non_stream" };
                state
                    .metrics
                    .stream_timeouts_total
                    .get_or_create(&StreamTimeoutLabels {
                        stage: stage.to_string(),
                        backend: backend_id.clone(),
                    })
                    .inc();
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    504,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::GATEWAY_TIMEOUT,
                    &req_id,
                    "upstream_timeout",
                    if stream_req {
                        "ttft_timeout"
                    } else {
                        "non_stream_timeout"
                    },
                    "Upstream response timed out waiting for headers/TTFT",
                    &[],
                );
            }
        };

        let up_status = resp.status();

        // Retryable 502/503/504 handling (bounded read timeout & size cap so a stalled error body
        // never hangs indefinitely holding DispatchPermit / GlobalInflightGuard).
        if matches!(
            up_status,
            StatusCode::BAD_GATEWAY
                | StatusCode::SERVICE_UNAVAILABLE
                | StatusCode::GATEWAY_TIMEOUT
        ) {
            let err_read_timeout = req_timeout
                .saturating_sub(dispatch_start.elapsed())
                .min(Duration::from_secs(5))
                .max(Duration::from_millis(50));
            let err_bytes = collect_bounded_error_body(resp.into_body(), err_read_timeout).await;
            pre_commit_disconnect.disarm();
            drop(metric_inflight);
            drop(permit);

            let is_draining = is_shutting_down_payload(&err_bytes);
            if is_draining {
                state.registry.mark_draining(&backend_id);
            } else if up_status == StatusCode::BAD_GATEWAY {
                state.registry.mark_transport_failure(&backend_id);
            }
            state.scheduler.notify_waiters();

            if can_retry && Instant::now() < deadline {
                state
                    .metrics
                    .restart_retries_total
                    .get_or_create(&RetryLabels {
                        backend: backend_id.clone(),
                        outcome: if is_draining {
                            "draining_failover"
                        } else {
                            "http_5xx_retry"
                        }
                        .to_string(),
                    })
                    .inc();
                excluded.insert(backend_id);
                attempt += 1;
                continue;
            }
            record_request_outcome(
                &state,
                protocol,
                if stream_req { "true" } else { "false" },
                &model,
                &backend_id,
                &metric_tenant,
                prio.as_str(),
                up_status.as_u16(),
            );
            if protocol == FrontendProtocol::AnthropicMessages {
                let msg = String::from_utf8_lossy(&err_bytes).into_owned();
                let mut extra = vec![("x-g2m-backend", backend_id)];
                if up_status == StatusCode::SERVICE_UNAVAILABLE {
                    extra.push(("retry-after", "2".to_string()));
                }
                return format_protocol_error_response(
                    protocol,
                    up_status,
                    &req_id,
                    "overloaded_error",
                    "upstream_5xx",
                    &msg,
                    &extra,
                );
            }
            let mut rb = Response::builder()
                .status(up_status)
                .header("content-type", "application/json")
                .header("x-request-id", &req_id)
                .header("x-g2m-backend", &backend_id);
            if up_status == StatusCode::SERVICE_UNAVAILABLE {
                rb = rb.header("retry-after", "2");
            }
            return rb
                .body(Body::from(err_bytes))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
        }

        // Upstream 429: ensure Retry-After header exists
        if up_status == StatusCode::TOO_MANY_REQUESTS {
            state.registry.record_429(&backend_id, now_epoch_ms());
            let retry_after = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("1")
                .to_string();
            let err_read_timeout = req_timeout
                .saturating_sub(dispatch_start.elapsed())
                .min(Duration::from_secs(5))
                .max(Duration::from_millis(50));
            let err_bytes = collect_bounded_error_body(resp.into_body(), err_read_timeout).await;
            pre_commit_disconnect.disarm();
            drop(metric_inflight);
            state
                .metrics
                .shed_429_total
                .get_or_create(&ShedLabels {
                    priority: prio.as_str().to_string(),
                    reason: "upstream_429".to_string(),
                })
                .inc();
            record_request_outcome(
                &state,
                protocol,
                stream_label,
                &model,
                &backend_id,
                &metric_tenant,
                prio.as_str(),
                429,
            );
            if protocol == FrontendProtocol::AnthropicMessages {
                return format_protocol_error_response(
                    protocol,
                    StatusCode::TOO_MANY_REQUESTS,
                    &req_id,
                    "rate_limit_error",
                    "upstream_429",
                    "Upstream backend returned 429 rate limit",
                    &[
                        ("retry-after", retry_after),
                        ("x-g2m-backend", backend_id),
                        ("x-g2m-route-reason", route_reason.as_str().to_string()),
                    ],
                );
            }
            return Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header("content-type", "application/json")
                .header("retry-after", retry_after)
                .header("x-request-id", &req_id)
                .header("x-g2m-backend", &backend_id)
                .header("x-g2m-route-reason", route_reason.as_str())
                .body(Body::from(err_bytes))
                .unwrap_or_else(|_| StatusCode::TOO_MANY_REQUESTS.into_response());
        }

        if stream_req && up_status.is_success() {
            let remain_ttft = ttft_timeout.saturating_sub(dispatch_start.elapsed());
            let pre_commit_res =
                wait_for_first_substantive_delta_with_timeout(resp.into_body(), remain_ttft).await;
            pre_commit_disconnect.disarm();
            match pre_commit_res {
                PreCommitResult::Committed {
                    buffered,
                    remaining_body,
                    scanner,
                } => {
                    // First substantive token arrived -> upstream prefill is complete and stream
                    // has transitioned to decode; release gateway prefill lane immediately so the
                    // next queued long prefill can start without waiting for decode completion.
                    permit.mark_prefill_done();
                    let ttft = req_start.elapsed().as_secs_f64();
                    state
                        .metrics
                        .ttft_seconds
                        .get_or_create(&TtftLabels {
                            backend: backend_id.clone(),
                            route_reason: route_reason.as_str().to_string(),
                        })
                        .observe(ttft);
                    state.registry.record_request_success(&backend_id);
                    let prefix_existed_before = if !matches!(
                        state
                            .registry
                            .get(&backend_id)
                            .map(|r| r.snapshot(now_epoch_ms()).circuit),
                        Some(CircuitState::Open)
                    ) {
                        state.prefix_table.record_affinity_commit(
                            &signature.tenant_blocks,
                            &backend_id,
                            Instant::now(),
                        )
                    } else {
                        vec![false; signature.tenant_blocks.len()]
                    };
                    state
                        .metrics
                        .requests_total
                        .get_or_create(&ReqLabels {
                            model: model.clone(),
                            backend: backend_id.clone(),
                            tenant: metric_tenant.clone(),
                            priority: prio.as_str().to_string(),
                            status: "200".to_string(),
                        })
                        .inc();
                    state
                        .metrics
                        .protocol_requests_total
                        .get_or_create(&ProtocolReqLabels {
                            protocol: protocol.as_str().to_string(),
                            stream: "true".to_string(),
                            status: "200".to_string(),
                        })
                        .inc();

                    let mut translator = match protocol {
                        FrontendProtocol::OpenAiChat | FrontendProtocol::OpenAiCompletions => {
                            StreamTranslator::Passthrough
                        }
                        FrontendProtocol::AnthropicMessages => {
                            StreamTranslator::Anthropic(AnthropicSseTranslator::new(&req_id, &model))
                        }
                        FrontendProtocol::OpenAiResponses => {
                            StreamTranslator::Responses(ResponsesSseTranslator::new(&req_id, &model))
                        }
                    };
                    let mut pending_out = VecDeque::new();
                    for chunk in buffered {
                        if let Some(out_chunk) = translator.translate_chunk(chunk) {
                            pending_out.push_back(out_chunk);
                        }
                    }

                    let keepalive_interval = if state.config.timeouts.keepalive_interval_ms > 0 {
                        Some(Duration::from_millis(
                            state.config.timeouts.keepalive_interval_ms,
                        ))
                    } else {
                        None
                    };
                    let keepalive_sleep =
                        keepalive_interval.map(|d| Box::pin(tokio::time::sleep(d)));
                    let idle_deadline = tokio::time::Instant::now() + stream_idle_timeout;

                    let live_stream = ProgressAwareSseStream {
                        state: Arc::clone(&state),
                        protocol,
                        backend_id: backend_id.clone(),
                        prefix_blocks: signature.tenant_blocks.clone(),
                        prefix_existed_before,
                        feedback_recorded: false,
                        _metric_inflight: metric_inflight,
                        _global_guard: global_guard_opt.take(),
                        _permit: permit,
                        _retry_lease: retry_lease,
                        body: Some(remaining_body),
                        pending_out,
                        scanner,
                        translator,
                        idle_timeout: stream_idle_timeout,
                        idle_deadline,
                        idle_sleep: Box::pin(tokio::time::sleep_until(idle_deadline)),
                        keepalive_interval,
                        keepalive_sleep,
                        done: false,
                    };

                    let mut rb = Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header("cache-control", "no-cache")
                        .header("x-accel-buffering", "no")
                        .header("x-request-id", &req_id)
                        .header("x-g2m-backend", &backend_id)
                        .header("x-g2m-route-reason", route_reason.as_str())
                        .header("x-g2m-prefix-source", prefix_source.header_value());
                    if let Some(ref ofrom) = overflow_from {
                        if let Ok(hv) = HeaderValue::from_str(ofrom) {
                            rb = rb.header("x-g2m-overflow-from", hv);
                        }
                    }
                    if let Some(ref t) = auth_ctx.outgoing_tenant_header {
                        if let Ok(hv) = HeaderValue::from_str(t) {
                            rb = rb.header("x-g2m-tenant", hv);
                        }
                    }
                    return rb
                        .body(Body::from_stream(live_stream))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }
                PreCommitResult::TtftTimeout => {
                    drop(metric_inflight);
                    state
                        .metrics
                        .stream_timeouts_total
                        .get_or_create(&StreamTimeoutLabels {
                            stage: "ttft".to_string(),
                            backend: backend_id.clone(),
                        })
                        .inc();
                    record_request_outcome(
                        &state,
                        protocol,
                        "true",
                        &model,
                        &backend_id,
                        &metric_tenant,
                        prio.as_str(),
                        504,
                    );
                    drop(permit);
                    return format_protocol_error_response(
                        protocol,
                        StatusCode::GATEWAY_TIMEOUT,
                        &req_id,
                        "upstream_timeout",
                        "ttft_timeout",
                        "Timed out waiting for first substantive token (TTFT)",
                        &[("x-g2m-backend", backend_id)],
                    );
                }
                PreCommitResult::UpstreamErrorFrame(msg) => {
                    drop(metric_inflight);
                    record_request_outcome(
                        &state,
                        protocol,
                        "true",
                        &model,
                        &backend_id,
                        &metric_tenant,
                        prio.as_str(),
                        502,
                    );
                    drop(permit);
                    return format_protocol_error_response(
                        protocol,
                        StatusCode::BAD_GATEWAY,
                        &req_id,
                        "upstream_error",
                        "upstream_stream_error",
                        &msg,
                        &[("x-g2m-backend", backend_id)],
                    );
                }
                PreCommitResult::RetryableDrop => {
                    drop(metric_inflight);
                    state
                        .metrics
                        .premature_eof_total
                        .get_or_create(&PrematureEofLabels {
                            backend: backend_id.clone(),
                            committed: "false".to_string(),
                        })
                        .inc();
                    drop(permit);
                    if can_retry && Instant::now() < deadline {
                        state
                            .metrics
                            .restart_retries_total
                            .get_or_create(&RetryLabels {
                                backend: backend_id.clone(),
                                outcome: "pre_commit_sse_retry".to_string(),
                            })
                            .inc();
                        // Exclude the failing backend so multi-backend clusters fail over immediately;
                        // if single-backend, the `None` route branch applies backoff and retries it.
                        excluded.insert(backend_id);
                        attempt += 1;
                        continue;
                    }
                    record_request_outcome(
                        &state,
                        protocol,
                        "true",
                        &model,
                        &backend_id,
                        &metric_tenant,
                        prio.as_str(),
                        502,
                    );
                    return format_protocol_error_response(
                        protocol,
                        StatusCode::BAD_GATEWAY,
                        &req_id,
                        "upstream_stream_truncated",
                        "premature_eof_before_delta",
                        "Upstream SSE stream closed before producing any substantive token",
                        &[],
                    );
                }
            }
        }

        // Non-streaming (or non-retryable 4xx) response
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let remain_body_timeout = req_timeout.saturating_sub(dispatch_start.elapsed());
        let body_collect_res =
            tokio::time::timeout(remain_body_timeout, resp.into_body().collect()).await;
        pre_commit_disconnect.disarm();
        let resp_bytes = match body_collect_res {
            Ok(Ok(c)) => c.to_bytes(),
            Ok(Err(_)) => {
                drop(metric_inflight);
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    502,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::BAD_GATEWAY,
                    &req_id,
                    "upstream_error",
                    "upstream_read_failed",
                    "Failed reading upstream response body",
                    &[],
                );
            }
            Err(_) => {
                drop(metric_inflight);
                state
                    .metrics
                    .stream_timeouts_total
                    .get_or_create(&StreamTimeoutLabels {
                        stage: "non_stream".to_string(),
                        backend: backend_id.clone(),
                    })
                    .inc();
                record_request_outcome(
                    &state,
                    protocol,
                    stream_label,
                    &model,
                    &backend_id,
                    &metric_tenant,
                    prio.as_str(),
                    504,
                );
                return format_protocol_error_response(
                    protocol,
                    StatusCode::GATEWAY_TIMEOUT,
                    &req_id,
                    "upstream_timeout",
                    "non_stream_timeout",
                    "Timed out reading non-streaming upstream response",
                    &[("x-g2m-backend", backend_id)],
                );
            }
        };
        drop(metric_inflight);

        let final_body: Bytes = if up_status.is_success() {
            state.registry.record_request_success(&backend_id);
            let cached_ratio = extract_cached_ratio(&resp_bytes);
            state.prefix_table.record_affinity(
                &signature.tenant_blocks,
                &backend_id,
                Instant::now(),
                cached_ratio,
            );
            state
                .metrics
                .ttft_seconds
                .get_or_create(&TtftLabels {
                    backend: backend_id.clone(),
                    route_reason: route_reason.as_str().to_string(),
                })
                .observe(req_start.elapsed().as_secs_f64());

            match protocol {
                FrontendProtocol::OpenAiChat | FrontendProtocol::OpenAiCompletions => resp_bytes,
                FrontendProtocol::AnthropicMessages => {
                    let parsed = serde_json::from_slice::<Value>(&resp_bytes).ok();
                    match parsed
                        .as_ref()
                        .map(|v| translate_openai_to_anthropic_response(v, &model))
                    {
                        Some(Ok(v)) => Bytes::from(v.to_string()),
                        _ => {
                            state
                                .metrics
                                .protocol_translation_errors_total
                                .get_or_create(&ProtocolErrorLabels {
                                    protocol: protocol.as_str().to_string(),
                                    stage: "response_translate".to_string(),
                                })
                                .inc();
                            record_request_outcome(
                                &state,
                                protocol,
                                "false",
                                &model,
                                &backend_id,
                                &metric_tenant,
                                prio.as_str(),
                                502,
                            );
                            return format_protocol_error_response(
                                protocol,
                                StatusCode::BAD_GATEWAY,
                                &req_id,
                                "api_error",
                                "response_translate_failed",
                                "Failed translating upstream response to Anthropic Messages format",
                                &[("x-g2m-backend", backend_id)],
                            );
                        }
                    }
                }
                FrontendProtocol::OpenAiResponses => {
                    let parsed = serde_json::from_slice::<Value>(&resp_bytes).ok();
                    match parsed
                        .as_ref()
                        .map(|v| translate_openai_to_responses_response(v, &model))
                    {
                        Some(Ok(v)) => Bytes::from(v.to_string()),
                        _ => {
                            state
                                .metrics
                                .protocol_translation_errors_total
                                .get_or_create(&ProtocolErrorLabels {
                                    protocol: protocol.as_str().to_string(),
                                    stage: "response_translate".to_string(),
                                })
                                .inc();
                            record_request_outcome(
                                &state,
                                protocol,
                                "false",
                                &model,
                                &backend_id,
                                &metric_tenant,
                                prio.as_str(),
                                502,
                            );
                            return format_protocol_error_response(
                                protocol,
                                StatusCode::BAD_GATEWAY,
                                &req_id,
                                "api_error",
                                "response_translate_failed",
                                "Failed translating upstream response to OpenAI Responses format",
                                &[("x-g2m-backend", backend_id)],
                            );
                        }
                    }
                }
            }
        } else if protocol == FrontendProtocol::AnthropicMessages {
            let msg = serde_json::from_slice::<Value>(&resp_bytes)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_else(|| String::from_utf8_lossy(&resp_bytes).into_owned());
            record_request_outcome(
                &state,
                protocol,
                if stream_req { "true" } else { "false" },
                &model,
                &backend_id,
                &metric_tenant,
                prio.as_str(),
                up_status.as_u16(),
            );
            return format_protocol_error_response(
                protocol,
                up_status,
                &req_id,
                if up_status.is_server_error() {
                    "api_error"
                } else {
                    "invalid_request_error"
                },
                "upstream_error",
                &msg,
                &[
                    ("x-g2m-backend", backend_id),
                    ("x-g2m-route-reason", route_reason.as_str().to_string()),
                ],
            );
        } else {
            resp_bytes
        };

        record_request_outcome(
            &state,
            protocol,
            stream_label,
            &model,
            &backend_id,
            &metric_tenant,
            prio.as_str(),
            up_status.as_u16(),
        );

        let mut rb = Response::builder()
            .status(up_status)
            .header("content-type", content_type)
            .header("x-request-id", &req_id)
            .header("x-g2m-backend", &backend_id)
            .header("x-g2m-route-reason", route_reason.as_str())
            .header("x-g2m-prefix-source", prefix_source.header_value());
        if let Some(ref ofrom) = overflow_from {
            if let Ok(hv) = HeaderValue::from_str(ofrom) {
                rb = rb.header("x-g2m-overflow-from", hv);
            }
        }
        if let Some(ref t) = auth_ctx.outgoing_tenant_header {
            if let Ok(hv) = HeaderValue::from_str(t) {
                rb = rb.header("x-g2m-tenant", hv);
            }
        }
        return rb
            .body(Body::from(final_body))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }
}

#[allow(clippy::too_many_arguments)]
fn no_backend_response(
    protocol: FrontendProtocol,
    stream_label: &str,
    model: &str,
    req_id: &str,
    state: &AppState,
    auth_ctx: &AuthContext,
    metric_tenant: &str,
) -> Response {
    record_request_outcome(
        state,
        protocol,
        stream_label,
        model,
        "none",
        metric_tenant,
        auth_ctx.effective_priority.as_str(),
        503,
    );
    format_protocol_error_response(
        protocol,
        StatusCode::SERVICE_UNAVAILABLE,
        req_id,
        "service_unavailable",
        "no_healthy_backends",
        "No healthy eligible backend available",
        &[("retry-after", "2".to_string())],
    )
}

const MAX_UPSTREAM_ERR_BODY_BYTES: usize = 256 * 1024;

async fn collect_bounded_error_body(body: Incoming, timeout: Duration) -> Bytes {
    match tokio::time::timeout(
        timeout,
        http_body_util::Limited::new(body, MAX_UPSTREAM_ERR_BODY_BYTES).collect(),
    )
    .await
    {
        Ok(Ok(collected)) => collected.to_bytes(),
        _ => Bytes::new(),
    }
}

fn pick_backoff_ms(table: &[u64], attempt: usize) -> u64 {
    if table.is_empty() {
        return 500;
    }
    table[attempt.min(table.len() - 1)]
}

fn is_shutting_down_payload(bytes: &[u8]) -> bool {
    if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
        return v
            .get("error")
            .and_then(|e| e.get("type"))
            .and_then(Value::as_str)
            == Some("server_shutting_down");
    }
    false
}

fn extract_cached_ratio_from_value(v: &Value) -> Option<f64> {
    let usage = v.get("usage")?;
    let prompt = usage.get("prompt_tokens").and_then(Value::as_u64)?;
    if prompt == 0 {
        return None;
    }
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)?;
    Some((cached as f64 / prompt as f64).clamp(0.0, 1.0))
}

fn extract_cached_ratio(bytes: &[u8]) -> Option<f64> {
    let v = serde_json::from_slice::<Value>(bytes).ok()?;
    extract_cached_ratio_from_value(&v)
}

enum PreCommitResult {
    Committed {
        buffered: Vec<Bytes>,
        remaining_body: Incoming,
        scanner: SseLineScanner,
    },
    TtftTimeout,
    UpstreamErrorFrame(String),
    RetryableDrop,
}

/// Reads upstream SSE until first substantive delta, bounded by Progress-Aware TTFT timeout.
async fn wait_for_first_substantive_delta_with_timeout(
    mut body: Incoming,
    ttft_timeout: Duration,
) -> PreCommitResult {
    const MAX_PRECOMMIT_BYTES: usize = 256 * 1024;
    let deadline = tokio::time::Instant::now() + ttft_timeout;
    let mut buffered = Vec::new();
    let mut buffered_len = 0usize;
    let mut scanner = SseLineScanner::default();

    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return PreCommitResult::TtftTimeout;
        }
        let next_frame = tokio::time::timeout(deadline - now, body.frame()).await;
        let frame_opt = match next_frame {
            Ok(opt) => opt,
            Err(_) => return PreCommitResult::TtftTimeout,
        };
        let Some(frame_res) = frame_opt else {
            break;
        };
        let Ok(frame) = frame_res else {
            return PreCommitResult::RetryableDrop;
        };
        if let Ok(chunk) = frame.into_data() {
            buffered_len = buffered_len.saturating_add(chunk.len());
            let events = scanner.push_chunk(&chunk);
            buffered.push(chunk);
            if scanner.saw_error {
                return PreCommitResult::UpstreamErrorFrame(
                    scanner
                        .error_message
                        .unwrap_or_else(|| "Upstream emitted an SSE error before first token".into()),
                );
            }
            if scanner.saw_substantive || buffered_len > MAX_PRECOMMIT_BYTES {
                return PreCommitResult::Committed {
                    buffered,
                    remaining_body: body,
                    scanner,
                };
            }
            if events.contains(&SseEventKind::Done) {
                return PreCommitResult::RetryableDrop;
            }
        }
    }

    let _ = scanner.flush_remaining();
    if scanner.saw_error {
        PreCommitResult::UpstreamErrorFrame(
            scanner
                .error_message
                .unwrap_or_else(|| "Upstream emitted an SSE error before first token".into()),
        )
    } else if scanner.saw_substantive {
        PreCommitResult::Committed {
            buffered,
            remaining_body: body,
            scanner,
        }
    } else {
        PreCommitResult::RetryableDrop
    }
}

enum StreamTranslator {
    Passthrough,
    Anthropic(AnthropicSseTranslator),
    Responses(ResponsesSseTranslator),
}

impl StreamTranslator {
    fn translate_chunk(&mut self, chunk: Bytes) -> Option<Bytes> {
        match self {
            Self::Passthrough => {
                if chunk.is_empty() {
                    None
                } else {
                    Some(chunk)
                }
            }
            Self::Anthropic(tr) => {
                let out = tr.push_chunk(&chunk);
                if out.is_empty() {
                    None
                } else {
                    Some(Bytes::from(out))
                }
            }
            Self::Responses(tr) => {
                let out = tr.push_chunk(&chunk);
                if out.is_empty() {
                    None
                } else {
                    Some(Bytes::from(out))
                }
            }
        }
    }

    fn finish_eof(&mut self, premature: bool, error_code: &str, error_msg: &str) -> Option<Bytes> {
        match self {
            Self::Passthrough => {
                if premature {
                    if error_code == "stream_idle_timeout" {
                        Some(Bytes::from_static(STREAM_IDLE_TIMEOUT_SSE_FRAME.as_bytes()))
                    } else {
                        Some(Bytes::from_static(PREMATURE_EOF_SSE_FRAME.as_bytes()))
                    }
                } else {
                    None
                }
            }
            Self::Anthropic(tr) => {
                let out = tr.finish_eof(premature, Some(error_msg));
                if out.is_empty() {
                    None
                } else {
                    Some(Bytes::from(out))
                }
            }
            Self::Responses(tr) => {
                let out = tr.finish_eof(premature, error_code, error_msg);
                if out.is_empty() {
                    None
                } else {
                    Some(Bytes::from(out))
                }
            }
        }
    }
}

struct PreCommitDisconnectGuard {
    state: Arc<AppState>,
    protocol: FrontendProtocol,
    backend_id: String,
    armed: bool,
}

impl PreCommitDisconnectGuard {
    fn arm(state: Arc<AppState>, protocol: FrontendProtocol, backend_id: String) -> Self {
        Self {
            state,
            protocol,
            backend_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PreCommitDisconnectGuard {
    fn drop(&mut self) {
        if self.armed {
            self.state
                .metrics
                .client_disconnects_total
                .get_or_create(&ClientDisconnectLabels {
                    protocol: self.protocol.as_str().to_string(),
                    backend: self.backend_id.clone(),
                })
                .inc();
        }
    }
}

struct MetricInflightGuard {
    state: Arc<AppState>,
    labels: InflightLabels,
}

impl MetricInflightGuard {
    fn acquire(state: Arc<AppState>, labels: InflightLabels) -> Self {
        state
            .metrics
            .requests_inflight
            .get_or_create(&labels)
            .inc();
        Self { state, labels }
    }
}

impl Drop for MetricInflightGuard {
    fn drop(&mut self) {
        self.state
            .metrics
            .requests_inflight
            .get_or_create(&self.labels)
            .dec();
    }
}

struct ProgressAwareSseStream {
    state: Arc<AppState>,
    protocol: FrontendProtocol,
    backend_id: String,
    prefix_blocks: Vec<u128>,
    prefix_existed_before: Vec<bool>,
    feedback_recorded: bool,
    _metric_inflight: MetricInflightGuard,
    _global_guard: Option<GlobalInflightGuard>,
    _permit: DispatchPermit,
    _retry_lease: Option<RetryBufLease>,
    body: Option<Incoming>,
    pending_out: VecDeque<Bytes>,
    scanner: SseLineScanner,
    translator: StreamTranslator,
    idle_timeout: Duration,
    idle_deadline: tokio::time::Instant,
    idle_sleep: Pin<Box<tokio::time::Sleep>>,
    keepalive_interval: Option<Duration>,
    keepalive_sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    done: bool,
}

impl ProgressAwareSseStream {
    fn record_stream_cached_feedback(&mut self) {
        if self.feedback_recorded || self.scanner.saw_error {
            return;
        }
        let Some(ratio) = self.scanner.cached_ratio else {
            return;
        };
        self.feedback_recorded = true;
        if !matches!(
            self.state
                .registry
                .get(&self.backend_id)
                .map(|r| r.snapshot(now_epoch_ms()).circuit),
            Some(CircuitState::Open)
        ) {
            self.state.prefix_table.record_affinity_feedback(
                &self.prefix_blocks,
                &self.prefix_existed_before,
                &self.backend_id,
                Instant::now(),
                ratio,
            );
        }
    }

    fn reset_keepalive(&mut self) {
        if let (Some(interval), Some(sleep)) =
            (self.keepalive_interval, self.keepalive_sleep.as_mut())
        {
            sleep.as_mut().reset(tokio::time::Instant::now() + interval);
        }
    }

    fn emit_idle_timeout(&mut self) -> Poll<Option<Result<Bytes, std::convert::Infallible>>> {
        // Drop upstream Incoming body immediately to abort backend decode slot!
        self.body = None;
        self.done = true;
        self.state
            .metrics
            .stream_timeouts_total
            .get_or_create(&StreamTimeoutLabels {
                stage: "idle".to_string(),
                backend: self.backend_id.clone(),
            })
            .inc();
        if let Some(out) = self.translator.finish_eof(
            true,
            "stream_idle_timeout",
            "upstream stream stalled without token progress",
        ) {
            return Poll::Ready(Some(Ok(out)));
        }
        Poll::Ready(None)
    }

    fn keepalive_frame(&self) -> Bytes {
        match self.protocol {
            FrontendProtocol::AnthropicMessages => {
                Bytes::from_static(b"event: ping\ndata: {\"type\":\"ping\"}\n\n")
            }
            FrontendProtocol::OpenAiChat
            | FrontendProtocol::OpenAiCompletions
            | FrontendProtocol::OpenAiResponses => Bytes::from_static(b": keepalive\n\n"),
        }
    }
}

impl Stream for ProgressAwareSseStream {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(chunk) = self.pending_out.pop_front() {
            self.reset_keepalive();
            return Poll::Ready(Some(Ok(chunk)));
        }
        if self.done {
            return Poll::Ready(None);
        }

        loop {
            let poll_res = match self.body.as_mut() {
                Some(b) => Pin::new(b).poll_frame(cx),
                None => {
                    self.done = true;
                    return Poll::Ready(None);
                }
            };

            match poll_res {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(chunk) = frame.into_data() {
                        let events = self.scanner.push_chunk(&chunk);
                        // Progress-Aware: reset idle timer STRICTLY on substantive token/tool/terminal
                        // progress—NEVER on `: keepalive` comments or empty NonSubstantive deltas.
                        let has_progress = events.iter().any(|e| e.is_progress());
                        if has_progress {
                            let next_dl = tokio::time::Instant::now() + self.idle_timeout;
                            self.idle_deadline = next_dl;
                            self.idle_sleep.as_mut().reset(next_dl);
                        } else if tokio::time::Instant::now() >= self.idle_deadline {
                            // Even under continuous keepalive or empty-delta spam on Passthrough,
                            // enforce the idle timeout deterministically!
                            return self.emit_idle_timeout();
                        }
                        if let Some(out) = self.translator.translate_chunk(chunk) {
                            self.reset_keepalive();
                            return Poll::Ready(Some(Ok(out)));
                        }
                    }
                }
                Poll::Ready(Some(Err(_))) | Poll::Ready(None) => {
                    let _ = self.scanner.flush_remaining();
                    let premature = !self.scanner.saw_terminal;
                    self.body = None;
                    self.done = true;
                    if premature {
                        self.state
                            .metrics
                            .premature_eof_total
                            .get_or_create(&PrematureEofLabels {
                                backend: self.backend_id.clone(),
                                committed: "true".to_string(),
                            })
                            .inc();
                    } else {
                        self.record_stream_cached_feedback();
                    }
                    if let Some(out) = self.translator.finish_eof(
                        premature,
                        "premature_eof",
                        "upstream stream terminated prematurely",
                    ) {
                        return Poll::Ready(Some(Ok(out)));
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    if self.idle_sleep.as_mut().poll(cx).is_ready() {
                        return self.emit_idle_timeout();
                    }
                    if let Some(ka_sleep) = self.keepalive_sleep.as_mut() {
                        if ka_sleep.as_mut().poll(cx).is_ready() {
                            // Emit keepalive downstream WITHOUT resetting idle_sleep!
                            self.reset_keepalive();
                            return Poll::Ready(Some(Ok(self.keepalive_frame())));
                        }
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

impl Drop for ProgressAwareSseStream {
    fn drop(&mut self) {
        if self.scanner.saw_terminal {
            self.record_stream_cached_feedback();
        }
        // Explicit cancellation propagation: dropping `self.body` closes upstream connection
        // immediately so g2m_server frees decode slots via `sink.is_writable() == false`.
        let client_aborted = !self.done && !self.scanner.saw_terminal;
        self.body = None;
        if client_aborted {
            self.state
                .metrics
                .client_disconnects_total
                .get_or_create(&ClientDisconnectLabels {
                    protocol: self.protocol.as_str().to_string(),
                    backend: self.backend_id.clone(),
                })
                .inc();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_classifier_enforces_commit_on_first_substantive_delta() {
        assert_eq!(classify_sse_line(": keepalive"), SseEventKind::Keepalive);
        assert_eq!(
            classify_sse_line(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#),
            SseEventKind::NonSubstantive
        );
        assert_eq!(
            classify_sse_line(r#"data: {"choices":[{"delta":{"content":""}}]}"#),
            SseEventKind::NonSubstantive
        );
        assert_eq!(
            classify_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":"think"}}]}"#),
            SseEventKind::SubstantiveDelta
        );
        assert_eq!(
            classify_sse_line(r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#),
            SseEventKind::SubstantiveDelta
        );
        assert_eq!(
            classify_sse_line(r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"1"}]}}]}"#),
            SseEventKind::SubstantiveDelta
        );
        assert_eq!(classify_sse_line("data: [DONE]"), SseEventKind::Done);
    }

    #[test]
    fn retry_buffer_pool_enforces_per_req_and_global_caps() {
        let pool = RetryBufferPool::new(100, 150);
        assert!(pool.try_acquire(101).is_none());
        let l1 = pool.try_acquire(100).unwrap();
        assert!(pool.try_acquire(60).is_none());
        assert_eq!(pool.used_bytes(), 100);
        drop(l1);
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.try_acquire(60).is_some());
    }

    #[test]
    fn dialect_adapter_rewrites_thinking_param() {
        let mut b = json!({"model": "m", "enable_thinking": true});
        adapt_dialect(&mut b, ThinkingParamStyle::ChatTemplateKwargs);
        assert!(b.get("enable_thinking").is_none());
        assert_eq!(b["chat_template_kwargs"]["enable_thinking"], json!(true));

        adapt_dialect(&mut b, ThinkingParamStyle::None);
        assert!(b.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn sse_scanner_extracts_cached_ratio_from_usage_chunk() {
        let mut sc = SseLineScanner::default();
        let sse = concat!(
            "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":80,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\n",
            "data: [DONE]\n\n"
        );
        let _ = sc.push_chunk(sse.as_bytes());
        assert!(sc.saw_substantive);
        assert!(sc.saw_terminal);
        assert!((sc.cached_ratio.unwrap() - 0.5).abs() < 1e-6);

        let mut sc_zero = SseLineScanner::default();
        let _ = sc_zero.push_chunk(
            b"data: {\"id\":\"c2\",\"choices\":[],\"usage\":{\"prompt_tokens\":80,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n",
        );
        assert!((sc_zero.cached_ratio.unwrap() - 0.0).abs() < 1e-6);

        // Missing prompt_tokens_details must yield None (never falsely trigger eviction decay)
        let mut sc_none = SseLineScanner::default();
        let _ = sc_none.push_chunk(
            b"data: {\"id\":\"c3\",\"choices\":[],\"usage\":{\"prompt_tokens\":80,\"completion_tokens\":5}}\n\n",
        );
        assert!(sc_none.cached_ratio.is_none());
    }
}
