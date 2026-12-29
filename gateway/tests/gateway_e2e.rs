use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::stream;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::net::TcpListener;

use g2m_gateway::auth::sha256_hex;
use g2m_gateway::config::{
    AuthConfig, BackendConfig, BackendKind, DiscoveryConfig, GatewayConfig, PrefixConfig, Priority,
    RetryConfig, SchedulerConfig, ServerConfig, TenantConfig, ThinkingParamStyle, TimeoutConfig,
};
use g2m_gateway::discovery::RadixBloomFilter;
use g2m_gateway::prefix_index::{
    compute_prefix_blocks, extract_request_features, HASH_SCHEME_TOKEN_SPLITMIX64_V1,
    HASH_SCHEME_UTF8_CANON_V2,
};
use g2m_gateway::proxy::STREAM_IDLE_TIMEOUT_SSE_FRAME;
use g2m_gateway::{build_router, AppState};

struct RichMockBackend {
    mode: Mutex<String>,
    kv_util_r0: Mutex<f64>,
    kv_util_r1: Mutex<f64>,
    ready_ok: AtomicBool,
    radix_supported: AtomicBool,
    radix_hashes: Mutex<Vec<String>>,
    radix_bloom_b64: Mutex<Option<(String, usize, u32)>>,
    radix_payload_override: Mutex<Option<(Option<String>, Value)>>,
    active_requests_report: AtomicUsize,
    dp_skew_ratio: Mutex<Option<f64>>,
    slowpath_alerts: Mutex<Vec<String>>,
    active_streams: Arc<AtomicUsize>,
    cancelled_streams: Arc<AtomicUsize>,
    hold_ms: AtomicUsize,
    ready_delay_ms: AtomicUsize,
}

impl Default for RichMockBackend {
    fn default() -> Self {
        Self {
            mode: Mutex::new("ok".into()),
            kv_util_r0: Mutex::new(0.20),
            kv_util_r1: Mutex::new(0.20),
            ready_ok: AtomicBool::new(true),
            radix_supported: AtomicBool::new(false),
            radix_hashes: Mutex::new(Vec::new()),
            radix_bloom_b64: Mutex::new(None),
            radix_payload_override: Mutex::new(None),
            active_requests_report: AtomicUsize::new(0),
            dp_skew_ratio: Mutex::new(Some(1.05)),
            slowpath_alerts: Mutex::new(Vec::new()),
            active_streams: Arc::new(AtomicUsize::new(0)),
            cancelled_streams: Arc::new(AtomicUsize::new(0)),
            hold_ms: AtomicUsize::new(0),
            ready_delay_ms: AtomicUsize::new(0),
        }
    }
}

struct StreamCancelGuard {
    active: Arc<AtomicUsize>,
    cancelled: Arc<AtomicUsize>,
    completed: bool,
}

impl StreamCancelGuard {
    fn mark_completed(mut self) {
        self.completed = true;
    }
}

impl Drop for StreamCancelGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
        if !self.completed {
            self.cancelled.fetch_add(1, Ordering::SeqCst);
        }
    }
}

async fn spawn_rich_mock(st: Arc<RichMockBackend>) -> String {
    let app = Router::new()
        .route(
            "/health",
            get(|State(st): State<Arc<RichMockBackend>>| async move {
                let r0 = *st.kv_util_r0.lock();
                let r1 = *st.kv_util_r1.lock();
                let alerts = st.slowpath_alerts.lock().clone();
                let skew = *st.dp_skew_ratio.lock();
                let ready = st.ready_ok.load(Ordering::SeqCst);
                Json(json!({
                    "status": "ok",
                    "ready": ready,
                    "active_requests": st.active_streams.load(Ordering::SeqCst) + st.active_requests_report.load(Ordering::SeqCst),
                    "pending_requests": 0,
                    "prefilling_requests": 0,
                    "draining": false,
                    "comm_backend": "hcl",
                    "dp_skew_ratio": skew,
                    "slowpath_degraded": !alerts.is_empty(),
                    "slowpath_alerts": alerts,
                    "effective_manifest": {
                        "git_commit": "49201e1",
                        "topology": "DP2xTP4xEP8",
                        "comm_backend": "hcl"
                    },
                    "hbm_breakdown": {
                        "kv_pool_utilization": r0,
                        "ranks": [
                            {"rank": 0, "valid": true, "kv_pool_utilization": r0},
                            {"rank": 1, "valid": true, "kv_pool_utilization": r1}
                        ]
                    }
                }))
            }),
        )
        .route(
            "/ready",
            get(|State(st): State<Arc<RichMockBackend>>| async move {
                let d = st.ready_delay_ms.load(Ordering::SeqCst);
                if d > 0 {
                    tokio::time::sleep(Duration::from_millis(d as u64)).await;
                }
                if st.ready_ok.load(Ordering::SeqCst) {
                    (
                        StatusCode::OK,
                        Json(json!({"ready": true, "reason": "ok", "stalled": false})),
                    )
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({"ready": false, "reason": "stalled", "stalled": true})),
                    )
                }
            }),
        )
        .route(
            "/v1/radix_digest",
            get(|State(st): State<Arc<RichMockBackend>>| async move {
                if let Some((hdr_opt, body)) = st.radix_payload_override.lock().clone() {
                    let mut resp = (StatusCode::OK, Json(body)).into_response();
                    if let Some(hval) = hdr_opt {
                        resp.headers_mut().insert(
                            "x-g2m-hash-scheme",
                            axum::http::HeaderValue::from_str(&hval).unwrap(),
                        );
                    }
                    return resp;
                }
                if !st.radix_supported.load(Ordering::SeqCst) {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({"error": {"message": "not implemented"}})),
                    )
                        .into_response();
                }
                let hashes = st.radix_hashes.lock().clone();
                let bloom_opt = st.radix_bloom_b64.lock().clone();
                let r0 = *st.kv_util_r0.lock();
                let mut payload = json!({
                    "schema_version": 2,
                    "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
                    "canon_spec_version": 2,
                    "block_tokens": 256,
                    "epoch": 9,
                    "kv_pool_utilization": r0,
                    "total_cached_blocks": hashes.len(),
                    "prefix_hashes": hashes
                });
                if let Some((b64, nbits, nhashes)) = bloom_opt {
                    payload["bloom_filter"] = json!({
                        "bits_base64": b64,
                        "num_bits": nbits,
                        "num_hashes": nhashes,
                        "hash_alg": "sha256_double_hash"
                    });
                }
                let mut resp = (StatusCode::OK, Json(payload)).into_response();
                resp.headers_mut().insert(
                    "x-g2m-hash-scheme",
                    axum::http::HeaderValue::from_static(HASH_SCHEME_UTF8_CANON_V2),
                );
                resp
            }),
        )
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{ "id": "dsv41", "object": "model", "max_model_len": 131072 }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|State(st): State<Arc<RichMockBackend>>, body: Bytes| async move {
                let hold = st.hold_ms.load(Ordering::SeqCst);
                if hold > 0 {
                    tokio::time::sleep(Duration::from_millis(hold as u64)).await;
                }
                let req_json: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let is_stream = req_json
                    .get("stream")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let mode = st.mode.lock().clone();

                match mode.as_str() {
                    "steady_slow_stream" => {
                        // 5 chunks spaced 55ms apart = 275ms total (> 130ms idle timeout!)
                        let s = stream::unfold(0u8, |step| async move {
                            if step > 5 {
                                return None;
                            }
                            if step > 0 {
                                tokio::time::sleep(Duration::from_millis(55)).await;
                            }
                            let chunk = match step {
                                0..=3 => format!(
                                    "data: {{\"id\":\"c1\",\"choices\":[{{\"delta\":{{\"content\":\"tok{step} \"}}}}]}}\n\n"
                                ),
                                4 => "data: {\"id\":\"c1\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".to_string(),
                                _ => "data: [DONE]\n\n".to_string(),
                            };
                            Some((Ok::<Bytes, std::io::Error>(Bytes::from(chunk)), step + 1))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "stalled_after_first_token" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u8, guard), |(step, guard)| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"start\"}}]}\n\n",
                                    )),
                                    (1, guard),
                                )),
                                1..=6 => {
                                    // Emit keepalive comments ONLY — no real token progress!
                                    tokio::time::sleep(Duration::from_millis(70)).await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from(": keepalive\n\n")),
                                        (step + 1, guard),
                                    ))
                                }
                                _ => {
                                    guard.mark_completed();
                                    None
                                }
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "ttft_hang" => {
                        let s = stream::unfold(0u8, |step| async move {
                            if step >= 5 {
                                return None;
                            }
                            tokio::time::sleep(Duration::from_millis(80)).await;
                            Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from(": keepalive\n\n")),
                                step + 1,
                            ))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "infinite_cancel_probe" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u32, guard), |(step, guard)| async move {
                            if step > 200 {
                                guard.mark_completed();
                                return None;
                            }
                            if step > 0 {
                                tokio::time::sleep(Duration::from_millis(25)).await;
                            }
                            let chunk = format!(
                                "data: {{\"id\":\"cancel-1\",\"choices\":[{{\"delta\":{{\"content\":\"t{step} \"}}}}]}}\n\n"
                            );
                            Some((Ok::<Bytes, std::io::Error>(Bytes::from(chunk)), (step + 1, guard)))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "empty_delta_spam" => {
                        let s = stream::unfold(0u8, |step| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"ed-1\",\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
                                    )),
                                    1,
                                )),
                                1..=20 => {
                                    // Non-substantive empty delta spam MUST NOT reset idle timer!
                                    tokio::time::sleep(Duration::from_millis(25)).await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from(
                                            "data: {\"id\":\"ed-1\",\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n",
                                        )),
                                        step + 1,
                                    ))
                                }
                                _ => None,
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "keepalive_spam" => {
                        let s = stream::unfold(0u8, |step| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"ka-1\",\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
                                    )),
                                    1,
                                )),
                                1..=30 => {
                                    // High-frequency keepalives on Passthrough MUST still fire idle timeout!
                                    tokio::time::sleep(Duration::from_millis(12)).await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from(": keepalive\n\n")),
                                        step + 1,
                                    ))
                                }
                                _ => None,
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "slow_with_gateway_keepalive" => {
                        // Two tokens separated by 95ms (< 220ms idle, > 40ms keepalive interval)
                        let s = stream::unfold(0u8, |step| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"gwka-1\",\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
                                    )),
                                    1,
                                )),
                                1 => {
                                    tokio::time::sleep(Duration::from_millis(95)).await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from(
                                            "data: {\"id\":\"gwka-1\",\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
                                        )),
                                        2,
                                    ))
                                }
                                2 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"gwka-1\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                    )),
                                    3,
                                )),
                                3 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from("data: [DONE]\n\n")),
                                    4,
                                )),
                                _ => None,
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "pre_commit_drop" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                            Ok(Bytes::from(": keepalive\n\n")),
                            Ok(Bytes::from("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    "post_commit_eof" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![Ok(Bytes::from(
                            "data: {\"id\":\"eof-1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n",
                        ))];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    "multi_tool_stream" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                            Ok(Bytes::from("data: {\"id\":\"mt-1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"fn_a\",\"arguments\":\"{\\\"x\\\":1}\"}}]}}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"mt-1\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"fn_b\",\"arguments\":\"{\\\"y\\\":2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"mt-1\",\"model\":\"dsv41\",\"choices\":[],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":14,\"total_tokens\":44}}\n\n")),
                            Ok(Bytes::from("data: [DONE]\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    "upstream_400" => (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "context too long", "type": "invalid_request_error"}})),
                    )
                        .into_response(),
                    "upstream_500" => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({"error": {"message": "engine panic", "type": "server_error"}})),
                    )
                        .into_response(),
                    "stalled_503_body" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u8, guard), |(step, guard)| async move {
                            if step == 0 {
                                tokio::time::sleep(Duration::from_secs(10)).await;
                                Some((Ok::<Bytes, std::io::Error>(Bytes::from("{}")), (1, guard)))
                            } else {
                                guard.mark_completed();
                                None
                            }
                        });
                        Response::builder()
                            .status(StatusCode::SERVICE_UNAVAILABLE)
                            .header("content-type", "application/json")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "nonstream_body_hang_cancel" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u8, guard), |(step, guard)| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from("{\"id\":\"slow-ns\",")),
                                    (1, guard),
                                )),
                                1..=60 => {
                                    tokio::time::sleep(Duration::from_millis(25)).await;
                                    Some((Ok::<Bytes, std::io::Error>(Bytes::from(" ")), (step + 1, guard)))
                                }
                                _ => {
                                    guard.mark_completed();
                                    None
                                }
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "delayed_usage_after_finish" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u8, guard), |(step, guard)| async move {
                            match step {
                                0 => Some((
                                    Ok::<Bytes, std::io::Error>(Bytes::from(
                                        "data: {\"id\":\"du-1\",\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
                                    )),
                                    (1, guard),
                                )),
                                1 => {
                                    tokio::time::sleep(Duration::from_millis(350)).await;
                                    Some((
                                        Ok::<Bytes, std::io::Error>(Bytes::from(
                                            "data: {\"id\":\"du-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n",
                                        )),
                                        (2, guard),
                                    ))
                                }
                                _ => {
                                    guard.mark_completed();
                                    None
                                }
                            }
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "stream_cached_hit" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                            Ok(Bytes::from("data: {\"id\":\"sc-hit\",\"choices\":[{\"delta\":{\"content\":\"hit\"}}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"sc-hit\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"sc-hit\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2,\"total_tokens\":102,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n")),
                            Ok(Bytes::from("data: [DONE]\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    "stream_cached_zero" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                            Ok(Bytes::from("data: {\"id\":\"sc-zero\",\"choices\":[{\"delta\":{\"content\":\"miss\"}}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"sc-zero\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                            Ok(Bytes::from("data: {\"id\":\"sc-zero\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2,\"total_tokens\":102,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n")),
                            Ok(Bytes::from("data: [DONE]\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    "precommit_hang_cancel" => {
                        st.active_streams.fetch_add(1, Ordering::SeqCst);
                        let guard = StreamCancelGuard {
                            active: Arc::clone(&st.active_streams),
                            cancelled: Arc::clone(&st.cancelled_streams),
                            completed: false,
                        };
                        let s = stream::unfold((0u8, guard), |(step, guard)| async move {
                            if step >= 80 {
                                guard.mark_completed();
                                return None;
                            }
                            tokio::time::sleep(Duration::from_millis(25)).await;
                            // Keepalive only -> gateway remains in pre-commit TTFT wait!
                            Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from(": keepalive\n\n")),
                                (step + 1, guard),
                            ))
                        });
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    }
                    "rich_thinking_and_tool" => {
                        if is_stream {
                            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                                Ok(Bytes::from("data: {\"id\":\"cmpl-rich\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"reasoning_content\":\"分析中\"}}]}\n\n")),
                                Ok(Bytes::from("data: {\"id\":\"cmpl-rich\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"content\":\"正在查询\"}}]}\n\n")),
                                Ok(Bytes::from("data: {\"id\":\"cmpl-rich\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n")),
                                Ok(Bytes::from("data: {\"id\":\"cmpl-rich\",\"model\":\"dsv41\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n")),
                                Ok(Bytes::from("data: {\"id\":\"cmpl-rich\",\"model\":\"dsv41\",\"choices\":[],\"usage\":{\"prompt_tokens\":88,\"completion_tokens\":22,\"total_tokens\":110,\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\n")),
                                Ok(Bytes::from("data: [DONE]\n\n")),
                            ];
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .body(Body::from_stream(stream::iter(chunks)))
                                .unwrap()
                        } else {
                            Json(json!({
                                "id": "cmpl-rich",
                                "object": "chat.completion",
                                "model": "dsv41",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "先查天气",
                                        "content": "好的",
                                        "tool_calls": [{
                                            "id": "call_abc",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": "{\"city\":\"Tokyo\"}"
                                            }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": {
                                    "prompt_tokens": 88,
                                    "completion_tokens": 22,
                                    "total_tokens": 110,
                                    "prompt_tokens_details": {"cached_tokens": 40}
                                }
                            }))
                            .into_response()
                        }
                    }
                    _ => {
                        if is_stream {
                            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                                Ok(Bytes::from("data: {\"id\":\"cmpl-ok\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")),
                                Ok(Bytes::from("data: {\"id\":\"cmpl-ok\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                                Ok(Bytes::from("data: [DONE]\n\n")),
                            ];
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .body(Body::from_stream(stream::iter(chunks)))
                                .unwrap()
                        } else {
                            Json(json!({
                                "id": "cmpl-ok",
                                "object": "chat.completion",
                                "model": "dsv41",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
                            }))
                            .into_response()
                        }
                    }
                }
            }),
        )
        .layer(axum::extract::DefaultBodyLimit::disable())
        .with_state(st);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn mk_backend_cfg(id: &str, url: String, max_conc: usize, shm: Option<&str>) -> BackendConfig {
    BackendConfig {
        id: id.into(),
        base_url: url,
        kind: BackendKind::G2mDsv41,
        models: vec!["dsv41".into()],
        virtual_groups: vec!["deepseek-auto".into()],
        thinking_param_style: ThinkingParamStyle::G2m,
        max_concurrency: Some(max_conc),
        sweet_cap: Some(max_conc),
        prefill_cap: Some(2),
        max_model_len: Some(131_072),
        supports_vision: Some(true),
        supports_video: Some(false),
        supports_function_calling: Some(true),
        supports_guided_decoding: Some(true),
        peer_shm_group: shm.map(str::to_string),
        prefill_tps: Some(16_000.0),
        remote: false,
        api_key_env: None,
    }
}

async fn spawn_gateway(cfg: GatewayConfig) -> (String, Arc<AppState>) {
    let state = AppState::from_config(cfg).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), state)
}

fn make_client() -> Client<HttpConnector, Full<Bytes>> {
    Client::builder(TokioExecutor::new()).build(HttpConnector::new())
}

fn anon_auth() -> AuthConfig {
    AuthConfig {
        require_auth: false,
        trusted_lan_anonymous: true,
        tenants: vec![],
    }
}

#[tokio::test]
async fn test_progress_aware_timeouts_steady_passes_and_stalled_or_ttft_aborts() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            backoff_ms: vec![10],
            restart_buffer_max_ms: 100,
            ..Default::default()
        },
        timeouts: TimeoutConfig {
            connect_timeout_ms: 1000,
            ttft_timeout_ms: 140,
            stream_idle_timeout_ms: 130,
            non_stream_timeout_ms: 2000,
            keepalive_interval_ms: 500,
        },
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, _state) = spawn_gateway(cfg).await;
    let client = make_client();
    let body = json!({"model": "dsv41", "stream": true, "messages": [{"role": "user", "content": "go"}]}).to_string();

    // 1. Steady slow stream: total 275ms > 130ms idle timeout, but each token arrives every 55ms -> MUST PASS!
    *mock.mode.lock() = "steady_slow_stream".into();
    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let txt1 = String::from_utf8(r1.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(txt1.contains("tok3"));
    assert!(txt1.contains("[DONE]"));
    assert!(!txt1.contains("stream_idle_timeout"));

    // 2. Stalled stream (only keepalive after first token): MUST hit idle timeout & drop upstream!
    *mock.mode.lock() = "stalled_after_first_token".into();
    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let txt2 = String::from_utf8(r2.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(txt2.contains("start"));
    assert!(txt2.contains(STREAM_IDLE_TIMEOUT_SSE_FRAME.trim()));
    assert!(!txt2.contains("[DONE]"));

    // 3. TTFT timeout (keepalives only, never produces first substantive token): MUST return 504!
    *mock.mode.lock() = "ttft_hang".into();
    let r3 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(body)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::GATEWAY_TIMEOUT);

    // Check Prometheus metrics record both idle and ttft timeouts
    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("g2m_gw_stream_timeouts_total"));
    assert!(metrics_txt.contains("stage=\"idle\""));
    assert!(metrics_txt.contains("stage=\"ttft\""));
}

#[tokio::test]
async fn test_global_pre_admission_429_and_v22_health_aggregation() {
    let mock = Arc::new(RichMockBackend::default());
    mock.hold_ms.store(200, Ordering::SeqCst);
    *mock.kv_util_r0.lock() = 0.45;
    *mock.kv_util_r1.lock() = 0.92;
    *mock.dp_skew_ratio.lock() = Some(1.18);
    *mock.slowpath_alerts.lock() = vec!["comm_va_oob_fallback>0".into()];
    mock.radix_supported.store(false, Ordering::SeqCst);
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig {
            max_total_inflight: 2,
            ..Default::default()
        },
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b8c", url, 8, None)],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    state.registry.poll_once().await;
    let client = make_client();

    // Verify aggregated v2.1 /health fields + non-silent alerts
    let health_bytes = client
        .request(Request::builder().uri(format!("{gw}/health")).body(Full::new(Bytes::new())).unwrap())
        .await
        .unwrap()
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes();
    let health: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert!((health["max_kv_pool_utilization"].as_f64().unwrap() - 0.92).abs() < 1e-6);
    assert!((health["dp_skew_ratio_max"].as_f64().unwrap() - 1.18).abs() < 1e-6);
    assert_eq!(health["slowpath_degraded"], json!(true));
    assert_eq!(health["effective_manifests"]["b8c"]["git_commit"], json!("49201e1"));
    let alerts_str = health["gateway_alerts"].to_string();
    assert!(alerts_str.contains("radix_digest_fallback_local_lru"));
    assert!(alerts_str.contains("backend_kv_overflow_watermark"));

    // Reset KV so requests dispatch and saturate global pre-admission limit (2)
    *mock.kv_util_r1.lock() = 0.40;
    state.registry.poll_once().await;

    let payload = json!({"model": "dsv41", "messages": [{"role": "user", "content": "burst"}]}).to_string();
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = client.clone();
        let u = format!("{gw}/v1/chat/completions");
        let p = payload.clone();
        handles.push(tokio::spawn(async move {
            let req = Request::builder()
                .method("POST")
                .uri(u)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(p)))
                .unwrap();
            let t_req = Instant::now();
            let resp = c.request(req).await.unwrap();
            (resp.status(), resp.headers().clone(), t_req.elapsed())
        }));
    }

    let mut shed_429 = 0usize;
    for h in handles {
        let (st, hdrs, dur) = h.await.unwrap();
        if st == StatusCode::TOO_MANY_REQUESTS {
            shed_429 += 1;
            assert_eq!(hdrs.get("retry-after").unwrap().to_str().unwrap(), "1");
            assert_eq!(
                hdrs.get("x-g2m-retry-reason").unwrap().to_str().unwrap(),
                "global_concurrency_limit"
            );
            assert!(dur < Duration::from_millis(100), "429 must shed in ms, took {dur:?}");
        }
    }
    assert!(shed_429 >= 4, "expected burst shedding, got {shed_429} (elapsed {:?})", t0.elapsed());
    assert_eq!(state.scheduler.global_inflight_count(), 0);
}

#[tokio::test]
async fn test_radix_digest_hit_kv90_and_ready_overflow_and_404_fallback() {
    let m8 = Arc::new(RichMockBackend::default());
    let m4 = Arc::new(RichMockBackend::default());
    m8.radix_supported.store(true, Ordering::SeqCst);
    m4.radix_supported.store(true, Ordering::SeqCst);

    let prompt_json = json!({
        "model": "deepseek-auto",
        "messages": [{"role": "user", "content": "shared radix prompt ".repeat(40)}]
    });
    let feat = extract_request_features(&prompt_json);
    let sig = compute_prefix_blocks("anon_shared", "deepseek-auto", &feat);
    *m8.radix_hashes.lock() = sig.blocks.iter().map(|k| format!("{k:032x}")).collect();

    let u8 = spawn_rich_mock(Arc::clone(&m8)).await;
    let u4 = spawn_rich_mock(Arc::clone(&m4)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![
            mk_backend_cfg("b8c", u8, 32, None),
            mk_backend_cfg("b4c", u4, 16, None),
        ],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    state.registry.poll_once().await;
    let client = make_client();

    // Turn 1: Radix digest hit directly on b8c
    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt_json.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b8c");
    assert_eq!(r1.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "radix_digest_hit");
    assert_eq!(r1.headers().get("x-g2m-prefix-source").unwrap().to_str().unwrap(), "radix_digest");

    // Turn 2: b8c KV jumps to 94% (>=90%) -> MUST overflow unconditionally to b4c!
    *m8.kv_util_r1.lock() = 0.94;
    state.registry.poll_once().await;
    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt_json.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b4c");
    assert_eq!(r2.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "kv_overflow");
    assert_eq!(r2.headers().get("x-g2m-overflow-from").unwrap().to_str().unwrap(), "b8c");

    // Turn 3: b8c KV cools down, but /ready returns 503 -> MUST overflow with ready_overflow!
    *m8.kv_util_r1.lock() = 0.30;
    m8.ready_ok.store(false, Ordering::SeqCst);
    state.registry.poll_once().await;
    let r3 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt_json.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    assert_eq!(r3.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b4c");
    assert_eq!(r3.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "ready_overflow");

    // Verify Prometheus gateway_route_overflow_total recorded both kv_overflow & ready_overflow
    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("gateway_route_overflow_total"));
    assert!(metrics_txt.contains("reason=\"kv_overflow\""));
    assert!(metrics_txt.contains("reason=\"ready_overflow\""));
}

#[tokio::test]
async fn test_anthropic_messages_and_openai_responses_end_to_end() {
    let mock = Arc::new(RichMockBackend::default());
    *mock.mode.lock() = "rich_thinking_and_tool".into();
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: true,
            trusted_lan_anonymous: false,
            tenants: vec![TenantConfig {
                tenant_id: "claude_dev".into(),
                token_sha256: Some(sha256_hex(b"secret-anthropic-key")),
                api_key_env: None,
                tier: "interactive".into(),
                max_priority: Priority::Interactive,
                max_queue: 16,
                allowed_models: vec!["*".into()],
                allowed_subtenants: vec![],
                allow_cloud: false,
            }],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 8, None)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    // 1. Anthropic non-streaming via x-api-key
    let anth_body = json!({
        "model": "dsv41",
        "max_tokens": 1024,
        "thinking": {"type": "enabled", "budget_tokens": 256},
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
    });
    let r_anth = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .header("x-api-key", "secret-anthropic-key")
                .header("anthropic-version", "2023-06-01")
                .body(Full::new(Bytes::from(anth_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_anth.status(), StatusCode::OK);
    let anth_json: Value = serde_json::from_slice(&r_anth.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(anth_json["type"], json!("message"));
    assert_eq!(anth_json["stop_reason"], json!("tool_use"));
    assert_eq!(anth_json["content"][0]["type"], json!("thinking"));
    assert_eq!(anth_json["content"][1]["type"], json!("text"));
    assert_eq!(anth_json["content"][2]["type"], json!("tool_use"));
    assert_eq!(anth_json["content"][2]["name"], json!("get_weather"));
    assert_eq!(anth_json["usage"]["input_tokens"], json!(48));
    assert_eq!(anth_json["usage"]["cache_read_input_tokens"], json!(40));

    // 2. Anthropic streaming SSE
    let mut anth_stream_body = anth_body.clone();
    anth_stream_body["stream"] = json!(true);
    let r_anth_s = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .header("x-api-key", "secret-anthropic-key")
                .body(Full::new(Bytes::from(anth_stream_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_anth_s.status(), StatusCode::OK);
    assert_eq!(r_anth_s.headers().get("cache-control").unwrap().to_str().unwrap(), "no-cache");
    assert_eq!(r_anth_s.headers().get("x-accel-buffering").unwrap().to_str().unwrap(), "no");
    let sse_anth = String::from_utf8(r_anth_s.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sse_anth.contains("event: message_start"));
    assert!(sse_anth.contains("thinking_delta"));
    assert!(sse_anth.contains("text_delta"));
    assert!(sse_anth.contains("input_json_delta"));
    assert!(sse_anth.contains("event: message_delta"));
    assert!(sse_anth.contains("event: message_stop"));

    // 3. Anthropic malformed request -> fail-closed 400 with Anthropic error envelope
    let r_bad = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .header("x-api-key", "secret-anthropic-key")
                .body(Full::new(Bytes::from(json!({"model": "dsv41"}).to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);
    let bad_json: Value = serde_json::from_slice(&r_bad.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(bad_json["type"], json!("error"));
    assert_eq!(bad_json["error"]["type"], json!("invalid_request_error"));

    // 4. OpenAI Responses non-streaming
    let resp_body = json!({
        "model": "dsv41",
        "instructions": "Be brief",
        "input": "Weather in Tokyo?",
        "reasoning": {"effort": "medium"}
    });
    let r_resp = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer secret-anthropic-key")
                .body(Full::new(Bytes::from(resp_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_resp.status(), StatusCode::OK);
    let rj: Value = serde_json::from_slice(&r_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(rj["object"], json!("response"));
    assert_eq!(rj["status"], json!("completed"));
    assert_eq!(rj["output"][0]["type"], json!("reasoning"));
    assert_eq!(rj["output"][1]["type"], json!("message"));
    assert_eq!(rj["output"][2]["type"], json!("function_call"));
    assert_eq!(rj["usage"]["total_tokens"], json!(110));

    // 5. OpenAI Responses streaming SSE
    let mut resp_stream_body = resp_body.clone();
    resp_stream_body["stream"] = json!(true);
    let r_resp_s = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer secret-anthropic-key")
                .body(Full::new(Bytes::from(resp_stream_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_resp_s.status(), StatusCode::OK);
    assert_eq!(r_resp_s.headers().get("cache-control").unwrap().to_str().unwrap(), "no-cache");
    assert_eq!(r_resp_s.headers().get("x-accel-buffering").unwrap().to_str().unwrap(), "no");
    let sse_resp = String::from_utf8(r_resp_s.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sse_resp.contains("event: response.created"));
    assert!(sse_resp.contains("event: response.reasoning_text.delta"));
    assert!(sse_resp.contains("event: response.output_text.delta"));
    assert!(sse_resp.contains("event: response.function_call_arguments.delta"));
    assert!(sse_resp.contains("event: response.completed"));

    // 6. OpenAI Responses malformed input -> fail-closed 400
    let r_resp_bad = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer secret-anthropic-key")
                .body(Full::new(Bytes::from(json!({"model": "dsv41", "input": []}).to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_resp_bad.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_client_disconnect_propagates_cancel_and_releases_upstream_slot() {
    let mock = Arc::new(RichMockBackend::default());
    *mock.mode.lock() = "infinite_cancel_probe".into();
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    let body = json!({
        "model": "dsv41",
        "max_tokens": 512,
        "stream": true,
        "messages": [{"role": "user", "content": "stream forever"}]
    });
    let mut resp = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Read just the first chunk, then immediately drop response (simulating client disconnect)
    let first = resp.body_mut().frame().await.unwrap().unwrap();
    assert!(first.into_data().is_ok());
    drop(resp);

    // Wait up to 800ms for TCP close -> gateway Stream drop -> upstream socket close -> mock Drop
    let deadline = Instant::now() + Duration::from_millis(800);
    while Instant::now() < deadline {
        if mock.cancelled_streams.load(Ordering::SeqCst) >= 1
            && mock.active_streams.load(Ordering::SeqCst) == 0
            && state.scheduler.global_inflight_count() == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    assert_eq!(mock.active_streams.load(Ordering::SeqCst), 0, "upstream slot must be released");
    assert!(
        mock.cancelled_streams.load(Ordering::SeqCst) >= 1,
        "upstream stream must observe disconnect cancellation"
    );
    assert_eq!(state.scheduler.global_inflight_count(), 0);
    assert_eq!(
        state.registry.get("b1").unwrap().snapshot(0).gw_dispatched_inflight,
        0
    );

    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("g2m_gw_client_disconnects_total"));
}

fn encode_base64_for_test(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    let mut i = 0;
    while i < data.len() {
        let b0 = data[i];
        let b1 = if i + 1 < data.len() { data[i + 1] } else { 0 };
        let b2 = if i + 2 < data.len() { data[i + 2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < data.len() {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < data.len() {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

#[tokio::test]
async fn test_radix_digest_404_legacy_fallback_bloom_filter_and_queue_overflow() {
    // Part A: Legacy 404 backend explicitly reports local_lru_fallback + sticky hit on turn 2
    let legacy = Arc::new(RichMockBackend::default());
    legacy.radix_supported.store(false, Ordering::SeqCst);
    let u_leg = spawn_rich_mock(Arc::clone(&legacy)).await;

    let cfg_leg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("legacy-4c", u_leg, 16, None)],
    };
    let (gw_leg, st_leg) = spawn_gateway(cfg_leg).await;
    st_leg.registry.poll_once().await;
    let client = make_client();

    let prompt = json!({
        "model": "dsv41",
        "messages": [{"role": "user", "content": "legacy fallback prefix ".repeat(30)}]
    });
    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_leg}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r1.headers().get("x-g2m-prefix-source").unwrap().to_str().unwrap(),
        "local_lru_fallback"
    );

    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_leg}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(
        r2.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(),
        "sticky_hit"
    );
    assert_eq!(
        r2.headers().get("x-g2m-prefix-source").unwrap().to_str().unwrap(),
        "local_lru_fallback"
    );

    let m_leg = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw_leg}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(m_leg.contains("fallback_local_lru_unsupported"));
    assert!(m_leg.contains("g2m_gw_backend_radix_digest_supported{backend=\"legacy-4c\"} 0"));

    // Part B: Bloom-filter-only /v1/radix_digest + queue saturation overflow to peer
    let b_bloom = Arc::new(RichMockBackend::default());
    let b_peer = Arc::new(RichMockBackend::default());
    b_bloom.radix_supported.store(true, Ordering::SeqCst);
    b_peer.radix_supported.store(true, Ordering::SeqCst);

    let feat = extract_request_features(&prompt);
    let sig = compute_prefix_blocks("anon_shared", "dsv41", &feat);
    let mut bf = RadixBloomFilter::new(1024, 4).unwrap();
    for k in &sig.blocks {
        bf.insert(*k);
    }
    *b_bloom.radix_bloom_b64.lock() = Some((encode_base64_for_test(&bf.bits), bf.num_bits, bf.num_hashes));

    let u_bf = spawn_rich_mock(Arc::clone(&b_bloom)).await;
    let u_pr = spawn_rich_mock(Arc::clone(&b_peer)).await;
    let cfg_bf = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![
            mk_backend_cfg("b-bloom", u_bf, 4, None),
            mk_backend_cfg("b-peer", u_pr, 4, None),
        ],
    };
    let (gw_bf, st_bf) = spawn_gateway(cfg_bf).await;
    st_bf.registry.poll_once().await;

    // Bloom-only hit routes to b-bloom
    let rb1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_bf}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rb1.status(), StatusCode::OK);
    assert_eq!(rb1.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b-bloom");
    assert_eq!(rb1.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "radix_digest_hit");

    // Saturate b-bloom concurrency (4/4) -> MUST overflow to b-peer with queue_overflow!
    b_bloom.active_requests_report.store(4, Ordering::SeqCst);
    st_bf.registry.poll_once().await;
    let rb2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_bf}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rb2.status(), StatusCode::OK);
    assert_eq!(rb2.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b-peer");
    assert_eq!(rb2.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "queue_overflow");
    assert_eq!(rb2.headers().get("x-g2m-overflow-from").unwrap().to_str().unwrap(), "b-bloom");
}

#[tokio::test]
async fn test_protocols_premature_eof_idle_timeout_and_multi_tool_calls() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig {
            connect_timeout_ms: 1000,
            ttft_timeout_ms: 1000,
            stream_idle_timeout_ms: 120,
            non_stream_timeout_ms: 2000,
            keepalive_interval_ms: 500,
        },
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    let anth_stream = json!({
        "model": "dsv41",
        "max_tokens": 256,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let resp_stream = json!({
        "model": "dsv41",
        "stream": true,
        "input": "hi"
    })
    .to_string();

    // 1. Post-commit premature EOF on Anthropic & Responses must emit explicit error (never fake stop/completed)
    *mock.mode.lock() = "post_commit_eof".into();
    let ra = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(anth_stream.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let sa = String::from_utf8(ra.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sa.contains("event: error"));
    assert!(!sa.contains("event: message_stop"));

    let rr = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(resp_stream.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let sr = String::from_utf8(rr.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sr.contains("event: response.failed"));
    assert!(!sr.contains("event: response.completed"));

    // 2. Post-commit idle timeout on Anthropic & Responses
    *mock.mode.lock() = "stalled_after_first_token".into();
    let ra_to = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(anth_stream.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let sa_to = String::from_utf8(ra_to.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sa_to.contains("event: error"));
    assert!(sa_to.contains("stalled"));
    assert!(!sa_to.contains("event: message_stop"));

    let rr_to = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(resp_stream.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let sr_to = String::from_utf8(rr_to.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sr_to.contains("event: response.failed"));
    assert!(sr_to.contains("stream_idle_timeout"));

    // 3. Multiple parallel tool calls streamed cleanly through both protocols
    *mock.mode.lock() = "multi_tool_stream".into();
    let ra_mt = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(anth_stream)))
                .unwrap(),
        )
        .await
        .unwrap();
    let sa_mt = String::from_utf8(ra_mt.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sa_mt.contains("\"name\":\"fn_a\""));
    assert!(sa_mt.contains("\"name\":\"fn_b\""));
    assert!(sa_mt.contains("\"stop_reason\":\"tool_use\""));
    assert!(sa_mt.contains("event: message_stop"));

    let rr_mt = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/responses"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(resp_stream)))
                .unwrap(),
        )
        .await
        .unwrap();
    let sr_mt = String::from_utf8(rr_mt.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sr_mt.contains("\"name\":\"fn_a\""));
    assert!(sr_mt.contains("\"name\":\"fn_b\""));
    assert!(sr_mt.contains("event: response.completed"));
}

#[tokio::test]
async fn test_large_body_above_2mib_succeeds_and_over_cap_returns_json_413() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let mut b1 = mk_backend_cfg("b1", url, 4, None);
    b1.max_model_len = Some(1_048_576); // 1M context window (matches DSV4.1 Gaudi2)
    let cfg = GatewayConfig {
        server: ServerConfig {
            max_body_bytes: 4 * 1024 * 1024, // 4 MiB (> Axum's hidden 2 MiB default!)
            ..Default::default()
        },
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![b1],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    // 1. 2.5 MiB body MUST succeed (was previously broken by Axum's 2 MiB DefaultBodyLimit)
    let big_2_5m = "a".repeat(2_600_000);
    let ok_body = json!({
        "model": "dsv41",
        "messages": [{"role": "user", "content": big_2_5m}]
    })
    .to_string();
    assert!(ok_body.len() > 2 * 1024 * 1024);
    let r_ok = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(ok_body)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK, "2.5 MiB body under 4 MiB cap must succeed");

    // 2. 4.5 MiB body MUST fail with protocol-native JSON 413 + X-Request-Id
    let too_big = "b".repeat(4_600_000);
    let over_body = json!({
        "model": "dsv41",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": too_big}]
    })
    .to_string();
    let r_413 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .header("x-request-id", "req-413-check")
                .body(Full::new(Bytes::from(over_body)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_413.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        r_413.headers().get("x-request-id").unwrap().to_str().unwrap(),
        "req-413-check"
    );
    let j413: Value =
        serde_json::from_slice(&r_413.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j413["type"], json!("error"));
    assert_eq!(j413["error"]["type"], json!("request_too_large"));
}

#[tokio::test]
async fn test_auth_precheck_returns_401_before_schema_400_and_records_metrics() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: true,
            trusted_lan_anonymous: false,
            tenants: vec![TenantConfig {
                tenant_id: "t1".into(),
                token_sha256: Some(sha256_hex(b"valid-secret")),
                api_key_env: None,
                tier: "interactive".into(),
                max_priority: Priority::Interactive,
                max_queue: 8,
                allowed_models: vec!["*".into()],
                allowed_subtenants: vec![],
                allow_cloud: false,
            }],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    // Unauthenticated invalid JSON MUST get 401 (NOT 400!)
    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from("{not valid json")))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::UNAUTHORIZED);

    // Case-insensitive BEARER scheme works
    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .header("authorization", "BEARER valid-secret")
                .body(Full::new(Bytes::from(
                    json!({"model": "dsv41", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);

    // Verify 401 was recorded in both requests_total and protocol_requests_total
    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_txt.contains("status=\"401\""));
    assert!(metrics_txt.contains("g2m_gw_protocol_requests_total{protocol=\"anthropic_messages\",stream=\"unknown\",status=\"401\"} 1"));
}

#[tokio::test]
async fn test_idle_timeout_defeats_empty_delta_and_keepalive_spam_and_emits_gw_keepalives() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig {
            connect_timeout_ms: 1000,
            ttft_timeout_ms: 1000,
            stream_idle_timeout_ms: 140,
            non_stream_timeout_ms: 2000,
            keepalive_interval_ms: 40,
        },
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();
    let chat_body = json!({"model": "dsv41", "stream": true, "messages": [{"role": "user", "content": "go"}]}).to_string();

    // 1. Empty delta spam (`content: ""` every 25ms) MUST NOT reset idle timer -> aborts with stream_idle_timeout
    *mock.mode.lock() = "empty_delta_spam".into();
    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(chat_body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let s1 = String::from_utf8(r1.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(s1.contains("first"));
    assert!(
        s1.contains(STREAM_IDLE_TIMEOUT_SSE_FRAME.trim()),
        "empty delta spam must still hit idle timeout: {s1}"
    );

    // 2. High-frequency `: keepalive` spam (every 12ms) on Passthrough MUST still hit idle timeout
    *mock.mode.lock() = "keepalive_spam".into();
    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(chat_body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    let s2 = String::from_utf8(r2.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(s2.contains("first"));
    assert!(
        s2.contains(STREAM_IDLE_TIMEOUT_SSE_FRAME.trim()),
        "keepalive spam must still hit idle timeout on Passthrough: {s2}"
    );

    // 3. Slow pause (95ms < 140ms idle, > 40ms keepalive_interval_ms) emits gateway keepalives & succeeds!
    *mock.mode.lock() = "slow_with_gateway_keepalive".into();
    let r3 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(chat_body)))
                .unwrap(),
        )
        .await
        .unwrap();
    let s3 = String::from_utf8(r3.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(s3.contains(": keepalive"), "gateway must emit keepalive during quiet gap: {s3}");
    assert!(s3.contains("world") && s3.contains("[DONE]"));

    let anth_body = json!({
        "model": "dsv41", "max_tokens": 64, "stream": true,
        "messages": [{"role": "user", "content": "go"}]
    })
    .to_string();
    let r4 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(anth_body)))
                .unwrap(),
        )
        .await
        .unwrap();
    let s4 = String::from_utf8(r4.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(s4.contains("event: ping"), "Anthropic stream must emit ping keepalive: {s4}");
    assert!(s4.contains("event: message_stop"));
}

#[tokio::test]
async fn test_precommit_sse_drop_fails_over_to_peer_and_ready_timeout_fails_closed() {
    let m_bad = Arc::new(RichMockBackend::default());
    *m_bad.mode.lock() = "pre_commit_drop".into();
    let m_good = Arc::new(RichMockBackend::default());
    *m_good.mode.lock() = "ok".into();

    let u_bad = spawn_rich_mock(Arc::clone(&m_bad)).await;
    let u_good = spawn_rich_mock(Arc::clone(&m_good)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig {
            probe_timeout_ms: 200,
            ..Default::default()
        },
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            backoff_ms: vec![10],
            restart_buffer_max_ms: 1000,
            ..Default::default()
        },
        timeouts: TimeoutConfig::default(),
        backends: vec![
            mk_backend_cfg("b_bad", u_bad, 4, None),
            mk_backend_cfg("b_good", u_good, 4, None),
        ],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    // 1. Even if WRH picks b_bad first (pre_commit_drop), gateway excludes b_bad and fails over cleanly to b_good!
    for i in 0..4 {
        let body = json!({
            "model": "dsv41",
            "stream": true,
            "messages": [{"role": "user", "content": format!("failover probe {i}")}]
        })
        .to_string();
        let resp = client
            .request(
                Request::builder()
                    .method("POST")
                    .uri(format!("{gw}/v1/chat/completions"))
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(body)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b_good");
        let txt = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(txt.contains("[DONE]"));
    }

    // 2. /ready probe timeout (delay 400ms > 200ms probe_timeout_ms) MUST fail closed (ready_ok = false)!
    m_bad.ready_delay_ms.store(400, Ordering::SeqCst);
    state.registry.poll_once().await;
    let snap_bad = state.registry.get("b_bad").unwrap().snapshot(0);
    assert!(
        !snap_bad.ready_ok && !snap_bad.healthy,
        "/ready timeout must fail closed, not silently treat backend as ready"
    );
}

#[tokio::test]
async fn test_streaming_4xx_label_and_stream_usage_cached_ratio_feedback() {
    let mock = Arc::new(RichMockBackend::default());
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 8, None)],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    let stream_body = json!({
        "model": "dsv41",
        "stream": true,
        "messages": [{"role": "user", "content": "streaming prefix decay check ".repeat(20)}]
    });
    let feat = extract_request_features(&stream_body);
    let sig = compute_prefix_blocks("anon_shared", "dsv41", &feat);

    // 1. Streaming request hitting upstream 400 MUST record stream="true", NOT stream="false"
    *mock.mode.lock() = "upstream_400".into();
    let r400 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(stream_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r400.status(), StatusCode::BAD_REQUEST);
    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        metrics_txt.contains("g2m_gw_protocol_requests_total{protocol=\"openai_chat\",stream=\"true\",status=\"400\"} 1"),
        "streaming 4xx must keep stream=\"true\": {metrics_txt}"
    );
    assert!(
        !metrics_txt.contains("g2m_gw_protocol_requests_total{protocol=\"openai_chat\",stream=\"false\",status=\"400\"}"),
        "streaming 4xx must not mislabel stream=\"false\""
    );

    // 2. Cold streaming symmetry check: Request 1 (cold, cached_tokens=0) creates entry with
    //    streak=0; Request 2 (1st warm miss) stays sticky (streak=1); Request 3 (2nd warm miss) decays!
    let cold_body = json!({
        "model": "dsv41",
        "stream": true,
        "messages": [{"role": "user", "content": "cold streaming symmetry prefix ".repeat(20)}]
    });
    let cold_feat = extract_request_features(&cold_body);
    let cold_sig = compute_prefix_blocks("anon_shared", "dsv41", &cold_feat);
    *mock.mode.lock() = "stream_cached_zero".into();
    for step in 1..=3 {
        let r = client
            .request(
                Request::builder()
                    .method("POST")
                    .uri(format!("{gw}/v1/chat/completions"))
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(cold_body.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let _ = r.into_body().collect().await.unwrap();
        let matched = state
            .prefix_table
            .lookup_backend_blocks(&cold_sig.tenant_blocks, "b1", Instant::now());
        if step < 3 {
            assert!(
                matched > 0,
                "cold streaming request + {} warm miss(es) must remain sticky (symmetric with non-streaming)",
                step - 1
            );
        } else {
            assert_eq!(
                matched, 0,
                "cold streaming + 2 consecutive warm cached_tokens=0 misses must decay affinity"
            );
        }
    }

    // 3. Streaming high cached_tokens keeps affinity warm, then 2 warm misses decay it
    *mock.mode.lock() = "stream_cached_hit".into();
    let r_hit = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(stream_body.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_hit.status(), StatusCode::OK);
    let _ = r_hit.into_body().collect().await.unwrap();
    assert!(
        state
            .prefix_table
            .lookup_backend_blocks(&sig.tenant_blocks, "b1", Instant::now())
            > 0,
        "warm streaming hit must remain present in PrefixAffinityTable"
    );

    // 3. Two consecutive streaming requests reporting cached_tokens=0 MUST decay affinity!
    *mock.mode.lock() = "stream_cached_zero".into();
    for _ in 0..2 {
        let r_miss = client
            .request(
                Request::builder()
                    .method("POST")
                    .uri(format!("{gw}/v1/chat/completions"))
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(stream_body.to_string())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_miss.status(), StatusCode::OK);
        let _ = r_miss.into_body().collect().await.unwrap();
    }
    assert_eq!(
        state
            .prefix_table
            .lookup_backend_blocks(&sig.tenant_blocks, "b1", Instant::now()),
        0,
        "2 consecutive streaming cached_tokens=0 feedbacks must decay evicted prefix"
    );
}

#[tokio::test]
async fn test_precommit_client_disconnect_records_metric_and_releases_slots() {
    let mock = Arc::new(RichMockBackend::default());
    *mock.mode.lock() = "precommit_hang_cancel".into();
    let url = spawn_rich_mock(Arc::clone(&mock)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig {
            connect_timeout_ms: 1000,
            ttft_timeout_ms: 5000,
            stream_idle_timeout_ms: 5000,
            non_stream_timeout_ms: 5000,
            keepalive_interval_ms: 500,
        },
        backends: vec![mk_backend_cfg("b1", url, 4, None)],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    let body = json!({
        "model": "dsv41",
        "max_tokens": 128,
        "stream": true,
        "messages": [{"role": "user", "content": "slow prefill"}]
    })
    .to_string();

    // Start request and abort it while gateway is still in pre-commit TTFT wait!
    let req_fut = client.request(
        Request::builder()
            .method("POST")
            .uri(format!("{gw}/v1/messages"))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))
            .unwrap(),
    );
    let aborted = tokio::time::timeout(Duration::from_millis(90), req_fut).await;
    assert!(
        aborted.is_err(),
        "request should still be in pre-commit wait when client disconnects"
    );

    let deadline = Instant::now() + Duration::from_millis(800);
    while Instant::now() < deadline {
        if mock.cancelled_streams.load(Ordering::SeqCst) >= 1
            && mock.active_streams.load(Ordering::SeqCst) == 0
            && state.scheduler.global_inflight_count() == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    assert_eq!(mock.active_streams.load(Ordering::SeqCst), 0);
    assert!(mock.cancelled_streams.load(Ordering::SeqCst) >= 1);
    assert_eq!(state.scheduler.global_inflight_count(), 0);
    assert_eq!(
        state.registry.get("b1").unwrap().snapshot(0).gw_dispatched_inflight,
        0
    );

    let metrics_txt = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        metrics_txt.contains("g2m_gw_client_disconnects_total{protocol=\"anthropic_messages\",backend=\"b1\"} 1"),
        "pre-commit client disconnect must increment g2m_gw_client_disconnects_total: {metrics_txt}"
    );
}

#[tokio::test]
async fn test_stalled_503_body_failover_nonstream_disconnect_500_and_503_shed_metrics() {
    // Part A: Stalled 503 error body MUST time out cleanly and fail over to healthy peer
    let m_stall = Arc::new(RichMockBackend::default());
    *m_stall.mode.lock() = "stalled_503_body".into();
    let m_good = Arc::new(RichMockBackend::default());
    *m_good.mode.lock() = "ok".into();

    let u_stall = spawn_rich_mock(Arc::clone(&m_stall)).await;
    let u_good = spawn_rich_mock(Arc::clone(&m_good)).await;

    let cfg_failover = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            backoff_ms: vec![10],
            restart_buffer_max_ms: 2000,
            ..Default::default()
        },
        timeouts: TimeoutConfig {
            connect_timeout_ms: 1000,
            ttft_timeout_ms: 250,
            stream_idle_timeout_ms: 500,
            non_stream_timeout_ms: 250,
            keepalive_interval_ms: 500,
        },
        backends: vec![
            mk_backend_cfg("b_stall", u_stall, 4, None),
            mk_backend_cfg("b_good", u_good, 4, None),
        ],
    };
    let (gw_fo, st_fo) = spawn_gateway(cfg_failover).await;
    let client = make_client();

    for i in 0..4 {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": format!("stalled 503 probe {i}")}]
        })
        .to_string();
        let t0 = Instant::now();
        let resp = client
            .request(
                Request::builder()
                    .method("POST")
                    .uri(format!("{gw_fo}/v1/chat/completions"))
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(body)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), "b_good");
        assert!(
            t0.elapsed() < Duration::from_millis(1200),
            "stalled 503 body must time out quickly and fail over, took {:?}",
            t0.elapsed()
        );
    }
    assert_eq!(st_fo.scheduler.global_inflight_count(), 0);
    assert_eq!(
        st_fo.registry.get("b_stall").unwrap().snapshot(0).gw_dispatched_inflight,
        0
    );

    // Part B: Non-streaming mid-body disconnect records client_disconnects_total + releases slots,
    //         upstream 500 on /v1/messages maps to Anthropic `api_error`,
    //         delayed usage chunk after finish_reason disconnect does NOT falsely count as disconnect!
    let m_single = Arc::new(RichMockBackend::default());
    let u_single = spawn_rich_mock(Arc::clone(&m_single)).await;
    let cfg_single = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            max_retry_body_bytes: 32, // forces can_retry=false for larger requests in Part C
            restart_buffer_max_ms: 500,
            ..Default::default()
        },
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", u_single.clone(), 4, None)],
    };
    let (gw_s, st_s) = spawn_gateway(cfg_single).await;

    // B1: Non-streaming mid-body disconnect
    *m_single.mode.lock() = "nonstream_body_hang_cancel".into();
    let ns_fut = client.request(
        Request::builder()
            .method("POST")
            .uri(format!("{gw_s}/v1/responses"))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                json!({"model": "dsv41", "input": "slow nonstream"}).to_string(),
            )))
            .unwrap(),
    );
    assert!(tokio::time::timeout(Duration::from_millis(90), ns_fut).await.is_err());
    let dl = Instant::now() + Duration::from_millis(800);
    while Instant::now() < dl {
        if m_single.cancelled_streams.load(Ordering::SeqCst) >= 1
            && m_single.active_streams.load(Ordering::SeqCst) == 0
            && st_s.scheduler.global_inflight_count() == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(m_single.active_streams.load(Ordering::SeqCst), 0);
    assert_eq!(st_s.scheduler.global_inflight_count(), 0);

    // B2: Upstream 500 on /v1/messages maps to Anthropic `api_error` (not `invalid_request_error`)
    *m_single.mode.lock() = "upstream_500".into();
    let r500_anth = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_s}/v1/messages"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    json!({"model": "dsv41", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r500_anth.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let j500: Value = serde_json::from_slice(&r500_anth.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j500["type"], json!("error"));
    assert_eq!(j500["error"]["type"], json!("api_error"));

    // B3: Client disconnects right after receiving `finish_reason: "stop"` before delayed `usage`
    //     chunk -> MUST NOT increment client_disconnects_total and MUST free slots!
    *m_single.mode.lock() = "delayed_usage_after_finish".into();
    let mut r_du = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_s}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    json!({"model": "dsv41", "stream": true, "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_du.status(), StatusCode::OK);
    let first_du = r_du.body_mut().frame().await.unwrap().unwrap().into_data().unwrap();
    assert!(String::from_utf8_lossy(&first_du).contains("finish_reason"));
    drop(r_du);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(st_s.scheduler.global_inflight_count(), 0);

    // B4: Non-retryable 503 draining shed (body > 32B max_retry_body_bytes) MUST NOT increment shed_429_total
    let m_metrics = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw_s}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        m_metrics.contains("g2m_gw_client_disconnects_total{protocol=\"openai_responses\",backend=\"b1\"} 1"),
        "non-stream disconnect must record client_disconnects_total=1: {m_metrics}"
    );
    assert!(
        !m_metrics.contains("g2m_gw_client_disconnects_total{protocol=\"openai_chat\""),
        "disconnect after finish_reason must not falsely increment client_disconnects_total: {m_metrics}"
    );

    // Part C: build_request_failed 500 metric reconciliation + 503 shed does NOT increment shed_429_total
    const BAD_KEY_ENV: &str = "G2M_TEST_INVALID_CRLF_API_KEY_E2E";
    std::env::set_var(BAD_KEY_ENV, "bad\r\nheader-value");
    let mut b_badhdr = mk_backend_cfg("b_badhdr", u_single, 4, None);
    b_badhdr.api_key_env = Some(BAD_KEY_ENV.to_string());
    let cfg_500 = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            max_retry_body_bytes: 16,
            ..Default::default()
        },
        timeouts: TimeoutConfig::default(),
        backends: vec![b_badhdr],
    };
    let (gw_500, st_500) = spawn_gateway(cfg_500).await;

    let r_build500 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_500}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    json!({"model": "dsv41", "messages": [{"role": "user", "content": "trigger bad header"}]}).to_string(),
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    std::env::remove_var(BAD_KEY_ENV);
    assert_eq!(r_build500.status(), StatusCode::INTERNAL_SERVER_ERROR);

    // Saturate backend (4/4) so a non-retryable request (>16B) queues in scheduler.acquire,
    // then mark backend draining mid-wait so scheduler.acquire returns ShedError{status=503}!
    // This hits the exact Err(shed) branch and proves 503 NEVER increments g2m_gw_shed_429_total.
    let mut guards = Vec::new();
    for _ in 0..4 {
        guards.push(st_500.registry.acquire_inflight("b_badhdr").unwrap());
    }
    let st_500_bg = Arc::clone(&st_500);
    let drain_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        st_500_bg.registry.mark_draining("b_badhdr");
        st_500_bg.scheduler.notify_waiters();
    });
    let r_503 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_500}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    json!({"model": "dsv41", "messages": [{"role": "user", "content": "non retryable draining payload"}]}).to_string(),
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    drain_task.await.unwrap();
    drop(guards);
    assert_eq!(r_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r_503.headers().get("x-g2m-retry-reason").unwrap().to_str().unwrap(),
        "backend_draining_or_open"
    );

    let m500 = String::from_utf8(
        client
            .request(Request::builder().uri(format!("{gw_500}/metrics")).body(Full::new(Bytes::new())).unwrap())
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        m500.contains("g2m_gw_requests_total{model=\"dsv41\",backend=\"b_badhdr\",tenant=\"anon_shared\",priority=\"interactive\",status=\"500\"} 1"),
        "build_request_failed must record requests_total status=500: {m500}"
    );
    assert!(
        m500.contains("g2m_gw_requests_total{model=\"dsv41\",backend=\"b_badhdr\",tenant=\"anon_shared\",priority=\"interactive\",status=\"503\"} 1"),
        "draining shed must record requests_total status=503: {m500}"
    );
    assert!(
        m500.contains("g2m_gw_protocol_requests_total{protocol=\"openai_chat\",stream=\"false\",status=\"500\"} 1"),
        "build_request_failed must record protocol_requests_total status=500: {m500}"
    );
    assert!(
        !m500.contains("g2m_gw_shed_429_total{"),
        "HTTP 503 draining shed must NOT increment g2m_gw_shed_429_total: {m500}"
    );
}

#[tokio::test]
async fn test_radix_digest_bloom_stride_probe_hits_16k_prefix_after_16k_append() {
    use g2m_gateway::discovery::MAX_RADIX_PROBE_STEPS;
    use g2m_gateway::prefix_index::wrh_score;

    let sys_16k = "system-archive-entry-block ".repeat(2700);
    let user_16k = "appended-continuation-turn ".repeat(2700);

    let prefix_prompt = json!({
        "model": "dsv41",
        "messages": [{"role": "system", "content": sys_16k}]
    });
    let full_prompt = json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": sys_16k},
            {"role": "user", "content": user_16k}
        ]
    });

    let prefix_feat = extract_request_features(&prefix_prompt);
    let full_feat = extract_request_features(&full_prompt);
    let prefix_sig = compute_prefix_blocks("anon_shared", "dsv41", &prefix_feat);
    let full_sig = compute_prefix_blocks("anon_shared", "dsv41", &full_feat);

    assert!(
        prefix_sig.blocks.len() >= 64,
        "expected >=16K cached prefix (>=64 blocks), got {}",
        prefix_sig.blocks.len()
    );
    assert!(
        full_sig.blocks.len() - prefix_sig.blocks.len() >= 64,
        "expected >=16K appended tail (>=64 blocks), got {}",
        full_sig.blocks.len() - prefix_sig.blocks.len()
    );
    assert!(
        full_sig.blocks.starts_with(&prefix_sig.blocks),
        "message boundary anchor must keep cached prefix aligned inside full prompt"
    );

    // Put the live Bloom digest on the WRH LOSER so the router can ONLY pick it via stride hit.
    let s_a = wrh_score(full_sig.anchor_key, "b-alpha", 16.0);
    let s_b = wrh_score(full_sig.anchor_key, "b-beta", 16.0);
    let (bloom_id, cold_id) = if s_a >= s_b {
        ("b-beta", "b-alpha")
    } else {
        ("b-alpha", "b-beta")
    };

    let b_bloom = Arc::new(RichMockBackend::default());
    let b_cold = Arc::new(RichMockBackend::default());
    b_bloom.radix_supported.store(true, Ordering::SeqCst);
    b_cold.radix_supported.store(true, Ordering::SeqCst);

    let (u_a, u_b) = if bloom_id == "b-alpha" {
        (
            spawn_rich_mock(Arc::clone(&b_bloom)).await,
            spawn_rich_mock(Arc::clone(&b_cold)).await,
        )
    } else {
        (
            spawn_rich_mock(Arc::clone(&b_cold)).await,
            spawn_rich_mock(Arc::clone(&b_bloom)).await,
        )
    };

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![
            mk_backend_cfg("b-alpha", u_a, 16, None),
            mk_backend_cfg("b-beta", u_b, 16, None),
        ],
    };
    let (gw, st) = spawn_gateway(cfg).await;
    st.registry.poll_once().await;
    let client = make_client();

    // Baseline check: with both live /v1/radix_digest empty, WRH selects `cold_id`.
    let r_cold = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(full_prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_cold.status(), StatusCode::OK);
    assert_eq!(
        r_cold
            .headers()
            .get("x-g2m-backend")
            .unwrap()
            .to_str()
            .unwrap(),
        cold_id
    );
    assert_eq!(
        r_cold
            .headers()
            .get("x-g2m-route-reason")
            .unwrap()
            .to_str()
            .unwrap(),
        "wrh"
    );

    // Populate ONLY the first ~16K prefix blocks into `bloom_id`'s Bloom filter (exact_hashes empty).
    let mut bf = RadixBloomFilter::new(8192, 4).unwrap();
    for &k in &prefix_sig.blocks {
        bf.insert(k);
    }
    let tail_start = full_sig.blocks.len() - MAX_RADIX_PROBE_STEPS;
    assert!(
        full_sig.blocks[tail_start..]
            .iter()
            .all(|k| !bf.contains(*k)),
        "old tail-32 scan must miss all tail blocks (RED baseline for live Bloom 16K+16K)"
    );
    *b_bloom.radix_bloom_b64.lock() =
        Some((encode_base64_for_test(&bf.bits), bf.num_bits, bf.num_hashes));
    st.registry.poll_once().await;

    // Warm check: stride anchor probe in live /v1/radix_digest Bloom flips route to `bloom_id`.
    let r_warm = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(full_prompt.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_warm.status(), StatusCode::OK);
    assert_eq!(
        r_warm
            .headers()
            .get("x-g2m-backend")
            .unwrap()
            .to_str()
            .unwrap(),
        bloom_id,
        "live Bloom stride probe must route 16K-cached+16K-appended request to affinity backend"
    );
    assert_eq!(
        r_warm
            .headers()
            .get("x-g2m-route-reason")
            .unwrap()
            .to_str()
            .unwrap(),
        "radix_digest_hit"
    );
    assert_eq!(
        r_warm
            .headers()
            .get("x-g2m-prefix-source")
            .unwrap()
            .to_str()
            .unwrap(),
        "radix_digest"
    );

    let metrics = String::from_utf8(
        client
            .request(
                Request::builder()
                    .uri(format!("{gw}/metrics"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        metrics.contains("g2m_gw_prefix_lookup_mode_total{mode=\"radix_digest_hit\"} 1"),
        "expected radix_digest_hit metric == 1, got:\n{metrics}"
    );
}

#[tokio::test]
async fn test_radix_digest_v1_keyspace_mismatch_fails_closed_and_v2_multiturn_hits() {
    use g2m_gateway::prefix_index::{apply_radix_tenant_domain_v2, wrh_score};
    use std::path::Path;

    let fx_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("gateway crate parent repo root")
        .join("tests/fixtures/radix_canon_v2_vectors.json");
    let fx: Value =
        serde_json::from_str(&std::fs::read_to_string(fx_path).unwrap()).unwrap();

    // ------------------------------------------------------------------
    // Phase 1 (RED): Legacy v1 engine (schema_version=1, no hash_scheme)
    // MUST fail closed as keyspace_mismatch — never supported/silent miss.
    // ------------------------------------------------------------------
    let legacy = Arc::new(RichMockBackend::default());
    *legacy.radix_payload_override.lock() = Some((
        None,
        fx["legacy_v1_mismatch_payloads"]["implicit_v1_no_scheme"].clone(),
    ));
    let u_leg = spawn_rich_mock(Arc::clone(&legacy)).await;
    let cfg_leg = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("legacy-e8b", u_leg, 16, None)],
    };
    let (gw_leg, st_leg) = spawn_gateway(cfg_leg).await;
    st_leg.registry.poll_once().await;
    let client = make_client();

    let t1_req = &fx["cases"]["openai_turn1"]["request"];
    let r_leg = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_leg}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(t1_req.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_leg.status(), StatusCode::OK);
    assert_eq!(
        r_leg
            .headers()
            .get("x-g2m-prefix-source")
            .unwrap()
            .to_str()
            .unwrap(),
        "local_lru_fallback"
    );

    let health_leg: Value = serde_json::from_slice(
        &client
            .request(
                Request::builder()
                    .uri(format!("{gw_leg}/health"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(
        health_leg["backends"][0]["radix_digest_status"],
        json!("keyspace_mismatch")
    );
    assert_eq!(
        health_leg["radix_digest_summary"]["keyspace_mismatch_backends"],
        json!(["legacy-e8b"])
    );
    let alerts_leg = health_leg["gateway_alerts"].as_array().unwrap();
    let mm_alert = alerts_leg
        .iter()
        .find(|a| a["code"] == json!("radix_digest_keyspace_mismatch"))
        .expect("gateway_alerts must contain radix_digest_keyspace_mismatch");
    assert_eq!(mm_alert["severity"], json!("error"));
    assert_eq!(
        mm_alert["details"][0]["actual_hash_scheme"],
        json!(HASH_SCHEME_TOKEN_SPLITMIX64_V1)
    );

    let metrics_leg = String::from_utf8(
        client
            .request(
                Request::builder()
                    .uri(format!("{gw_leg}/metrics"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_leg.contains("g2m_gw_backend_radix_digest_supported{backend=\"legacy-e8b\"} 0"));
    assert!(
        metrics_leg
            .contains("g2m_gw_backend_radix_digest_keyspace_mismatch{backend=\"legacy-e8b\"} 1")
    );
    assert!(metrics_leg.contains(
        "g2m_gw_prefix_lookup_mode_total{mode=\"fallback_local_lru_keyspace_mismatch\"} 1"
    ));

    // ------------------------------------------------------------------
    // Phase 2 (GREEN): Unified v2 keyspace populated SOLELY from Python
    // oracle JSON (zero gateway compute_prefix_blocks injection!).
    // ------------------------------------------------------------------
    let t2_req = &fx["cases"]["openai_turn2_reordered_tools_required"]["request"];
    let anth_t1_req = &fx["cases"]["anthropic_turn1_equivalent"]["request"];
    let oracle_t1_bloom_b64 = fx["cases"]["openai_turn1"]["expected_bloom_512_h4"]
        .as_str()
        .unwrap()
        .to_string();

    let anchor_hex = fx["cases"]["openai_turn1"]["expected_tenant_alpha"][0]
        .as_str()
        .unwrap();
    let _ = anchor_hex; // Sanity check fixture tenant keys remain present.

    // Pick WRH loser using tenant-separated anchor key from fixture so routing can ONLY win via live radix_digest_hit.
    let raw_t1_b0 = u128::from_str_radix(
        fx["cases"]["openai_turn1"]["expected_blocks"][0]
            .as_str()
            .unwrap(),
        16,
    )
    .unwrap();
    let anon_anchor = apply_radix_tenant_domain_v2(raw_t1_b0, "anon_shared");
    let sa = wrh_score(anon_anchor, "b-alpha", 16.0);
    let sb = wrh_score(anon_anchor, "b-beta", 16.0);
    let warm_id = if sa >= sb { "b-beta" } else { "b-alpha" };

    // Use a non-synthetic anon tenant key computed from the real fixture so WRH order is deterministic
    let b_warm = Arc::new(RichMockBackend::default());
    let b_cold = Arc::new(RichMockBackend::default());
    b_warm.radix_supported.store(true, Ordering::SeqCst);
    b_cold.radix_supported.store(true, Ordering::SeqCst);
    *b_warm.radix_payload_override.lock() = Some((
        Some(HASH_SCHEME_UTF8_CANON_V2.to_string()),
        json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "canon_spec_version": 2,
            "block_tokens": 256,
            "epoch": 12,
            "total_cached_blocks": fx["cases"]["openai_turn1"]["expected_blocks"].as_array().unwrap().len(),
            "prefix_hashes": [],
            "bloom_filter": {
                "bits_base64": oracle_t1_bloom_b64,
                "num_bits": 512,
                "num_hashes": 4,
                "hash_alg": "sha256_double_hash"
            }
        }),
    ));
    *b_cold.radix_payload_override.lock() = Some((
        Some(HASH_SCHEME_UTF8_CANON_V2.to_string()),
        json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "canon_spec_version": 2,
            "block_tokens": 256,
            "epoch": 1,
            "total_cached_blocks": 0,
            "prefix_hashes": []
        }),
    ));

    let (u_a, u_b) = if warm_id == "b-alpha" {
        (
            spawn_rich_mock(Arc::clone(&b_warm)).await,
            spawn_rich_mock(Arc::clone(&b_cold)).await,
        )
    } else {
        (
            spawn_rich_mock(Arc::clone(&b_cold)).await,
            spawn_rich_mock(Arc::clone(&b_warm)).await,
        )
    };
    let mut ba = mk_backend_cfg("b-alpha", u_a, 16, None);
    ba.models.push("deepseek-v4.1-flash-g2m-8c".into());
    let mut bb = mk_backend_cfg("b-beta", u_b, 16, None);
    bb.models.push("deepseek-v4.1-flash-g2m-8c".into());
    let cfg_v2 = GatewayConfig {
        server: ServerConfig::default(),
        auth: anon_auth(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![ba, bb],
    };
    let (gw_v2, st_v2) = spawn_gateway(cfg_v2).await;
    st_v2.registry.poll_once().await;

    // 2a. Anthropic /v1/messages Turn 1 hits warm backend via oracle Bloom
    let r_anth = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_v2}/v1/messages"))
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(Full::new(Bytes::from(anth_t1_req.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_anth.status(), StatusCode::OK);
    assert_eq!(
        r_anth
            .headers()
            .get("x-g2m-backend")
            .unwrap()
            .to_str()
            .unwrap(),
        warm_id
    );
    assert_eq!(
        r_anth
            .headers()
            .get("x-g2m-route-reason")
            .unwrap()
            .to_str()
            .unwrap(),
        "radix_digest_hit"
    );
    assert_eq!(
        r_anth
            .headers()
            .get("x-g2m-prefix-source")
            .unwrap()
            .to_str()
            .unwrap(),
        "radix_digest"
    );

    // 2b. OpenAI Turn 2 (reordered tools + tool_choice=required + model alias + tool history) hits warm backend
    let r_t2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw_v2}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(t2_req.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_t2.status(), StatusCode::OK);
    assert_eq!(
        r_t2.headers()
            .get("x-g2m-backend")
            .unwrap()
            .to_str()
            .unwrap(),
        warm_id
    );
    assert_eq!(
        r_t2.headers()
            .get("x-g2m-route-reason")
            .unwrap()
            .to_str()
            .unwrap(),
        "radix_digest_hit"
    );

    let health_v2: Value = serde_json::from_slice(
        &client
            .request(
                Request::builder()
                    .uri(format!("{gw_v2}/health"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(
        health_v2["radix_digest_summary"]["supported_fresh"],
        json!(2)
    );
    assert_eq!(
        health_v2["radix_digest_summary"]["keyspace_mismatch_backends"],
        json!([])
    );

    let metrics_v2 = String::from_utf8(
        client
            .request(
                Request::builder()
                    .uri(format!("{gw_v2}/metrics"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(
        metrics_v2.contains("g2m_gw_prefix_lookup_mode_total{mode=\"radix_digest_hit\"} 2"),
        "expected 2 oracle-backed radix_digest_hit decisions, got:\n{metrics_v2}"
    );
    assert!(
        metrics_v2.contains("g2m_gw_backend_radix_digest_keyspace_mismatch{backend=\"b-alpha\"} 0")
    );
    assert!(
        metrics_v2.contains("g2m_gw_backend_radix_digest_keyspace_mismatch{backend=\"b-beta\"} 0")
    );

    // ------------------------------------------------------------------
    // Phase 3 (RED): Header X-G2M-Hash-Scheme disagreeing with JSON body
    // MUST fail closed to probe_error (supported=0).
    // ------------------------------------------------------------------
    *b_warm.radix_payload_override.lock() = Some((
        Some(HASH_SCHEME_TOKEN_SPLITMIX64_V1.to_string()),
        json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "canon_spec_version": 2,
            "block_tokens": 256,
            "epoch": 13,
            "prefix_hashes": []
        }),
    ));
    st_v2.registry.poll_once().await;
    assert_eq!(
        st_v2.registry.get(warm_id).unwrap().snapshot(u64::MAX / 2).radix_digest_status,
        g2m_gateway::discovery::RadixDigestStatus::ProbeError
    );
}
