use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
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
use g2m_gateway::proxy::PREMATURE_EOF_SSE_FRAME;
use g2m_gateway::{build_router, AppState};

#[derive(Default)]
struct MockState {
    mode: Mutex<String>,
    attempt_counter: AtomicUsize,
    seen_tenants: Mutex<Vec<Option<String>>>,
    seen_req_ids: Mutex<Vec<Option<String>>>,
    hold_ms: AtomicUsize,
}

async fn spawn_mock_backend(mock: Arc<MockState>) -> String {
    let app = Router::new()
        .route(
            "/health",
            get(|| async {
                Json(json!({
                    "status": "ok",
                    "active_requests": 0,
                    "pending_requests": 0,
                    "prefilling_requests": 0,
                    "draining": false
                }))
            }),
        )
        .route(
            "/ready",
            get(|| async { Json(json!({"ready": true, "reason": "ok", "stalled": false})) }),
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
            post(|State(st): State<Arc<MockState>>, headers: HeaderMap, body: Bytes| async move {
                let n = st.attempt_counter.fetch_add(1, Ordering::SeqCst) + 1;
                let tenant = headers
                    .get("x-g2m-tenant")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let rid = headers
                    .get("x-request-id")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                st.seen_tenants.lock().push(tenant.clone());
                st.seen_req_ids.lock().push(rid);

                let hold = st.hold_ms.load(Ordering::SeqCst);
                if hold > 0 {
                    tokio::time::sleep(Duration::from_millis(hold as u64)).await;
                }

                let mode = st.mode.lock().clone();
                let req_json: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let is_stream = req_json.get("stream").and_then(Value::as_bool).unwrap_or(false);

                match mode.as_str() {
                    "draining" => Response::builder()
                        .status(StatusCode::SERVICE_UNAVAILABLE)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"error": {"message": "Server is shutting down", "type": "server_shutting_down"}})
                                .to_string(),
                        ))
                        .unwrap(),
                    "upstream_429_no_ra" => Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"error": {"message": "busy", "type": "rate_limit_error"}})
                                .to_string(),
                        ))
                        .unwrap(),
                    "sse_pre_commit_drop_once" => {
                        if n == 1 {
                            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                                Ok(Bytes::from(": keepalive\n\n")),
                                Ok(Bytes::from("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n")),
                            ];
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .body(Body::from_stream(stream::iter(chunks)))
                                .unwrap()
                        } else {
                            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                                Ok(Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"}}]}\n\n")),
                                Ok(Bytes::from("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                                Ok(Bytes::from("data: [DONE]\n\n")),
                            ];
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .body(Body::from_stream(stream::iter(chunks)))
                                .unwrap()
                        }
                    }
                    "sse_post_commit_drop" => {
                        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                            Ok(Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")),
                        ];
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(stream::iter(chunks)))
                            .unwrap()
                    }
                    _ => {
                        if is_stream {
                            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                                Ok(Bytes::from("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")),
                                Ok(Bytes::from("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")),
                                Ok(Bytes::from("data: [DONE]\n\n")),
                            ];
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "text/event-stream")
                                .body(Body::from_stream(stream::iter(chunks)))
                                .unwrap()
                        } else {
                            Json(json!({
                                "id": format!("cmpl-{n}"),
                                "object": "chat.completion",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 80}},
                                "seen_tenant": tenant
                            }))
                            .into_response()
                        }
                    }
                }
            }),
        )
        .with_state(mock);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn mk_backend_cfg(id: &str, url: String, max_conc: usize) -> BackendConfig {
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
        peer_shm_group: Some("local".into()),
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

#[tokio::test]
async fn test_503_draining_failover() {
    let m_a = Arc::new(MockState::default());
    *m_a.mode.lock() = "draining".into();
    let m_b = Arc::new(MockState::default());
    *m_b.mode.lock() = "ok".into();

    let url_a = spawn_mock_backend(Arc::clone(&m_a)).await;
    let url_b = spawn_mock_backend(Arc::clone(&m_b)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: false,
            trusted_lan_anonymous: true,
            tenants: vec![],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            backoff_ms: vec![10, 20],
            restart_buffer_max_ms: 2000,
            ..Default::default()
        },
        timeouts: TimeoutConfig::default(),
        backends: vec![
            mk_backend_cfg("backend-a", url_a, 4),
            mk_backend_cfg("backend-b", url_b, 4),
        ],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    let req = Request::builder()
        .method("POST")
        .uri(format!("{gw}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(
            json!({"model": "dsv41", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
        )))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // One of the two backends returned 503 draining and must have been ejected cleanly.
    let snaps = state.registry.snapshots(0);
    let draining_count = snaps.iter().filter(|b| b.draining).count();
    let served_by = resp.headers().get("x-g2m-backend").unwrap().to_str().unwrap();
    if m_a.attempt_counter.load(Ordering::SeqCst) > 0 {
        assert_eq!(served_by, "backend-b");
        assert_eq!(draining_count, 1);
    } else {
        assert_eq!(served_by, "backend-b");
    }
}

#[tokio::test]
async fn test_429_retry_after_and_queue_shed() {
    let m_a = Arc::new(MockState::default());
    *m_a.mode.lock() = "ok".into();
    m_a.hold_ms.store(250, Ordering::SeqCst);
    let url_a = spawn_mock_backend(Arc::clone(&m_a)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: false,
            trusted_lan_anonymous: true,
            tenants: vec![],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig {
            max_cluster_queue: 1,
            max_tenant_queue: 1,
            default_queue_wait_ms: 500,
            ..Default::default()
        },
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url_a.clone(), 1)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    let payload = json!({"model": "dsv41", "messages": [{"role": "user", "content": "x"}]}).to_string();
    let mut handles = Vec::new();
    for _ in 0..4 {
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
            c.request(req).await.unwrap()
        }));
    }

    let mut saw_shed = false;
    for h in handles {
        let resp = h.await.unwrap();
        if resp.status() == StatusCode::TOO_MANY_REQUESTS {
            saw_shed = true;
            let ra: u64 = resp
                .headers()
                .get("retry-after")
                .expect("429 must include Retry-After")
                .to_str()
                .unwrap()
                .parse()
                .unwrap();
            assert!(ra >= 1);
            assert!(resp.headers().get("x-g2m-queue-depth").is_some());
            assert!(resp.headers().get("x-request-id").is_some());
        }
    }
    assert!(saw_shed, "expected at least one 429 shed under burst");

    // Also verify upstream 429 without Retry-After gets Retry-After synthesized.
    m_a.hold_ms.store(0, Ordering::SeqCst);
    *m_a.mode.lock() = "upstream_429_no_ra".into();
    let req = Request::builder()
        .method("POST")
        .uri(format!("{gw}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(payload)))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers().get("retry-after").unwrap().to_str().unwrap(), "1");
}

#[tokio::test]
async fn test_cross_tenant_zero_bleed_and_fail_closed_auth() {
    let m_a = Arc::new(MockState::default());
    *m_a.mode.lock() = "ok".into();
    let url_a = spawn_mock_backend(Arc::clone(&m_a)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: true,
            trusted_lan_anonymous: false,
            tenants: vec![
                TenantConfig {
                    tenant_id: "tenant_a".into(),
                    token_sha256: Some(sha256_hex(b"key-a-unit")),
                    api_key_env: None,
                    tier: "interactive".into(),
                    max_priority: Priority::Interactive,
                    max_queue: 8,
                    allowed_models: vec!["*".into()],
                    allowed_subtenants: vec!["sub1".into()],
                    allow_cloud: false,
                },
                TenantConfig {
                    tenant_id: "tenant_b".into(),
                    token_sha256: Some(sha256_hex(b"key-b-unit")),
                    api_key_env: None,
                    tier: "interactive".into(),
                    max_priority: Priority::Interactive,
                    max_queue: 8,
                    allowed_models: vec!["*".into()],
                    allowed_subtenants: vec![],
                    allow_cloud: false,
                },
            ],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url_a, 8)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();
    let body = json!({"model": "dsv41", "messages": [{"role": "user", "content": "same prompt"}]}).to_string();

    // Missing key -> 401
    let r_unauth = client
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
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    // Spoofed X-G2M-Tenant -> 403
    let r_spoof = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer key-a-unit")
                .header("x-g2m-tenant", "tenant_b")
                .body(Full::new(Bytes::from(body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_spoof.status(), StatusCode::FORBIDDEN);

    // Tenant A (allowed subtenant) and Tenant B send identical prompt -> distinct outgoing headers
    let ra = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer key-a-unit")
                .header("x-g2m-tenant", "sub1")
                .body(Full::new(Bytes::from(body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ra.status(), StatusCode::OK);
    assert_eq!(ra.headers().get("x-g2m-tenant").unwrap().to_str().unwrap(), "tenant_a:sub1");

    let rb = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .header("authorization", "Bearer key-b-unit")
                .body(Full::new(Bytes::from(body)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rb.status(), StatusCode::OK);
    assert_eq!(rb.headers().get("x-g2m-tenant").unwrap().to_str().unwrap(), "tenant_b");
    assert_eq!(
        rb.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(),
        "wrh",
        "Tenant B must NOT hit Tenant A's prefix affinity cache"
    );

    let seen = m_a.seen_tenants.lock().clone();
    assert_eq!(
        seen,
        vec![Some("tenant_a:sub1".into()), Some("tenant_b".into())]
    );
}

#[tokio::test]
async fn test_prefix_affinity_hit_and_observability() {
    let m1 = Arc::new(MockState::default());
    let m2 = Arc::new(MockState::default());
    let u1 = spawn_mock_backend(Arc::clone(&m1)).await;
    let u2 = spawn_mock_backend(Arc::clone(&m2)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: false,
            trusted_lan_anonymous: true,
            tenants: vec![],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", u1, 8), mk_backend_cfg("b2", u2, 8)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    let shared_sys = "system prompt block ".repeat(40);
    let turn1 = json!({
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "turn 1"}
        ]
    });
    let turn2 = json!({
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "answer 1"},
            {"role": "user", "content": "turn 2"}
        ]
    });

    let r1 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .header("x-request-id", "trace-turn-1")
                .body(Full::new(Bytes::from(turn1.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(r1.headers().get("x-request-id").unwrap().to_str().unwrap(), "trace-turn-1");
    let first_backend = r1.headers().get("x-g2m-backend").unwrap().to_str().unwrap().to_string();

    let r2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(turn2.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert_eq!(r2.headers().get("x-g2m-backend").unwrap().to_str().unwrap(), first_backend);
    assert_eq!(r2.headers().get("x-g2m-route-reason").unwrap().to_str().unwrap(), "sticky_hit");

    // Verify /ready, /health, /v1/models, /metrics
    let ready = client.request(Request::builder().uri(format!("{gw}/ready")).body(Full::new(Bytes::new())).unwrap()).await.unwrap();
    assert_eq!(ready.status(), StatusCode::OK);

    let health_bytes = client.request(Request::builder().uri(format!("{gw}/health")).body(Full::new(Bytes::new())).unwrap()).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let health: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health["is_gateway"], json!(true));
    assert_eq!(health["status"], json!("ok"));

    let models_bytes = client.request(Request::builder().uri(format!("{gw}/v1/models")).body(Full::new(Bytes::new())).unwrap()).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let models: Value = serde_json::from_slice(&models_bytes).unwrap();
    let ids: Vec<&str> = models["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
    assert!(ids.contains(&"dsv41"));
    assert!(ids.contains(&"deepseek-auto"));

    let metrics_bytes = client.request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap()).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let metrics_txt = String::from_utf8(metrics_bytes.to_vec()).unwrap();
    assert!(metrics_txt.contains("g2m_gw_prefix_route_decisions_total"));
    assert!(metrics_txt.contains("sticky_hit"));
}

#[tokio::test]
async fn test_sse_pre_commit_retry_and_post_commit_premature_eof() {
    let m = Arc::new(MockState::default());
    *m.mode.lock() = "sse_pre_commit_drop_once".into();
    let url = spawn_mock_backend(Arc::clone(&m)).await;

    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig {
            require_auth: false,
            trusted_lan_anonymous: true,
            tenants: vec![],
        },
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig {
            backoff_ms: vec![15, 25],
            restart_buffer_max_ms: 2000,
            ..Default::default()
        },
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 4)],
    };
    let (gw, _) = spawn_gateway(cfg).await;
    let client = make_client();

    let stream_body = json!({"model": "dsv41", "stream": true, "messages": [{"role": "user", "content": "stream"}]}).to_string();
    let resp = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(stream_body.clone())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get("x-accel-buffering").unwrap().to_str().unwrap(), "no");
    let sse_text = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sse_text.contains("recovered"));
    assert!(sse_text.contains("[DONE]"));
    assert!(!sse_text.contains("premature_eof"));
    assert_eq!(m.attempt_counter.load(Ordering::SeqCst), 2, "must have retried once pre-commit");

    // Post-commit EOF: must NOT retry, must NOT fake [DONE], MUST emit premature_eof frame
    m.attempt_counter.store(0, Ordering::SeqCst);
    *m.mode.lock() = "sse_post_commit_drop".into();
    let resp2 = client
        .request(
            Request::builder()
                .method("POST")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(stream_body)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let sse2 = String::from_utf8(resp2.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(sse2.contains("partial"));
    assert!(sse2.contains(PREMATURE_EOF_SSE_FRAME.trim()));
    assert!(!sse2.contains("[DONE]"));
    assert_eq!(m.attempt_counter.load(Ordering::SeqCst), 1, "post-commit EOF must NEVER retry");

    // Confirm premature_eof metric recorded
    let metrics_bytes = client.request(Request::builder().uri(format!("{gw}/metrics")).body(Full::new(Bytes::new())).unwrap()).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let metrics_txt = String::from_utf8(metrics_bytes.to_vec()).unwrap();
    assert!(metrics_txt.contains("g2m_gw_premature_eof_total"));
}

#[tokio::test]
async fn test_ready_draining_and_cors_headers() {
    let m = Arc::new(MockState::default());
    let url = spawn_mock_backend(Arc::clone(&m)).await;
    let cfg = GatewayConfig {
        server: ServerConfig::default(),
        auth: AuthConfig::default(),
        discovery: DiscoveryConfig::default(),
        prefix: PrefixConfig::default(),
        scheduler: SchedulerConfig::default(),
        retry: RetryConfig::default(),
        timeouts: TimeoutConfig::default(),
        backends: vec![mk_backend_cfg("b1", url, 4)],
    };
    let (gw, state) = spawn_gateway(cfg).await;
    let client = make_client();

    // CORS preflight allows X-G2M-Tenant & X-Request-Id
    let opt_resp = client
        .request(
            Request::builder()
                .method("OPTIONS")
                .uri(format!("{gw}/v1/chat/completions"))
                .header("origin", "http://localhost:3000")
                .header("access-control-request-method", "POST")
                .header("access-control-request-headers", "x-g2m-tenant,x-request-id")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(opt_resp.status().is_success());
    let allow_hdrs = opt_resp
        .headers()
        .get("access-control-allow-headers")
        .unwrap()
        .to_str()
        .unwrap()
        .to_ascii_lowercase();
    assert!(allow_hdrs.contains("x-g2m-tenant"));
    assert!(allow_hdrs.contains("x-request-id"));

    // /ready is 200 normally, 503 when draining
    let r_ok = client
        .request(Request::builder().uri(format!("{gw}/ready")).body(Full::new(Bytes::new())).unwrap())
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);

    state.set_draining(true);
    let r_drain = client
        .request(Request::builder().uri(format!("{gw}/ready")).body(Full::new(Bytes::new())).unwrap())
        .await
        .unwrap();
    assert_eq!(r_drain.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = serde_json::from_slice(&r_drain.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["ready"], json!(false));
    assert_eq!(body["reason"], json!("draining"));
}
