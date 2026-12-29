#![forbid(unsafe_code)]

pub mod aggregator;
pub mod auth;
pub mod config;
pub mod discovery;
pub mod metrics;
pub mod prefix_index;
pub mod protocol;
pub mod proxy;
pub mod routing_policy;
pub mod scheduler;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderName, Method};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use http_body_util::Full;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use tower_http::cors::{Any, CorsLayer};

use crate::auth::TenantRegistry;
use crate::config::GatewayConfig;
use crate::discovery::BackendRegistry;
use crate::metrics::GatewayMetrics;
use crate::prefix_index::PrefixAffinityTable;
use crate::proxy::RetryBufferPool;
use crate::scheduler::ClusterScheduler;

pub type HttpClient = Client<HttpConnector, Full<Bytes>>;

pub struct AppState {
    pub config: GatewayConfig,
    pub tenants: TenantRegistry,
    pub registry: Arc<BackendRegistry>,
    pub prefix_table: PrefixAffinityTable,
    pub scheduler: ClusterScheduler,
    pub retry_pool: RetryBufferPool,
    pub metrics: GatewayMetrics,
    pub http_client: HttpClient,
    pub req_seq: AtomicU64,
    draining: AtomicBool,
}

impl AppState {
    pub fn from_config(config: GatewayConfig) -> Result<Arc<Self>, String> {
        let tenants = TenantRegistry::from_configs(&config.auth.tenants)?;
        let registry = Arc::new(BackendRegistry::new_with_kv_redline(
            config.backends.clone(),
            config.discovery.clone(),
            &config.server.listen_addr,
            config.prefix.kv_overflow_threshold,
        ));
        let prefix_table = PrefixAffinityTable::new(
            config.prefix.max_entries,
            Duration::from_secs(config.prefix.ttl_secs),
        );
        let scheduler = ClusterScheduler::new_with_kv_redline(
            config.scheduler.clone(),
            config.prefix.kv_overflow_threshold,
        );
        let retry_pool = RetryBufferPool::new(
            config.retry.max_retry_body_bytes,
            config.retry.max_global_retry_buffer_bytes,
        );
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        connector.set_connect_timeout(Some(Duration::from_millis(
            config.timeouts.connect_timeout_ms.max(100),
        )));
        let http_client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(90))
            .build(connector);

        Ok(Arc::new(Self {
            config,
            tenants,
            registry,
            prefix_table,
            scheduler,
            retry_pool,
            metrics: GatewayMetrics::new(),
            http_client,
            req_seq: AtomicU64::new(0),
            draining: AtomicBool::new(false),
        }))
    }

    pub fn set_draining(&self, val: bool) {
        self.draining.store(val, Ordering::Release);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            HeaderName::from_static("authorization"),
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("anthropic-version"),
            HeaderName::from_static("anthropic-beta"),
            HeaderName::from_static("content-type"),
            HeaderName::from_static("accept"),
            HeaderName::from_static("x-requested-with"),
            HeaderName::from_static("x-g2m-tenant"),
            HeaderName::from_static("x-g2m-session"),
            HeaderName::from_static("x-g2m-priority"),
            HeaderName::from_static("x-g2m-max-queue-ms"),
            HeaderName::from_static("x-g2m-ttft-timeout-ms"),
            HeaderName::from_static("x-g2m-idle-timeout-ms"),
            HeaderName::from_static("x-request-id"),
        ])
        .expose_headers([
            HeaderName::from_static("x-request-id"),
            HeaderName::from_static("retry-after"),
            HeaderName::from_static("x-g2m-backend"),
            HeaderName::from_static("x-g2m-route-reason"),
            HeaderName::from_static("x-g2m-prefix-source"),
            HeaderName::from_static("x-g2m-overflow-from"),
            HeaderName::from_static("x-g2m-queue-depth"),
            HeaderName::from_static("x-g2m-retry-reason"),
        ]);

    Router::new()
        .route("/v1/chat/completions", post(proxy::chat_completions_handler))
        .route("/v1/completions", post(proxy::completions_handler))
        .route("/v1/messages", post(proxy::anthropic_messages_handler))
        .route("/v1/responses", post(proxy::openai_responses_handler))
        .route("/v1/models", get(aggregator::models_handler))
        .route("/health", get(aggregator::health_handler))
        .route("/ready", get(aggregator::ready_handler))
        .route("/metrics", get(aggregator::metrics_handler))
        // Enforce configurable server.max_body_bytes (default 32 MiB) inside proxy handlers
        // rather than Axum's 2 MiB DefaultBodyLimit so 128K-1M / multimodal bodies work and
        // oversized bodies receive protocol-native JSON 413 with X-Request-Id.
        .layer(DefaultBodyLimit::disable())
        .layer(cors)
        .with_state(state)
}
