use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use crate::auth::{generate_request_id, sanitize_request_id};
use crate::discovery::{now_epoch_ms, RadixDigestStatus};
use crate::metrics::{BackendLabels, PriorityLabels};
use crate::prefix_index::GATEWAY_PREFIX_HASH_SCHEME;
use crate::AppState;

fn resolve_req_id(headers: &HeaderMap, state: &AppState) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_request_id)
        .unwrap_or_else(|| {
            let seq = state.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
            generate_request_id(seq)
        })
}

fn json_with_req_id(status: StatusCode, req_id: &str, body: Value) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("x-request-id", req_id)
        .body(axum::body::Body::from(body.to_string()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// `GET /v1/models`: aggregates healthy backends' model cards + virtual `deepseek-auto`.
pub async fn models_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let req_id = resolve_req_id(&headers, &state);
    let snaps = state.registry.snapshots(now_epoch_ms());
    let healthy_count = snaps
        .iter()
        .filter(|b| b.healthy && b.ready_ok && !b.draining && !b.stalled)
        .count();
    let mut cards: BTreeMap<String, Value> = BTreeMap::new();

    for b in &snaps {
        if !b.healthy || !b.ready_ok || b.draining || b.stalled {
            continue;
        }
        if !b.model_cards.is_empty() {
            for card in &b.model_cards {
                if let Some(id) = card.get("id").and_then(Value::as_str) {
                    cards.entry(id.to_string()).or_insert_with(|| card.clone());
                }
            }
        } else {
            for m in &b.models {
                cards.entry(m.clone()).or_insert_with(|| {
                    json!({
                        "id": m,
                        "object": "model",
                        "owned_by": b.id,
                        "max_model_len": b.max_model_len,
                        "supports_vision": b.supports_vision,
                        "supports_video": b.supports_video,
                        "supports_function_calling": b.supports_function_calling,
                        "supports_guided_decoding": b.supports_guided_decoding,
                        "supports_prompt_caching": true,
                    })
                });
            }
        }
        for g in &b.virtual_groups {
            let group_id = g.trim();
            if !group_id.is_empty() {
                cards.entry(group_id.to_string()).or_insert_with(|| {
                    json!({
                        "id": group_id,
                        "object": "model",
                        "owned_by": "g2m-gateway",
                        "max_model_len": b.max_model_len,
                        "supports_vision": b.supports_vision,
                        "supports_video": b.supports_video,
                        "supports_function_calling": b.supports_function_calling,
                        "supports_guided_decoding": b.supports_guided_decoding,
                        "supports_prompt_caching": true,
                    })
                });
            }
        }
    }

    json_with_req_id(
        StatusCode::OK,
        &req_id,
        json!({
            "object": "list",
            "data": cards.into_values().collect::<Vec<_>>(),
            "x_g2m_backends": snaps.len(),
            "x_g2m_healthy_backends": healthy_count,
        }),
    )
}

/// `GET /health`: OpenAI/MCP-compatible health endpoint + aggregated backend v2.1 telemetry
/// (`effective_manifest`, `dp_skew_ratio`, `slowpath_alerts`, KV watermarks, explicit gateway alerts).
pub async fn health_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let req_id = resolve_req_id(&headers, &state);
    let snaps = state.registry.snapshots(now_epoch_ms());
    let depths = state.scheduler.queue_depths();
    let global_inflight = state.scheduler.global_inflight_count();
    let total_max_conc: usize = snaps
        .iter()
        .filter(|b| !b.remote && b.healthy && b.ready_ok && !b.draining && !b.stalled)
        .map(|b| b.max_concurrency)
        .sum();
    let total_active: usize = snaps.iter().map(|b| b.effective_inflight).sum();
    let max_seq_len: usize = snaps.iter().map(|b| b.max_model_len).max().unwrap_or(0);
    let vision_enabled = snaps.iter().any(|b| b.supports_vision);
    let guided_enabled = snaps.iter().any(|b| b.supports_guided_decoding);
    let healthy_backends = snaps
        .iter()
        .filter(|b| b.healthy && b.ready_ok && !b.draining && !b.stalled)
        .count();
    let draining = state.is_draining();

    let max_kv_util = snaps
        .iter()
        .filter(|b| !b.remote)
        .map(|b| b.kv_pool_utilization)
        .fold(0.0f64, f64::max);

    let dp_skew_ratio_max = snaps
        .iter()
        .filter_map(|b| b.dp_skew_ratio)
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |prev| prev.max(v))));

    let mut effective_manifests = serde_json::Map::new();
    let mut aggregated_slowpath_alerts: Vec<Value> = Vec::new();
    let mut gateway_alerts: Vec<Value> = Vec::new();
    let mut radix_supported = 0usize;
    let mut radix_mismatch_backends: Vec<String> = Vec::new();
    let mut radix_mismatch_details: Vec<Value> = Vec::new();
    let mut radix_fallback_backends: Vec<String> = Vec::new();
    let mut radix_stale_backends: Vec<String> = Vec::new();

    for b in &snaps {
        if let Some(ref em) = b.effective_manifest {
            effective_manifests.insert(b.id.clone(), em.clone());
        }
        for alert in &b.slowpath_alerts {
            aggregated_slowpath_alerts.push(json!({
                "backend": b.id,
                "alert": alert
            }));
        }
        if !b.remote {
            match b.radix_digest_status {
                RadixDigestStatus::Supported if b.radix_digest_fresh => radix_supported += 1,
                RadixDigestStatus::Supported | RadixDigestStatus::ProbeError => {
                    radix_stale_backends.push(b.id.clone());
                }
                RadixDigestStatus::KeyspaceMismatch => {
                    radix_mismatch_backends.push(b.id.clone());
                    radix_mismatch_details.push(json!({
                        "backend": b.id,
                        "expected_hash_scheme": GATEWAY_PREFIX_HASH_SCHEME,
                        "actual_hash_scheme": b.radix_digest_hash_scheme,
                        "reason": b.radix_digest_mismatch_reason,
                    }));
                }
                RadixDigestStatus::Unsupported404 => {
                    radix_fallback_backends.push(b.id.clone());
                }
                RadixDigestStatus::Unknown => {}
            }
            if b.kv_pool_utilization >= state.config.prefix.kv_overflow_threshold {
                gateway_alerts.push(json!({
                    "code": "backend_kv_overflow_watermark",
                    "severity": "warn",
                    "backend": b.id,
                    "kv_pool_utilization": b.kv_pool_utilization,
                    "threshold": state.config.prefix.kv_overflow_threshold,
                }));
            }
        }
    }

    if !radix_mismatch_backends.is_empty() {
        gateway_alerts.push(json!({
            "code": "radix_digest_keyspace_mismatch",
            "severity": "error",
            "backends": radix_mismatch_backends,
            "expected_hash_scheme": GATEWAY_PREFIX_HASH_SCHEME,
            "details": radix_mismatch_details,
            "message": "One or more backends exported /v1/radix_digest with an incompatible hash_scheme; refusing to mark supported and explicitly falling back to local LRU prefix routing"
        }));
    }
    if !radix_fallback_backends.is_empty() {
        gateway_alerts.push(json!({
            "code": "radix_digest_fallback_local_lru",
            "severity": "warn",
            "backends": radix_fallback_backends,
            "message": "One or more backends returned 404 for /v1/radix_digest; gateway explicitly fell back to local LRU prefix routing"
        }));
    }
    if !radix_stale_backends.is_empty() {
        gateway_alerts.push(json!({
            "code": "radix_digest_stale_or_error",
            "severity": "warn",
            "backends": radix_stale_backends,
            "message": "One or more backends have stale or errored /v1/radix_digest; falling back to local LRU"
        }));
    }
    let any_slowpath_degraded =
        !aggregated_slowpath_alerts.is_empty() || snaps.iter().any(|b| b.slowpath_degraded);
    if any_slowpath_degraded {
        gateway_alerts.push(json!({
            "code": "backend_slowpath_alerts_active",
            "severity": "warn",
            "count": aggregated_slowpath_alerts.len(),
        }));
    }

    let status = if draining {
        "draining"
    } else if healthy_backends > 0 {
        "ok"
    } else {
        "degraded"
    };

    json_with_req_id(
        StatusCode::OK,
        &req_id,
        json!({
            "status": status,
            "role": "gateway",
            "is_gateway": true,
            "draining": draining,
            "max_concurrency": total_max_conc,
            "active_requests": total_active,
            "pending_requests": depths.total(),
            "global_inflight": global_inflight,
            "max_seq_len": max_seq_len,
            "vision_enabled": vision_enabled,
            "guided_decoding_enabled": guided_enabled,
            "max_kv_pool_utilization": max_kv_util,
            "dp_skew_ratio_max": dp_skew_ratio_max,
            "slowpath_degraded": any_slowpath_degraded,
            "slowpath_alerts": aggregated_slowpath_alerts,
            "effective_manifests": Value::Object(effective_manifests),
            "radix_digest_summary": {
                "expected_hash_scheme": GATEWAY_PREFIX_HASH_SCHEME,
                "supported_fresh": radix_supported,
                "keyspace_mismatch_backends": radix_mismatch_backends,
                "keyspace_mismatch_details": radix_mismatch_details,
                "fallback_local_lru_backends": radix_fallback_backends,
                "stale_or_error_backends": radix_stale_backends,
            },
            "gateway_alerts": gateway_alerts,
            "gw_queued_requests": depths,
            "retry_buffer_used_bytes": state.retry_pool.used_bytes(),
            "backends": snaps,
        }),
    )
}

/// `GET /ready`: matches GaudiRun `v2.1` readiness contract (`200` ready / `503` draining or no ready backend).
pub async fn ready_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let req_id = resolve_req_id(&headers, &state);
    let draining = state.is_draining();
    let snaps = state.registry.snapshots(now_epoch_ms());
    let ready_backends = snaps
        .iter()
        .filter(|b| b.healthy && b.ready_ok && !b.draining && !b.stalled)
        .count();
    let max_kv_util = snaps
        .iter()
        .filter(|b| !b.remote)
        .map(|b| b.kv_pool_utilization)
        .fold(0.0f64, f64::max);
    let dp_skew_ratio_max = snaps
        .iter()
        .filter_map(|b| b.dp_skew_ratio)
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |prev| prev.max(v))));
    let slowpath_alerts_count: usize = snaps.iter().map(|b| b.slowpath_alerts.len()).sum();

    let (ready, reason, code) = if draining {
        (false, "draining", StatusCode::SERVICE_UNAVAILABLE)
    } else if ready_backends == 0 {
        (false, "no_healthy_backends", StatusCode::SERVICE_UNAVAILABLE)
    } else {
        (true, "ok", StatusCode::OK)
    };
    json_with_req_id(
        code,
        &req_id,
        json!({
            "ready": ready,
            "reason": reason,
            "healthy_backends": ready_backends,
            "ready_backends": ready_backends,
            "total_backends": snaps.len(),
            "max_kv_pool_utilization": max_kv_util,
            "dp_skew_ratio_max": dp_skew_ratio_max,
            "slowpath_alerts_count": slowpath_alerts_count,
        }),
    )
}

/// `GET /metrics`: Prometheus exposition format (`g2m_gw_*` + `gateway_route_overflow_total`).
pub async fn metrics_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let req_id = resolve_req_id(&headers, &state);
    let snaps = state.registry.snapshots(now_epoch_ms());
    for b in &snaps {
        let lbl = BackendLabels {
            backend: b.id.clone(),
        };
        state
            .metrics
            .backend_up
            .get_or_create(&lbl)
            .set(i64::from(b.healthy && !b.draining));
        state
            .metrics
            .backend_ready
            .get_or_create(&lbl)
            .set(i64::from(b.ready_ok && b.healthy && !b.draining && !b.stalled));
        state
            .metrics
            .backend_radix_digest_supported
            .get_or_create(&lbl)
            .set(i64::from(
                b.radix_digest_status == RadixDigestStatus::Supported && b.radix_digest_fresh,
            ));
        state
            .metrics
            .backend_radix_digest_keyspace_mismatch
            .get_or_create(&lbl)
            .set(i64::from(
                b.radix_digest_status == RadixDigestStatus::KeyspaceMismatch,
            ));
        state
            .metrics
            .backend_pressure_milli
            .get_or_create(&lbl)
            .set((b.pressure * 1000.0).round() as i64);
        state
            .metrics
            .backend_kv_util_milli
            .get_or_create(&lbl)
            .set((b.kv_pool_utilization * 1000.0).round() as i64);
        if let Some(skew) = b.dp_skew_ratio {
            state
                .metrics
                .backend_dp_skew_ratio_milli
                .get_or_create(&lbl)
                .set((skew * 1000.0).round() as i64);
        }
        state
            .metrics
            .backend_slowpath_alerts
            .get_or_create(&lbl)
            .set(b.slowpath_alerts.len() as i64);
    }
    state
        .metrics
        .global_inflight
        .set(state.scheduler.global_inflight_count() as i64);
    let depths = state.scheduler.queue_depths();
    state
        .metrics
        .queue_depth
        .get_or_create(&PriorityLabels {
            priority: "express".to_string(),
        })
        .set(depths.express as i64);
    state
        .metrics
        .queue_depth
        .get_or_create(&PriorityLabels {
            priority: "interactive".to_string(),
        })
        .set(depths.interactive as i64);
    state
        .metrics
        .queue_depth
        .get_or_create(&PriorityLabels {
            priority: "batch".to_string(),
        })
        .set(depths.batch as i64);

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/plain; version=0.0.4; charset=utf-8")
        .header("x-request-id", &req_id)
        .body(axum::body::Body::from(state.metrics.encode()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
