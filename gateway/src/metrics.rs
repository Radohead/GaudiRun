use prometheus_client::encoding::text::encode;
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::{exponential_buckets, Histogram};
use prometheus_client::registry::Registry;

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ReqLabels {
    pub model: String,
    pub backend: String,
    pub tenant: String,
    pub priority: String,
    pub status: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct InflightLabels {
    pub backend: String,
    pub priority: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct PriorityLabels {
    pub priority: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ReasonLabels {
    pub reason: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct BackendLabels {
    pub backend: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct RetryLabels {
    pub backend: String,
    pub outcome: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct PrematureEofLabels {
    pub backend: String,
    pub committed: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ShedLabels {
    pub priority: String,
    pub reason: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct TtftLabels {
    pub backend: String,
    pub route_reason: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct OverflowLabels {
    pub reason: String,
    pub from_backend: String,
    pub to_backend: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct PrefixLookupModeLabels {
    pub mode: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct StreamTimeoutLabels {
    pub stage: String,
    pub backend: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ProtocolReqLabels {
    pub protocol: String,
    pub stream: String,
    pub status: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ProtocolErrorLabels {
    pub protocol: String,
    pub stage: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ClientDisconnectLabels {
    pub protocol: String,
    pub backend: String,
}

pub struct GatewayMetrics {
    registry: Registry,
    pub requests_total: Family<ReqLabels, Counter>,
    pub requests_inflight: Family<InflightLabels, Gauge>,
    pub global_inflight: Gauge,
    pub queue_depth: Family<PriorityLabels, Gauge>,
    pub queue_wait_seconds: Family<PriorityLabels, Histogram>,
    pub ttft_seconds: Family<TtftLabels, Histogram>,
    pub prefix_route_decisions_total: Family<ReasonLabels, Counter>,
    pub route_overflow_total: Family<OverflowLabels, Counter>,
    pub prefix_lookup_mode_total: Family<PrefixLookupModeLabels, Counter>,
    pub backend_up: Family<BackendLabels, Gauge>,
    pub backend_ready: Family<BackendLabels, Gauge>,
    pub backend_radix_digest_supported: Family<BackendLabels, Gauge>,
    pub backend_radix_digest_keyspace_mismatch: Family<BackendLabels, Gauge>,
    pub backend_pressure_milli: Family<BackendLabels, Gauge>,
    pub backend_kv_util_milli: Family<BackendLabels, Gauge>,
    pub backend_dp_skew_ratio_milli: Family<BackendLabels, Gauge>,
    pub backend_slowpath_alerts: Family<BackendLabels, Gauge>,
    pub restart_retries_total: Family<RetryLabels, Counter>,
    pub premature_eof_total: Family<PrematureEofLabels, Counter>,
    pub shed_429_total: Family<ShedLabels, Counter>,
    pub stream_timeouts_total: Family<StreamTimeoutLabels, Counter>,
    pub protocol_requests_total: Family<ProtocolReqLabels, Counter>,
    pub protocol_translation_errors_total: Family<ProtocolErrorLabels, Counter>,
    pub client_disconnects_total: Family<ClientDisconnectLabels, Counter>,
}

impl Default for GatewayMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl GatewayMetrics {
    pub fn new() -> Self {
        let mut registry = Registry::default();

        let requests_total = Family::<ReqLabels, Counter>::default();
        registry.register(
            "g2m_gw_requests",
            "Total gateway requests processed",
            requests_total.clone(),
        );

        let requests_inflight = Family::<InflightLabels, Gauge>::default();
        registry.register(
            "g2m_gw_requests_inflight",
            "Current gateway inflight requests per backend and priority",
            requests_inflight.clone(),
        );

        let global_inflight = Gauge::default();
        registry.register(
            "g2m_gw_global_inflight",
            "Current total active+queued requests held by gateway pre-admission gate",
            global_inflight.clone(),
        );

        let queue_depth = Family::<PriorityLabels, Gauge>::default();
        registry.register(
            "g2m_gw_queue_depth",
            "Current queued requests by priority",
            queue_depth.clone(),
        );

        let queue_wait_seconds = Family::<PriorityLabels, Histogram>::new_with_constructor(|| {
            Histogram::new(exponential_buckets(0.005, 2.0, 14))
        });
        registry.register(
            "g2m_gw_queue_wait_seconds",
            "Queue wait duration in seconds",
            queue_wait_seconds.clone(),
        );

        let ttft_seconds = Family::<TtftLabels, Histogram>::new_with_constructor(|| {
            Histogram::new(exponential_buckets(0.01, 2.0, 14))
        });
        registry.register(
            "g2m_gw_ttft_seconds",
            "Time to first substantive token in seconds",
            ttft_seconds.clone(),
        );

        let prefix_route_decisions_total = Family::<ReasonLabels, Counter>::default();
        registry.register(
            "g2m_gw_prefix_route_decisions",
            "Routing decisions by reason",
            prefix_route_decisions_total.clone(),
        );

        let route_overflow_total = Family::<OverflowLabels, Counter>::default();
        registry.register(
            "gateway_route_overflow",
            "Total requests overflowed away from overloaded/unready primary backend",
            route_overflow_total.clone(),
        );

        let prefix_lookup_mode_total = Family::<PrefixLookupModeLabels, Counter>::default();
        registry.register(
            "g2m_gw_prefix_lookup_mode",
            "Paired fast-path vs explicit fallback prefix lookup mode counters",
            prefix_lookup_mode_total.clone(),
        );

        let backend_up = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_up",
            "Backend health status (1=up, 0=down/draining)",
            backend_up.clone(),
        );

        let backend_ready = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_ready",
            "Backend /ready status (1=ready 200, 0=not ready)",
            backend_ready.clone(),
        );

        let backend_radix_digest_supported = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_radix_digest_supported",
            "Whether backend supports live /v1/radix_digest with compatible hash_scheme (1=supported, 0=fallback local LRU)",
            backend_radix_digest_supported.clone(),
        );

        let backend_radix_digest_keyspace_mismatch = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_radix_digest_keyspace_mismatch",
            "Whether backend /v1/radix_digest returned an incompatible hash_scheme (1=mismatch, 0=ok/unsupported)",
            backend_radix_digest_keyspace_mismatch.clone(),
        );

        let backend_pressure_milli = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_pressure_milli",
            "Normalized backend pressure * 1000",
            backend_pressure_milli.clone(),
        );

        let backend_kv_util_milli = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_kv_util_milli",
            "Backend KV pool utilization * 1000",
            backend_kv_util_milli.clone(),
        );

        let backend_dp_skew_ratio_milli = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_dp_skew_ratio_milli",
            "Backend dp_skew_ratio * 1000",
            backend_dp_skew_ratio_milli.clone(),
        );

        let backend_slowpath_alerts = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "g2m_gw_backend_slowpath_alerts",
            "Number of active slowpath_alerts reported by backend /health",
            backend_slowpath_alerts.clone(),
        );

        let restart_retries_total = Family::<RetryLabels, Counter>::default();
        registry.register(
            "g2m_gw_restart_retries",
            "Pre-commit upstream restart/failover retries",
            restart_retries_total.clone(),
        );

        let premature_eof_total = Family::<PrematureEofLabels, Counter>::default();
        registry.register(
            "g2m_gw_premature_eof",
            "Upstream SSE premature EOF events",
            premature_eof_total.clone(),
        );

        let shed_429_total = Family::<ShedLabels, Counter>::default();
        registry.register(
            "g2m_gw_shed_429",
            "Requests shed with HTTP 429",
            shed_429_total.clone(),
        );

        let stream_timeouts_total = Family::<StreamTimeoutLabels, Counter>::default();
        registry.register(
            "g2m_gw_stream_timeouts",
            "Progress-aware stream and request timeout events by stage",
            stream_timeouts_total.clone(),
        );

        let protocol_requests_total = Family::<ProtocolReqLabels, Counter>::default();
        registry.register(
            "g2m_gw_protocol_requests",
            "Gateway requests broken down by frontend wire protocol",
            protocol_requests_total.clone(),
        );

        let protocol_translation_errors_total = Family::<ProtocolErrorLabels, Counter>::default();
        registry.register(
            "g2m_gw_protocol_translation_errors",
            "Protocol validation and translation failure counters (zero silent fallback)",
            protocol_translation_errors_total.clone(),
        );

        let client_disconnects_total = Family::<ClientDisconnectLabels, Counter>::default();
        registry.register(
            "g2m_gw_client_disconnects",
            "Downstream client disconnects propagated as upstream stream cancellations",
            client_disconnects_total.clone(),
        );

        Self {
            registry,
            requests_total,
            requests_inflight,
            global_inflight,
            queue_depth,
            queue_wait_seconds,
            ttft_seconds,
            prefix_route_decisions_total,
            route_overflow_total,
            prefix_lookup_mode_total,
            backend_up,
            backend_ready,
            backend_radix_digest_supported,
            backend_radix_digest_keyspace_mismatch,
            backend_pressure_milli,
            backend_kv_util_milli,
            backend_dp_skew_ratio_milli,
            backend_slowpath_alerts,
            restart_retries_total,
            premature_eof_total,
            shed_429_total,
            stream_timeouts_total,
            protocol_requests_total,
            protocol_translation_errors_total,
            client_disconnects_total,
        }
    }

    pub fn encode(&self) -> String {
        let mut buf = String::new();
        let _ = encode(&mut buf, &self.registry);
        buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_encodes_gateway_route_overflow_total() {
        let m = GatewayMetrics::new();
        m.route_overflow_total
            .get_or_create(&OverflowLabels {
                reason: "kv_overflow".into(),
                from_backend: "b8c".into(),
                to_backend: "b4c".into(),
            })
            .inc();
        let text = m.encode();
        assert!(text.contains("gateway_route_overflow_total"));
        assert!(text.contains("kv_overflow"));
    }
}
