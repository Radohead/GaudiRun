use std::collections::HashSet;
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatewayConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub auth: AuthConfig,
    #[serde(default)]
    pub discovery: DiscoveryConfig,
    #[serde(default)]
    pub prefix: PrefixConfig,
    #[serde(default)]
    pub scheduler: SchedulerConfig,
    #[serde(default)]
    pub retry: RetryConfig,
    #[serde(default)]
    pub timeouts: TimeoutConfig,
    #[serde(default)]
    pub backends: Vec<BackendConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "default_listen_addr")]
    pub listen_addr: String,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default = "default_shutdown_grace_ms")]
    pub shutdown_grace_ms: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen_addr: default_listen_addr(),
            max_body_bytes: default_max_body_bytes(),
            shutdown_grace_ms: default_shutdown_grace_ms(),
        }
    }
}

fn default_listen_addr() -> String {
    "127.0.0.1:8090".to_string()
}
fn default_max_body_bytes() -> usize {
    32 * 1024 * 1024
}
fn default_shutdown_grace_ms() -> u64 {
    10_000
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthConfig {
    #[serde(default)]
    pub require_auth: bool,
    #[serde(default = "default_true")]
    pub trusted_lan_anonymous: bool,
    #[serde(default)]
    pub tenants: Vec<TenantConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Batch = 0,
    Interactive = 1,
    Express = 2,
}

impl Priority {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Batch => "batch",
            Self::Interactive => "interactive",
            Self::Express => "express",
        }
    }

    pub fn parse_header(val: &str) -> Option<Self> {
        match val.trim().to_ascii_lowercase().as_str() {
            "express" | "high" => Some(Self::Express),
            "interactive" | "normal" => Some(Self::Interactive),
            "batch" | "low" => Some(Self::Batch),
            _ => None,
        }
    }
}

fn default_max_priority() -> Priority {
    Priority::Interactive
}
fn default_tenant_tier() -> String {
    "interactive".to_string()
}
fn default_tenant_max_queue() -> usize {
    32
}
fn default_wildcard_models() -> Vec<String> {
    vec!["*".to_string()]
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TenantConfig {
    pub tenant_id: String,
    #[serde(default)]
    pub token_sha256: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default = "default_tenant_tier")]
    pub tier: String,
    #[serde(default = "default_max_priority")]
    pub max_priority: Priority,
    #[serde(default = "default_tenant_max_queue")]
    pub max_queue: usize,
    #[serde(default = "default_wildcard_models")]
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub allowed_subtenants: Vec<String>,
    #[serde(default)]
    pub allow_cloud: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    G2mDsv41,
    G2mM5,
    Vllm,
    #[default]
    Generic,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingParamStyle {
    #[default]
    G2m,
    ChatTemplateKwargs,
    None,
}

fn default_true() -> bool {
    true
}

pub const DEFAULT_FALLBACK_MAX_CONCURRENCY: usize = 16;
pub const DEFAULT_FALLBACK_MAX_MODEL_LEN: usize = 131_072;
pub const DEFAULT_FALLBACK_PREFILL_TPS: f64 = 12_000.0;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendConfig {
    pub id: String,
    pub base_url: String,
    #[serde(default)]
    pub kind: BackendKind,
    /// Optional static model aliases. Automatically merged with models probed from `/v1/models` & `/health`.
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub virtual_groups: Vec<String>,
    #[serde(default)]
    pub thinking_param_style: ThinkingParamStyle,
    /// Optional override; omit (`None`) to auto-probe from backend `/health`.
    #[serde(default)]
    pub max_concurrency: Option<usize>,
    /// Optional override; omit (`None`) to derive dynamically from effective `max_concurrency`.
    #[serde(default)]
    pub sweet_cap: Option<usize>,
    /// Optional override; omit (`None`) to auto-probe from backend `/health` (chunked prefill / DP topology).
    #[serde(default)]
    pub prefill_cap: Option<usize>,
    /// Optional override; omit (`None`) to auto-probe from backend `/health` & `/v1/models`.
    #[serde(default)]
    pub max_model_len: Option<usize>,
    /// Optional override; omit (`None`) to auto-probe from backend `/health` & `/v1/models`.
    #[serde(default)]
    pub supports_vision: Option<bool>,
    /// Optional override; omit (`None`) to auto-probe from backend `/v1/models` (`input_modalities`).
    #[serde(default)]
    pub supports_video: Option<bool>,
    /// Optional override; omit (`None`) to auto-probe from backend `/v1/models`.
    #[serde(default)]
    pub supports_function_calling: Option<bool>,
    /// Optional override; omit (`None`) to auto-probe from backend `/health` & `/v1/models`.
    #[serde(default)]
    pub supports_guided_decoding: Option<bool>,
    #[serde(default)]
    pub peer_shm_group: Option<String>,
    /// Optional override; omit (`None`) to auto-probe from `/health.prefill_tps` (fallback 12,000 tok/s).
    #[serde(default)]
    pub prefill_tps: Option<f64>,
    #[serde(default)]
    pub remote: bool,
    #[serde(default)]
    pub api_key_env: Option<String>,
}

impl BackendConfig {
    pub fn compute_sweet_cap(max_conc: usize, sweet_override: Option<usize>) -> usize {
        let mc = max_conc.max(1);
        if let Some(cap) = sweet_override {
            return cap.max(1).min(mc);
        }
        // Align with endpointRouter.ts sweet-spot formula
        if mc >= 24 {
            ((mc as f64 * 0.75).floor() as usize).max(8)
        } else {
            mc.clamp(1, 10)
        }
    }

    pub fn default_prefill_cap_for_kind(&self) -> usize {
        match self.kind {
            BackendKind::G2mDsv41 | BackendKind::G2mM5 => 1,
            BackendKind::Vllm | BackendKind::Generic => 2,
        }
    }

    pub fn effective_max_concurrency(&self, probed: Option<usize>) -> (usize, &'static str) {
        if let Some(v) = self.max_concurrency {
            (v.max(1), "config_override")
        } else if let Some(v) = probed.filter(|&n| n > 0) {
            (v, "probed_health")
        } else {
            (DEFAULT_FALLBACK_MAX_CONCURRENCY, "default")
        }
    }

    pub fn effective_sweet_cap(&self) -> usize {
        let (mc, _) = self.effective_max_concurrency(None);
        Self::compute_sweet_cap(mc, self.sweet_cap)
    }

    pub fn effective_prefill_cap(&self, probed: Option<usize>) -> (usize, &'static str) {
        if let Some(v) = self.prefill_cap {
            (v.max(1), "config_override")
        } else if let Some(v) = probed.filter(|&n| n > 0) {
            (v, "probed_health")
        } else {
            (self.default_prefill_cap_for_kind(), "kind_default")
        }
    }

    pub fn effective_max_model_len(
        &self,
        probed_health: Option<usize>,
        probed_models: Option<usize>,
    ) -> (usize, &'static str) {
        if let Some(v) = self.max_model_len {
            (v.max(32), "config_override")
        } else if let Some(v) = probed_health.filter(|&n| n >= 32) {
            (v, "probed_health")
        } else if let Some(v) = probed_models.filter(|&n| n >= 32) {
            (v, "probed_models")
        } else {
            (DEFAULT_FALLBACK_MAX_MODEL_LEN, "default")
        }
    }
}

fn default_poll_interval_ms() -> u64 {
    500
}
fn default_probe_timeout_ms() -> u64 {
    1500
}
fn default_disc_port_min() -> u16 {
    8080
}
fn default_disc_port_max() -> u16 {
    8099
}
fn default_excluded_ports() -> Vec<u16> {
    vec![8091]
}
fn default_radix_digest_stale_ms() -> u64 {
    15_000
}
fn default_radix_digest_reprobe_404_ms() -> u64 {
    60_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoveryConfig {
    #[serde(default = "default_poll_interval_ms")]
    pub poll_interval_ms: u64,
    #[serde(default = "default_probe_timeout_ms")]
    pub probe_timeout_ms: u64,
    #[serde(default)]
    pub monitor_discovery_url: Option<String>,
    #[serde(default = "default_disc_port_min")]
    pub allowed_discovery_port_min: u16,
    #[serde(default = "default_disc_port_max")]
    pub allowed_discovery_port_max: u16,
    #[serde(default = "default_excluded_ports")]
    pub excluded_ports: Vec<u16>,
    #[serde(default = "default_true")]
    pub radix_digest_enabled: bool,
    #[serde(default = "default_radix_digest_stale_ms")]
    pub radix_digest_stale_ms: u64,
    #[serde(default = "default_radix_digest_reprobe_404_ms")]
    pub radix_digest_reprobe_404_ms: u64,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            poll_interval_ms: default_poll_interval_ms(),
            probe_timeout_ms: default_probe_timeout_ms(),
            monitor_discovery_url: None,
            allowed_discovery_port_min: default_disc_port_min(),
            allowed_discovery_port_max: default_disc_port_max(),
            excluded_ports: default_excluded_ports(),
            radix_digest_enabled: true,
            radix_digest_stale_ms: default_radix_digest_stale_ms(),
            radix_digest_reprobe_404_ms: default_radix_digest_reprobe_404_ms(),
        }
    }
}

fn default_prefix_max_entries() -> usize {
    100_000
}
fn default_prefix_ttl_secs() -> u64 {
    1800
}
fn default_overflow_interactive() -> f64 {
    0.85
}
fn default_overflow_batch() -> f64 {
    0.95
}
fn default_sticky_wait_budget_ms() -> f64 {
    4000.0
}
fn default_hysteresis_delta() -> f64 {
    0.15
}
fn default_kv_overflow_threshold() -> f64 {
    0.90
}
fn default_anti_oscillation_cooldown_ms() -> u64 {
    2_000
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixConfig {
    #[serde(default = "default_prefix_max_entries")]
    pub max_entries: usize,
    #[serde(default = "default_prefix_ttl_secs")]
    pub ttl_secs: u64,
    #[serde(default = "default_overflow_interactive")]
    pub overflow_threshold_interactive: f64,
    #[serde(default = "default_overflow_batch")]
    pub overflow_threshold_batch: f64,
    #[serde(default = "default_sticky_wait_budget_ms")]
    pub sticky_wait_budget_ms: f64,
    #[serde(default = "default_hysteresis_delta")]
    pub hysteresis_delta: f64,
    #[serde(default = "default_kv_overflow_threshold")]
    pub kv_overflow_threshold: f64,
    #[serde(default)]
    pub queue_overflow_threshold: Option<usize>,
    #[serde(default = "default_anti_oscillation_cooldown_ms")]
    pub anti_oscillation_cooldown_ms: u64,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self {
            max_entries: default_prefix_max_entries(),
            ttl_secs: default_prefix_ttl_secs(),
            overflow_threshold_interactive: default_overflow_interactive(),
            overflow_threshold_batch: default_overflow_batch(),
            sticky_wait_budget_ms: default_sticky_wait_budget_ms(),
            hysteresis_delta: default_hysteresis_delta(),
            kv_overflow_threshold: default_kv_overflow_threshold(),
            queue_overflow_threshold: None,
            anti_oscillation_cooldown_ms: default_anti_oscillation_cooldown_ms(),
        }
    }
}

fn default_max_total_inflight() -> usize {
    512
}
fn default_max_cluster_queue() -> usize {
    128
}
fn default_max_tenant_queue() -> usize {
    32
}
fn default_queue_wait_ms() -> u64 {
    120_000
}
fn default_aging_promote_ms() -> u64 {
    15_000
}
fn default_express_new_tokens() -> usize {
    2048
}
fn default_express_cached_tail_tokens() -> usize {
    512
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerConfig {
    #[serde(default = "default_max_total_inflight")]
    pub max_total_inflight: usize,
    #[serde(default = "default_max_cluster_queue")]
    pub max_cluster_queue: usize,
    #[serde(default = "default_max_tenant_queue")]
    pub max_tenant_queue: usize,
    #[serde(default = "default_queue_wait_ms")]
    pub default_queue_wait_ms: u64,
    #[serde(default = "default_aging_promote_ms")]
    pub aging_promote_ms: u64,
    #[serde(default = "default_express_new_tokens")]
    pub express_max_new_tokens: usize,
    #[serde(default = "default_express_cached_tail_tokens")]
    pub express_cached_tail_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_total_inflight: default_max_total_inflight(),
            max_cluster_queue: default_max_cluster_queue(),
            max_tenant_queue: default_max_tenant_queue(),
            default_queue_wait_ms: default_queue_wait_ms(),
            aging_promote_ms: default_aging_promote_ms(),
            express_max_new_tokens: default_express_new_tokens(),
            express_cached_tail_tokens: default_express_cached_tail_tokens(),
        }
    }
}

fn default_max_retry_body_bytes() -> usize {
    8 * 1024 * 1024
}
fn default_max_global_retry_buffer_bytes() -> usize {
    256 * 1024 * 1024
}
fn default_restart_buffer_max_ms() -> u64 {
    30_000
}
fn default_backoff_ms() -> Vec<u64> {
    vec![500, 1500, 3000, 5000, 5000]
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetryConfig {
    #[serde(default = "default_max_retry_body_bytes")]
    pub max_retry_body_bytes: usize,
    #[serde(default = "default_max_global_retry_buffer_bytes")]
    pub max_global_retry_buffer_bytes: usize,
    #[serde(default = "default_restart_buffer_max_ms")]
    pub restart_buffer_max_ms: u64,
    #[serde(default = "default_backoff_ms")]
    pub backoff_ms: Vec<u64>,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retry_body_bytes: default_max_retry_body_bytes(),
            max_global_retry_buffer_bytes: default_max_global_retry_buffer_bytes(),
            restart_buffer_max_ms: default_restart_buffer_max_ms(),
            backoff_ms: default_backoff_ms(),
        }
    }
}

fn default_connect_timeout_ms() -> u64 {
    5_000
}
fn default_ttft_timeout_ms() -> u64 {
    300_000
}
fn default_stream_idle_timeout_ms() -> u64 {
    120_000
}
fn default_non_stream_timeout_ms() -> u64 {
    600_000
}
fn default_keepalive_interval_ms() -> u64 {
    10_000
}

/// Progress-Aware timeout configuration: separates TTFT (prefill) timeout from
/// per-token streaming stall timeout so long generations never trip fixed 60s caps.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeoutConfig {
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    #[serde(default = "default_ttft_timeout_ms")]
    pub ttft_timeout_ms: u64,
    #[serde(default = "default_stream_idle_timeout_ms")]
    pub stream_idle_timeout_ms: u64,
    #[serde(default = "default_non_stream_timeout_ms")]
    pub non_stream_timeout_ms: u64,
    #[serde(default = "default_keepalive_interval_ms")]
    pub keepalive_interval_ms: u64,
}

impl Default for TimeoutConfig {
    fn default() -> Self {
        Self {
            connect_timeout_ms: default_connect_timeout_ms(),
            ttft_timeout_ms: default_ttft_timeout_ms(),
            stream_idle_timeout_ms: default_stream_idle_timeout_ms(),
            non_stream_timeout_ms: default_non_stream_timeout_ms(),
            keepalive_interval_ms: default_keepalive_interval_ms(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
}

pub fn parse_http_url(url: &str) -> Result<ParsedUrl, ConfigError> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else {
        return Err(ConfigError(format!(
            "unsupported URL scheme (expected http:// or https://): {trimmed}"
        )));
    };
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(ConfigError(format!(
            "invalid URL authority (userinfo forbidden): {trimmed}"
        )));
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let (ipv6, tail) = after_bracket
            .split_once(']')
            .ok_or_else(|| ConfigError(format!("unclosed IPv6 host in URL: {trimmed}")))?;
        let port = if let Some(p_str) = tail.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| ConfigError(format!("invalid port in URL: {trimmed}")))?
        } else if tail.is_empty() {
            default_port
        } else {
            return Err(ConfigError(format!("invalid IPv6 URL tail: {trimmed}")));
        };
        (ipv6.to_ascii_lowercase(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|_| ConfigError(format!("invalid port in URL: {trimmed}")))?;
        (h.to_ascii_lowercase(), port)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };

    if host.is_empty() {
        return Err(ConfigError(format!("empty host in URL: {trimmed}")));
    }
    Ok(ParsedUrl {
        scheme: scheme.to_string(),
        host,
        port,
    })
}

pub fn parse_listen_port(listen_addr: &str) -> Option<u16> {
    if let Some((_, p)) = listen_addr.rsplit_once(':') {
        p.parse::<u16>().ok()
    } else {
        None
    }
}

pub fn is_valid_env_var_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_uppercase() || first == b'_') {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
}

pub fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn is_valid_tenant_label(label: &str) -> bool {
    let bytes = label.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes.iter().all(|b| {
        b.is_ascii_lowercase()
            || b.is_ascii_digit()
            || matches!(*b, b'_' | b'.' | b':' | b'-')
    })
}

fn is_forbidden_metadata_or_link_local(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "0.0.0.0"
        || h == "::"
        || h.starts_with("169.254.")
        || h.starts_with("fe80:")
        || h == "metadata.google.internal"
}

/// SSRF guard for `:8086` `/api/state` dynamic discovery candidates.
pub fn is_discovery_target_allowed(
    monitor_url: &str,
    candidate_url: &str,
    cfg: &DiscoveryConfig,
    listen_port: u16,
) -> bool {
    let Ok(mon) = parse_http_url(monitor_url) else {
        return false;
    };
    let Ok(cand) = parse_http_url(candidate_url) else {
        return false;
    };
    if cand.scheme != "http" && cand.scheme != "https" {
        return false;
    }
    if is_forbidden_metadata_or_link_local(&cand.host) {
        return false;
    }
    if cand.host != mon.host {
        return false;
    }
    if cand.port < cfg.allowed_discovery_port_min || cand.port > cfg.allowed_discovery_port_max {
        return false;
    }
    if cand.port == listen_port || cfg.excluded_ports.contains(&cand.port) {
        return false;
    }
    true
}

impl GatewayConfig {
    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            ConfigError(format!("failed to read config {}: {e}", path.display()))
        })?;
        let cfg: Self = toml::from_str(&raw)
            .map_err(|e| ConfigError(format!("failed to parse TOML {}: {e}", path.display())))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.server.listen_addr.trim().is_empty() {
            return Err(ConfigError("server.listen_addr must not be empty".into()));
        }
        if self.server.max_body_bytes == 0 {
            return Err(ConfigError("server.max_body_bytes must be > 0".into()));
        }
        if self.discovery.allowed_discovery_port_min > self.discovery.allowed_discovery_port_max {
            return Err(ConfigError(
                "discovery.allowed_discovery_port_min must be <= max".into(),
            ));
        }
        if self.timeouts.ttft_timeout_ms == 0
            || self.timeouts.stream_idle_timeout_ms == 0
            || self.timeouts.non_stream_timeout_ms == 0
        {
            return Err(ConfigError(
                "timeouts (ttft/stream_idle/non_stream) must be > 0".into(),
            ));
        }
        if !(0.1..=1.0).contains(&self.prefix.kv_overflow_threshold) {
            return Err(ConfigError(
                "prefix.kv_overflow_threshold must be within [0.1, 1.0]".into(),
            ));
        }

        let mut seen_tenant_ids = HashSet::new();
        for t in &self.auth.tenants {
            if !is_valid_tenant_label(&t.tenant_id) {
                return Err(ConfigError(format!(
                    "invalid tenant_id '{}' (must match ^[a-z0-9][a-z0-9_.:-]{{0,63}}$)",
                    t.tenant_id
                )));
            }
            if !seen_tenant_ids.insert(t.tenant_id.clone()) {
                return Err(ConfigError(format!("duplicate tenant_id '{}'", t.tenant_id)));
            }
            if let Some(ref hex) = t.token_sha256 {
                if !is_valid_sha256_hex(hex) {
                    return Err(ConfigError(format!(
                        "tenant '{}' token_sha256 must be 64 hex chars",
                        t.tenant_id
                    )));
                }
            }
            if let Some(ref env_name) = t.api_key_env {
                if !is_valid_env_var_name(env_name) {
                    return Err(ConfigError(format!(
                        "tenant '{}' api_key_env must be an env var name (UPPER_SNAKE_CASE), not a secret",
                        t.tenant_id
                    )));
                }
            }
            if t.token_sha256.is_none() && t.api_key_env.is_none() {
                return Err(ConfigError(format!(
                    "tenant '{}' must specify token_sha256 or api_key_env",
                    t.tenant_id
                )));
            }
            for sub in &t.allowed_subtenants {
                if !is_valid_tenant_label(sub) {
                    return Err(ConfigError(format!(
                        "tenant '{}' invalid allowed_subtenant '{}'",
                        t.tenant_id, sub
                    )));
                }
            }
        }

        let mut seen_ids = HashSet::new();
        let mut seen_endpoints = HashSet::new();
        for b in &self.backends {
            if b.id.trim().is_empty() {
                return Err(ConfigError("backend id must not be empty".into()));
            }
            if !seen_ids.insert(b.id.clone()) {
                return Err(ConfigError(format!("duplicate backend id '{}'", b.id)));
            }
            let parsed = parse_http_url(&b.base_url)?;
            let key = (parsed.host.clone(), parsed.port);
            if !seen_endpoints.insert(key.clone()) {
                return Err(ConfigError(format!(
                    "duplicate backend (host, port) endpoint {}:{} (backend '{}')",
                    key.0, key.1, b.id
                )));
            }
            if matches!(b.max_concurrency, Some(0)) {
                return Err(ConfigError(format!(
                    "backend '{}' max_concurrency must be > 0",
                    b.id
                )));
            }
            if matches!(b.prefill_cap, Some(0)) {
                return Err(ConfigError(format!(
                    "backend '{}' prefill_cap must be > 0",
                    b.id
                )));
            }
            if matches!(b.max_model_len, Some(n) if n < 32) {
                return Err(ConfigError(format!(
                    "backend '{}' max_model_len must be >= 32",
                    b.id
                )));
            }
            if let Some(tps) = b.prefill_tps {
                if !tps.is_finite() || tps <= 0.0 {
                    return Err(ConfigError(format!(
                        "backend '{}' prefill_tps must be a positive finite number",
                        b.id
                    )));
                }
            }
            if let Some(ref env_name) = b.api_key_env {
                if !is_valid_env_var_name(env_name) {
                    return Err(ConfigError(format!(
                        "backend '{}' api_key_env must be UPPER_SNAKE_CASE env var name, not a secret",
                        b.id
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_inline_api_key_secret_field() {
        let bad_toml = r#"
[[auth.tenants]]
tenant_id = "alice"
api_key = "inline-secret-forbidden"
"#;
        assert!(toml::from_str::<GatewayConfig>(bad_toml).is_err());
    }

    #[test]
    fn rejects_secret_looking_api_key_env_and_duplicate_host_port() {
        let bad_env = r#"
[[backends]]
id = "b1"
base_url = "http://127.0.0.1:18081"
api_key_env = "sk-not-an-env-var"
"#;
        let cfg: GatewayConfig = toml::from_str(bad_env).unwrap();
        assert!(cfg.validate().is_err());

        let dup_ep = r#"
[[backends]]
id = "b1"
base_url = "http://192.0.2.10:8081"
[[backends]]
id = "b2"
base_url = "http://192.0.2.10:8081"
"#;
        let cfg2: GatewayConfig = toml::from_str(dup_ep).unwrap();
        assert!(cfg2.validate().is_err());
    }

    #[test]
    fn ssrf_discovery_filter_blocks_foreign_host_8091_self_and_metadata() {
        let cfg = DiscoveryConfig::default();
        let mon = "http://192.0.2.10:8086/api/state";
        assert!(is_discovery_target_allowed(
            mon,
            "http://192.0.2.10:8082",
            &cfg,
            8090
        ));
        assert!(!is_discovery_target_allowed(
            mon,
            "http://192.0.2.10:8091",
            &cfg,
            8090
        ));
        assert!(!is_discovery_target_allowed(
            mon,
            "http://192.0.2.10:8090",
            &cfg,
            8090
        ));
        assert!(!is_discovery_target_allowed(
            mon,
            "http://198.51.100.10:8080",
            &cfg,
            8090
        ));
        assert!(!is_discovery_target_allowed(
            mon,
            "http://169.254.169.254:8082",
            &cfg,
            8090
        ));
        assert!(!is_discovery_target_allowed(
            mon,
            "http://192.0.2.10:22",
            &cfg,
            8090
        ));
    }

    #[test]
    fn parses_example_config_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/gateway.example.toml");
        let cfg = GatewayConfig::load_from_path(&path).unwrap();
        assert_eq!(cfg.server.listen_addr, "127.0.0.1:8090");
        assert!(cfg.backends.len() >= 4);
    }
}
