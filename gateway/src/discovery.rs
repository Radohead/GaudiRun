use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use futures_util::future::join_all;
use http_body_util::BodyExt;
use hyper::Request;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::{
    is_discovery_target_allowed, parse_listen_port, BackendConfig, BackendKind, DiscoveryConfig,
    ThinkingParamStyle,
};
use crate::prefix_index::{
    build_probe_indices, CANON_SPEC_VERSION_V2, GATEWAY_PREFIX_HASH_SCHEME,
    HASH_SCHEME_TOKEN_SPLITMIX64_V1, HASH_SCHEME_UTF8_CANON_V2, MAX_PROBE_STEPS,
    RADIX_DIGEST_SCHEMA_V1, RADIX_DIGEST_SCHEMA_V2,
};

pub const MAX_RADIX_PROBE_STEPS: usize = MAX_PROBE_STEPS;

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitState {
    Closed,
    Draining,
    Open,
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RadixDigestStatus {
    Unknown,
    Supported,
    KeyspaceMismatch,
    Unsupported404,
    ProbeError,
}

impl RadixDigestStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Supported => "supported",
            Self::KeyspaceMismatch => "keyspace_mismatch",
            Self::Unsupported404 => "unsupported_404",
            Self::ProbeError => "probe_error",
        }
    }
}

/// Zero-dependency Bloom filter for compact `/v1/radix_digest` prefix membership tests.
#[derive(Debug, Clone)]
pub struct RadixBloomFilter {
    pub bits: Vec<u8>,
    pub num_bits: usize,
    pub num_hashes: u32,
}

impl RadixBloomFilter {
    pub fn new(num_bits: usize, num_hashes: u32) -> Option<Self> {
        if num_bits == 0 || num_bits > 8 * 1024 * 1024 || num_hashes == 0 || num_hashes > 16 {
            return None;
        }
        let byte_len = num_bits.div_ceil(8);
        Some(Self {
            bits: vec![0u8; byte_len],
            num_bits,
            num_hashes,
        })
    }

    pub fn from_bytes(bits: Vec<u8>, num_bits: usize, num_hashes: u32) -> Option<Self> {
        if num_bits == 0 || num_bits > 8 * 1024 * 1024 || num_hashes == 0 || num_hashes > 16 {
            return None;
        }
        if bits.len().saturating_mul(8) < num_bits {
            return None;
        }
        Some(Self {
            bits,
            num_bits,
            num_hashes,
        })
    }

    fn hash_pair(key: u128) -> (u64, u64) {
        let mut h = Sha256::new();
        h.update(key.to_be_bytes());
        let d: [u8; 32] = h.finalize().into();
        let h1 = u64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
        let h2 = u64::from_be_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]) | 1;
        (h1, h2)
    }

    pub fn insert(&mut self, key: u128) {
        let (h1, h2) = Self::hash_pair(key);
        let m = self.num_bits as u64;
        for i in 0..u64::from(self.num_hashes) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            self.bits[bit / 8] |= 1u8 << (bit % 8);
        }
    }

    pub fn contains(&self, key: u128) -> bool {
        let (h1, h2) = Self::hash_pair(key);
        let m = self.num_bits as u64;
        for i in 0..u64::from(self.num_hashes) {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            if (self.bits[bit / 8] & (1u8 << (bit % 8))) == 0 {
                return false;
            }
        }
        true
    }
}

/// Minimal RFC 4648 base64 decoder (zero external dependency, bounded size).
pub fn decode_base64_standard(input: &str) -> Option<Vec<u8>> {
    const MAX_B64_LEN: usize = 2 * 1024 * 1024;
    if input.len() > MAX_B64_LEN {
        return None;
    }
    let cleaned: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !cleaned.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return None;
        }
    }
    Some(out)
}

#[derive(Debug, Clone)]
pub struct RadixDigestData {
    pub schema_version: u64,
    pub hash_scheme: String,
    pub epoch: u64,
    pub block_tokens: usize,
    pub updated_at_ms: u64,
    pub total_cached_blocks: usize,
    pub exact_hashes: HashSet<u128>,
    pub bloom: Option<RadixBloomFilter>,
}

/// Fail-closed negotiation outcome for `/v1/radix_digest`.
#[derive(Debug)]
pub enum RadixDigestParseOutcome {
    Supported(RadixDigestData),
    KeyspaceMismatch {
        schema_version: u64,
        expected_scheme: &'static str,
        actual_scheme: String,
    },
    Invalid,
}

impl RadixDigestData {
    pub fn contains_block(&self, key: u128) -> bool {
        if self.exact_hashes.contains(&key) {
            return true;
        }
        if let Some(ref bf) = self.bloom {
            return bf.contains(key);
        }
        false
    }

    pub fn match_longest_blocks(&self, blocks: &[u128]) -> usize {
        let mut probes = [0usize; MAX_PROBE_STEPS];
        let n_probes = build_probe_indices(blocks.len(), &mut probes);
        for &idx in &probes[..n_probes] {
            if self.exact_hashes.contains(&blocks[idx]) {
                return idx + 1;
            }
            if let Some(ref bf) = self.bloom {
                // P1-3: Require multi-block Bloom corroboration (3-block for idx >= 2,
                // 2-block for idx == 1 or multi-block idx == 0) to collapse 32-step compound
                // false-positive amplification from 31.6%..66.9% down to <0.02%.
                let corroborated = if idx >= 2 {
                    bf.contains(blocks[idx])
                        && bf.contains(blocks[0])
                        && bf.contains(blocks[idx - 1])
                } else if blocks.len() >= 2 {
                    bf.contains(blocks[0]) && bf.contains(blocks[1])
                } else {
                    bf.contains(blocks[0])
                };
                if corroborated {
                    return idx + 1;
                }
            }
        }
        0
    }
}

pub fn parse_hex_u128(hex: &str) -> Option<u128> {
    let trimmed = hex.trim().strip_prefix("0x").unwrap_or(hex.trim());
    if trimmed.is_empty() || trimmed.len() > 32 {
        return None;
    }
    u128::from_str_radix(trimmed, 16).ok()
}

/// Parses and negotiates `/v1/radix_digest` against `GATEWAY_PREFIX_HASH_SCHEME`
/// (`docs/radix_digest_contract.md` v2). Fail-closed invariants:
/// - Missing or unknown `schema_version` -> `Invalid` (no silent default to `1`).
/// - `schema_version == 1` with missing or `token_splitmix64_b256_v1` scheme -> `KeyspaceMismatch`.
/// - `schema_version == 1` claiming `utf8_canon_sha256_b256_v2` -> `Invalid`.
/// - `schema_version == 2` with missing/empty `hash_scheme` or header/body conflict -> `Invalid`.
/// - `schema_version == 2` with any scheme != `GATEWAY_PREFIX_HASH_SCHEME` -> `KeyspaceMismatch`.
pub fn parse_radix_digest_outcome(
    body: &Value,
    header_hash_scheme: Option<&str>,
    now_ms: u64,
) -> RadixDigestParseOutcome {
    if !body.is_object() {
        return RadixDigestParseOutcome::Invalid;
    }
    let Some(schema_ver) = body.get("schema_version").and_then(Value::as_u64) else {
        return RadixDigestParseOutcome::Invalid;
    };
    let hdr_scheme = header_hash_scheme
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let body_scheme: Option<&str> = match body.get("hash_scheme") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let Some(s) = v.as_str().map(str::trim) else {
                return RadixDigestParseOutcome::Invalid;
            };
            if s.is_empty() {
                return RadixDigestParseOutcome::Invalid;
            }
            Some(s)
        }
    };

    if let (Some(hs), Some(bs)) = (hdr_scheme, body_scheme) {
        if hs != bs {
            return RadixDigestParseOutcome::Invalid;
        }
    }

    match schema_ver {
        RADIX_DIGEST_SCHEMA_V1 => {
            let actual = body_scheme
                .or(hdr_scheme)
                .unwrap_or(HASH_SCHEME_TOKEN_SPLITMIX64_V1);
            if actual == HASH_SCHEME_UTF8_CANON_V2 {
                // v1 never specified utf8_canon_sha256_b256_v2; reject malformed claim.
                return RadixDigestParseOutcome::Invalid;
            }
            return RadixDigestParseOutcome::KeyspaceMismatch {
                schema_version: schema_ver,
                expected_scheme: GATEWAY_PREFIX_HASH_SCHEME,
                actual_scheme: actual.to_string(),
            };
        }
        RADIX_DIGEST_SCHEMA_V2 => {
            let Some(actual) = body_scheme else {
                return RadixDigestParseOutcome::Invalid;
            };
            if actual != GATEWAY_PREFIX_HASH_SCHEME {
                return RadixDigestParseOutcome::KeyspaceMismatch {
                    schema_version: schema_ver,
                    expected_scheme: GATEWAY_PREFIX_HASH_SCHEME,
                    actual_scheme: actual.to_string(),
                };
            }
            if let Some(csv) = body.get("canon_spec_version") {
                if !csv.is_null() && csv.as_u64() != Some(CANON_SPEC_VERSION_V2) {
                    return RadixDigestParseOutcome::Invalid;
                }
            }
        }
        _ => return RadixDigestParseOutcome::Invalid,
    }

    let epoch = body.get("epoch").and_then(Value::as_u64).unwrap_or(0);
    let block_tokens = match body.get("block_tokens") {
        None | Some(Value::Null) => 256usize,
        Some(v) => {
            let Some(n) = v.as_u64() else {
                return RadixDigestParseOutcome::Invalid;
            };
            if n == 0 {
                return RadixDigestParseOutcome::Invalid;
            }
            n as usize
        }
    };
    let mut exact_hashes = HashSet::new();
    if let Some(arr) = body.get("prefix_hashes").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                if let Some(k) = parse_hex_u128(s) {
                    exact_hashes.insert(k);
                }
            }
        }
    }
    let bloom = match body.get("bloom_filter") {
        None | Some(Value::Null) => None,
        Some(bf) => {
            if let Some(alg) = bf.get("hash_alg") {
                if !alg.is_null() && alg.as_str() != Some("sha256_double_hash") {
                    return RadixDigestParseOutcome::Invalid;
                }
            }
            let Some(bits_b64) = bf.get("bits_base64").and_then(Value::as_str) else {
                return RadixDigestParseOutcome::Invalid;
            };
            let Some(num_bits) = bf.get("num_bits").and_then(Value::as_u64) else {
                return RadixDigestParseOutcome::Invalid;
            };
            let Some(num_hashes) = bf.get("num_hashes").and_then(Value::as_u64) else {
                return RadixDigestParseOutcome::Invalid;
            };
            let Some(bits) = decode_base64_standard(bits_b64) else {
                return RadixDigestParseOutcome::Invalid;
            };
            let Some(parsed_bf) =
                RadixBloomFilter::from_bytes(bits, num_bits as usize, num_hashes as u32)
            else {
                return RadixDigestParseOutcome::Invalid;
            };
            Some(parsed_bf)
        }
    };
    let total_cached_blocks = body
        .get("total_cached_blocks")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(exact_hashes.len());

    RadixDigestParseOutcome::Supported(RadixDigestData {
        schema_version: schema_ver,
        hash_scheme: GATEWAY_PREFIX_HASH_SCHEME.to_string(),
        epoch,
        block_tokens,
        updated_at_ms: now_ms,
        total_cached_blocks,
        exact_hashes,
        bloom,
    })
}

/// Convenience wrapper returning `Some` strictly when schema v2 and `hash_scheme` match.
pub fn parse_radix_digest_json(body: &Value, now_ms: u64) -> Option<RadixDigestData> {
    match parse_radix_digest_outcome(body, None, now_ms) {
        RadixDigestParseOutcome::Supported(data) => Some(data),
        RadixDigestParseOutcome::KeyspaceMismatch { .. } | RadixDigestParseOutcome::Invalid => None,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CapabilitySources {
    pub prefill_cap: &'static str,
    pub max_concurrency: &'static str,
    pub max_model_len: &'static str,
    pub supports_vision: &'static str,
    pub supports_video: &'static str,
    pub supports_function_calling: &'static str,
    pub supports_guided_decoding: &'static str,
    pub prefill_tps: &'static str,
    pub models: &'static str,
}

impl Default for CapabilitySources {
    fn default() -> Self {
        Self {
            prefill_cap: "kind_default",
            max_concurrency: "default",
            max_model_len: "default",
            supports_vision: "default",
            supports_video: "default",
            supports_function_calling: "default",
            supports_guided_decoding: "default",
            prefill_tps: "default",
            models: "config",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendSnapshot {
    pub id: String,
    pub base_url: String,
    pub kind: BackendKind,
    pub models: Vec<String>,
    pub virtual_groups: Vec<String>,
    pub thinking_param_style: ThinkingParamStyle,
    pub max_concurrency: usize,
    pub sweet_cap: usize,
    pub prefill_cap: usize,
    pub max_model_len: usize,
    pub supports_vision: bool,
    pub supports_video: bool,
    pub supports_function_calling: bool,
    pub supports_guided_decoding: bool,
    pub peer_shm_group: Option<String>,
    pub prefill_tps: f64,
    pub remote: bool,
    pub topology: Option<String>,
    pub dp_groups: Option<usize>,
    pub capability_sources: CapabilitySources,
    #[serde(skip)]
    pub api_key_env: Option<String>,

    // Live health, readiness & concurrency telemetry
    pub circuit: CircuitState,
    pub healthy: bool,
    pub ready_ok: bool,
    pub ready_http_status: Option<u16>,
    pub draining: bool,
    pub stalled: bool,
    pub roce_degraded: bool,
    pub active_requests: usize,
    pub pending_requests: usize,
    pub prefilling_requests: usize,
    pub effective_prefilling: usize,
    pub kv_pool_utilization: f64,
    pub prefix_cache_hit_rate: Option<f64>,
    pub dp_skew_ratio: Option<f64>,
    pub slowpath_degraded: bool,
    pub slowpath_alerts: Vec<String>,
    pub comm_backend: Option<String>,
    pub effective_manifest: Option<Value>,
    pub radix_digest_status: RadixDigestStatus,
    pub radix_digest_fresh: bool,
    pub radix_digest_epoch: u64,
    pub radix_digest_cached_blocks: usize,
    pub radix_digest_hash_scheme: Option<String>,
    pub radix_digest_mismatch_reason: Option<String>,
    pub overflow_cooldown_until_ms: u64,
    pub gw_dispatched_inflight: usize,
    pub gw_unacked_dispatch: usize,
    pub effective_inflight: usize,
    pub pressure: f64,
    pub recent_429: bool,
    pub model_cards: Vec<Value>,
}

impl BackendSnapshot {
    pub fn from_config(cfg: &BackendConfig) -> Self {
        let (max_concurrency, mc_src) = cfg.effective_max_concurrency(None);
        let sweet_cap = BackendConfig::compute_sweet_cap(max_concurrency, cfg.sweet_cap);
        let (prefill_cap, pf_src) = cfg.effective_prefill_cap(None);
        let (max_model_len, ml_src) = cfg.effective_max_model_len(None, None);
        let (supports_vision, vis_src) = match cfg.supports_vision {
            Some(v) => (v, "config_override"),
            None => (false, "default"),
        };
        let (supports_video, vid_src) = match cfg.supports_video {
            Some(v) => (v, "config_override"),
            None => (false, "default"),
        };
        let (supports_function_calling, fc_src) = match cfg.supports_function_calling {
            Some(v) => (v, "config_override"),
            None => (true, "default"),
        };
        let (supports_guided_decoding, gd_src) = match cfg.supports_guided_decoding {
            Some(v) => (v, "config_override"),
            None => (true, "default"),
        };
        let (prefill_tps, tps_src) = match cfg.prefill_tps {
            Some(v) => (v.max(100.0), "config_override"),
            None => (crate::config::DEFAULT_FALLBACK_PREFILL_TPS, "default"),
        };
        let models_src = if cfg.models.is_empty() {
            "none"
        } else {
            "config"
        };
        Self {
            id: cfg.id.clone(),
            base_url: cfg.base_url.trim_end_matches('/').to_string(),
            kind: cfg.kind,
            models: cfg.models.clone(),
            virtual_groups: cfg.virtual_groups.clone(),
            thinking_param_style: cfg.thinking_param_style,
            max_concurrency,
            sweet_cap,
            prefill_cap,
            max_model_len,
            supports_vision,
            supports_video,
            supports_function_calling,
            supports_guided_decoding,
            peer_shm_group: cfg.peer_shm_group.clone(),
            prefill_tps,
            remote: cfg.remote,
            topology: None,
            dp_groups: None,
            capability_sources: CapabilitySources {
                prefill_cap: pf_src,
                max_concurrency: mc_src,
                max_model_len: ml_src,
                supports_vision: vis_src,
                supports_video: vid_src,
                supports_function_calling: fc_src,
                supports_guided_decoding: gd_src,
                prefill_tps: tps_src,
                models: models_src,
            },
            api_key_env: cfg.api_key_env.clone(),
            circuit: CircuitState::Closed,
            healthy: true,
            ready_ok: true,
            ready_http_status: None,
            draining: false,
            stalled: false,
            roce_degraded: false,
            active_requests: 0,
            pending_requests: 0,
            prefilling_requests: 0,
            effective_prefilling: 0,
            kv_pool_utilization: 0.0,
            prefix_cache_hit_rate: None,
            dp_skew_ratio: None,
            slowpath_degraded: false,
            slowpath_alerts: Vec::new(),
            comm_backend: None,
            effective_manifest: None,
            radix_digest_status: RadixDigestStatus::Unknown,
            radix_digest_fresh: false,
            radix_digest_epoch: 0,
            radix_digest_cached_blocks: 0,
            radix_digest_hash_scheme: None,
            radix_digest_mismatch_reason: None,
            overflow_cooldown_until_ms: 0,
            gw_dispatched_inflight: 0,
            gw_unacked_dispatch: 0,
            effective_inflight: 0,
            pressure: 0.0,
            recent_429: false,
            model_cards: Vec::new(),
        }
    }

    pub fn supports_model(&self, model: &str) -> bool {
        if model.is_empty() {
            return true;
        }
        self.models.iter().any(|m| m == model) || self.virtual_groups.iter().any(|g| g == model)
    }

    pub fn compute_pressure(
        effective_inflight: usize,
        max_concurrency: usize,
        kv_util: f64,
        prefilling: usize,
        prefill_cap: usize,
    ) -> f64 {
        Self::compute_pressure_with_kv_redline(
            effective_inflight,
            max_concurrency,
            kv_util,
            0.90,
            prefilling,
            prefill_cap,
        )
    }

    pub fn compute_pressure_with_kv_redline(
        effective_inflight: usize,
        max_concurrency: usize,
        kv_util: f64,
        kv_redline: f64,
        prefilling: usize,
        prefill_cap: usize,
    ) -> f64 {
        let conc_p = effective_inflight as f64 / max_concurrency.max(1) as f64;
        let kv_p = kv_util / kv_redline.clamp(0.10, 1.0);
        let pf_p = prefilling as f64 / prefill_cap.max(1) as f64;
        conc_p.max(kv_p).max(pf_p).max(0.0)
    }
}

#[derive(Debug, Default, Clone)]
pub struct ParsedHealth {
    pub active_requests: Option<usize>,
    pub pending_requests: Option<usize>,
    pub prefilling_requests: Option<usize>,
    pub max_concurrency: Option<usize>,
    pub max_seq_len: Option<usize>,
    pub prefill_cap: Option<usize>,
    pub dp_groups: Option<usize>,
    pub topology: Option<String>,
    pub model: Option<String>,
    pub kv_pool_utilization: Option<f64>,
    pub draining: Option<bool>,
    pub ready: Option<bool>,
    pub stalled: Option<bool>,
    pub roce_degraded: bool,
    pub prefix_cache_hit_rate: Option<f64>,
    pub vision_enabled: Option<bool>,
    pub guided_decoding_enabled: Option<bool>,
    pub prefill_tps: Option<f64>,
    pub dp_skew_ratio: Option<f64>,
    pub slowpath_degraded: bool,
    pub slowpath_alerts: Vec<String>,
    pub comm_backend: Option<String>,
    pub effective_manifest: Option<Value>,
}

/// Derives backend long-prefill concurrency capacity from `/health` & `effective_manifest`
/// without relying on static TOML hardcoding:
/// 1. Explicit self-report (`prefill_cap` / `max_concurrent_prefills` in `/health` or `effective_manifest`)
/// 2. G2M single-slot chunked prefill engine (`chunked_prefill_slice > 0`) or single DP group (`dp_groups == 1`) -> `1`
/// 3. Non-chunked multi-DP parallel prefill engine (`dp_prefill_enabled == true` & `dp_groups > 1`) -> `dp_groups`
fn derive_probed_prefill_cap(body: &Value) -> Option<usize> {
    let explicit = body
        .get("prefill_cap")
        .or_else(|| body.get("max_concurrent_prefills"))
        .or_else(|| {
            body.get("effective_manifest").and_then(|em| {
                em.get("prefill_cap")
                    .or_else(|| em.get("max_concurrent_prefills"))
            })
        })
        .and_then(Value::as_u64)
        .filter(|&v| v >= 1)
        .map(|v| v as usize);
    if explicit.is_some() {
        return explicit;
    }

    // G2M chunked prefill uses a single process-wide active_prefill slot for long contexts (>8K)
    // across TP4 / DP2xTP4 / DP4 (dp_prefill only batches <=2K short waves).
    if body
        .get("chunked_prefill_slice")
        .and_then(Value::as_u64)
        .is_some_and(|v| v > 0)
    {
        return Some(1);
    }

    let dp_groups = body
        .get("dp_groups")
        .and_then(Value::as_u64)
        .filter(|&v| v >= 1)
        .map(|v| v as usize);
    let dp_prefill_enabled = body.get("dp_prefill_enabled").and_then(Value::as_bool);
    match (dp_groups, dp_prefill_enabled) {
        (Some(1), _) => Some(1),
        (Some(dp), Some(true)) => Some(dp),
        (Some(_), Some(false)) => Some(1),
        _ => None,
    }
}

#[derive(Debug, Default, Clone)]
pub struct ProbedModelCapabilities {
    pub model_ids: Vec<String>,
    pub max_model_len: Option<usize>,
    pub supports_vision: Option<bool>,
    pub supports_video: Option<bool>,
    pub supports_function_calling: Option<bool>,
    pub supports_guided_decoding: Option<bool>,
}

/// Extracts dynamic model IDs and capabilities from `GET /v1/models` `data` array.
pub fn parse_model_card_capabilities(cards: &[Value]) -> ProbedModelCapabilities {
    let mut out = ProbedModelCapabilities::default();
    let mut seen_ids = HashSet::new();
    for card in cards {
        if let Some(id) = card
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if seen_ids.insert(id.to_string()) {
                out.model_ids.push(id.to_string());
            }
        }
        if let Some(ml) = card
            .get("max_model_len")
            .or_else(|| card.get("max_context_tokens"))
            .and_then(Value::as_u64)
            .filter(|&v| v >= 32)
            .map(|v| v as usize)
        {
            out.max_model_len = Some(out.max_model_len.map_or(ml, |prev| prev.max(ml)));
        }
        if let Some(v) = card.get("supports_vision").and_then(Value::as_bool) {
            out.supports_vision = Some(out.supports_vision.unwrap_or(false) || v);
        }
        if let Some(v) = card.get("supports_video").and_then(Value::as_bool) {
            out.supports_video = Some(out.supports_video.unwrap_or(false) || v);
        }
        if let Some(mods) = card.get("input_modalities").and_then(Value::as_array) {
            let has_img = mods.iter().any(|m| m.as_str() == Some("image"));
            let has_vid = mods.iter().any(|m| m.as_str() == Some("video"));
            if has_img {
                out.supports_vision = Some(true);
            }
            if has_vid {
                out.supports_video = Some(true);
            }
        }
        if let Some(v) = card.get("supports_function_calling").and_then(Value::as_bool) {
            out.supports_function_calling =
                Some(out.supports_function_calling.unwrap_or(false) || v);
        }
        if let Some(v) = card.get("supports_guided_decoding").and_then(Value::as_bool) {
            out.supports_guided_decoding = Some(out.supports_guided_decoding.unwrap_or(false) || v);
        }
    }
    out
}

/// Normalizes DSV4.1 (v2.0/v2.1), Mistral 5 (`ServingEngine`), and non-G2M `/health` JSON payloads.
pub fn parse_health_json(body: &Value) -> ParsedHealth {
    let slowpath_alerts: Vec<String> = body
        .get("slowpath_alerts")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| Some(v.to_string()))
                })
                .collect()
        })
        .unwrap_or_default();

    let slowpath_degraded = body
        .get("slowpath_degraded")
        .and_then(Value::as_bool)
        .unwrap_or(!slowpath_alerts.is_empty());

    let mut out = ParsedHealth {
        active_requests: body
            .get("active_requests")
            .and_then(Value::as_u64)
            .map(|v| v as usize),
        pending_requests: body
            .get("pending_requests")
            .and_then(Value::as_u64)
            .map(|v| v as usize),
        prefilling_requests: body
            .get("prefilling_requests")
            .and_then(Value::as_u64)
            .map(|v| v as usize),
        max_concurrency: body
            .get("max_concurrency")
            .and_then(Value::as_u64)
            .filter(|&v| v >= 1)
            .map(|v| v as usize),
        max_seq_len: body
            .get("max_seq_len")
            .or_else(|| body.get("max_model_len"))
            .and_then(Value::as_u64)
            .filter(|&v| v >= 32)
            .map(|v| v as usize),
        prefill_cap: derive_probed_prefill_cap(body),
        dp_groups: body
            .get("dp_groups")
            .and_then(Value::as_u64)
            .filter(|&v| v >= 1)
            .map(|v| v as usize),
        topology: body
            .get("topology")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        model: body
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        draining: body.get("draining").and_then(Value::as_bool),
        ready: body.get("ready").and_then(Value::as_bool),
        stalled: body.get("stalled").and_then(Value::as_bool),
        roce_degraded: body
            .get("roce_degraded")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        vision_enabled: body.get("vision_enabled").and_then(Value::as_bool),
        guided_decoding_enabled: body.get("guided_decoding_enabled").and_then(Value::as_bool),
        prefill_tps: body
            .get("prefill_tps")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0),
        dp_skew_ratio: body
            .get("dp_skew_ratio")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0),
        slowpath_degraded,
        slowpath_alerts,
        comm_backend: body
            .get("comm_backend")
            .and_then(Value::as_str)
            .map(str::to_string),
        effective_manifest: body.get("effective_manifest").cloned(),
        ..Default::default()
    };

    // DSV4.1 KV utilization (max across top-level + valid per-rank entries), top-level override,
    // or Mistral 5 page ratio.
    let mut max_kv: Option<f64> = None;
    if let Some(u) = body.get("kv_pool_utilization").and_then(Value::as_f64) {
        if u.is_finite() {
            max_kv = Some(u.clamp(0.0, 1.0));
        }
    }
    if let Some(hb) = body.get("hbm_breakdown") {
        if let Some(u) = hb.get("kv_pool_utilization").and_then(Value::as_f64) {
            if u.is_finite() {
                let c = u.clamp(0.0, 1.0);
                max_kv = Some(max_kv.map_or(c, |prev| prev.max(c)));
            }
        }
        if let Some(ranks) = hb.get("ranks").and_then(Value::as_array) {
            for r in ranks {
                let valid = r.get("valid").and_then(Value::as_bool).unwrap_or(true);
                if !valid {
                    continue;
                }
                if let Some(u) = r.get("kv_pool_utilization").and_then(Value::as_f64) {
                    if u.is_finite() {
                        let c = u.clamp(0.0, 1.0);
                        max_kv = Some(max_kv.map_or(c, |prev| prev.max(c)));
                    }
                }
            }
        }
    }
    if max_kv.is_none() {
        if let (Some(used), Some(total)) = (
            body.get("kv_pool_pages_used").and_then(Value::as_u64),
            body.get("kv_pool_pages_total").and_then(Value::as_u64),
        ) {
            if total > 0 {
                max_kv = Some((used as f64 / total as f64).clamp(0.0, 1.0));
            }
        }
    }
    out.kv_pool_utilization = max_kv;

    // Prefix cache hit rate (direct or derived from hits/misses)
    if let Some(r) = body
        .get("prefix_cache_token_hit_rate")
        .and_then(Value::as_f64)
    {
        out.prefix_cache_hit_rate = Some(r.clamp(0.0, 1.0));
    } else if let (Some(hits), Some(misses)) = (
        body.get("prefix_cache_hits").and_then(Value::as_u64),
        body.get("prefix_cache_misses").and_then(Value::as_u64),
    ) {
        let sum = hits + misses;
        if sum > 0 {
            out.prefix_cache_hit_rate = Some(hits as f64 / sum as f64);
        }
    }

    out
}

/// Applies GaudiRun `v2.1` `/ready` probe payload (`{ready, reason, stalled}`).
pub fn apply_ready_probe(snap: &mut BackendSnapshot, status: u16, body: Option<&Value>) {
    snap.ready_http_status = Some(status);
    if status != 200 {
        snap.ready_ok = false;
    }
    if let Some(v) = body {
        let ready = v
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(status == 200);
        let reason = v.get("reason").and_then(Value::as_str).unwrap_or("");
        let stalled = v
            .get("stalled")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || reason == "stalled";
        snap.stalled = stalled;
        snap.ready_ok = ready && status == 200;
        if reason == "draining" {
            snap.draining = true;
            snap.circuit = CircuitState::Draining;
            snap.healthy = false;
            snap.ready_ok = false;
        } else if !snap.ready_ok {
            snap.healthy = false;
        }
    } else if status != 200 {
        snap.ready_ok = false;
        snap.healthy = false;
    } else {
        snap.ready_ok = true;
    }
}

pub struct BackendRuntime {
    pub config: BackendConfig,
    pub kv_redline: f64,
    pub gw_dispatched_inflight: AtomicUsize,
    pub gw_unacked_dispatch: AtomicUsize,
    pub gw_active_long_prefills: AtomicUsize,
    pub last_health_epoch_ms: AtomicU64,
    pub last_429_epoch_ms: AtomicU64,
    pub overflow_cooldown_until_ms: AtomicU64,
    state: Mutex<BackendLiveState>,
}

struct BackendLiveState {
    circuit: CircuitState,
    consecutive_ok_probes: u32,
    ready_ok: bool,
    ready_http_status: Option<u16>,
    draining: bool,
    stalled: bool,
    roce_degraded: bool,
    active_requests: usize,
    pending_requests: usize,
    prefilling_requests: usize,
    kv_pool_utilization: f64,
    prefix_cache_hit_rate: Option<f64>,
    dp_skew_ratio: Option<f64>,
    slowpath_degraded: bool,
    slowpath_alerts: Vec<String>,
    comm_backend: Option<String>,
    effective_manifest: Option<Value>,
    // Dynamically probed backend capabilities (from /health + /v1/models)
    probed_max_concurrency: Option<usize>,
    probed_prefill_cap: Option<usize>,
    probed_max_model_len: Option<usize>,
    probed_vision_enabled: Option<bool>,
    probed_guided_decoding_enabled: Option<bool>,
    probed_prefill_tps: Option<f64>,
    probed_dp_groups: Option<usize>,
    probed_topology: Option<String>,
    probed_health_model: Option<String>,
    probed_model_caps: ProbedModelCapabilities,
    radix_digest_status: RadixDigestStatus,
    radix_digest_data: Option<RadixDigestData>,
    radix_digest_etag: Option<String>,
    radix_digest_hash_scheme: Option<String>,
    radix_digest_mismatch_reason: Option<String>,
    next_radix_reprobe_ms: u64,
    model_cards: Vec<Value>,
}

impl BackendRuntime {
    fn new(config: BackendConfig, kv_redline: f64) -> Self {
        Self {
            config,
            kv_redline: kv_redline.clamp(0.10, 1.0),
            gw_dispatched_inflight: AtomicUsize::new(0),
            gw_unacked_dispatch: AtomicUsize::new(0),
            gw_active_long_prefills: AtomicUsize::new(0),
            last_health_epoch_ms: AtomicU64::new(0),
            last_429_epoch_ms: AtomicU64::new(0),
            overflow_cooldown_until_ms: AtomicU64::new(0),
            state: Mutex::new(BackendLiveState {
                circuit: CircuitState::Closed,
                consecutive_ok_probes: 0,
                ready_ok: true,
                ready_http_status: None,
                draining: false,
                stalled: false,
                roce_degraded: false,
                active_requests: 0,
                pending_requests: 0,
                prefilling_requests: 0,
                kv_pool_utilization: 0.0,
                prefix_cache_hit_rate: None,
                dp_skew_ratio: None,
                slowpath_degraded: false,
                slowpath_alerts: Vec::new(),
                comm_backend: None,
                effective_manifest: None,
                probed_max_concurrency: None,
                probed_prefill_cap: None,
                probed_max_model_len: None,
                probed_vision_enabled: None,
                probed_guided_decoding_enabled: None,
                probed_prefill_tps: None,
                probed_dp_groups: None,
                probed_topology: None,
                probed_health_model: None,
                probed_model_caps: ProbedModelCapabilities::default(),
                radix_digest_status: RadixDigestStatus::Unknown,
                radix_digest_data: None,
                radix_digest_etag: None,
                radix_digest_hash_scheme: None,
                radix_digest_mismatch_reason: None,
                next_radix_reprobe_ms: 0,
                model_cards: Vec::new(),
            }),
        }
    }

    pub fn snapshot(&self, now_ms: u64) -> BackendSnapshot {
        self.snapshot_with_stale(now_ms, 15_000)
    }

    fn build_snapshot_locked(
        &self,
        st: &BackendLiveState,
        now_ms: u64,
        radix_stale_ms: u64,
    ) -> BackendSnapshot {
        let gw_disp = self.gw_dispatched_inflight.load(Ordering::Acquire);
        let last_health = self.last_health_epoch_ms.load(Ordering::Acquire);
        let unacked = if last_health == 0 || now_ms.saturating_sub(last_health) <= 2_000 {
            self.gw_unacked_dispatch.load(Ordering::Acquire)
        } else {
            0
        };
        // `gw_disp` already includes `unacked` dispatches since last /health, whereas
        // `active + pending` is the backend's last reported load before `unacked` arrived.
        let eff = (st.active_requests + st.pending_requests + unacked).max(gw_disp);
        let gw_long_pf = self.gw_active_long_prefills.load(Ordering::Acquire);
        let eff_pf = st.prefilling_requests.max(gw_long_pf);
        let last_429 = self.last_429_epoch_ms.load(Ordering::Acquire);
        let recent_429 = last_429 > 0 && now_ms.saturating_sub(last_429) <= 2_000;
        let healthy = matches!(st.circuit, CircuitState::Closed | CircuitState::HalfOpen)
            && !st.draining
            && !st.stalled
            && st.ready_ok;

        // Resolve live capabilities: explicit TOML override > probed /health > probed /v1/models > default
        let (eff_max_conc, mc_src) = self
            .config
            .effective_max_concurrency(st.probed_max_concurrency);
        let eff_sweet_cap = BackendConfig::compute_sweet_cap(eff_max_conc, self.config.sweet_cap);
        let (eff_prefill_cap, pf_src) = self.config.effective_prefill_cap(st.probed_prefill_cap);
        let (eff_max_model_len, ml_src) = self
            .config
            .effective_max_model_len(st.probed_max_model_len, st.probed_model_caps.max_model_len);
        let (eff_vision, vis_src) = match self.config.supports_vision {
            Some(v) => (v, "config_override"),
            None => match st.probed_vision_enabled {
                Some(v) => (v, "probed_health"),
                None => match st.probed_model_caps.supports_vision {
                    Some(v) => (v, "probed_models"),
                    None => (false, "default"),
                },
            },
        };
        let (eff_video, vid_src) = match self.config.supports_video {
            Some(v) => (v, "config_override"),
            None => match st.probed_model_caps.supports_video {
                Some(v) => (v, "probed_models"),
                None => (false, "default"),
            },
        };
        let (eff_fc, fc_src) = match self.config.supports_function_calling {
            Some(v) => (v, "config_override"),
            None => match st.probed_model_caps.supports_function_calling {
                Some(v) => (v, "probed_models"),
                None => (true, "default"),
            },
        };
        let (eff_guided, gd_src) = match self.config.supports_guided_decoding {
            Some(v) => (v, "config_override"),
            None => match st.probed_guided_decoding_enabled {
                Some(v) => (v, "probed_health"),
                None => match st.probed_model_caps.supports_guided_decoding {
                    Some(v) => (v, "probed_models"),
                    None => (true, "default"),
                },
            },
        };
        let (eff_prefill_tps, tps_src) = match self.config.prefill_tps {
            Some(v) => (v.max(100.0), "config_override"),
            None => match st.probed_prefill_tps {
                Some(v) => (v.max(100.0), "probed_health"),
                None => (crate::config::DEFAULT_FALLBACK_PREFILL_TPS, "default"),
            },
        };

        // Merge static config model aliases with dynamically probed /v1/models & /health.model
        let mut merged_models: Vec<String> = Vec::new();
        let mut seen_models: HashSet<String> = HashSet::new();
        for m in &self.config.models {
            if seen_models.insert(m.clone()) {
                merged_models.push(m.clone());
            }
        }
        let mut added_probed_model = false;
        for m in &st.probed_model_caps.model_ids {
            if seen_models.insert(m.clone()) {
                merged_models.push(m.clone());
                added_probed_model = true;
            }
        }
        if let Some(ref hm) = st.probed_health_model {
            if seen_models.insert(hm.clone()) {
                merged_models.push(hm.clone());
                added_probed_model = true;
            }
        }
        let models_src = match (!self.config.models.is_empty(), added_probed_model) {
            (true, true) => "config+probed",
            (false, true) => "probed",
            (true, false) => "config",
            (false, false) => "none",
        };

        let pressure = BackendSnapshot::compute_pressure_with_kv_redline(
            eff,
            eff_max_conc,
            st.kv_pool_utilization,
            self.kv_redline,
            eff_pf,
            eff_prefill_cap,
        );
        let (radix_fresh, radix_epoch, radix_blocks) = match (&st.radix_digest_status, &st.radix_digest_data) {
            (RadixDigestStatus::Supported, Some(d)) => {
                let fresh = now_ms == 0 || now_ms.saturating_sub(d.updated_at_ms) <= radix_stale_ms;
                (fresh, d.epoch, d.total_cached_blocks)
            }
            _ => (false, 0, 0),
        };

        let mut snap = BackendSnapshot::from_config(&self.config);
        snap.models = merged_models;
        snap.max_concurrency = eff_max_conc;
        snap.sweet_cap = eff_sweet_cap;
        snap.prefill_cap = eff_prefill_cap;
        snap.max_model_len = eff_max_model_len;
        snap.supports_vision = eff_vision;
        snap.supports_video = eff_video;
        snap.supports_function_calling = eff_fc;
        snap.supports_guided_decoding = eff_guided;
        snap.prefill_tps = eff_prefill_tps;
        snap.topology = st.probed_topology.clone();
        snap.dp_groups = st.probed_dp_groups;
        snap.capability_sources = CapabilitySources {
            prefill_cap: pf_src,
            max_concurrency: mc_src,
            max_model_len: ml_src,
            supports_vision: vis_src,
            supports_video: vid_src,
            supports_function_calling: fc_src,
            supports_guided_decoding: gd_src,
            prefill_tps: tps_src,
            models: models_src,
        };
        snap.circuit = st.circuit;
        snap.healthy = healthy;
        snap.ready_ok = st.ready_ok;
        snap.ready_http_status = st.ready_http_status;
        snap.draining = st.draining;
        snap.stalled = st.stalled;
        snap.roce_degraded = st.roce_degraded;
        snap.active_requests = st.active_requests;
        snap.pending_requests = st.pending_requests;
        snap.prefilling_requests = st.prefilling_requests;
        snap.effective_prefilling = eff_pf;
        snap.kv_pool_utilization = st.kv_pool_utilization;
        snap.prefix_cache_hit_rate = st.prefix_cache_hit_rate;
        snap.dp_skew_ratio = st.dp_skew_ratio;
        snap.slowpath_degraded = st.slowpath_degraded;
        snap.slowpath_alerts = st.slowpath_alerts.clone();
        snap.comm_backend = st.comm_backend.clone();
        snap.effective_manifest = st.effective_manifest.clone();
        snap.radix_digest_status = st.radix_digest_status;
        snap.radix_digest_fresh = radix_fresh;
        snap.radix_digest_epoch = radix_epoch;
        snap.radix_digest_cached_blocks = radix_blocks;
        snap.radix_digest_hash_scheme = st.radix_digest_hash_scheme.clone();
        snap.radix_digest_mismatch_reason = st.radix_digest_mismatch_reason.clone();
        snap.overflow_cooldown_until_ms = self.overflow_cooldown_until_ms.load(Ordering::Acquire);
        snap.gw_dispatched_inflight = gw_disp;
        snap.gw_unacked_dispatch = unacked;
        snap.effective_inflight = eff;
        snap.pressure = pressure;
        snap.recent_429 = recent_429;
        snap.model_cards = st.model_cards.clone();
        snap
    }

    pub fn snapshot_with_stale(&self, now_ms: u64, radix_stale_ms: u64) -> BackendSnapshot {
        let st = self.state.lock();
        self.build_snapshot_locked(&st, now_ms, radix_stale_ms)
    }

    /// Atomically evaluates a pure admission predicate under the backend state lock and
    /// reserves an inflight slot (and optional long-prefill lane) if allowed—eliminating
    /// check-then-act burst over-admission across the 500ms `/health` polling window.
    pub fn try_acquire_inflight_atomic<F, E>(
        self: &Arc<Self>,
        now_ms: u64,
        radix_stale_ms: u64,
        is_long_prefill: bool,
        predicate: F,
    ) -> Result<InflightGuard, E>
    where
        F: FnOnce(&BackendSnapshot) -> Result<(), E>,
    {
        let st = self.state.lock();
        let snap = self.build_snapshot_locked(&st, now_ms, radix_stale_ms);
        predicate(&snap)?;
        self.gw_dispatched_inflight.fetch_add(1, Ordering::AcqRel);
        self.gw_unacked_dispatch.fetch_add(1, Ordering::AcqRel);
        if is_long_prefill {
            self.gw_active_long_prefills.fetch_add(1, Ordering::AcqRel);
        }
        Ok(InflightGuard {
            runtime: Arc::clone(self),
            long_prefill_active: AtomicBool::new(is_long_prefill),
        })
    }

    pub fn match_radix_blocks(&self, blocks: &[u128], now_ms: u64, stale_ms: u64) -> (RadixDigestStatus, bool, usize) {
        let st = self.state.lock();
        let status = st.radix_digest_status;
        if status != RadixDigestStatus::Supported {
            return (status, false, 0);
        }
        let Some(ref data) = st.radix_digest_data else {
            return (RadixDigestStatus::ProbeError, false, 0);
        };
        let fresh = now_ms == 0 || now_ms.saturating_sub(data.updated_at_ms) <= stale_ms;
        if !fresh {
            return (status, false, 0);
        }
        (status, true, data.match_longest_blocks(blocks))
    }

    #[cfg(test)]
    pub(crate) fn set_kv_utilization_for_test(&self, kv: f64) {
        self.state.lock().kv_pool_utilization = kv;
    }
}

pub struct InflightGuard {
    runtime: Arc<BackendRuntime>,
    long_prefill_active: AtomicBool,
}

impl InflightGuard {
    pub fn backend_id(&self) -> &str {
        &self.runtime.config.id
    }

    /// Marks the request's long prefill phase as complete (e.g. first substantive token
    /// emitted, transitioning into decode), immediately freeing its gateway prefill lane.
    /// Safe and idempotent; `Drop` also calls this so errors/cancels never leak lanes.
    pub fn mark_prefill_done(&self) -> bool {
        if self.long_prefill_active.swap(false, Ordering::AcqRel) {
            self.runtime
                .gw_active_long_prefills
                .fetch_sub(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.mark_prefill_done();
        self.runtime
            .gw_dispatched_inflight
            .fetch_sub(1, Ordering::AcqRel);
        let _ = self
            .runtime
            .gw_unacked_dispatch
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                Some(v.saturating_sub(1))
            });
    }
}

pub struct BackendRegistry {
    runtimes: ArcSwap<Vec<Arc<BackendRuntime>>>,
    index: ArcSwap<HashMap<String, Arc<BackendRuntime>>>,
    discovery_cfg: DiscoveryConfig,
    listen_port: u16,
    probe_client: Client<HttpConnector, http_body_util::Empty<bytes::Bytes>>,
}

impl BackendRegistry {
    pub fn new(
        configs: Vec<BackendConfig>,
        discovery_cfg: DiscoveryConfig,
        listen_addr: &str,
    ) -> Self {
        Self::new_with_kv_redline(configs, discovery_cfg, listen_addr, 0.90)
    }

    pub fn new_with_kv_redline(
        configs: Vec<BackendConfig>,
        discovery_cfg: DiscoveryConfig,
        listen_addr: &str,
        kv_redline: f64,
    ) -> Self {
        let mut rts = Vec::with_capacity(configs.len());
        let mut idx = HashMap::with_capacity(configs.len());
        for c in configs {
            let rt = Arc::new(BackendRuntime::new(c, kv_redline));
            idx.insert(rt.config.id.clone(), Arc::clone(&rt));
            rts.push(rt);
        }
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(Duration::from_millis(
            discovery_cfg.probe_timeout_ms.max(200),
        )));
        let probe_client = Client::builder(TokioExecutor::new()).build(connector);
        Self {
            runtimes: ArcSwap::from_pointee(rts),
            index: ArcSwap::from_pointee(idx),
            discovery_cfg,
            listen_port: parse_listen_port(listen_addr).unwrap_or(8090),
            probe_client,
        }
    }

    pub fn snapshots(&self, now_ms: u64) -> Vec<BackendSnapshot> {
        let stale_ms = self.discovery_cfg.radix_digest_stale_ms;
        self.runtimes
            .load()
            .iter()
            .map(|rt| rt.snapshot_with_stale(now_ms, stale_ms))
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<Arc<BackendRuntime>> {
        self.index.load().get(id).cloned()
    }

    pub fn radix_digest_stale_ms(&self) -> u64 {
        self.discovery_cfg.radix_digest_stale_ms
    }

    pub fn match_radix_blocks(
        &self,
        id: &str,
        blocks: &[u128],
        now_ms: u64,
    ) -> (RadixDigestStatus, bool, usize) {
        let Some(rt) = self.get(id) else {
            return (RadixDigestStatus::Unknown, false, 0);
        };
        rt.match_radix_blocks(blocks, now_ms, self.discovery_cfg.radix_digest_stale_ms)
    }

    pub fn set_overflow_cooldown(&self, id: &str, until_ms: u64) {
        if let Some(rt) = self.get(id) {
            rt.overflow_cooldown_until_ms
                .store(until_ms, Ordering::Release);
        }
    }

    pub fn acquire_inflight(&self, id: &str) -> Option<InflightGuard> {
        let rt = self.get(id)?;
        rt.gw_dispatched_inflight.fetch_add(1, Ordering::AcqRel);
        rt.gw_unacked_dispatch.fetch_add(1, Ordering::AcqRel);
        Some(InflightGuard {
            runtime: rt,
            long_prefill_active: AtomicBool::new(false),
        })
    }

    pub fn mark_draining(&self, id: &str) {
        if let Some(rt) = self.get(id) {
            let mut st = rt.state.lock();
            st.draining = true;
            st.ready_ok = false;
            st.circuit = CircuitState::Draining;
            st.consecutive_ok_probes = 0;
        }
    }

    pub fn mark_transport_failure(&self, id: &str) {
        if let Some(rt) = self.get(id) {
            let mut st = rt.state.lock();
            st.circuit = CircuitState::Open;
            st.ready_ok = false;
            st.consecutive_ok_probes = 0;
        }
    }

    pub fn record_request_success(&self, id: &str) {
        if let Some(rt) = self.get(id) {
            let mut st = rt.state.lock();
            if st.circuit == CircuitState::HalfOpen {
                st.circuit = CircuitState::Closed;
                st.draining = false;
                st.stalled = false;
                st.ready_ok = true;
            }
        }
    }

    pub fn record_429(&self, id: &str, now_ms: u64) {
        if let Some(rt) = self.get(id) {
            rt.last_429_epoch_ms.store(now_ms, Ordering::Release);
        }
    }

    /// Deterministic `/v1/radix_digest` probe update helper (used by poller and unit tests).
    pub fn record_radix_digest_probe(
        &self,
        id: &str,
        http_status: Option<u16>,
        body: Option<&Value>,
        now_ms: u64,
    ) {
        self.record_radix_digest_probe_with_etag(id, http_status, body, None, now_ms);
    }

    /// Updates `/v1/radix_digest` state including ETag & `304 Not Modified` freshness refresh.
    pub fn record_radix_digest_probe_with_etag(
        &self,
        id: &str,
        http_status: Option<u16>,
        body: Option<&Value>,
        etag: Option<String>,
        now_ms: u64,
    ) {
        self.record_radix_digest_probe_with_headers(id, http_status, body, etag, None, now_ms);
    }

    /// Updates `/v1/radix_digest` state with Fail-Closed `hash_scheme` + header cross-check.
    pub fn record_radix_digest_probe_with_headers(
        &self,
        id: &str,
        http_status: Option<u16>,
        body: Option<&Value>,
        etag: Option<String>,
        header_hash_scheme: Option<&str>,
        now_ms: u64,
    ) {
        let Some(rt) = self.get(id) else { return };
        let mut st = rt.state.lock();
        let prev_status = st.radix_digest_status;

        match http_status {
            Some(200) => {
                let outcome = body
                    .map(|v| parse_radix_digest_outcome(v, header_hash_scheme, now_ms))
                    .unwrap_or(RadixDigestParseOutcome::Invalid);
                match outcome {
                    RadixDigestParseOutcome::Supported(parsed) => {
                        let eff_etag = etag.or_else(|| {
                            Some(format!("\"{}-{}\"", parsed.hash_scheme, parsed.epoch))
                        });
                        st.radix_digest_hash_scheme = Some(parsed.hash_scheme.clone());
                        st.radix_digest_mismatch_reason = None;
                        st.radix_digest_status = RadixDigestStatus::Supported;
                        st.radix_digest_data = Some(parsed);
                        st.radix_digest_etag = eff_etag;
                        st.next_radix_reprobe_ms = 0;
                    }
                    RadixDigestParseOutcome::KeyspaceMismatch {
                        schema_version,
                        expected_scheme,
                        actual_scheme,
                    } => {
                        let reason = format!(
                            "expected hash_scheme={expected_scheme}, got {actual_scheme} (schema_version={schema_version})"
                        );
                        st.radix_digest_status = RadixDigestStatus::KeyspaceMismatch;
                        st.radix_digest_data = None;
                        st.radix_digest_etag = None;
                        st.radix_digest_hash_scheme = Some(actual_scheme);
                        st.radix_digest_mismatch_reason = Some(reason.clone());
                        st.next_radix_reprobe_ms =
                            now_ms.saturating_add(self.discovery_cfg.radix_digest_reprobe_404_ms);
                        if prev_status != RadixDigestStatus::KeyspaceMismatch {
                            tracing::error!(
                                backend = %id,
                                %reason,
                                "radix_digest_keyspace_mismatch: refusing to mark supported; explicitly falling back to local LRU prefix index"
                            );
                        }
                    }
                    RadixDigestParseOutcome::Invalid => {
                        st.radix_digest_status = RadixDigestStatus::ProbeError;
                        st.radix_digest_data = None;
                        st.radix_digest_etag = None;
                        st.radix_digest_hash_scheme = None;
                        st.radix_digest_mismatch_reason = None;
                    }
                }
            }
            Some(304) => {
                if st.radix_digest_status == RadixDigestStatus::Supported {
                    if let Some(ref mut data) = st.radix_digest_data {
                        data.updated_at_ms = now_ms;
                        if etag.is_some() {
                            st.radix_digest_etag = etag;
                        }
                    } else {
                        st.radix_digest_status = RadixDigestStatus::ProbeError;
                    }
                } else {
                    st.radix_digest_status = RadixDigestStatus::ProbeError;
                }
            }
            Some(404 | 405 | 501) => {
                st.radix_digest_status = RadixDigestStatus::Unsupported404;
                st.radix_digest_data = None;
                st.radix_digest_etag = None;
                st.radix_digest_hash_scheme = None;
                st.radix_digest_mismatch_reason = None;
                st.next_radix_reprobe_ms =
                    now_ms.saturating_add(self.discovery_cfg.radix_digest_reprobe_404_ms);
                if prev_status != RadixDigestStatus::Unsupported404 {
                    tracing::warn!(
                        backend = %id,
                        http_status = http_status.unwrap_or(404),
                        "backend does not implement /v1/radix_digest; explicitly falling back to local LRU prefix index"
                    );
                }
            }
            _ => {
                st.radix_digest_status = RadixDigestStatus::ProbeError;
            }
        }
    }

    /// Deterministic probe update helper (used by both poller and unit tests).
    pub fn record_probe_result(
        &self,
        id: &str,
        health_ok: bool,
        parsed: Option<ParsedHealth>,
        ready_status: Option<(u16, Option<Value>)>,
        model_cards: Option<Vec<Value>>,
        now_ms: u64,
    ) {
        self.record_probe_result_with_unacked(
            id,
            health_ok,
            parsed,
            ready_status,
            model_cards,
            now_ms,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_probe_result_with_unacked(
        &self,
        id: &str,
        health_ok: bool,
        parsed: Option<ParsedHealth>,
        ready_status: Option<(u16, Option<Value>)>,
        model_cards: Option<Vec<Value>>,
        now_ms: u64,
        pre_probe_unacked: Option<usize>,
    ) {
        let Some(rt) = self.get(id) else { return };
        let mut st = rt.state.lock();

        if !health_ok {
            st.circuit = CircuitState::Open;
            st.ready_ok = false;
            st.consecutive_ok_probes = 0;
            return;
        }

        let mut is_draining = false;
        let mut health_stalled = false;
        let mut health_ready: Option<bool> = None;

        if let Some(h) = parsed {
            st.active_requests = h.active_requests.unwrap_or(st.active_requests);
            st.pending_requests = h.pending_requests.unwrap_or(st.pending_requests);
            st.prefilling_requests = h.prefilling_requests.unwrap_or(0);
            if let Some(kv) = h.kv_pool_utilization {
                st.kv_pool_utilization = kv;
            }
            if let Some(rate) = h.prefix_cache_hit_rate {
                st.prefix_cache_hit_rate = Some(rate);
            }
            st.roce_degraded = h.roce_degraded;
            if let Some(d) = h.draining {
                is_draining = d;
            }
            if let Some(s) = h.stalled {
                health_stalled = s;
            }
            health_ready = h.ready;
            st.dp_skew_ratio = h.dp_skew_ratio;
            if !h.slowpath_alerts.is_empty() && st.slowpath_alerts != h.slowpath_alerts {
                tracing::warn!(
                    backend = %id,
                    alerts = ?h.slowpath_alerts,
                    "backend reported active slowpath_alerts in /health"
                );
            }
            st.slowpath_degraded = h.slowpath_degraded;
            st.slowpath_alerts = h.slowpath_alerts;
            if h.comm_backend.is_some() {
                st.comm_backend = h.comm_backend;
            }
            if h.effective_manifest.is_some() {
                st.effective_manifest = h.effective_manifest;
            }
            if h.max_concurrency.is_some() {
                st.probed_max_concurrency = h.max_concurrency;
            }
            if h.prefill_cap.is_some() {
                st.probed_prefill_cap = h.prefill_cap;
            }
            if h.max_seq_len.is_some() {
                st.probed_max_model_len = h.max_seq_len;
            }
            if h.vision_enabled.is_some() {
                st.probed_vision_enabled = h.vision_enabled;
            }
            if h.guided_decoding_enabled.is_some() {
                st.probed_guided_decoding_enabled = h.guided_decoding_enabled;
            }
            if h.prefill_tps.is_some() {
                st.probed_prefill_tps = h.prefill_tps;
            }
            if h.dp_groups.is_some() {
                st.probed_dp_groups = h.dp_groups;
            }
            if h.topology.is_some() {
                st.probed_topology = h.topology;
            }
            if h.model.is_some() {
                st.probed_health_model = h.model;
            }
        }
        if let Some(cards) = model_cards {
            st.probed_model_caps = parse_model_card_capabilities(&cards);
            st.model_cards = cards;
        }

        let mut stalled = health_stalled;
        let mut ready_ok = health_ready.unwrap_or(true);
        if let Some((code, body)) = ready_status {
            let mut tmp = BackendSnapshot::from_config(&rt.config);
            apply_ready_probe(&mut tmp, code, body.as_ref());
            st.ready_http_status = Some(code);
            if tmp.draining {
                is_draining = true;
            }
            stalled = stalled || tmp.stalled;
            ready_ok = tmp.ready_ok;
        }

        st.draining = is_draining;
        st.stalled = stalled;
        st.ready_ok = ready_ok && !is_draining && !stalled;
        rt.last_health_epoch_ms.store(now_ms, Ordering::Release);
        // Subtract only requests already counted before /health started so dispatches
        // occurring while /health, /ready, and /v1/models were in flight stay accounted.
        match pre_probe_unacked {
            Some(ack) => {
                let _ = rt
                    .gw_unacked_dispatch
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                        Some(v.saturating_sub(ack))
                    });
            }
            None => {
                rt.gw_unacked_dispatch.store(0, Ordering::Release);
            }
        }

        if is_draining {
            st.circuit = CircuitState::Draining;
            st.consecutive_ok_probes = 0;
        } else if stalled || !ready_ok {
            st.circuit = CircuitState::Open;
            st.consecutive_ok_probes = 0;
        } else {
            st.consecutive_ok_probes = st.consecutive_ok_probes.saturating_add(1);
            match st.circuit {
                CircuitState::Open | CircuitState::Draining => {
                    if st.consecutive_ok_probes >= 2 {
                        st.circuit = CircuitState::HalfOpen;
                    }
                }
                CircuitState::Closed | CircuitState::HalfOpen => {}
            }
        }
    }

    /// Filter `:8086` `/api/state` candidate URLs with SSRF guard and skip `is_gateway == true`.
    pub fn filter_discovered_urls(&self, state_json: &Value) -> Vec<String> {
        let Some(ref mon_url) = self.discovery_cfg.monitor_discovery_url else {
            return Vec::new();
        };
        let mut accepted = Vec::new();
        let Some(items) = state_json
            .get("instances")
            .or_else(|| state_json.get("backends"))
            .and_then(Value::as_array)
        else {
            return accepted;
        };
        for item in items {
            if item
                .get("is_gateway")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            if let Some(url) = item
                .get("url")
                .or_else(|| item.get("base_url"))
                .and_then(Value::as_str)
            {
                if is_discovery_target_allowed(mon_url, url, &self.discovery_cfg, self.listen_port)
                {
                    accepted.push(url.to_string());
                }
            }
        }
        accepted
    }

    pub fn record_model_cards(&self, id: &str, cards: Vec<Value>) {
        if let Some(rt) = self.get(id) {
            let mut st = rt.state.lock();
            st.probed_model_caps = parse_model_card_capabilities(&cards);
            st.model_cards = cards;
        }
    }

    pub async fn poll_once(&self) {
        let timeout = Duration::from_millis(self.discovery_cfg.probe_timeout_ms.max(200));
        let rts = self.runtimes.load().clone();
        join_all(rts.iter().map(|rt| self.poll_backend(rt, timeout))).await;
    }

    async fn poll_backend(&self, rt: &Arc<BackendRuntime>, timeout: Duration) {
        if rt.config.remote && rt.config.base_url.starts_with("https://") {
            return;
        }
        let base = rt.config.base_url.trim_end_matches('/');
        let health_url = format!("{base}/health");
        let pre_probe_unacked = rt.gw_unacked_dispatch.load(Ordering::Acquire);
        let health_res = tokio::time::timeout(timeout, self.get_json(&health_url, None)).await;
        match health_res {
            Ok(Ok((status, body, _, _))) if (200..300).contains(&status) => {
                let parsed = body.as_ref().map(parse_health_json);

                // Run /ready, /v1/models, and /v1/radix_digest concurrently, committing
                // /health + /ready + KV immediately when /ready completes so neither slow
                // /v1/models nor slow /v1/radix_digest ever delays KV>=90% or /ready!=200 detection.
                let ready_commit_fut = async {
                    let ready_url = format!("{base}/ready");
                    let ready_res =
                        tokio::time::timeout(timeout, self.get_json(&ready_url, None)).await;
                    let ready_status = match ready_res {
                        // 404/405/501 means legacy engine without /ready; fall back to /health.
                        Ok(Ok((404 | 405 | 501, _, _, _))) => None,
                        Ok(Ok((code, v, _, _))) => Some((code, v)),
                        // Timeout or transport error on /ready fails closed (not ready).
                        _ => Some((503, None)),
                    };
                    self.record_probe_result_with_unacked(
                        &rt.config.id,
                        true,
                        parsed,
                        ready_status,
                        None,
                        now_epoch_ms(),
                        Some(pre_probe_unacked),
                    );
                };

                let models_fut = async {
                    let models_url = format!("{base}/v1/models");
                    if let Ok(Ok((code, Some(v), _, _))) =
                        tokio::time::timeout(timeout, self.get_json(&models_url, None)).await
                    {
                        if (200..300).contains(&code) {
                            if let Some(cards) = v.get("data").and_then(Value::as_array).cloned() {
                                self.record_model_cards(&rt.config.id, cards);
                            }
                        }
                    }
                };

                let radix_fut = async {
                    if !self.discovery_cfg.radix_digest_enabled {
                        return;
                    }
                    let check_ms = now_epoch_ms();
                    let (should_probe_radix, cached_etag) = {
                        let st = rt.state.lock();
                        let should = !matches!(
                            st.radix_digest_status,
                            RadixDigestStatus::Unsupported404 | RadixDigestStatus::KeyspaceMismatch
                        ) || check_ms >= st.next_radix_reprobe_ms;
                        let etag = if st.radix_digest_status == RadixDigestStatus::Supported {
                            st.radix_digest_etag.clone()
                        } else {
                            None
                        };
                        (should, etag)
                    };
                    if should_probe_radix {
                        let radix_url = format!("{base}/v1/radix_digest");
                        match tokio::time::timeout(
                            timeout,
                            self.get_json(&radix_url, cached_etag.as_deref()),
                        )
                        .await
                        {
                            Ok(Ok((code, v, resp_etag, hdr_scheme))) => {
                                self.record_radix_digest_probe_with_headers(
                                    &rt.config.id,
                                    Some(code),
                                    v.as_ref(),
                                    resp_etag,
                                    hdr_scheme.as_deref(),
                                    now_epoch_ms(),
                                );
                            }
                            _ => {
                                self.record_radix_digest_probe_with_headers(
                                    &rt.config.id,
                                    None,
                                    None,
                                    None,
                                    None,
                                    now_epoch_ms(),
                                );
                            }
                        }
                    }
                };

                tokio::join!(ready_commit_fut, models_fut, radix_fut);
            }
            Ok(Ok((503, body, _, _))) => {
                let is_draining = body
                    .as_ref()
                    .and_then(|v| v.get("error"))
                    .and_then(|e| e.get("type"))
                    .and_then(Value::as_str)
                    == Some("server_shutting_down");
                if is_draining {
                    self.mark_draining(&rt.config.id);
                } else {
                    self.record_probe_result(&rt.config.id, false, None, None, None, now_epoch_ms());
                }
            }
            _ => {
                self.record_probe_result(&rt.config.id, false, None, None, None, now_epoch_ms());
            }
        }
    }

    async fn get_json(
        &self,
        url: &str,
        if_none_match: Option<&str>,
    ) -> Result<(u16, Option<Value>, Option<String>, Option<String>), ()> {
        let mut req_b = Request::builder().method("GET").uri(url);
        if let Some(etag) = if_none_match {
            req_b = req_b.header("if-none-match", etag);
        }
        let req = req_b.body(http_body_util::Empty::new()).map_err(|_| ())?;
        let resp = self.probe_client.request(req).await.map_err(|_| ())?;
        let status = resp.status().as_u16();
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let hash_scheme = resp
            .headers()
            .get("x-g2m-hash-scheme")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let bytes = resp.into_body().collect().await.map_err(|_| ())?.to_bytes();
        let json = serde_json::from_slice::<Value>(&bytes).ok();
        Ok((status, json, etag, hash_scheme))
    }

    pub fn spawn_poller(self: &Arc<Self>, shutdown_rx: tokio::sync::watch::Receiver<bool>) {
        let interval_ms = self.discovery_cfg.poll_interval_ms.max(100);
        let timeout = Duration::from_millis(self.discovery_cfg.probe_timeout_ms.max(200));
        let rts = self.runtimes.load().clone();
        // Spawn an independent poller task per backend with MissedTickBehavior::Skip so one
        // hung backend never delays healthy siblings' periodic KV/readiness refresh ticks.
        for rt in rts.iter() {
            let reg = Arc::clone(self);
            let rt = Arc::clone(rt);
            let mut rx = shutdown_rx.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    tokio::select! {
                        _ = ticker.tick() => {
                            tokio::select! {
                                _ = reg.poll_backend(&rt, timeout) => {}
                                _ = rx.changed() => {
                                    if *rx.borrow() {
                                        break;
                                    }
                                }
                            }
                        }
                        _ = rx.changed() => {
                            if *rx.borrow() {
                                break;
                            }
                        }
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_dsv41_v22_fields_and_max_per_rank_kv() {
        let dsv = json!({
            "active_requests": 4,
            "pending_requests": 2,
            "prefilling_requests": 1,
            "comm_backend": "hcl",
            "dp_skew_ratio": 1.143,
            "slowpath_degraded": true,
            "slowpath_alerts": ["roce_uncorrectable_delta>0"],
            "effective_manifest": {
                "git_commit": "49201e1",
                "topology": "DP2xTP4xEP8",
                "comm_backend": "hcl"
            },
            "hbm_breakdown": {
                "kv_pool_utilization": 0.62,
                "ranks": [
                    { "rank": 0, "valid": true, "kv_pool_utilization": 0.62 },
                    { "rank": 1, "valid": true, "kv_pool_utilization": 0.93 },
                    { "rank": 2, "valid": false, "kv_pool_utilization": 0.99 }
                ]
            },
            "prefix_cache_token_hit_rate": 0.88,
            "roce_degraded": true,
            "draining": false
        });
        let p = parse_health_json(&dsv);
        assert_eq!(p.active_requests, Some(4));
        assert_eq!(p.pending_requests, Some(2));
        assert_eq!(p.prefilling_requests, Some(1));
        assert!((p.kv_pool_utilization.unwrap() - 0.93).abs() < 1e-6);
        assert!((p.dp_skew_ratio.unwrap() - 1.143).abs() < 1e-6);
        assert!(p.slowpath_degraded);
        assert_eq!(p.slowpath_alerts, vec!["roce_uncorrectable_delta>0"]);
        assert_eq!(p.comm_backend.as_deref(), Some("hcl"));
        assert_eq!(
            p.effective_manifest.as_ref().unwrap()["git_commit"],
            json!("49201e1")
        );

        let m5 = json!({
            "active_requests": 2,
            "kv_pool_pages_used": 300,
            "kv_pool_pages_total": 600,
            "prefix_cache_hits": 75,
            "prefix_cache_misses": 25,
            "draining": true
        });
        let pm = parse_health_json(&m5);
        assert!((pm.kv_pool_utilization.unwrap() - 0.5).abs() < 1e-6);
        assert!((pm.prefix_cache_hit_rate.unwrap() - 0.75).abs() < 1e-6);
        assert_eq!(pm.draining, Some(true));
    }

    #[test]
    fn radix_digest_exact_and_bloom_parsing_and_404_fallback() {
        let mut bf = RadixBloomFilter::new(256, 3).unwrap();
        let target_key: u128 = 0xdeadbeef_cafebabe_01234567_89abcdef;
        bf.insert(target_key);
        assert!(bf.contains(target_key));

        let payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 7,
            "total_cached_blocks": 2,
            "prefix_hashes": ["0000000000000000000000000000000a", "deadbeefcafebabe0123456789abcdef"]
        });
        let parsed = parse_radix_digest_json(&payload, 10_000).unwrap();
        assert_eq!(parsed.epoch, 7);
        assert_eq!(parsed.match_longest_blocks(&[0x0a, target_key, 0x99]), 2);
        assert_eq!(parsed.match_longest_blocks(&[0x99]), 0);
    }

    #[test]
    fn circuit_breaker_ejects_on_drain_and_recovers_after_two_probes() {
        let cfg = BackendConfig {
            id: "b1".into(),
            base_url: "http://127.0.0.1:18081".into(),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: None,
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        };
        let reg = BackendRegistry::new(vec![cfg], DiscoveryConfig::default(), "127.0.0.1:8090");
        reg.mark_draining("b1");
        assert!(!reg.get("b1").unwrap().snapshot(1000).healthy);

        reg.record_probe_result("b1", true, Some(ParsedHealth::default()), None, None, 1500);
        assert_eq!(
            reg.get("b1").unwrap().snapshot(1500).circuit,
            CircuitState::Draining
        );

        reg.record_probe_result("b1", true, Some(ParsedHealth::default()), None, None, 2000);
        assert_eq!(
            reg.get("b1").unwrap().snapshot(2000).circuit,
            CircuitState::HalfOpen
        );

        reg.record_request_success("b1");
        assert_eq!(
            reg.get("b1").unwrap().snapshot(2100).circuit,
            CircuitState::Closed
        );
    }

    #[test]
    fn filters_gateway_self_entries_from_discovery() {
        let disc = DiscoveryConfig {
            monitor_discovery_url: Some("http://192.0.2.10:8086/api/state".into()),
            ..Default::default()
        };
        let reg = BackendRegistry::new(vec![], disc, "127.0.0.1:8090");
        let state = json!({
            "instances": [
                { "url": "http://192.0.2.10:8082", "is_gateway": false },
                { "url": "http://192.0.2.10:8083", "is_gateway": true },
                { "url": "http://192.0.2.10:8091", "is_gateway": false },
                { "url": "http://192.0.2.10:8090", "is_gateway": false }
            ]
        });
        assert_eq!(
            reg.filter_discovered_urls(&state),
            vec!["http://192.0.2.10:8082"]
        );
    }

    #[test]
    fn effective_inflight_does_not_double_count_unacked_and_tracks_bypass() {
        let cfg = BackendConfig {
            id: "b1".into(),
            base_url: "http://127.0.0.1:18081".into(),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: Some(10),
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        };
        let reg = BackendRegistry::new(vec![cfg], DiscoveryConfig::default(), "127.0.0.1:8090");

        // Pure gateway dispatches: 1 request must count as 1, NOT 2; 8 must count as 8, NOT 16!
        let mut guards = Vec::new();
        for i in 1..=8 {
            guards.push(reg.acquire_inflight("b1").unwrap());
            let snap = reg.get("b1").unwrap().snapshot(1_000);
            assert_eq!(
                snap.effective_inflight, i,
                "gateway inflight must not double-count gw_disp + unacked"
            );
        }
        guards.clear();
        assert_eq!(reg.get("b1").unwrap().snapshot(1_000).effective_inflight, 0);

        // Bypass traffic (active=5) + 2 new unacked gateway dispatches = 7
        reg.record_probe_result(
            "b1",
            true,
            Some(ParsedHealth {
                active_requests: Some(5),
                ..Default::default()
            }),
            None,
            None,
            2_000,
        );
        let g1 = reg.acquire_inflight("b1").unwrap();
        let g2 = reg.acquire_inflight("b1").unwrap();
        assert_eq!(reg.get("b1").unwrap().snapshot(2_100).effective_inflight, 7);
        drop(g1);
        drop(g2);
    }

    #[test]
    fn radix_digest_rejects_bad_hash_alg_zero_block_tokens_and_handles_304() {
        // Unsupported bloom hash_alg fails closed (None)
        let bad_alg = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 1,
            "bloom_filter": {
                "bits_base64": "AAAA",
                "num_bits": 16,
                "num_hashes": 2,
                "hash_alg": "xxhash64"
            }
        });
        assert!(parse_radix_digest_json(&bad_alg, 1_000).is_none());

        // Zero block_tokens fails closed (None)
        let zero_bt = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 0,
            "epoch": 1
        });
        assert!(parse_radix_digest_json(&zero_bt, 1_000).is_none());

        // Oversized Bloom num_bits fails closed
        assert!(RadixBloomFilter::from_bytes(vec![0u8; 8], 16 * 1024 * 1024, 2).is_none());

        // 304 Not Modified refreshes updated_at_ms without losing cached hashes
        let cfg = BackendConfig {
            id: "b1".into(),
            base_url: "http://127.0.0.1:18081".into(),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: None,
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        };
        let reg = BackendRegistry::new(vec![cfg], DiscoveryConfig::default(), "127.0.0.1:8090");
        let payload = json!({
            "schema_version": 2,
            "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
            "block_tokens": 256,
            "epoch": 5,
            "prefix_hashes": ["0000000000000000000000000000000a"]
        });
        reg.record_radix_digest_probe_with_etag("b1", Some(200), Some(&payload), Some("\"5\"".into()), 1_000);
        // At t=20_000 (> 15_000 stale), stale until 304 refreshes it
        assert!(!reg.get("b1").unwrap().snapshot(20_000).radix_digest_fresh);
        reg.record_radix_digest_probe_with_etag("b1", Some(304), None, Some("\"5\"".into()), 20_000);
        assert!(reg.get("b1").unwrap().snapshot(20_500).radix_digest_fresh);
        let (_, fresh, blocks) = reg.match_radix_blocks("b1", &[0x0a], 20_500);
        assert!(fresh);
        assert_eq!(blocks, 1);

        // Header/body hash_scheme conflict fails closed to ProbeError and clears cached digest
        reg.record_radix_digest_probe_with_headers(
            "b1",
            Some(200),
            Some(&payload),
            None,
            Some(HASH_SCHEME_TOKEN_SPLITMIX64_V1),
            21_000,
        );
        let snap_err = reg.get("b1").unwrap().snapshot(21_000);
        assert_eq!(snap_err.radix_digest_status, RadixDigestStatus::ProbeError);
        assert!(!snap_err.radix_digest_fresh);

        // Legacy v1 response marks KeyspaceMismatch (never Supported)
        let v1_legacy = json!({
            "schema_version": 1,
            "block_tokens": 256,
            "epoch": 99,
            "prefix_hashes": ["0000000000000000000000000000000a"]
        });
        reg.record_radix_digest_probe_with_headers("b1", Some(200), Some(&v1_legacy), None, None, 22_000);
        let snap_mm = reg.get("b1").unwrap().snapshot(22_000);
        assert_eq!(snap_mm.radix_digest_status, RadixDigestStatus::KeyspaceMismatch);
        assert!(!snap_mm.radix_digest_fresh);
        assert_eq!(
            snap_mm.radix_digest_hash_scheme.as_deref(),
            Some(HASH_SCHEME_TOKEN_SPLITMIX64_V1)
        );
        assert!(snap_mm.radix_digest_mismatch_reason.is_some());
        // 304 while KeyspaceMismatch must NOT flip back to Supported
        reg.record_radix_digest_probe_with_etag("b1", Some(304), None, Some("\"99\"".into()), 22_500);
        assert_ne!(
            reg.get("b1").unwrap().snapshot(22_500).radix_digest_status,
            RadixDigestStatus::Supported
        );
    }

    #[tokio::test]
    async fn poll_once_concurrent_hung_backend_does_not_block_healthy_sibling() {
        use axum::{routing::get, Json, Router};
        use tokio::net::TcpListener;

        async fn spawn_hung_node() -> String {
            let app = Router::new().route(
                "/health",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(800)).await;
                    Json(json!({"status": "ok"}))
                }),
            );
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://{addr}")
        }

        async fn spawn_fast_kv94_node() -> String {
            let app = Router::new()
                .route(
                    "/health",
                    get(|| async {
                        Json(json!({
                            "status": "ok",
                            "ready": true,
                            "hbm_breakdown": {"kv_pool_utilization": 0.94}
                        }))
                    }),
                )
                .route(
                    "/ready",
                    get(|| async { Json(json!({"ready": true, "reason": "ok", "stalled": false})) }),
                )
                .route(
                    "/v1/models",
                    get(|| async { Json(json!({"object": "list", "data": [{"id": "dsv41"}]})) }),
                )
                .route(
                    "/v1/radix_digest",
                    get(|| async { (axum::http::StatusCode::NOT_FOUND, Json(json!({}))) }),
                );
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://{addr}")
        }

        let u_hung1 = spawn_hung_node().await;
        let u_hung2 = spawn_hung_node().await;
        let u_fast = spawn_fast_kv94_node().await;

        let mk = |id: &str, url: String| BackendConfig {
            id: id.into(),
            base_url: url,
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: None,
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        };

        // List hung backends FIRST so serial probing would block `fast` for 2 * 250ms = 500ms!
        let disc = DiscoveryConfig {
            probe_timeout_ms: 250,
            radix_digest_enabled: true,
            ..Default::default()
        };
        let reg = Arc::new(BackendRegistry::new(
            vec![
                mk("hung1", u_hung1),
                mk("hung2", u_hung2),
                mk("fast", u_fast),
            ],
            disc,
            "127.0.0.1:8090",
        ));

        let t0 = std::time::Instant::now();
        let reg_poll = Arc::clone(&reg);
        let poll_task = tokio::spawn(async move {
            reg_poll.poll_once().await;
        });

        // Verify `fast` updates well BEFORE the 250ms timeout of hung1/hung2 expires!
        let mut saw_fast_before_timeout = false;
        while t0.elapsed() < Duration::from_millis(160) {
            let snap = reg.get("fast").unwrap().snapshot(now_epoch_ms());
            if snap.kv_pool_utilization >= 0.93 {
                saw_fast_before_timeout = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            saw_fast_before_timeout,
            "healthy sibling must update immediately without waiting on hung backends"
        );

        poll_task.await.unwrap();
        let total_elapsed = t0.elapsed();
        assert!(
            total_elapsed < Duration::from_millis(450),
            "2 hung backends (250ms timeout each) must time out concurrently, took {total_elapsed:?}"
        );
        assert!(!reg.get("hung1").unwrap().snapshot(now_epoch_ms()).healthy);
        assert!(!reg.get("hung2").unwrap().snapshot(now_epoch_ms()).healthy);
        let fast_snap = reg.get("fast").unwrap().snapshot(now_epoch_ms());
        assert!(fast_snap.healthy && fast_snap.ready_ok);
        assert!((fast_snap.kv_pool_utilization - 0.94).abs() < 1e-6);
    }

    #[tokio::test]
    async fn spawn_poller_isolated_per_backend_and_slow_models_never_delay_kv_commit() {
        use axum::{routing::get, Json, Router};
        use std::sync::atomic::AtomicU32;
        use tokio::net::TcpListener;

        let fast_kv_milli = Arc::new(AtomicU32::new(200)); // starts at 0.20, later spikes to 0.95
        let fast_kv_clone = Arc::clone(&fast_kv_milli);
        let models_delay_ms = Arc::new(AtomicU64::new(350));
        let models_delay_clone = Arc::clone(&models_delay_ms);

        let fast_app = Router::new()
            .route(
                "/health",
                get(move || {
                    let kv = fast_kv_clone.load(Ordering::SeqCst) as f64 / 1000.0;
                    async move {
                        Json(json!({
                            "status": "ok",
                            "ready": true,
                            "hbm_breakdown": {"kv_pool_utilization": kv}
                        }))
                    }
                }),
            )
            .route(
                "/ready",
                get(|| async { Json(json!({"ready": true, "reason": "ok", "stalled": false})) }),
            )
            // Deliberately slow /v1/models in Part 1 MUST NOT block /health + /ready KV commit!
            .route(
                "/v1/models",
                get(move || {
                    let d = models_delay_clone.load(Ordering::SeqCst);
                    async move {
                        if d > 0 {
                            tokio::time::sleep(Duration::from_millis(d)).await;
                        }
                        Json(json!({"object": "list", "data": [{"id": "dsv41"}]}))
                    }
                }),
            )
            .route(
                "/v1/radix_digest",
                get(|| async { (axum::http::StatusCode::NOT_FOUND, Json(json!({}))) }),
            );
        let l_fast = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let u_fast = format!("http://{}", l_fast.local_addr().unwrap());
        tokio::spawn(async move {
            let _ = axum::serve(l_fast, fast_app).await;
        });

        let hung_app = Router::new().route(
            "/health",
            get(|| async {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Json(json!({"status": "ok"}))
            }),
        );
        let l_hung = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let u_hung = format!("http://{}", l_hung.local_addr().unwrap());
        tokio::spawn(async move {
            let _ = axum::serve(l_hung, hung_app).await;
        });

        let mk = |id: &str, url: String| BackendConfig {
            id: id.into(),
            base_url: url,
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(16),
            sweet_cap: None,
            prefill_cap: Some(2),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        };

        // probe_timeout_ms = 600ms >> poll_interval_ms = 100ms
        let reg = Arc::new(BackendRegistry::new(
            vec![mk("hung", u_hung), mk("fast", u_fast)],
            DiscoveryConfig {
                poll_interval_ms: 100,
                probe_timeout_ms: 600,
                radix_digest_enabled: true,
                ..Default::default()
            },
            "127.0.0.1:8090",
        ));

        // Part 1: Verify single-backend slow /v1/models (350ms) does NOT delay KV=0.95 commit!
        fast_kv_milli.store(950, Ordering::SeqCst);
        let t0 = std::time::Instant::now();
        let reg_one = Arc::clone(&reg);
        let one_task = tokio::spawn(async move {
            reg_one.poll_once().await;
        });
        let mut saw_kv95_early = false;
        while t0.elapsed() < Duration::from_millis(180) {
            if reg.get("fast").unwrap().snapshot(now_epoch_ms()).kv_pool_utilization >= 0.94 {
                saw_kv95_early = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            saw_kv95_early,
            "slow /v1/models (350ms) must not delay committing /health + /ready KV=0.95"
        );
        one_task.abort();

        // Part 2: Under spawn_poller, hung node (600ms timeout) MUST NOT delay fast's next tick!
        models_delay_ms.store(0, Ordering::SeqCst);
        fast_kv_milli.store(200, Ordering::SeqCst);
        let (tx, rx) = tokio::sync::watch::channel(false);
        reg.spawn_poller(rx);

        // Wait for initial tick to see 0.20, then spike to 0.96 and verify detection < 350ms
        // (would have taken >= 600ms if spawn_poller waited on hung's poll_once barrier!)
        let wait_low = std::time::Instant::now();
        while wait_low.elapsed() < Duration::from_millis(300) {
            if reg.get("fast").unwrap().snapshot(now_epoch_ms()).kv_pool_utilization <= 0.25 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(reg.get("fast").unwrap().snapshot(now_epoch_ms()).kv_pool_utilization <= 0.25);

        // Wait ~50ms so `hung` is mid-hang in its 600ms timeout, then spike `fast` to 0.96
        tokio::time::sleep(Duration::from_millis(50)).await;
        fast_kv_milli.store(960, Ordering::SeqCst);
        let t_spike = std::time::Instant::now();
        let mut detected = false;
        while t_spike.elapsed() < Duration::from_millis(350) {
            if reg.get("fast").unwrap().snapshot(now_epoch_ms()).kv_pool_utilization >= 0.95 {
                detected = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let _ = tx.send(true);
        assert!(
            detected,
            "spawn_poller must refresh healthy sibling on its own cadence without waiting on hung peer"
        );
    }

    #[test]
    fn auto_probes_capabilities_from_health_and_models_and_respects_overrides() {
        // Minimal zero-hardcoded config: all capabilities omitted (`None`) & models empty
        let minimal_cfg = BackendConfig {
            id: "auto_g2m".into(),
            base_url: "http://127.0.0.1:18081".into(),
            kind: BackendKind::G2mDsv41,
            virtual_groups: vec!["deepseek-auto".into(), "auto".into()],
            ..Default::default()
        };
        // Explicit override config: operator pins prefill_cap=3 & max_concurrency=8
        let override_cfg = BackendConfig {
            id: "pinned".into(),
            base_url: "http://127.0.0.1:18082".into(),
            kind: BackendKind::G2mDsv41,
            models: vec!["alias-a".into()],
            max_concurrency: Some(8),
            prefill_cap: Some(3),
            max_model_len: Some(262_144),
            supports_vision: Some(false),
            ..Default::default()
        };

        let reg = BackendRegistry::new_with_kv_redline(
            vec![minimal_cfg, override_cfg],
            DiscoveryConfig::default(),
            "127.0.0.1:8090",
            0.80,
        );

        // Before first probe: G2M kind defaults to prefill_cap=1
        let pre = reg.get("auto_g2m").unwrap().snapshot(1_000);
        assert_eq!(pre.prefill_cap, 1);
        assert_eq!(pre.capability_sources.prefill_cap, "kind_default");

        // Probe realistic G2M /health + /v1/models (chunked_prefill_slice=4096, dp_groups=2, max_concurrency=32)
        let h_g2m = parse_health_json(&json!({
            "status": "ok",
            "model": "deepseek-v4.1-flash-g2m-8c",
            "topology": "DP2xTP4",
            "dp_groups": 2,
            "dp_prefill_enabled": true,
            "chunked_prefill_slice": 4096,
            "max_concurrency": 32,
            "max_seq_len": 1048576,
            "vision_enabled": true,
            "guided_decoding_enabled": true,
            "hbm_breakdown": {"kv_pool_utilization": 0.40}
        }));
        let cards = vec![json!({
            "id": "deepseek-v4.1-flash-g2m-8c",
            "max_model_len": 1048576,
            "supports_vision": true,
            "input_modalities": ["text", "image", "video"],
            "supports_function_calling": true
        })];
        reg.record_probe_result("auto_g2m", true, Some(h_g2m.clone()), None, Some(cards.clone()), 2_000);
        reg.record_probe_result("pinned", true, Some(h_g2m), None, Some(cards), 2_000);

        let snap = reg.get("auto_g2m").unwrap().snapshot(2_100);
        assert_eq!(snap.prefill_cap, 1, "chunked_prefill_slice>0 must probe prefill_cap=1 even on DP2");
        assert_eq!(snap.capability_sources.prefill_cap, "probed_health");
        assert_eq!(snap.max_concurrency, 32);
        assert_eq!(snap.sweet_cap, 24, "sweet_cap must dynamically recompute from probed max_concurrency=32");
        assert_eq!(snap.capability_sources.max_concurrency, "probed_health");
        assert_eq!(snap.max_model_len, 1_048_576);
        assert_eq!(snap.capability_sources.max_model_len, "probed_health");
        assert!(snap.supports_vision);
        assert_eq!(snap.capability_sources.supports_vision, "probed_health");
        assert!(snap.supports_video);
        assert_eq!(snap.capability_sources.supports_video, "probed_models");
        assert!(snap.supports_function_calling);
        assert_eq!(snap.capability_sources.supports_function_calling, "probed_models");
        assert!(snap.supports_guided_decoding);
        assert_eq!(snap.capability_sources.supports_guided_decoding, "probed_health");
        assert_eq!(snap.models, vec!["deepseek-v4.1-flash-g2m-8c"]);
        assert_eq!(snap.capability_sources.models, "probed");
        assert_eq!(snap.topology.as_deref(), Some("DP2xTP4"));
        assert_eq!(snap.dp_groups, Some(2));
        // Custom kv_redline=0.80 -> kv=0.40 produces pressure 0.40/0.80 = 0.50 (NOT 0.40/0.90 = 0.444!)
        assert!((snap.pressure - 0.50).abs() < 1e-6);

        // Explicit operator overrides stay pinned while models merge static + probed
        let pin = reg.get("pinned").unwrap().snapshot(2_100);
        assert_eq!(pin.prefill_cap, 3);
        assert_eq!(pin.capability_sources.prefill_cap, "config_override");
        assert_eq!(pin.max_concurrency, 8);
        assert_eq!(pin.max_model_len, 262_144);
        assert!(!pin.supports_vision);
        assert_eq!(pin.models, vec!["alias-a", "deepseek-v4.1-flash-g2m-8c"]);
        assert_eq!(pin.capability_sources.models, "config+probed");

        // Future engine explicitly advertising max_concurrent_prefills=3 updates dynamically
        let h_multi = parse_health_json(&json!({
            "status": "ok",
            "chunked_prefill_slice": 4096,
            "max_concurrent_prefills": 3
        }));
        reg.record_probe_result("auto_g2m", true, Some(h_multi), None, None, 3_000);
        assert_eq!(reg.get("auto_g2m").unwrap().snapshot(3_100).prefill_cap, 3);

        // Non-chunked multi-DP parallel prefill engine derives dp_groups
        let h_dp4 = parse_health_json(&json!({
            "status": "ok",
            "dp_groups": 4,
            "dp_prefill_enabled": true
        }));
        reg.record_probe_result("auto_g2m", true, Some(h_dp4), None, None, 4_000);
        assert_eq!(reg.get("auto_g2m").unwrap().snapshot(4_100).prefill_cap, 4);
    }

    fn legacy_tail_only_match_longest_blocks(data: &RadixDigestData, blocks: &[u128]) -> usize {
        for (probed, (idx, key)) in blocks.iter().enumerate().rev().enumerate() {
            if probed >= MAX_RADIX_PROBE_STEPS {
                break;
            }
            if data.contains_block(*key) {
                return idx + 1;
            }
        }
        0
    }

    fn make_block_chain(seed: u128, len: usize) -> Vec<u128> {
        (0..len)
            .map(|i| seed.wrapping_add((i as u128).wrapping_mul(1009) + 1))
            .collect()
    }

    #[test]
    fn match_longest_blocks_stride_anchors_cover_64_128_512_bloom_and_exact() {
        // Cases: (total_len, cached_prefix_len, expected_longest_anchor_depth)
        // With tail-24 + 8 stride anchors (max 32 probes):
        // - len=64  (16K):  tail 63..=40, anchors [39, 33, 27, 22, 16, 11, 5, 0]
        // - len=128 (32K):  tail 127..=104, anchors [103, 88, 73, 58, 44, 29, 14, 0]
        // - len=512 (128K): tail 511..=488, anchors [487, 417, 347, 278, 208, 139, 69, 0]
        let cases = [
            (64usize, 16usize, 12usize),
            (128usize, 64usize, 59usize),
            (512usize, 64usize, 1usize),
            (512usize, 140usize, 140usize),
            (512usize, 256usize, 209usize),
        ];

        for (i, (total_len, cached_len, expected_depth)) in cases.iter().copied().enumerate() {
            let full = make_block_chain(0x40_0000 + (i as u128) * 100_000, total_len);
            let cached = &full[..cached_len];

            // 1. Bloom-only digest
            let mut bf = RadixBloomFilter::new(8192, 4).unwrap();
            for &k in cached {
                bf.insert(k);
            }
            let bloom_digest = RadixDigestData {
                schema_version: 2,
                hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
                epoch: 1,
                block_tokens: 256,
                updated_at_ms: 1_000,
                total_cached_blocks: cached_len,
                exact_hashes: HashSet::new(),
                bloom: Some(bf),
            };
            assert_eq!(
                legacy_tail_only_match_longest_blocks(&bloom_digest, &full),
                0,
                "legacy tail-32 scan must miss total={total_len} cached={cached_len} (RED baseline)"
            );
            assert_eq!(
                bloom_digest.match_longest_blocks(&full),
                expected_depth,
                "bloom total={total_len} cached={cached_len} must hit stride anchor"
            );

            // 2. Exact-hashes-only digest
            let exact_digest = RadixDigestData {
                schema_version: 2,
                hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
                epoch: 2,
                block_tokens: 256,
                updated_at_ms: 1_000,
                total_cached_blocks: cached_len,
                exact_hashes: cached.iter().copied().collect(),
                bloom: None,
            };
            assert_eq!(
                legacy_tail_only_match_longest_blocks(&exact_digest, &full),
                0,
                "legacy tail-32 scan must miss exact total={total_len} cached={cached_len} (RED baseline)"
            );
            assert_eq!(
                exact_digest.match_longest_blocks(&full),
                expected_depth,
                "exact total={total_len} cached={cached_len} must hit stride anchor"
            );
        }
    }

    #[test]
    fn match_longest_blocks_boundaries_mixed_sources_and_isolation() {
        use crate::prefix_index::{compute_prefix_blocks, extract_request_features};

        // Empty slice
        let empty_digest = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 0,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: 0,
            exact_hashes: HashSet::new(),
            bloom: None,
        };
        assert_eq!(empty_digest.match_longest_blocks(&[]), 0);

        // len <= 32 (every index probed descending) and len == 33 boundary
        for len in [1usize, 16, 24, 32, 33] {
            let full = make_block_chain(0x80_0000 + (len as u128) * 10_000, len);
            // Only shallowest block 0 cached
            let digest_head = RadixDigestData {
                schema_version: 2,
                hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
                epoch: 1,
                block_tokens: 256,
                updated_at_ms: 1_000,
                total_cached_blocks: 1,
                exact_hashes: [full[0]].into_iter().collect(),
                bloom: None,
            };
            assert_eq!(digest_head.match_longest_blocks(&full), 1, "len={len} head");
            if len == 33 {
                assert_eq!(
                    legacy_tail_only_match_longest_blocks(&digest_head, &full),
                    0
                );
            }

            // Deepest block cached
            let digest_tail = RadixDigestData {
                schema_version: 2,
                hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
                epoch: 1,
                block_tokens: 256,
                updated_at_ms: 1_000,
                total_cached_blocks: 1,
                exact_hashes: [full[len - 1]].into_iter().collect(),
                bloom: None,
            };
            assert_eq!(
                digest_tail.match_longest_blocks(&full),
                len,
                "len={len} tail"
            );
        }

        // len == 33 exact anchor order check (tail 32..=9 + head [8, 6, 5, 4, 3, 2, 1, 0])
        let mut probes = [0usize; MAX_PROBE_STEPS];
        assert_eq!(build_probe_indices(33, &mut probes), MAX_PROBE_STEPS);
        assert_eq!(MAX_RADIX_PROBE_STEPS, MAX_PROBE_STEPS);
        let full33 = make_block_chain(0x90_0000, 33);
        let digest33_idx8 = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 1,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: 1,
            exact_hashes: [full33[8]].into_iter().collect(),
            bloom: None,
        };
        assert_eq!(digest33_idx8.match_longest_blocks(&full33), 9);

        // Mixed exact_hashes + bloom over 128 blocks: anchors [103, 88, 73, 58, 44, 29, 14, 0]
        let full128 = make_block_chain(0xa0_0000, 128);
        let mut bf1 = RadixBloomFilter::new(8192, 4).unwrap();
        for &k in &full128[..59] {
            bf1.insert(k);
        }
        let mixed_bloom_deeper = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 3,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: 59,
            exact_hashes: [full128[29]].into_iter().collect(),
            bloom: Some(bf1),
        };
        assert_eq!(mixed_bloom_deeper.match_longest_blocks(&full128), 59);

        let mut bf2 = RadixBloomFilter::new(8192, 4).unwrap();
        for &k in &full128[..45] {
            bf2.insert(k);
        }
        let mixed_exact_deeper = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 4,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: 46,
            exact_hashes: [full128[73]].into_iter().collect(),
            bloom: Some(bf2),
        };
        assert_eq!(mixed_exact_deeper.match_longest_blocks(&full128), 74);

        let mixed_tail_exact = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 5,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: 46,
            exact_hashes: [full128[127]].into_iter().collect(),
            bloom: mixed_exact_deeper.bloom.clone(),
        };
        assert_eq!(mixed_tail_exact.match_longest_blocks(&full128), 128);

        // Tenant-separated isolation over >64-block shared prompt + virtual model alias invariance
        let shared_sys = "tenant-isolated-long-context-chunk ".repeat(2200);
        let new_user = "newly-appended-turn-payload ".repeat(2800);
        let feat_dsv = extract_request_features(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": new_user}
            ]
        }));
        let feat_alias = extract_request_features(&json!({
            "model": "deepseek-auto",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": new_user}
            ]
        }));
        let feat_sys_only = extract_request_features(&json!({
            "model": "dsv41",
            "messages": [{"role": "system", "content": shared_sys}]
        }));
        let prefix_alpha = compute_prefix_blocks("tenant-alpha", "dsv41", &feat_sys_only);
        let full_alpha_dsv = compute_prefix_blocks("tenant-alpha", "dsv41", &feat_dsv);
        let full_beta_dsv = compute_prefix_blocks("tenant-beta", "dsv41", &feat_dsv);
        let full_alpha_alias = compute_prefix_blocks("tenant-alpha", "deepseek-auto", &feat_alias);
        assert!(prefix_alpha.blocks.len() >= 64);
        assert!(full_alpha_dsv.blocks.len() - prefix_alpha.blocks.len() >= 64);
        assert_eq!(full_alpha_dsv.blocks, full_alpha_alias.blocks);

        let mut bf_iso = RadixBloomFilter::new(8192, 4).unwrap();
        for &k in &prefix_alpha.tenant_blocks {
            bf_iso.insert(k);
        }
        let digest_alpha = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 6,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: prefix_alpha.tenant_blocks.len(),
            exact_hashes: prefix_alpha.tenant_blocks.iter().copied().collect(),
            bloom: Some(bf_iso),
        };
        assert_eq!(
            legacy_tail_only_match_longest_blocks(&digest_alpha, &full_alpha_dsv.tenant_blocks),
            0
        );
        assert!(digest_alpha.match_longest_blocks(&full_alpha_dsv.tenant_blocks) > 0);
        assert_eq!(digest_alpha.match_longest_blocks(&full_beta_dsv.tenant_blocks), 0);
    }

    #[test]
    fn p1_3_bloom_corroboration_suppresses_32step_monte_carlo_fpr() {
        // P1-3 prove-red/prove-green Monte Carlo test at engine worst-case Bloom load (m/n = 10, k = 4):
        // n = 819 keys in m = 8192 bits, k = 4 hashes => single-probe FPR ~ 1.18%,
        // 32-step legacy single-probe compound FPR ~ 31.6% (> 30%).
        let n_cached = 819usize;
        let mut bf = RadixBloomFilter::new(8192, 4).unwrap();
        for i in 0..n_cached {
            let k = 0x1111_2222_3333_4444u128
                .wrapping_add((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            bf.insert(k);
        }
        let digest = RadixDigestData {
            schema_version: 2,
            hash_scheme: HASH_SCHEME_UTF8_CANON_V2.into(),
            epoch: 10,
            block_tokens: 256,
            updated_at_ms: 1_000,
            total_cached_blocks: n_cached,
            exact_hashes: HashSet::new(),
            bloom: Some(bf),
        };

        let legacy_single_probe = |blocks: &[u128]| -> usize {
            let mut probes = [0usize; MAX_PROBE_STEPS];
            let n_probes = build_probe_indices(blocks.len(), &mut probes);
            for &idx in &probes[..n_probes] {
                if digest.contains_block(blocks[idx]) {
                    return idx + 1;
                }
            }
            0
        };

        let trials = 4000usize;
        let mut legacy_fp = 0usize;
        let mut fixed_fp = 0usize;
        let mut state: u64 = 0xfeed_face_cafe_beef;
        let mut next_u128 = || -> u128 {
            let mut step = || {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };
            ((step() as u128) << 64) | (step() as u128)
        };

        let mut cold_blocks = vec![0u128; 512];
        for _ in 0..trials {
            for b in &mut cold_blocks {
                *b = next_u128();
            }
            if legacy_single_probe(&cold_blocks) > 0 {
                legacy_fp += 1;
            }
            if digest.match_longest_blocks(&cold_blocks) > 0 {
                fixed_fp += 1;
            }
        }
        let legacy_rate = legacy_fp as f64 / trials as f64;
        let fixed_rate = fixed_fp as f64 / trials as f64;
        assert!(
            legacy_rate > 0.25,
            "RED baseline must show >25% legacy 32-step compound FPR, got {:.4}%",
            legacy_rate * 100.0
        );
        assert!(
            fixed_rate < 0.0005,
            "P1-3: corroborated bloom 32-step FPR must be <0.05%, got {:.4}% ({fixed_fp}/{trials})",
            fixed_rate * 100.0
        );
    }
}
