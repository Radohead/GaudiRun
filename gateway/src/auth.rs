use std::collections::HashSet;
use std::fmt;

use sha2::{Digest, Sha256};

use crate::config::{is_valid_tenant_label, AuthConfig, Priority, TenantConfig};

pub fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(input);
    hasher.finalize().into()
}

pub fn sha256_hex(input: &[u8]) -> String {
    let digest = sha256_bytes(input);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn parse_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = from_hex_digit(bytes[i * 2])?;
        let lo = from_hex_digit(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn from_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Branchless constant-time comparison for fixed 32-byte SHA-256 digests.
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub fn sanitize_request_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return None;
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        Some(trimmed.to_string())
    } else {
        None
    }
}

pub fn generate_request_id(seq: u64) -> String {
    format!("gw-{}-{seq}", std::process::id())
}

#[derive(Clone)]
pub struct TenantRecord {
    pub tenant_id: String,
    key_hashes: Vec<[u8; 32]>,
    pub tier: String,
    pub max_priority: Priority,
    pub max_queue: usize,
    pub allowed_models: HashSet<String>,
    pub allowed_subtenants: HashSet<String>,
    pub allow_cloud: bool,
}

impl fmt::Debug for TenantRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TenantRecord")
            .field("tenant_id", &self.tenant_id)
            .field("key_count", &self.key_hashes.len())
            .field("tier", &self.tier)
            .field("max_priority", &self.max_priority)
            .field("allow_cloud", &self.allow_cloud)
            .finish()
    }
}

impl TenantRecord {
    pub fn allows_model(&self, model: &str) -> bool {
        self.allowed_models.contains("*") || self.allowed_models.contains(model)
    }
}

#[derive(Debug, Default, Clone)]
pub struct TenantRegistry {
    tenants: Vec<TenantRecord>,
    known_metric_tenants: HashSet<String>,
}

impl TenantRegistry {
    pub fn from_configs(configs: &[TenantConfig]) -> Result<Self, String> {
        let mut tenants = Vec::with_capacity(configs.len());
        let mut known_metric_tenants = HashSet::new();
        for c in configs {
            let mut key_hashes = Vec::new();
            if let Some(ref hex) = c.token_sha256 {
                let digest = parse_hex_32(hex)
                    .ok_or_else(|| format!("invalid token_sha256 for tenant '{}'", c.tenant_id))?;
                key_hashes.push(digest);
            }
            if let Some(ref env_name) = c.api_key_env {
                if let Ok(val) = std::env::var(env_name) {
                    if !val.trim().is_empty() {
                        key_hashes.push(sha256_bytes(val.trim().as_bytes()));
                    }
                }
            }
            known_metric_tenants.insert(c.tenant_id.clone());
            tenants.push(TenantRecord {
                tenant_id: c.tenant_id.clone(),
                key_hashes,
                tier: c.tier.clone(),
                max_priority: c.max_priority,
                max_queue: c.max_queue.max(1),
                allowed_models: c.allowed_models.iter().cloned().collect(),
                allowed_subtenants: c.allowed_subtenants.iter().cloned().collect(),
                allow_cloud: c.allow_cloud,
            });
        }
        Ok(Self {
            tenants,
            known_metric_tenants,
        })
    }

    pub fn lookup_bearer(&self, bearer_token: &str) -> Option<&TenantRecord> {
        let candidate = sha256_bytes(bearer_token.as_bytes());
        let mut matched: Option<&TenantRecord> = None;
        // Scan all records/hashes so timing does not leak matching index.
        for rec in &self.tenants {
            for h in &rec.key_hashes {
                if constant_time_eq_32(&candidate, h) {
                    matched = Some(rec);
                }
            }
        }
        matched
    }

    pub fn metric_tenant_label(&self, tenant_id: &str) -> String {
        if tenant_id == "anon_shared" {
            return "anon_shared".to_string();
        }
        if self.known_metric_tenants.contains(tenant_id) {
            tenant_id.to_string()
        } else {
            "_other".to_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthContext {
    pub tenant_id: String,
    /// Strictly isolated namespace for prefix affinity hashing.
    pub prefix_namespace: String,
    /// Exact `X-G2M-Tenant` header forwarded downstream (`None` ONLY for approved anon shared bucket).
    pub outgoing_tenant_header: Option<String>,
    pub max_priority: Priority,
    pub max_queue: usize,
    pub allow_cloud: bool,
    pub effective_priority: Priority,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthError {
    pub status: u16,
    pub error_type: &'static str,
    pub code: &'static str,
    pub message: String,
}

fn extract_bearer(auth_header: Option<&str>) -> Result<Option<&str>, AuthError> {
    let Some(raw) = auth_header else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let Some((scheme, rest)) = trimmed.split_once(char::is_whitespace) else {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "invalid_auth_scheme",
            message: "Authorization header must use Bearer scheme".to_string(),
        });
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "invalid_auth_scheme",
            message: "Authorization header must use Bearer scheme".to_string(),
        });
    }
    let token = rest.trim();
    if token.is_empty() {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "empty_bearer_token",
            message: "Bearer token must not be empty".to_string(),
        });
    }
    Ok(Some(token))
}

fn hash16_hex(input: &str) -> String {
    let full = sha256_bytes(input.as_bytes());
    let mut out = String::with_capacity(16);
    for b in &full[..8] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Resolves API credential from `Authorization: Bearer <key>` or `x-api-key: <key>`.
/// Fails closed if both headers are present with mismatched values.
pub fn resolve_api_key_header<'a>(
    auth_header: Option<&'a str>,
    x_api_key_header: Option<&'a str>,
) -> Result<Option<&'a str>, AuthError> {
    let bearer = extract_bearer(auth_header)?;
    let x_key = x_api_key_header.map(str::trim).filter(|s| !s.is_empty());
    match (bearer, x_key) {
        (Some(b), Some(x)) => {
            if constant_time_eq_32(&sha256_bytes(b.as_bytes()), &sha256_bytes(x.as_bytes())) {
                Ok(Some(b))
            } else {
                Err(AuthError {
                    status: 401,
                    error_type: "authentication_error",
                    code: "conflicting_api_keys",
                    message: "Authorization Bearer token and x-api-key header conflict".to_string(),
                })
            }
        }
        (Some(b), None) => Ok(Some(b)),
        (None, Some(x)) => Ok(Some(x)),
        (None, None) => Ok(None),
    }
}

/// Pre-body credential gate so unauthenticated callers cannot probe schema validation
/// (`400`) before receiving `401`/`403` when auth is required or invalid headers are supplied.
pub fn precheck_credentials(
    registry: &TenantRegistry,
    auth_cfg: &AuthConfig,
    auth_header: Option<&str>,
    x_api_key_header: Option<&str>,
    inbound_tenant_header: Option<&str>,
) -> Result<(), AuthError> {
    let token_opt = resolve_api_key_header(auth_header, x_api_key_header)?;
    let inbound_tenant = inbound_tenant_header
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(token) = token_opt {
        let Some(rec) = registry.lookup_bearer(token) else {
            return Err(AuthError {
                status: 401,
                error_type: "authentication_error",
                code: "invalid_api_key",
                message: "Invalid API key".to_string(),
            });
        };
        if let Some(sub) = inbound_tenant {
            if !is_valid_tenant_label(sub) || !rec.allowed_subtenants.contains(sub) {
                return Err(AuthError {
                    status: 403,
                    error_type: "permission_error",
                    code: "forbidden_tenant_header",
                    message: "Inbound X-G2M-Tenant is not allowed for this API key".to_string(),
                });
            }
        }
        return Ok(());
    }

    if auth_cfg.require_auth {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "missing_api_key",
            message: "Missing Authorization Bearer token".to_string(),
        });
    }
    if inbound_tenant.is_some() {
        return Err(AuthError {
            status: 403,
            error_type: "permission_error",
            code: "unauthenticated_tenant_header",
            message: "X-G2M-Tenant header requires an authenticated Bearer key".to_string(),
        });
    }
    if !auth_cfg.trusted_lan_anonymous {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "anonymous_disabled",
            message: "Anonymous LAN access is disabled".to_string(),
        });
    }
    Ok(())
}

/// Pure W4.8 Fail-Closed tenant authentication & isolation decision (supports Bearer & x-api-key).
#[allow(clippy::too_many_arguments)]
pub fn authenticate_request_with_api_key(
    registry: &TenantRegistry,
    auth_cfg: &AuthConfig,
    auth_header: Option<&str>,
    x_api_key_header: Option<&str>,
    inbound_tenant_header: Option<&str>,
    body_user: Option<&str>,
    requested_model: &str,
    requested_priority: Priority,
    default_max_queue: usize,
) -> Result<AuthContext, AuthError> {
    let token_opt = resolve_api_key_header(auth_header, x_api_key_header)?;
    authenticate_with_resolved_token(
        registry,
        auth_cfg,
        token_opt,
        inbound_tenant_header,
        body_user,
        requested_model,
        requested_priority,
        default_max_queue,
    )
}

/// Pure W4.8 Fail-Closed tenant authentication & isolation decision.
#[allow(clippy::too_many_arguments)]
pub fn authenticate_request(
    registry: &TenantRegistry,
    auth_cfg: &AuthConfig,
    auth_header: Option<&str>,
    inbound_tenant_header: Option<&str>,
    body_user: Option<&str>,
    requested_model: &str,
    requested_priority: Priority,
    default_max_queue: usize,
) -> Result<AuthContext, AuthError> {
    let token_opt = extract_bearer(auth_header)?;
    authenticate_with_resolved_token(
        registry,
        auth_cfg,
        token_opt,
        inbound_tenant_header,
        body_user,
        requested_model,
        requested_priority,
        default_max_queue,
    )
}

#[allow(clippy::too_many_arguments)]
fn authenticate_with_resolved_token(
    registry: &TenantRegistry,
    auth_cfg: &AuthConfig,
    bearer: Option<&str>,
    inbound_tenant_header: Option<&str>,
    body_user: Option<&str>,
    requested_model: &str,
    requested_priority: Priority,
    default_max_queue: usize,
) -> Result<AuthContext, AuthError> {
    let inbound_tenant = inbound_tenant_header
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let user_field = body_user.map(str::trim).filter(|s| !s.is_empty());

    // Any supplied Authorization header MUST validate — never silently fall back to anonymous.
    if let Some(token) = bearer {
        let Some(rec) = registry.lookup_bearer(token) else {
            return Err(AuthError {
                status: 401,
                error_type: "authentication_error",
                code: "invalid_api_key",
                message: "Invalid API key".to_string(),
            });
        };
        if !requested_model.is_empty() && !rec.allows_model(requested_model) {
            return Err(AuthError {
                status: 403,
                error_type: "permission_error",
                code: "model_not_allowed",
                message: format!(
                    "Tenant '{}' is not permitted to access model '{requested_model}'",
                    rec.tenant_id
                ),
            });
        }
        let mut effective_ns = rec.tenant_id.clone();
        if let Some(sub) = inbound_tenant {
            if !is_valid_tenant_label(sub) || !rec.allowed_subtenants.contains(sub) {
                return Err(AuthError {
                    status: 403,
                    error_type: "permission_error",
                    code: "forbidden_tenant_header",
                    message: "Inbound X-G2M-Tenant is not allowed for this API key".to_string(),
                });
            }
            effective_ns = format!("{}:{sub}", rec.tenant_id);
        }
        if let Some(u) = user_field {
            let candidate = format!("{effective_ns}:{}", hash16_hex(u));
            effective_ns = if candidate.len() <= 64 {
                candidate
            } else {
                format!("{}:{}", rec.tenant_id, hash16_hex(&format!("{effective_ns}:{u}")))
            };
        }
        let clamped_priority = requested_priority.min(rec.max_priority);
        return Ok(AuthContext {
            tenant_id: rec.tenant_id.clone(),
            prefix_namespace: effective_ns.clone(),
            outgoing_tenant_header: Some(effective_ns),
            max_priority: rec.max_priority,
            max_queue: rec.max_queue,
            allow_cloud: rec.allow_cloud,
            effective_priority: clamped_priority,
        });
    }

    // No Bearer token provided:
    if auth_cfg.require_auth {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "missing_api_key",
            message: "Missing Authorization Bearer token".to_string(),
        });
    }

    // Fail-closed: never trust spoofed X-G2M-Tenant without an authenticated key.
    if inbound_tenant.is_some() {
        return Err(AuthError {
            status: 403,
            error_type: "permission_error",
            code: "unauthenticated_tenant_header",
            message: "X-G2M-Tenant header requires an authenticated Bearer key".to_string(),
        });
    }

    if !auth_cfg.trusted_lan_anonymous {
        return Err(AuthError {
            status: 401,
            error_type: "authentication_error",
            code: "anonymous_disabled",
            message: "Anonymous LAN access is disabled".to_string(),
        });
    }

    // W4.8 contract: non-empty body.user isolates into a hashed bucket (never shared anon bucket).
    if let Some(u) = user_field {
        let ns = format!("anon:{}", hash16_hex(u));
        return Ok(AuthContext {
            tenant_id: "anon_user".to_string(),
            prefix_namespace: ns.clone(),
            outgoing_tenant_header: Some(ns),
            max_priority: Priority::Interactive,
            max_queue: default_max_queue.max(1),
            allow_cloud: false,
            effective_priority: requested_priority.min(Priority::Interactive),
        });
    }

    // Approved LAN anonymous shared bucket (only when auth, tenant header, and body.user are ALL absent).
    Ok(AuthContext {
        tenant_id: "anon_shared".to_string(),
        prefix_namespace: "anon_shared".to_string(),
        outgoing_tenant_header: None,
        max_priority: Priority::Interactive,
        max_queue: default_max_queue.max(1),
        allow_cloud: false,
        effective_priority: requested_priority.min(Priority::Interactive),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_registry() -> TenantRegistry {
        let configs = vec![
            TenantConfig {
                tenant_id: "alice".to_string(),
                token_sha256: Some(sha256_hex(b"alice-test-key")),
                api_key_env: None,
                tier: "interactive".to_string(),
                max_priority: Priority::Interactive,
                max_queue: 16,
                allowed_models: vec!["deepseek-auto".to_string(), "dsv41".to_string()],
                allowed_subtenants: vec!["cli".to_string()],
                allow_cloud: false,
            },
            TenantConfig {
                tenant_id: "bob".to_string(),
                token_sha256: Some(sha256_hex(b"bob-test-key")),
                api_key_env: None,
                tier: "express".to_string(),
                max_priority: Priority::Express,
                max_queue: 32,
                allowed_models: vec!["*".to_string()],
                allowed_subtenants: vec![],
                allow_cloud: true,
            },
        ];
        TenantRegistry::from_configs(&configs).unwrap()
    }

    #[test]
    fn fail_closed_auth_and_tenant_isolation_matrix() {
        let reg = test_registry();
        let cfg = AuthConfig {
            require_auth: false,
            trusted_lan_anonymous: true,
            tenants: vec![],
        };

        // 1. Invalid bearer never falls back to anonymous
        let e = authenticate_request(&reg, &cfg, Some("Bearer wrong"), None, None, "dsv41", Priority::Interactive, 32)
            .unwrap_err();
        assert_eq!(e.status, 401);

        // 2. Spoofed X-G2M-Tenant without key is 403
        let e = authenticate_request(&reg, &cfg, None, Some("bob"), None, "dsv41", Priority::Interactive, 32)
            .unwrap_err();
        assert_eq!(e.status, 403);

        // 3. Valid key with disallowed subtenant is 403
        let e = authenticate_request(&reg, &cfg, Some("Bearer alice-test-key"), Some("bob"), None, "dsv41", Priority::Interactive, 32)
            .unwrap_err();
        assert_eq!(e.status, 403);

        // 4. Valid key with allowed subtenant yields isolated namespace + priority clamp
        let ctx = authenticate_request(&reg, &cfg, Some("Bearer alice-test-key"), Some("cli"), None, "dsv41", Priority::Express, 32)
            .unwrap();
        assert_eq!(ctx.outgoing_tenant_header.as_deref(), Some("alice:cli"));
        assert_eq!(ctx.effective_priority, Priority::Interactive);
        assert!(!ctx.allow_cloud);

        // 5. Distinct tenants yield distinct namespaces
        let bob = authenticate_request(&reg, &cfg, Some("Bearer bob-test-key"), None, None, "dsv41", Priority::Express, 32)
            .unwrap();
        assert_ne!(ctx.prefix_namespace, bob.prefix_namespace);
        assert!(bob.allow_cloud);

        // 6. Disallowed model is 403
        let e = authenticate_request(&reg, &cfg, Some("Bearer alice-test-key"), None, None, "qwen4", Priority::Interactive, 32)
            .unwrap_err();
        assert_eq!(e.status, 403);

        // 7. Anonymous with body.user is isolated (not shared)
        let u = authenticate_request(&reg, &cfg, None, None, Some("u123"), "dsv41", Priority::Interactive, 32)
            .unwrap();
        assert!(u.outgoing_tenant_header.as_deref().unwrap().starts_with("anon:"));

        // 8. Pure anonymous LAN omits header
        let anon = authenticate_request(&reg, &cfg, None, None, None, "dsv41", Priority::Interactive, 32)
            .unwrap();
        assert_eq!(anon.outgoing_tenant_header, None);
        assert_eq!(anon.prefix_namespace, "anon_shared");

        // 9. require_auth=true blocks anonymous
        let strict = AuthConfig {
            require_auth: true,
            trusted_lan_anonymous: false,
            tenants: vec![],
        };
        let e = authenticate_request(&reg, &strict, None, None, None, "dsv41", Priority::Interactive, 32)
            .unwrap_err();
        assert_eq!(e.status, 401);
    }

    #[test]
    fn sanitize_request_id_filters_invalid_chars() {
        assert_eq!(sanitize_request_id("req-abc_123:4.5").as_deref(), Some("req-abc_123:4.5"));
        assert_eq!(sanitize_request_id("bad\r\nid"), None);
        assert_eq!(sanitize_request_id(""), None);
    }

    #[test]
    fn constant_time_eq_works() {
        let a = sha256_bytes(b"hello");
        let b = sha256_bytes(b"hello");
        let c = sha256_bytes(b"world");
        assert!(constant_time_eq_32(&a, &b));
        assert!(!constant_time_eq_32(&a, &c));
    }

    #[test]
    fn x_api_key_constant_time_auth_and_conflict_rejection() {
        let reg = test_registry();
        let strict = AuthConfig {
            require_auth: true,
            trusted_lan_anonymous: false,
            tenants: vec![],
        };
        let ctx = authenticate_request_with_api_key(
            &reg,
            &strict,
            None,
            Some("alice-test-key"),
            Some("cli"),
            None,
            "dsv41",
            Priority::Interactive,
            32,
        )
        .unwrap();
        assert_eq!(ctx.tenant_id, "alice");
        assert_eq!(ctx.outgoing_tenant_header.as_deref(), Some("alice:cli"));

        // Conflicting Authorization and x-api-key fails closed with 401
        let err = authenticate_request_with_api_key(
            &reg,
            &strict,
            Some("Bearer alice-test-key"),
            Some("bob-test-key"),
            None,
            None,
            "dsv41",
            Priority::Interactive,
            32,
        )
        .unwrap_err();
        assert_eq!(err.status, 401);
        assert_eq!(err.code, "conflicting_api_keys");
    }
}
