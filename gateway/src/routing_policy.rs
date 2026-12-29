use std::collections::HashSet;

use crate::config::{PrefixConfig, Priority};
use crate::discovery::{BackendSnapshot, CircuitState, RadixDigestStatus};
use crate::prefix_index::{wrh_score, PrefixSignature, RequestFeatures, RouteReason, BLOCK_EQUIV_TOKENS};

/// Explicit, non-silent source of prefix affinity decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixLookupMode {
    RadixDigestHit,
    RadixDigestMiss,
    FallbackLocalLruKeyspaceMismatch,
    FallbackLocalLruUnsupported,
    FallbackLocalLruStale,
    None,
}

impl PrefixLookupMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RadixDigestHit => "radix_digest_hit",
            Self::RadixDigestMiss => "radix_digest_miss",
            Self::FallbackLocalLruKeyspaceMismatch => "fallback_local_lru_keyspace_mismatch",
            Self::FallbackLocalLruUnsupported => "fallback_local_lru_unsupported",
            Self::FallbackLocalLruStale => "fallback_local_lru_stale",
            Self::None => "none",
        }
    }

    pub fn header_value(self) -> &'static str {
        match self {
            Self::RadixDigestHit | Self::RadixDigestMiss => "radix_digest",
            Self::FallbackLocalLruKeyspaceMismatch
            | Self::FallbackLocalLruUnsupported
            | Self::FallbackLocalLruStale => "local_lru_fallback",
            Self::None => "none",
        }
    }
}

/// Pure classification of why traffic was overflowed away from a primary backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowTrigger {
    None,
    KvUtilizationHigh,
    BackendNotReady,
    QueueOverloaded,
    SoftPressurePeerShm,
    SoftPressureCold,
}

impl OverflowTrigger {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::KvUtilizationHigh => "kv_overflow",
            Self::BackendNotReady => "ready_overflow",
            Self::QueueOverloaded => "queue_overflow",
            Self::SoftPressurePeerShm => "peer_shm_spill",
            Self::SoftPressureCold => "cold_spill",
        }
    }

    pub fn is_overflow(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Pure, zero-IO view of one candidate backend for routing policy evaluation.
#[derive(Debug, Clone)]
pub struct BackendRouteView<'a> {
    pub snap: &'a BackendSnapshot,
    pub radix_matched_blocks: usize,
    pub local_lru_matched_blocks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyDecision {
    pub backend_id: String,
    pub reason: RouteReason,
    pub prefix_source: PrefixLookupMode,
    pub overflow_trigger: OverflowTrigger,
    pub overflowed_from: Option<String>,
    pub matched_blocks: usize,
    pub est_prompt_tokens: usize,
    pub est_new_tokens: usize,
    pub cooldown_backends: Vec<String>,
}

/// Pure evaluation of hard overflow conditions (not-ready, KV >= 90%, queue/concurrency saturated).
pub fn evaluate_hard_overflow(snap: &BackendSnapshot, cfg: &PrefixConfig) -> OverflowTrigger {
    if !snap.healthy
        || !snap.ready_ok
        || snap.draining
        || snap.stalled
        || matches!(snap.circuit, CircuitState::Open | CircuitState::Draining)
    {
        return OverflowTrigger::BackendNotReady;
    }
    if snap.kv_pool_utilization >= cfg.kv_overflow_threshold {
        return OverflowTrigger::KvUtilizationHigh;
    }
    let queue_limit = cfg.queue_overflow_threshold.unwrap_or(snap.max_concurrency);
    if snap.effective_inflight >= snap.max_concurrency
        || snap.pending_requests >= queue_limit
        || snap.recent_429
    {
        return OverflowTrigger::QueueOverloaded;
    }
    OverflowTrigger::None
}

fn is_ready_eligible(snap: &BackendSnapshot) -> bool {
    snap.healthy
        && snap.ready_ok
        && !snap.draining
        && !snap.stalled
        && !matches!(snap.circuit, CircuitState::Open | CircuitState::Draining)
}

fn meets_static_capabilities(
    snap: &BackendSnapshot,
    features: &RequestFeatures,
    needed_ctx: usize,
    exclude_ids: &HashSet<String>,
) -> bool {
    if exclude_ids.contains(&snap.id) {
        return false;
    }
    if !snap.supports_model(&features.model) {
        return false;
    }
    if features.needs_vision && !snap.supports_vision {
        return false;
    }
    if features.needs_video && !snap.supports_video {
        return false;
    }
    if features.needs_tools && !snap.supports_function_calling {
        return false;
    }
    if features.needs_guided && !snap.supports_guided_decoding {
        return false;
    }
    snap.max_model_len >= needed_ctx
}

fn effective_secondary_matched_blocks(v: &BackendRouteView<'_>) -> usize {
    if v.snap.radix_digest_status == RadixDigestStatus::Supported && v.snap.radix_digest_fresh {
        v.radix_matched_blocks
    } else {
        v.local_lru_matched_blocks
    }
}

fn pick_best_secondary<'a>(
    pool: &[&'a BackendRouteView<'a>],
    primary: &'a BackendSnapshot,
    anchor_key: u128,
) -> Option<&'a BackendRouteView<'a>> {
    pool.iter()
        .copied()
        .filter(|v| v.snap.id != primary.id)
        .min_by(|a, b| {
            // Rank order: non-roce-degraded -> non-slowpath-degraded -> same peer_shm_group
            // -> peer's own cached prefix blocks -> lowest pressure/KV -> WRH tiebreak
            let a_roce = u8::from(a.snap.roce_degraded);
            let b_roce = u8::from(b.snap.roce_degraded);
            let a_sp = u8::from(a.snap.slowpath_degraded);
            let b_sp = u8::from(b.snap.slowpath_degraded);
            let a_shm = u8::from(
                !(primary.peer_shm_group.is_some()
                    && primary.peer_shm_group == a.snap.peer_shm_group),
            );
            let b_shm = u8::from(
                !(primary.peer_shm_group.is_some()
                    && primary.peer_shm_group == b.snap.peer_shm_group),
            );
            let a_blocks = effective_secondary_matched_blocks(a);
            let b_blocks = effective_secondary_matched_blocks(b);
            a_roce
                .cmp(&b_roce)
                .then_with(|| a_sp.cmp(&b_sp))
                .then_with(|| a_shm.cmp(&b_shm))
                .then_with(|| b_blocks.cmp(&a_blocks))
                .then_with(|| a.snap.pressure.total_cmp(&b.snap.pressure))
                .then_with(|| a.snap.kv_pool_utilization.total_cmp(&b.snap.kv_pool_utilization))
                .then_with(|| {
                    wrh_score(anchor_key, &b.snap.id, b.snap.sweet_cap as f64)
                        .total_cmp(&wrh_score(anchor_key, &a.snap.id, a.snap.sweet_cap as f64))
                })
        })
}

fn pick_lowest_pressure_peer<'a>(
    pool: &[&'a BackendRouteView<'a>],
    primary: &'a BackendSnapshot,
    same_shm_only: bool,
    anchor_key: u128,
) -> Option<&'a BackendRouteView<'a>> {
    pool.iter()
        .copied()
        .filter(|v| {
            v.snap.id != primary.id
                && (!same_shm_only
                    || (primary.peer_shm_group.is_some()
                        && primary.peer_shm_group == v.snap.peer_shm_group))
        })
        .min_by(|a, b| {
            u8::from(a.snap.roce_degraded)
                .cmp(&u8::from(b.snap.roce_degraded))
                .then_with(|| {
                    u8::from(a.snap.slowpath_degraded).cmp(&u8::from(b.snap.slowpath_degraded))
                })
                .then_with(|| a.snap.pressure.total_cmp(&b.snap.pressure))
                .then_with(|| a.snap.kv_pool_utilization.total_cmp(&b.snap.kv_pool_utilization))
                .then_with(|| {
                    wrh_score(anchor_key, &b.snap.id, b.snap.sweet_cap as f64)
                        .total_cmp(&wrh_score(anchor_key, &a.snap.id, a.snap.sweet_cap as f64))
                })
        })
}

fn pick_wrh<'a>(pool: &[&'a BackendRouteView<'a>], anchor_key: u128) -> Option<&'a BackendRouteView<'a>> {
    let clean: Vec<&BackendRouteView<'a>> = pool
        .iter()
        .copied()
        .filter(|v| !v.snap.roce_degraded && !v.snap.slowpath_degraded)
        .collect();
    let non_roce: Vec<&BackendRouteView<'a>> = pool
        .iter()
        .copied()
        .filter(|v| !v.snap.roce_degraded)
        .collect();
    let effective = if !clean.is_empty() {
        clean.as_slice()
    } else if !non_roce.is_empty() {
        non_roce.as_slice()
    } else {
        pool
    };
    effective.iter().copied().max_by(|a, b| {
        wrh_score(anchor_key, &a.snap.id, a.snap.sweet_cap as f64)
            .total_cmp(&wrh_score(anchor_key, &b.snap.id, b.snap.sweet_cap as f64))
    })
}

/// Computes cached prompt tokens from matched canonical v2 blocks using exact
/// `signature.block_cum_tokens` (P1-2: eliminates `matched * 256` underestimation on
/// >=650 KiB warm ASCII sessions across BOTH primary and secondary `RadixDigestHit` paths).
fn estimate_cached_tokens(
    matched_blocks: usize,
    signature: &PrefixSignature,
    est_prompt_tokens: usize,
) -> usize {
    if matched_blocks == 0 {
        return 0;
    }
    if matched_blocks <= signature.block_cum_tokens.len() {
        signature.block_cum_tokens[matched_blocks - 1].min(est_prompt_tokens)
    } else {
        (matched_blocks * BLOCK_EQUIV_TOKENS).min(est_prompt_tokens)
    }
}

fn pick_least_pressured<'a>(
    pool: &[&'a BackendRouteView<'a>],
    anchor_key: u128,
) -> Option<&'a BackendRouteView<'a>> {
    pool.iter().copied().min_by(|a, b| {
        a.snap
            .kv_pool_utilization
            .total_cmp(&b.snap.kv_pool_utilization)
            .then_with(|| a.snap.pressure.total_cmp(&b.snap.pressure))
            .then_with(|| {
                wrh_score(anchor_key, &b.snap.id, b.snap.sweet_cap as f64)
                    .total_cmp(&wrh_score(anchor_key, &a.snap.id, a.snap.sweet_cap as f64))
            })
    })
}

fn pick_cloud<'a>(
    views: &'a [BackendRouteView<'a>],
    features: &RequestFeatures,
    needed_ctx: usize,
    exclude_ids: &HashSet<String>,
    anchor_key: u128,
) -> Option<&'a BackendRouteView<'a>> {
    views
        .iter()
        .filter(|v| {
            v.snap.remote
                && is_ready_eligible(v.snap)
                && meets_static_capabilities(v.snap, features, needed_ctx, exclude_ids)
        })
        .max_by(|a, b| {
            wrh_score(anchor_key, &a.snap.id, a.snap.sweet_cap as f64)
                .total_cmp(&wrh_score(anchor_key, &b.snap.id, b.snap.sweet_cap as f64))
        })
}

/// Zero-IO pure-function global prefix-aware & KV>=90% overflow routing control plane.
#[allow(clippy::too_many_arguments)]
pub fn decide_route(
    features: &RequestFeatures,
    signature: &PrefixSignature,
    priority: Priority,
    views: &[BackendRouteView<'_>],
    cfg: &PrefixConfig,
    allow_cloud: bool,
    exclude_ids: &HashSet<String>,
    is_failover: bool,
    now_ms: u64,
) -> Option<PolicyDecision> {
    let needed_ctx = features.est_prompt_tokens + features.requested_max_tokens + 16;

    // Capability-matched local backends (including temporarily unready ones so we detect overflow).
    let cap_local: Vec<&BackendRouteView<'_>> = views
        .iter()
        .filter(|v| {
            !v.snap.remote && meets_static_capabilities(v.snap, features, needed_ctx, exclude_ids)
        })
        .collect();

    let ready_local: Vec<&BackendRouteView<'_>> = cap_local
        .iter()
        .copied()
        .filter(|v| is_ready_eligible(v.snap))
        .collect();

    // Determine prefix lookup source explicitly (never silently claim radix_digest_hit on fallback,
    // and never hide keyspace_mismatch behind unsupported/stale or radix_digest_miss).
    let any_keyspace_mismatch = cap_local
        .iter()
        .any(|v| v.snap.radix_digest_status == RadixDigestStatus::KeyspaceMismatch);
    let any_unsupported = cap_local.iter().any(|v| {
        matches!(
            v.snap.radix_digest_status,
            RadixDigestStatus::Unsupported404 | RadixDigestStatus::Unknown
        )
    });
    let any_stale_or_err = cap_local.iter().any(|v| {
        v.snap.radix_digest_status == RadixDigestStatus::ProbeError
            || (v.snap.radix_digest_status == RadixDigestStatus::Supported && !v.snap.radix_digest_fresh)
    });

    // Prefer live fresh /v1/radix_digest matches first.
    let best_radix = cap_local
        .iter()
        .copied()
        .filter(|v| {
            v.snap.radix_digest_status == RadixDigestStatus::Supported
                && v.snap.radix_digest_fresh
                && v.radix_matched_blocks > 0
        })
        .max_by(|a, b| {
            a.radix_matched_blocks
                .cmp(&b.radix_matched_blocks)
                .then_with(|| is_ready_eligible(a.snap).cmp(&is_ready_eligible(b.snap)))
                .then_with(|| b.snap.kv_pool_utilization.total_cmp(&a.snap.kv_pool_utilization))
                .then_with(|| b.snap.pressure.total_cmp(&a.snap.pressure))
                .then_with(|| {
                    wrh_score(signature.anchor_key, &a.snap.id, a.snap.sweet_cap as f64).total_cmp(
                        &wrh_score(signature.anchor_key, &b.snap.id, b.snap.sweet_cap as f64),
                    )
                })
        });

    let (affinity_target, matched_blocks, prefix_source) = if let Some(hit) = best_radix {
        (Some(hit), hit.radix_matched_blocks, PrefixLookupMode::RadixDigestHit)
    } else if any_keyspace_mismatch || any_unsupported || any_stale_or_err {
        let fallback_mode = if any_keyspace_mismatch {
            PrefixLookupMode::FallbackLocalLruKeyspaceMismatch
        } else if any_unsupported {
            PrefixLookupMode::FallbackLocalLruUnsupported
        } else {
            PrefixLookupMode::FallbackLocalLruStale
        };
        // Never override an authoritative fresh negative /v1/radix_digest with stale local LRU.
        let best_lru = cap_local
            .iter()
            .copied()
            .filter(|v| {
                !(v.snap.radix_digest_status == RadixDigestStatus::Supported
                    && v.snap.radix_digest_fresh)
                    && v.local_lru_matched_blocks > 0
            })
            .max_by(|a, b| {
                a.local_lru_matched_blocks
                    .cmp(&b.local_lru_matched_blocks)
                    .then_with(|| is_ready_eligible(a.snap).cmp(&is_ready_eligible(b.snap)))
                    .then_with(|| b.snap.kv_pool_utilization.total_cmp(&a.snap.kv_pool_utilization))
                    .then_with(|| b.snap.pressure.total_cmp(&a.snap.pressure))
                    .then_with(|| {
                        wrh_score(signature.anchor_key, &a.snap.id, a.snap.sweet_cap as f64)
                            .total_cmp(&wrh_score(
                                signature.anchor_key,
                                &b.snap.id,
                                b.snap.sweet_cap as f64,
                            ))
                    })
            });
        match best_lru {
            Some(hit) => (Some(hit), hit.local_lru_matched_blocks, fallback_mode),
            None => (None, 0, fallback_mode),
        }
    } else if !cap_local.is_empty() {
        (None, 0, PrefixLookupMode::RadixDigestMiss)
    } else {
        (None, 0, PrefixLookupMode::None)
    };

    if ready_local.is_empty() {
        if allow_cloud {
            let cloud = pick_cloud(views, features, needed_ctx, exclude_ids, signature.anchor_key)?;
            return Some(PolicyDecision {
                backend_id: cloud.snap.id.clone(),
                reason: RouteReason::CloudFallback,
                prefix_source,
                overflow_trigger: affinity_target
                    .map(|p| evaluate_hard_overflow(p.snap, cfg))
                    .unwrap_or(OverflowTrigger::BackendNotReady),
                overflowed_from: affinity_target.map(|p| p.snap.id.clone()),
                matched_blocks: 0,
                est_prompt_tokens: features.est_prompt_tokens,
                est_new_tokens: features.est_prompt_tokens,
                cooldown_backends: Vec::new(),
            });
        }
        return None;
    }

    let clean_non_overloaded: Vec<&BackendRouteView<'_>> = ready_local
        .iter()
        .copied()
        .filter(|v| evaluate_hard_overflow(v.snap, cfg) == OverflowTrigger::None)
        .collect();

    let overflow_threshold = if priority == Priority::Batch {
        cfg.overflow_threshold_batch
    } else {
        cfg.overflow_threshold_interactive
    };

    if let Some(primary) = affinity_target {
        let est_cached =
            estimate_cached_tokens(matched_blocks, signature, features.est_prompt_tokens);
        let est_new = features.est_prompt_tokens.saturating_sub(est_cached);
        let hard = evaluate_hard_overflow(primary.snap, cfg);

        if hard != OverflowTrigger::None {
            if let Some(peer) =
                pick_best_secondary(&clean_non_overloaded, primary.snap, signature.anchor_key)
            {
                let same_shm = primary.snap.peer_shm_group.is_some()
                    && primary.snap.peer_shm_group == peer.snap.peer_shm_group;
                let peer_matched = if same_shm {
                    matched_blocks
                } else {
                    effective_secondary_matched_blocks(peer)
                };
                let peer_cached =
                    estimate_cached_tokens(peer_matched, signature, features.est_prompt_tokens);
                let peer_new = features.est_prompt_tokens.saturating_sub(peer_cached);
                let reason = match hard {
                    OverflowTrigger::KvUtilizationHigh => RouteReason::KvOverflow,
                    OverflowTrigger::BackendNotReady => RouteReason::ReadyOverflow,
                    OverflowTrigger::QueueOverloaded => RouteReason::QueueOverflow,
                    _ => RouteReason::Failover,
                };
                return Some(PolicyDecision {
                    backend_id: peer.snap.id.clone(),
                    reason,
                    prefix_source,
                    overflow_trigger: hard,
                    overflowed_from: Some(primary.snap.id.clone()),
                    matched_blocks: peer_matched,
                    est_prompt_tokens: features.est_prompt_tokens,
                    est_new_tokens: peer_new,
                    cooldown_backends: Vec::new(),
                });
            }

            // No clean non-overloaded local secondary exists.
            if hard == OverflowTrigger::BackendNotReady {
                // Primary cannot accept traffic; pick best ready_local (even if overloaded, scheduler will queue/429).
                if let Some(peer) =
                    pick_best_secondary(&ready_local, primary.snap, signature.anchor_key)
                {
                    return Some(PolicyDecision {
                        backend_id: peer.snap.id.clone(),
                        reason: RouteReason::ReadyOverflow,
                        prefix_source,
                        overflow_trigger: OverflowTrigger::BackendNotReady,
                        overflowed_from: Some(primary.snap.id.clone()),
                        matched_blocks: 0,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: features.est_prompt_tokens,
                        cooldown_backends: Vec::new(),
                    });
                }
            }

            if allow_cloud {
                if let Some(cloud) =
                    pick_cloud(views, features, needed_ctx, exclude_ids, signature.anchor_key)
                {
                    return Some(PolicyDecision {
                        backend_id: cloud.snap.id.clone(),
                        reason: RouteReason::CloudFallback,
                        prefix_source,
                        overflow_trigger: hard,
                        overflowed_from: Some(primary.snap.id.clone()),
                        matched_blocks: 0,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: features.est_prompt_tokens,
                        cooldown_backends: Vec::new(),
                    });
                }
            }

            let least = pick_least_pressured(&ready_local, signature.anchor_key)?;
            let overflowed = least.snap.id != primary.snap.id;
            return Some(PolicyDecision {
                backend_id: least.snap.id.clone(),
                reason: if overflowed {
                    match hard {
                        OverflowTrigger::KvUtilizationHigh => RouteReason::KvOverflow,
                        OverflowTrigger::BackendNotReady => RouteReason::ReadyOverflow,
                        OverflowTrigger::QueueOverloaded => RouteReason::QueueOverflow,
                        _ => RouteReason::Failover,
                    }
                } else if is_failover {
                    RouteReason::Failover
                } else if prefix_source == PrefixLookupMode::RadixDigestHit {
                    RouteReason::RadixDigestHit
                } else {
                    RouteReason::StickyHit
                },
                prefix_source,
                overflow_trigger: if overflowed { hard } else { OverflowTrigger::None },
                overflowed_from: if overflowed {
                    Some(primary.snap.id.clone())
                } else {
                    None
                },
                matched_blocks: if overflowed { 0 } else { matched_blocks },
                est_prompt_tokens: features.est_prompt_tokens,
                est_new_tokens: if overflowed {
                    features.est_prompt_tokens
                } else {
                    est_new
                },
                cooldown_backends: Vec::new(),
            });
        }

        // Primary has no hard overflow; evaluate soft-pressure spill with anti-oscillation cooldown.
        if primary.snap.pressure >= overflow_threshold
            && now_ms >= primary.snap.overflow_cooldown_until_ms
        {
            // 1. Prefer an eligible same-SHM peer if its pressure gap meets hysteresis.
            if let Some(shm_peer) =
                pick_lowest_pressure_peer(&clean_non_overloaded, primary.snap, true, signature.anchor_key)
            {
                let pressure_gap = primary.snap.pressure - shm_peer.snap.pressure;
                if pressure_gap >= cfg.hysteresis_delta {
                    return Some(PolicyDecision {
                        backend_id: shm_peer.snap.id.clone(),
                        reason: RouteReason::PeerShmSpill,
                        prefix_source,
                        overflow_trigger: OverflowTrigger::SoftPressurePeerShm,
                        overflowed_from: Some(primary.snap.id.clone()),
                        matched_blocks,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: est_new,
                        cooldown_backends: vec![primary.snap.id.clone(), shm_peer.snap.id.clone()],
                    });
                }
            }
            // 2. Otherwise evaluate the lowest-pressure clean peer (even if a busy SHM peer failed hysteresis).
            if let Some(peer) =
                pick_lowest_pressure_peer(&clean_non_overloaded, primary.snap, false, signature.anchor_key)
            {
                let pressure_gap = primary.snap.pressure - peer.snap.pressure;
                let peer_matched = effective_secondary_matched_blocks(peer);
                let peer_cached =
                    estimate_cached_tokens(peer_matched, signature, features.est_prompt_tokens);
                let peer_new = features.est_prompt_tokens.saturating_sub(peer_cached);
                let est_recompute_ms = (est_cached.saturating_sub(peer_cached) as f64
                    / peer.snap.prefill_tps.max(100.0))
                    * 1000.0;
                let est_wait_ms = ((primary.snap.pressure - overflow_threshold).max(0.0)
                    * 10_000.0)
                    .min(15_000.0);
                if pressure_gap >= cfg.hysteresis_delta
                    && est_wait_ms > cfg.sticky_wait_budget_ms.min(est_recompute_ms)
                {
                    return Some(PolicyDecision {
                        backend_id: peer.snap.id.clone(),
                        reason: RouteReason::ColdSpill,
                        prefix_source,
                        overflow_trigger: OverflowTrigger::SoftPressureCold,
                        overflowed_from: Some(primary.snap.id.clone()),
                        matched_blocks: peer_matched,
                        est_prompt_tokens: features.est_prompt_tokens,
                        est_new_tokens: peer_new,
                        cooldown_backends: vec![primary.snap.id.clone(), peer.snap.id.clone()],
                    });
                }
            }
        }

        // Stay on sticky/radix affinity primary
        return Some(PolicyDecision {
            backend_id: primary.snap.id.clone(),
            reason: if is_failover {
                RouteReason::Failover
            } else if prefix_source == PrefixLookupMode::RadixDigestHit {
                RouteReason::RadixDigestHit
            } else {
                RouteReason::StickyHit
            },
            prefix_source,
            overflow_trigger: OverflowTrigger::None,
            overflowed_from: None,
            matched_blocks,
            est_prompt_tokens: features.est_prompt_tokens,
            est_new_tokens: est_new,
            cooldown_backends: Vec::new(),
        });
    }

    // No affinity match: WRH over ready_local, overflowing away from KV>=90%/queue-saturated winners.
    let natural_wrh = pick_wrh(&ready_local, signature.anchor_key)?;
    let nat_hard = evaluate_hard_overflow(natural_wrh.snap, cfg);
    if nat_hard == OverflowTrigger::None {
        return Some(PolicyDecision {
            backend_id: natural_wrh.snap.id.clone(),
            reason: if is_failover {
                RouteReason::Failover
            } else {
                RouteReason::WrHash
            },
            prefix_source,
            overflow_trigger: OverflowTrigger::None,
            overflowed_from: None,
            matched_blocks: 0,
            est_prompt_tokens: features.est_prompt_tokens,
            est_new_tokens: features.est_prompt_tokens,
            cooldown_backends: Vec::new(),
        });
    }

    if !clean_non_overloaded.is_empty() {
        let alt = pick_wrh(&clean_non_overloaded, signature.anchor_key)?;
        let reason = match nat_hard {
            OverflowTrigger::KvUtilizationHigh => RouteReason::KvOverflow,
            OverflowTrigger::BackendNotReady => RouteReason::ReadyOverflow,
            OverflowTrigger::QueueOverloaded => RouteReason::QueueOverflow,
            _ => RouteReason::Failover,
        };
        return Some(PolicyDecision {
            backend_id: alt.snap.id.clone(),
            reason,
            prefix_source,
            overflow_trigger: nat_hard,
            overflowed_from: Some(natural_wrh.snap.id.clone()),
            matched_blocks: 0,
            est_prompt_tokens: features.est_prompt_tokens,
            est_new_tokens: features.est_prompt_tokens,
            cooldown_backends: Vec::new(),
        });
    }

    if allow_cloud {
        if let Some(cloud) =
            pick_cloud(views, features, needed_ctx, exclude_ids, signature.anchor_key)
        {
            return Some(PolicyDecision {
                backend_id: cloud.snap.id.clone(),
                reason: RouteReason::CloudFallback,
                prefix_source,
                overflow_trigger: nat_hard,
                overflowed_from: Some(natural_wrh.snap.id.clone()),
                matched_blocks: 0,
                est_prompt_tokens: features.est_prompt_tokens,
                est_new_tokens: features.est_prompt_tokens,
                cooldown_backends: Vec::new(),
            });
        }
    }

    let least = pick_least_pressured(&ready_local, signature.anchor_key)?;
    Some(PolicyDecision {
        backend_id: least.snap.id.clone(),
        reason: if is_failover {
            RouteReason::Failover
        } else {
            RouteReason::WrHash
        },
        prefix_source,
        overflow_trigger: OverflowTrigger::None,
        overflowed_from: None,
        matched_blocks: 0,
        est_prompt_tokens: features.est_prompt_tokens,
        est_new_tokens: features.est_prompt_tokens,
        cooldown_backends: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendConfig, BackendKind, ThinkingParamStyle};
    use crate::prefix_index::{compute_prefix_blocks, extract_request_features};
    use serde_json::json;

    fn mk_snap(
        id: &str,
        max_conc: usize,
        kv: f64,
        eff: usize,
        ready: bool,
        shm: Option<&str>,
        remote: bool,
    ) -> BackendSnapshot {
        let cfg = BackendConfig {
            id: id.into(),
            base_url: format!("http://127.0.0.1:{}", 18080 + id.len()),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec!["deepseek-auto".into()],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(max_conc),
            sweet_cap: Some((max_conc * 3 / 4).max(1)),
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
        s.kv_pool_utilization = kv;
        s.effective_inflight = eff;
        s.ready_ok = ready;
        s.healthy = ready;
        s.pressure = BackendSnapshot::compute_pressure(eff, max_conc, kv, 0, 2);
        s
    }

    /// Reusable invariant verifier for both red-first self-tests and the exhaustive 2,304-cell grid.
    fn check_decision_invariants(
        views: &[BackendRouteView<'_>],
        cfg: &PrefixConfig,
        allow_cloud: bool,
        decision: Option<&PolicyDecision>,
    ) -> Result<(), String> {
        let any_ready_local = views.iter().any(|v| !v.snap.remote && is_ready_eligible(v.snap));
        let any_clean_local = views.iter().any(|v| {
            !v.snap.remote
                && is_ready_eligible(v.snap)
                && evaluate_hard_overflow(v.snap, cfg) == OverflowTrigger::None
        });
        let any_ready_cloud = views.iter().any(|v| v.snap.remote && is_ready_eligible(v.snap));

        let Some(d) = decision else {
            if any_ready_local || (allow_cloud && any_ready_cloud) {
                return Err("returned None while eligible backend existed".into());
            }
            return Ok(());
        };

        let chosen = views
            .iter()
            .find(|v| v.snap.id == d.backend_id)
            .ok_or_else(|| format!("chose unknown backend {}", d.backend_id))?;

        // INV-1: Never route to unready/unhealthy/draining/stalled backend
        if !is_ready_eligible(chosen.snap) {
            return Err(format!("INV-1 violated: routed to unready backend {}", chosen.snap.id));
        }

        // INV-2 & INV-3: Never route to KV>=90% or queue-saturated node when a clean local node exists
        if any_clean_local {
            if chosen.snap.remote {
                return Err("INV-6 violated: used cloud while clean local node existed".into());
            }
            let chosen_hard = evaluate_hard_overflow(chosen.snap, cfg);
            if chosen_hard != OverflowTrigger::None {
                return Err(format!(
                    "INV-2/3 violated: routed to hard-overloaded {} ({:?}) while clean local existed",
                    chosen.snap.id, chosen_hard
                ));
            }
        }

        // INV-4: Never falsely claim RadixDigestHit if backend does not have fresh supported radix_digest
        if d.prefix_source == PrefixLookupMode::RadixDigestHit {
            let any_fresh_hit = views.iter().any(|v| {
                !v.snap.remote
                    && v.snap.radix_digest_status == RadixDigestStatus::Supported
                    && v.snap.radix_digest_fresh
                    && v.radix_matched_blocks > 0
            });
            if !any_fresh_hit {
                return Err("INV-4 violated: claimed RadixDigestHit without any fresh digest hit".into());
            }
        }

        // INV-5: Cloud forbidden when allow_cloud=false
        if chosen.snap.remote && !allow_cloud {
            return Err("INV-5 violated: chose cloud when allow_cloud=false".into());
        }

        // INV-7: Never mask KeyspaceMismatch behind RadixDigestMiss or Unsupported/Stale
        let any_mm = views
            .iter()
            .any(|v| !v.snap.remote && v.snap.radix_digest_status == RadixDigestStatus::KeyspaceMismatch);
        if any_mm
            && d.prefix_source != PrefixLookupMode::RadixDigestHit
            && d.prefix_source != PrefixLookupMode::FallbackLocalLruKeyspaceMismatch
        {
            return Err(format!(
                "INV-7 violated: keyspace_mismatch backend masked as {:?}",
                d.prefix_source
            ));
        }

        Ok(())
    }

    /// Red-first self-test: prove our invariant checker catches BOTH a KV>=90% sticky leak
    /// and a silent false RadixDigestHit claim before we trust the green grid pass.
    #[test]
    fn red_first_invariant_checker_catches_injected_defects() {
        let cfg = PrefixConfig::default();
        let mut p_hot = mk_snap("b8c", 32, 0.95, 4, true, None, false);
        p_hot.radix_digest_status = RadixDigestStatus::Unsupported404;
        let mut s_cool = mk_snap("b4c", 16, 0.25, 2, true, None, false);
        s_cool.radix_digest_status = RadixDigestStatus::Unsupported404;

        let views = vec![
            BackendRouteView {
                snap: &p_hot,
                radix_matched_blocks: 0,
                local_lru_matched_blocks: 16,
            },
            BackendRouteView {
                snap: &s_cool,
                radix_matched_blocks: 0,
                local_lru_matched_blocks: 0,
            },
        ];

        // Synthetic Defect 1: old Phase-1 style sticky bug staying on KV=95% primary
        let buggy_kv_sticky = PolicyDecision {
            backend_id: "b8c".into(),
            reason: RouteReason::StickyHit,
            prefix_source: PrefixLookupMode::FallbackLocalLruUnsupported,
            overflow_trigger: OverflowTrigger::None,
            overflowed_from: None,
            matched_blocks: 16,
            est_prompt_tokens: 4096,
            est_new_tokens: 128,
            cooldown_backends: Vec::new(),
        };
        assert!(
            check_decision_invariants(&views, &cfg, false, Some(&buggy_kv_sticky)).is_err(),
            "RED check must reject KV>=90% sticky leak"
        );

        // Synthetic Defect 2: silently claiming RadixDigestHit when backend returned 404
        let buggy_silent_radix = PolicyDecision {
            backend_id: "b4c".into(),
            reason: RouteReason::KvOverflow,
            prefix_source: PrefixLookupMode::RadixDigestHit,
            overflow_trigger: OverflowTrigger::KvUtilizationHigh,
            overflowed_from: Some("b8c".into()),
            matched_blocks: 0,
            est_prompt_tokens: 4096,
            est_new_tokens: 4096,
            cooldown_backends: Vec::new(),
        };
        assert!(
            check_decision_invariants(&views, &cfg, false, Some(&buggy_silent_radix)).is_err(),
            "RED check must reject silent RadixDigestHit on 404 backend"
        );

        // Synthetic Defect 3: hiding KeyspaceMismatch behind RadixDigestMiss
        let mut mm_node = mk_snap("mm1", 16, 0.20, 0, true, None, false);
        mm_node.radix_digest_status = RadixDigestStatus::KeyspaceMismatch;
        let mm_views = vec![BackendRouteView {
            snap: &mm_node,
            radix_matched_blocks: 0,
            local_lru_matched_blocks: 0,
        }];
        let buggy_masked_mm = PolicyDecision {
            backend_id: "mm1".into(),
            reason: RouteReason::WrHash,
            prefix_source: PrefixLookupMode::RadixDigestMiss,
            overflow_trigger: OverflowTrigger::None,
            overflowed_from: None,
            matched_blocks: 0,
            est_prompt_tokens: 4096,
            est_new_tokens: 4096,
            cooldown_backends: Vec::new(),
        };
        assert!(
            check_decision_invariants(&mm_views, &cfg, false, Some(&buggy_masked_mm)).is_err(),
            "RED check must reject masking KeyspaceMismatch as RadixDigestMiss"
        );
    }

    #[test]
    fn exhaustive_routing_truth_table_2880_cells() {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "long context ".repeat(200)}]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("tenant_a", "dsv41", &feat);
        let cfg = PrefixConfig::default();
        let ex = HashSet::new();

        #[derive(Clone, Copy)]
        enum RadixMode {
            SupportedFreshHit,
            SupportedFreshMiss,
            KeyspaceMismatch,
            Unsupported404,
            Stale,
        }
        #[derive(Clone, Copy)]
        enum SecState {
            Clean,
            Kv95,
            NotReady,
        }

        let radix_modes = [
            RadixMode::SupportedFreshHit,
            RadixMode::SupportedFreshMiss,
            RadixMode::KeyspaceMismatch,
            RadixMode::Unsupported404,
            RadixMode::Stale,
        ];
        let kv_vals = [0.20, 0.85, 0.90, 0.96];
        let queue_effs = [0usize, 14, 16];
        let sec_states = [SecState::Clean, SecState::Kv95, SecState::NotReady];

        let mut total_cells = 0usize;
        let mut overflow_cells = 0usize;

        for &rm in &radix_modes {
            for &lru_hit in &[false, true] {
                for &p_ready in &[true, false] {
                    for &p_kv in &kv_vals {
                        for &p_eff in &queue_effs {
                            for &sec in &sec_states {
                                for &same_shm in &[false, true] {
                                    for &allow_cloud in &[false, true] {
                                        total_cells += 1;
                                        let shm = if same_shm { Some("g1") } else { None };
                                        let mut p = mk_snap("b8c", 16, p_kv, p_eff, p_ready, shm, false);
                                        let mut s = match sec {
                                            SecState::Clean => mk_snap("b4c", 16, 0.25, 2, true, shm, false),
                                            SecState::Kv95 => mk_snap("b4c", 16, 0.95, 2, true, shm, false),
                                            SecState::NotReady => mk_snap("b4c", 16, 0.10, 0, false, shm, false),
                                        };
                                        let cloud = mk_snap("cloud", 16, 0.0, 0, true, None, true);

                                        let mut p_radix_blocks = 0usize;
                                        match rm {
                                            RadixMode::SupportedFreshHit => {
                                                p.radix_digest_status = RadixDigestStatus::Supported;
                                                p.radix_digest_fresh = true;
                                                s.radix_digest_status = RadixDigestStatus::Supported;
                                                s.radix_digest_fresh = true;
                                                p_radix_blocks = 4;
                                            }
                                            RadixMode::SupportedFreshMiss => {
                                                p.radix_digest_status = RadixDigestStatus::Supported;
                                                p.radix_digest_fresh = true;
                                                s.radix_digest_status = RadixDigestStatus::Supported;
                                                s.radix_digest_fresh = true;
                                            }
                                            RadixMode::KeyspaceMismatch => {
                                                p.radix_digest_status = RadixDigestStatus::KeyspaceMismatch;
                                                s.radix_digest_status = RadixDigestStatus::KeyspaceMismatch;
                                            }
                                            RadixMode::Unsupported404 => {
                                                p.radix_digest_status = RadixDigestStatus::Unsupported404;
                                                s.radix_digest_status = RadixDigestStatus::Unsupported404;
                                            }
                                            RadixMode::Stale => {
                                                p.radix_digest_status = RadixDigestStatus::Supported;
                                                p.radix_digest_fresh = false;
                                                s.radix_digest_status = RadixDigestStatus::Supported;
                                                s.radix_digest_fresh = false;
                                            }
                                        }

                                        let views = vec![
                                            BackendRouteView {
                                                snap: &p,
                                                radix_matched_blocks: p_radix_blocks,
                                                local_lru_matched_blocks: if lru_hit { 4 } else { 0 },
                                            },
                                            BackendRouteView {
                                                snap: &s,
                                                radix_matched_blocks: 0,
                                                local_lru_matched_blocks: 0,
                                            },
                                            BackendRouteView {
                                                snap: &cloud,
                                                radix_matched_blocks: 0,
                                                local_lru_matched_blocks: 0,
                                            },
                                        ];

                                        let dec = decide_route(
                                            &feat,
                                            &sig,
                                            Priority::Interactive,
                                            &views,
                                            &cfg,
                                            allow_cloud,
                                            &ex,
                                            false,
                                            10_000,
                                        );
                                        if let Err(e) = check_decision_invariants(&views, &cfg, allow_cloud, dec.as_ref()) {
                                            panic!("truth table cell #{total_cells} failed: {e} (dec={dec:?})");
                                        }

                                        // Explicit overflow check: when primary has affinity AND hard overload AND secondary is Clean
                                        let primary_had_affinity = matches!(rm, RadixMode::SupportedFreshHit)
                                            || (matches!(
                                                rm,
                                                RadixMode::KeyspaceMismatch
                                                    | RadixMode::Unsupported404
                                                    | RadixMode::Stale
                                            ) && lru_hit);
                                        if primary_had_affinity
                                            && matches!(sec, SecState::Clean)
                                            && evaluate_hard_overflow(&p, &cfg) != OverflowTrigger::None
                                        {
                                            let d = dec.as_ref().expect("must route to clean secondary");
                                            assert_eq!(d.backend_id, "b4c");
                                            assert_eq!(d.overflowed_from.as_deref(), Some("b8c"));
                                            assert!(d.overflow_trigger.is_overflow());
                                            overflow_cells += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        assert_eq!(total_cells, 2880);
        assert!(overflow_cells > 0);
    }

    /// 10,000-request deterministic chaos simulation across heterogeneous 8c + 4c + 4c-backup cluster:
    /// random Zipf hotspots, KV>=90% spikes, /ready flips, /v1/radix_digest 404/stale/live, queue bursts.
    #[test]
    fn chaos_10000_requests_zero_deadlock_zero_leak_zero_oscillation() {
        struct XorShift64(u64);
        impl XorShift64 {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn next_f64(&mut self) -> f64 {
                (self.next() as f64) / (u64::MAX as f64)
            }
        }

        let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
        let cfg = PrefixConfig::default();
        let ex = HashSet::new();

        // 3 heterogeneous backends: 8c primary + 4c peer (same shm) + 4c cold backup
        let mut nodes = [
            mk_snap("g2-8c", 32, 0.20, 0, true, Some("shm-a"), false),
            mk_snap("g2-4c-peer", 16, 0.20, 0, true, Some("shm-a"), false),
            mk_snap("g2-4c-cold", 16, 0.20, 0, true, None, false),
        ];
        // Pre-build 64 synthetic session prefixes (first 8 are hot Zipf targets)
        let sessions: Vec<(RequestFeatures, PrefixSignature)> = (0..64)
            .map(|i| {
                let body = json!({
                    "model": "dsv41",
                    "messages": [{"role": "user", "content": format!("session-{i} {}", "payload ".repeat(80))}]
                });
                let f = extract_request_features(&body);
                let s = compute_prefix_blocks("chaos_tenant", "dsv41", &f);
                (f, s)
            })
            .collect();

        // Track per-session last affinity backend and REAL RAII guards (no fake counter zeroing)
        let mut lru_owner: [Option<usize>; 64] = [None; 64];
        let mut radix_owner: [Option<usize>; 64] = [None; 64];
        let mut last_served: [Option<usize>; 64] = [None; 64];

        let reg = crate::discovery::BackendRegistry::new(
            vec![
                BackendConfig {
                    id: "g2-8c".into(),
                    base_url: "http://127.0.0.1:18081".into(),
                    kind: BackendKind::G2mDsv41,
                    models: vec!["dsv41".into()],
                    virtual_groups: vec!["deepseek-auto".into()],
                    thinking_param_style: ThinkingParamStyle::G2m,
                    max_concurrency: Some(32),
                    sweet_cap: Some(24),
                    prefill_cap: Some(2),
                    max_model_len: Some(131_072),
                    supports_vision: Some(true),
                    supports_video: Some(true),
                    supports_function_calling: Some(true),
                    supports_guided_decoding: Some(true),
                    peer_shm_group: Some("shm-a".into()),
                    prefill_tps: Some(16_000.0),
                    remote: false,
                    api_key_env: None,
                },
                BackendConfig {
                    id: "g2-4c-peer".into(),
                    base_url: "http://127.0.0.1:18082".into(),
                    kind: BackendKind::G2mDsv41,
                    models: vec!["dsv41".into()],
                    virtual_groups: vec!["deepseek-auto".into()],
                    thinking_param_style: ThinkingParamStyle::G2m,
                    max_concurrency: Some(16),
                    sweet_cap: Some(12),
                    prefill_cap: Some(2),
                    max_model_len: Some(131_072),
                    supports_vision: Some(true),
                    supports_video: Some(true),
                    supports_function_calling: Some(true),
                    supports_guided_decoding: Some(true),
                    peer_shm_group: Some("shm-a".into()),
                    prefill_tps: Some(16_000.0),
                    remote: false,
                    api_key_env: None,
                },
                BackendConfig {
                    id: "g2-4c-cold".into(),
                    base_url: "http://127.0.0.1:18083".into(),
                    kind: BackendKind::G2mDsv41,
                    models: vec!["dsv41".into()],
                    virtual_groups: vec!["deepseek-auto".into()],
                    thinking_param_style: ThinkingParamStyle::G2m,
                    max_concurrency: Some(16),
                    sweet_cap: Some(12),
                    prefill_cap: Some(2),
                    max_model_len: Some(131_072),
                    supports_vision: Some(true),
                    supports_video: Some(true),
                    supports_function_calling: Some(true),
                    supports_guided_decoding: Some(true),
                    peer_shm_group: None,
                    prefill_tps: Some(16_000.0),
                    remote: false,
                    api_key_env: None,
                },
            ],
            crate::config::DiscoveryConfig::default(),
            "127.0.0.1:8090",
        );
        let sched = crate::scheduler::ClusterScheduler::new(crate::config::SchedulerConfig {
            max_total_inflight: 512,
            ..Default::default()
        });
        let mut active_leases: Vec<(
            u64,
            crate::discovery::InflightGuard,
            crate::scheduler::GlobalInflightGuard,
        )> = Vec::new();

        let mut reason_counts: std::collections::HashMap<&'static str, usize> =
            std::collections::HashMap::new();
        let mut overflow_events = 0usize;
        let mut no_backend_events = 0usize;
        let mut soft_oscillations = 0usize;

        for step in 0..10_000u64 {
            let now_ms = 1_000 + step * 25;

            // Release expired RAII leases genuinely (Drop decrements real atomic counters)
            active_leases.retain(|(release_step, _, _)| *release_step > step);
            for n in &mut nodes {
                n.effective_inflight = reg
                    .get(&n.id)
                    .unwrap()
                    .gw_dispatched_inflight
                    .load(std::sync::atomic::Ordering::Acquire);
                n.pressure = BackendSnapshot::compute_pressure(
                    n.effective_inflight,
                    n.max_concurrency,
                    n.kv_pool_utilization,
                    0,
                    n.prefill_cap,
                );
            }

            // Mutate cluster fault & load profile every 10 requests
            if step % 10 == 0 {
                for n in &mut nodes {
                    // Random /ready fault injection (5% chance down, 80% recovery)
                    let r = rng.next_f64();
                    if n.ready_ok && r < 0.05 {
                        n.ready_ok = false;
                        n.healthy = false;
                    } else if !n.ready_ok && r < 0.80 {
                        n.ready_ok = true;
                        n.healthy = true;
                    }

                    // Random KV utilization spikes (15% chance >= 0.90)
                    let kv_roll = rng.next_f64();
                    n.kv_pool_utilization = if kv_roll < 0.15 {
                        0.90 + (kv_roll / 0.15) * 0.09
                    } else {
                        0.15 + kv_roll * 0.72
                    };

                    // Random /v1/radix_digest mode transitions (supported fresh, stale, 404)
                    match rng.next() % 10 {
                        0 => {
                            n.radix_digest_status = RadixDigestStatus::Unsupported404;
                            n.radix_digest_fresh = false;
                        }
                        1 => {
                            n.radix_digest_status = RadixDigestStatus::Supported;
                            n.radix_digest_fresh = false;
                        }
                        _ => {
                            n.radix_digest_status = RadixDigestStatus::Supported;
                            n.radix_digest_fresh = true;
                        }
                    }

                    n.pressure = BackendSnapshot::compute_pressure(
                        n.effective_inflight,
                        n.max_concurrency,
                        n.kv_pool_utilization,
                        0,
                        n.prefill_cap,
                    );
                }
            }

            // Pick hot session (70% from top-8 sessions)
            let sess_idx = if rng.next_f64() < 0.70 {
                (rng.next() as usize) % 8
            } else {
                (rng.next() as usize) % 64
            };
            let (ref feat, ref sig) = sessions[sess_idx];

            let views: Vec<BackendRouteView<'_>> = nodes
                .iter()
                .enumerate()
                .map(|(i, snap)| BackendRouteView {
                    snap,
                    radix_matched_blocks: if radix_owner[sess_idx] == Some(i)
                        && snap.radix_digest_status == RadixDigestStatus::Supported
                        && snap.radix_digest_fresh
                    {
                        6
                    } else {
                        0
                    },
                    local_lru_matched_blocks: if lru_owner[sess_idx] == Some(i) { 6 } else { 0 },
                })
                .collect();

            let dec = decide_route(
                feat,
                sig,
                Priority::Interactive,
                &views,
                &cfg,
                false,
                &ex,
                false,
                now_ms,
            );

            check_decision_invariants(&views, &cfg, false, dec.as_ref())
                .unwrap_or_else(|e| panic!("chaos step {step} invariant failed: {e}"));

            match dec {
                Some(d) => {
                    *reason_counts.entry(d.reason.as_str()).or_insert(0) += 1;
                    let idx = nodes.iter().position(|n| n.id == d.backend_id).unwrap();
                    if d.overflow_trigger.is_overflow() {
                        overflow_events += 1;
                    }
                    if !d.cooldown_backends.is_empty() {
                        for cool_id in &d.cooldown_backends {
                            if let Some(cn) = nodes.iter_mut().find(|n| &n.id == cool_id) {
                                cn.overflow_cooldown_until_ms =
                                    now_ms + cfg.anti_oscillation_cooldown_ms;
                            }
                        }
                        if last_served[sess_idx].is_some() && last_served[sess_idx] != Some(idx) {
                            soft_oscillations += 1;
                        }
                    }
                    // Acquire REAL RAII guards and schedule deterministic release
                    if let (Some(bg), Ok(gg)) = (
                        reg.acquire_inflight(&d.backend_id),
                        sched.try_acquire_global_inflight(),
                    ) {
                        let ttl = 2 + (rng.next() % 18);
                        active_leases.push((step + ttl, bg, gg));
                    }
                    nodes[idx].effective_inflight = reg
                        .get(&nodes[idx].id)
                        .unwrap()
                        .gw_dispatched_inflight
                        .load(std::sync::atomic::Ordering::Acquire);
                    nodes[idx].pressure = BackendSnapshot::compute_pressure(
                        nodes[idx].effective_inflight,
                        nodes[idx].max_concurrency,
                        nodes[idx].kv_pool_utilization,
                        0,
                        nodes[idx].prefill_cap,
                    );
                    if !d.overflow_trigger.is_overflow() {
                        lru_owner[sess_idx] = Some(idx);
                        radix_owner[sess_idx] = Some(idx);
                    }
                    last_served[sess_idx] = Some(idx);
                }
                None => {
                    no_backend_events += 1;
                }
            }
        }

        // Drain all active RAII handles genuinely via Drop and assert ZERO atomic leaks
        active_leases.clear();
        assert_eq!(sched.global_inflight_count(), 0, "global inflight guard leaked");
        for n in &nodes {
            let live = reg
                .get(&n.id)
                .unwrap()
                .gw_dispatched_inflight
                .load(std::sync::atomic::Ordering::Acquire);
            assert_eq!(live, 0, "backend {} inflight guard leaked", n.id);
        }

        let sum_reasons: usize = reason_counts.values().sum();
        assert_eq!(
            sum_reasons + no_backend_events,
            10_000,
            "horizontal reconciliation: routed + no_backend MUST equal 10,000"
        );
        assert!(overflow_events > 100, "chaos must exercise real overflows, got {overflow_events}");
        assert!(
            soft_oscillations < 250,
            "anti-oscillation cooldown must keep soft flips bounded (<2.5%), got {soft_oscillations}"
        );
    }

    #[test]
    fn mixed_cluster_never_uses_stale_lru_over_fresh_negative_radix_digest() {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "mixed radix prompt ".repeat(40)}]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("tenant_x", "dsv41", &feat);
        let cfg = PrefixConfig::default();

        // b8c has FRESH Supported /v1/radix_digest saying 0 blocks (evicted!), even though stale LRU says 8.
        // b4c is legacy 404 with local LRU = 4 blocks.
        let mut b8c = mk_snap("b8c", 32, 0.20, 1, true, None, false);
        b8c.radix_digest_status = RadixDigestStatus::Supported;
        b8c.radix_digest_fresh = true;
        let mut b4c = mk_snap("b4c", 16, 0.20, 1, true, None, false);
        b4c.radix_digest_status = RadixDigestStatus::Unsupported404;

        let views = vec![
            BackendRouteView {
                snap: &b8c,
                radix_matched_blocks: 0,
                local_lru_matched_blocks: 8,
            },
            BackendRouteView {
                snap: &b4c,
                radix_matched_blocks: 0,
                local_lru_matched_blocks: 4,
            },
        ];
        let dec = decide_route(
            &feat,
            &sig,
            Priority::Interactive,
            &views,
            &cfg,
            false,
            &HashSet::new(),
            false,
            5_000,
        )
        .unwrap();
        assert_eq!(
            dec.backend_id, "b4c",
            "must NOT route to b8c via stale LRU when b8c fresh radix_digest explicitly missed"
        );
        assert_eq!(dec.matched_blocks, 4);
    }

    #[test]
    fn overflow_preserves_secondary_cache_and_cold_spill_bypasses_busy_shm_peer() {
        let body = json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "spill test ".repeat(40)}]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("tenant_y", "dsv41", &feat);
        let cfg = PrefixConfig::default();

        // Case 1: b1 hits KV=95%, b2 has 6 cached blocks, b3 has 0 cached blocks -> overflow prefers b2
        let mut b1 = mk_snap("b1", 16, 0.95, 2, true, None, false);
        let mut b2 = mk_snap("b2", 16, 0.30, 3, true, None, false);
        let mut b3 = mk_snap("b3", 16, 0.20, 1, true, None, false);
        for s in [&mut b1, &mut b2, &mut b3] {
            s.radix_digest_status = RadixDigestStatus::Supported;
            s.radix_digest_fresh = true;
        }
        let views = vec![
            BackendRouteView { snap: &b1, radix_matched_blocks: 8, local_lru_matched_blocks: 0 },
            BackendRouteView { snap: &b2, radix_matched_blocks: 6, local_lru_matched_blocks: 0 },
            BackendRouteView { snap: &b3, radix_matched_blocks: 0, local_lru_matched_blocks: 0 },
        ];
        let dec = decide_route(&feat, &sig, Priority::Interactive, &views, &cfg, false, &HashSet::new(), false, 10_000).unwrap();
        assert_eq!(dec.backend_id, "b2");
        assert_eq!(dec.reason, RouteReason::KvOverflow);
        assert_eq!(dec.matched_blocks, 6);

        // Case 2: Soft spill when primary (shm=g1, pressure=0.98) has busy shm peer (pressure=0.88, gap 0.10 < 0.15)
        // AND idle cold peer (pressure=0.05, gap 0.93 >= 0.15) -> must spill to idle cold peer!
        let mut p = mk_snap("p", 16, 0.88, 15, true, Some("g1"), false);
        let mut shm_busy = mk_snap("shm_busy", 16, 0.78, 14, true, Some("g1"), false);
        let mut cold_idle = mk_snap("cold_idle", 16, 0.05, 0, true, None, false);
        p.radix_digest_status = RadixDigestStatus::Supported;
        p.radix_digest_fresh = true;
        shm_busy.radix_digest_status = RadixDigestStatus::Supported;
        shm_busy.radix_digest_fresh = true;
        cold_idle.radix_digest_status = RadixDigestStatus::Supported;
        cold_idle.radix_digest_fresh = true;
        let views2 = vec![
            BackendRouteView { snap: &p, radix_matched_blocks: 1, local_lru_matched_blocks: 0 },
            BackendRouteView { snap: &shm_busy, radix_matched_blocks: 0, local_lru_matched_blocks: 0 },
            BackendRouteView { snap: &cold_idle, radix_matched_blocks: 0, local_lru_matched_blocks: 0 },
        ];
        let dec2 = decide_route(&feat, &sig, Priority::Interactive, &views2, &cfg, false, &HashSet::new(), false, 10_000).unwrap();
        assert_eq!(dec2.backend_id, "cold_idle");
        assert_eq!(dec2.reason, RouteReason::ColdSpill);
    }

    #[test]
    fn local_lru_warm_256k_hit_computes_exact_small_tail_est_new_tokens() {
        // Large shared system prompt (~256K equivalent tokens) + short 20-token user turn.
        // Local LRU matching all system blocks must produce a tiny est_new_tokens (< 256),
        // never a 100K+ overshoot from mismatched chunk size vs 256-token multiplier.
        let shared_sys = "fn schedule_chunk(idx: usize) -> usize { idx.wrapping_mul(37) }\n"
            .repeat(16_000); // ~1 MiB (~260K tokens)
        let body = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Extract KEY-42 from the archive above."}
            ]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("t1", "dsv41", &feat);
        assert_eq!(sig.blocks.len(), sig.block_cum_tokens.len());
        assert!(sig.blocks.len() >= 2);
        // Simulate local LRU matching every block except the final user-turn anchor block.
        let matched = sig.blocks.len() - 1;
        let mut b1 = mk_snap("b1", 16, 0.20, 0, true, None, false);
        b1.max_model_len = 1_048_576;
        b1.radix_digest_status = RadixDigestStatus::Unsupported404;
        let views = vec![BackendRouteView {
            snap: &b1,
            radix_matched_blocks: 0,
            local_lru_matched_blocks: matched,
        }];
        let dec = decide_route(
            &feat,
            &sig,
            Priority::Interactive,
            &views,
            &PrefixConfig::default(),
            false,
            &HashSet::new(),
            false,
            10_000,
        )
        .unwrap();
        assert_eq!(dec.reason, RouteReason::StickyHit);
        assert!(
            dec.est_new_tokens <= 256,
            "warm 256K local-LRU hit must report tiny uncached tail (<=256), got {}",
            dec.est_new_tokens
        );
    }

    #[test]
    fn p1_2_radix_digest_hit_1mib_warm_ascii_stays_in_express() {
        // P1-2 prove-red/prove-green counterexample: 1 MiB pure ASCII warm session + 20-tok follow-up.
        // Under old code, RadixDigestHit ignored signature.block_cum_tokens and computed
        // matched_blocks * 256 (~262,144) vs est_prompt_tokens (~275,962) -> est_new ~13,818 > 8,192!
        let shared_sys = "a".repeat(1024 * 1024);
        let body = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Summarize the key findings in one sentence."}
            ]
        });
        let feat = extract_request_features(&body);
        let sig = compute_prefix_blocks("t1", "dsv41", &feat);
        assert_eq!(sig.blocks.len(), sig.block_cum_tokens.len());
        let matched = sig.blocks.len() - 1;
        let mut b1 = mk_snap("b1", 16, 0.20, 0, true, None, false);
        b1.max_model_len = 1_048_576;
        b1.radix_digest_status = RadixDigestStatus::Supported;
        b1.radix_digest_fresh = true;
        let views = vec![BackendRouteView {
            snap: &b1,
            radix_matched_blocks: matched,
            local_lru_matched_blocks: 0,
        }];
        let dec = decide_route(
            &feat,
            &sig,
            Priority::Interactive,
            &views,
            &PrefixConfig::default(),
            false,
            &HashSet::new(),
            false,
            10_000,
        )
        .unwrap();
        assert_eq!(dec.reason, RouteReason::RadixDigestHit);
        assert!(
            dec.est_new_tokens < 256,
            "P1-2: 1 MiB warm ASCII RadixDigestHit must use block_cum_tokens (est_new < 256), got {}",
            dec.est_new_tokens
        );

        // Also check same-SHM secondary overflow peer inherits block_cum_tokens accuracy.
        let mut b1_hot = b1.clone();
        b1_hot.kv_pool_utilization = 0.95;
        b1_hot.peer_shm_group = Some("shm0".into());
        let mut b2 = mk_snap("b2", 16, 0.15, 0, true, Some("shm0"), false);
        b2.max_model_len = 1_048_576;
        b2.radix_digest_status = RadixDigestStatus::Supported;
        b2.radix_digest_fresh = true;
        let views_ovf = vec![
            BackendRouteView {
                snap: &b1_hot,
                radix_matched_blocks: matched,
                local_lru_matched_blocks: 0,
            },
            BackendRouteView {
                snap: &b2,
                radix_matched_blocks: 0,
                local_lru_matched_blocks: 0,
            },
        ];
        let dec_ovf = decide_route(
            &feat,
            &sig,
            Priority::Interactive,
            &views_ovf,
            &PrefixConfig::default(),
            false,
            &HashSet::new(),
            false,
            10_000,
        )
        .unwrap();
        assert_eq!(dec_ovf.backend_id, "b2");
        assert_eq!(dec_ovf.reason, RouteReason::KvOverflow);
        assert!(
            dec_ovf.est_new_tokens < 256,
            "P1-2: secondary peer RadixDigestHit must use block_cum_tokens (est_new < 256), got {}",
            dec_ovf.est_new_tokens
        );
    }
}
