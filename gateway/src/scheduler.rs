use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::Serialize;
use tokio::sync::Notify;

use crate::config::{Priority, SchedulerConfig};
use crate::discovery::{now_epoch_ms, BackendRegistry, BackendSnapshot, CircuitState, InflightGuard};

/// Requests whose estimated uncached prompt exceeds this threshold occupy a backend
/// prefill lane (`prefill_cap`) until their first substantive token arrives, preventing
/// concurrent long cold bursts from flooding the backend's internal queue and HoL-blocking
/// short interactive (`Express`) requests.
pub const LONG_PREFILL_TOKENS_THRESHOLD: usize = 8_192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Watermark {
    Green,
    Yellow,
    Red,
    DrainingOrOpen,
}

#[inline]
fn effective_prefilling(snap: &BackendSnapshot) -> usize {
    snap.effective_prefilling.max(snap.prefilling_requests)
}

/// Pure 4-state backend admission watermark decision (defaults to W4.9 90% KV redline).
pub fn evaluate_watermark(snap: &BackendSnapshot) -> Watermark {
    evaluate_watermark_with_kv(snap, 0.90)
}

/// Pure 4-state backend admission watermark decision with configurable KV redline threshold.
pub fn evaluate_watermark_with_kv(snap: &BackendSnapshot, kv_redline: f64) -> Watermark {
    if snap.draining
        || snap.stalled
        || !snap.healthy
        || !snap.ready_ok
        || matches!(snap.circuit, CircuitState::Draining | CircuitState::Open)
    {
        return Watermark::DrainingOrOpen;
    }
    if snap.effective_inflight >= snap.max_concurrency
        || snap.kv_pool_utilization >= kv_redline
        || snap.recent_429
    {
        return Watermark::Red;
    }
    let yellow_kv = (kv_redline - 0.10).max(0.50);
    if snap.effective_inflight >= snap.sweet_cap
        || snap.kv_pool_utilization >= yellow_kv
        || effective_prefilling(snap) >= snap.prefill_cap
    {
        return Watermark::Yellow;
    }
    Watermark::Green
}

/// Pure admissibility decision honoring RFC 4.2/4.3 Express 25% reserve under `Yellow`
/// and keeping additional long cold prefills (`> 8,192` uncached tokens) in the gateway's
/// priority queue while the backend's prefill lane (`prefill_cap`) is already saturated.
pub fn can_admit(
    wm: Watermark,
    priority: Priority,
    est_new_tokens: usize,
    snap: &BackendSnapshot,
) -> bool {
    match wm {
        Watermark::DrainingOrOpen | Watermark::Red => false,
        Watermark::Green => snap.effective_inflight < snap.max_concurrency,
        Watermark::Yellow => match priority {
            Priority::Express => {
                let prefill_lane_saturated = est_new_tokens > LONG_PREFILL_TOKENS_THRESHOLD
                    && effective_prefilling(snap) >= snap.prefill_cap;
                !prefill_lane_saturated && snap.effective_inflight < snap.max_concurrency
            }
            Priority::Interactive => {
                let express_reserve = if snap.max_concurrency > 1 {
                    (snap.sweet_cap / 4).clamp(1, snap.max_concurrency - 1)
                } else {
                    0
                };
                est_new_tokens <= LONG_PREFILL_TOKENS_THRESHOLD
                    && snap.effective_inflight
                        < snap.max_concurrency.saturating_sub(express_reserve)
            }
            Priority::Batch => false,
        },
    }
}

/// Promotes starved tickets after `aging_ms` (Batch -> Interactive; 2*aging_ms -> Express).
pub fn aged_priority(base: Priority, waited: Duration, aging_ms: u64) -> Priority {
    let aging = Duration::from_millis(aging_ms.max(1));
    if waited >= aging.saturating_mul(2) {
        Priority::Express
    } else if waited >= aging {
        match base {
            Priority::Batch => Priority::Interactive,
            Priority::Interactive | Priority::Express => Priority::Express,
        }
    } else {
        base
    }
}

pub fn classify_priority(
    requested: Priority,
    max_allowed: Priority,
    est_new_tokens: usize,
    cached_tail_tokens: Option<usize>,
    cfg: &SchedulerConfig,
) -> Priority {
    let base = requested.min(max_allowed);
    if base == Priority::Batch {
        return Priority::Batch;
    }
    let is_short_tail = est_new_tokens <= cfg.express_max_new_tokens
        || cached_tail_tokens.is_some_and(|t| t <= cfg.express_cached_tail_tokens);
    if is_short_tail && max_allowed >= Priority::Express {
        Priority::Express
    } else {
        base
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct QueueDepths {
    pub express: usize,
    pub interactive: usize,
    pub batch: usize,
}

impl QueueDepths {
    pub fn total(&self) -> usize {
        self.express + self.interactive + self.batch
    }
}

#[derive(Debug, Clone)]
pub struct ShedError {
    pub status: u16,
    pub retry_after_secs: u64,
    pub queue_depth: usize,
    pub reason: &'static str,
    pub message: String,
}

pub struct DispatchPermit {
    guard: Option<InflightGuard>,
    pub waited: Duration,
    pub effective_priority: Priority,
    notify: Arc<Notify>,
}

impl DispatchPermit {
    /// Releases the backend long-prefill lane upon first substantive token (entering decode)
    /// and immediately wakes queued waiters.
    pub fn mark_prefill_done(&self) {
        if let Some(ref guard) = self.guard {
            if guard.mark_prefill_done() {
                self.notify.notify_waiters();
            }
        }
    }
}

impl Drop for DispatchPermit {
    fn drop(&mut self) {
        // P1-4: Drop the InflightGuard (releasing inflight & prefill counters) strictly
        // BEFORE notify_waiters() so woken tasks never observe stale Red saturation and
        // stall for the 50ms fallback poll interval.
        if let Some(guard) = self.guard.take() {
            guard.mark_prefill_done();
            drop(guard);
        }
        self.notify.notify_waiters();
    }
}

struct QueuedTicket {
    id: u64,
    priority: Priority,
    est_new_tokens: usize,
    enqueued_at: Instant,
}

/// Per-backend 3-level DRR fair queue (eliminates cross-backend Head-of-Line blocking).
#[derive(Default)]
struct BackendQueue {
    express: VecDeque<QueuedTicket>,
    interactive_by_session: HashMap<String, VecDeque<QueuedTicket>>,
    interactive_order: VecDeque<String>,
    batch: VecDeque<QueuedTicket>,
}

impl BackendQueue {
    fn depths(&self) -> QueueDepths {
        let interactive = self
            .interactive_by_session
            .values()
            .map(VecDeque::len)
            .sum();
        QueueDepths {
            express: self.express.len(),
            interactive,
            batch: self.batch.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.express.is_empty() && self.interactive_by_session.is_empty() && self.batch.is_empty()
    }

    fn enqueue(&mut self, session_key: String, ticket: QueuedTicket) {
        match ticket.priority {
            Priority::Express => self.express.push_back(ticket),
            Priority::Batch => self.batch.push_back(ticket),
            Priority::Interactive => {
                let is_new = !self.interactive_by_session.contains_key(&session_key);
                self.interactive_by_session
                    .entry(session_key.clone())
                    .or_default()
                    .push_back(ticket);
                if is_new {
                    self.interactive_order.push_back(session_key);
                }
            }
        }
    }

    fn remove(&mut self, id: u64, session_key: &str, priority: Priority) -> bool {
        match priority {
            Priority::Express => remove_from_deque(&mut self.express, id),
            Priority::Batch => remove_from_deque(&mut self.batch, id),
            Priority::Interactive => {
                let mut found = false;
                if let Some(dq) = self.interactive_by_session.get_mut(session_key) {
                    found = remove_from_deque(dq, id);
                    if dq.is_empty() {
                        self.interactive_by_session.remove(session_key);
                        self.interactive_order.retain(|k| k != session_key);
                    }
                }
                found
            }
        }
    }

    /// Selects the next admissible ticket for this backend under the current watermark,
    /// promoting aged tickets so they never starve AND skipping non-admissible tickets
    /// under `Yellow` so an aged large/Batch ticket never deadlocks `Express`.
    fn next_admissible(
        &self,
        wm: Watermark,
        snap: &BackendSnapshot,
        aging_ms: u64,
        now: Instant,
    ) -> Option<(u64, Priority)> {
        if matches!(wm, Watermark::Red | Watermark::DrainingOrOpen) {
            return None;
        }
        let aging = Duration::from_millis(aging_ms);

        // 1. Oldest aged ticket that is admissible at its promoted priority.
        let mut oldest_aged: Option<(u64, Instant, Priority)> = None;
        let consider_aged = |t: &QueuedTicket, best: &mut Option<(u64, Instant, Priority)>| {
            let waited = now.duration_since(t.enqueued_at);
            if waited >= aging {
                let eff_prio = aged_priority(t.priority, waited, aging_ms);
                if can_admit(wm, eff_prio, t.est_new_tokens, snap)
                    && best.is_none_or(|(_, ts, _)| t.enqueued_at < ts)
                {
                    *best = Some((t.id, t.enqueued_at, eff_prio));
                }
            }
        };
        for t in self.express.iter().chain(self.batch.iter()) {
            consider_aged(t, &mut oldest_aged);
        }
        for dq in self.interactive_by_session.values() {
            if let Some(t) = dq.front() {
                consider_aged(t, &mut oldest_aged);
            }
        }
        if let Some((aged_id, _, eff_prio)) = oldest_aged {
            return Some((aged_id, eff_prio));
        }

        // 2. Express head
        if let Some(t) = self.express.front() {
            if can_admit(wm, Priority::Express, t.est_new_tokens, snap) {
                return Some((t.id, Priority::Express));
            }
        }

        // 3. Interactive DRR round-robin (first admissible session head)
        for sess in &self.interactive_order {
            if let Some(t) = self.interactive_by_session.get(sess).and_then(VecDeque::front) {
                if can_admit(wm, Priority::Interactive, t.est_new_tokens, snap) {
                    return Some((t.id, Priority::Interactive));
                }
            }
        }

        // 4. Batch head
        if let Some(t) = self.batch.front() {
            if can_admit(wm, Priority::Batch, t.est_new_tokens, snap) {
                return Some((t.id, Priority::Batch));
            }
        }
        None
    }

    fn rotate_interactive_session(&mut self, session_key: &str) {
        if let Some(pos) = self.interactive_order.iter().position(|k| k == session_key) {
            if let Some(k) = self.interactive_order.remove(pos) {
                if self.interactive_by_session.contains_key(&k) {
                    self.interactive_order.push_back(k);
                }
            }
        }
    }
}

struct QueueState {
    next_id: u64,
    by_backend: HashMap<String, BackendQueue>,
    tenant_counts: HashMap<String, usize>,
}

impl QueueState {
    fn new() -> Self {
        Self {
            next_id: 1,
            by_backend: HashMap::new(),
            tenant_counts: HashMap::new(),
        }
    }

    fn depths(&self) -> QueueDepths {
        let mut out = QueueDepths {
            express: 0,
            interactive: 0,
            batch: 0,
        };
        for bq in self.by_backend.values() {
            let d = bq.depths();
            out.express += d.express;
            out.interactive += d.interactive;
            out.batch += d.batch;
        }
        out
    }

    fn total(&self) -> usize {
        self.depths().total()
    }

    fn backend_is_empty(&self, backend_id: &str) -> bool {
        self.by_backend
            .get(backend_id)
            .is_none_or(BackendQueue::is_empty)
    }

    fn enqueue(
        &mut self,
        backend_id: &str,
        tenant_id: String,
        session_key: String,
        priority: Priority,
        est_new_tokens: usize,
        now: Instant,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        *self.tenant_counts.entry(tenant_id).or_insert(0) += 1;
        let ticket = QueuedTicket {
            id,
            priority,
            est_new_tokens,
            enqueued_at: now,
        };
        self.by_backend
            .entry(backend_id.to_string())
            .or_default()
            .enqueue(session_key, ticket);
        id
    }

    fn remove(
        &mut self,
        backend_id: &str,
        id: u64,
        tenant_id: &str,
        session_key: &str,
        priority: Priority,
    ) {
        let removed = if let Some(bq) = self.by_backend.get_mut(backend_id) {
            let r = bq.remove(id, session_key, priority);
            if bq.is_empty() {
                self.by_backend.remove(backend_id);
            }
            r
        } else {
            false
        };
        if removed {
            if let Some(cnt) = self.tenant_counts.get_mut(tenant_id) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.tenant_counts.remove(tenant_id);
                }
            }
        }
    }
}

fn remove_from_deque(dq: &mut VecDeque<QueuedTicket>, id: u64) -> bool {
    if let Some(pos) = dq.iter().position(|t| t.id == id) {
        dq.remove(pos);
        true
    } else {
        false
    }
}

pub struct GlobalInflightGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for GlobalInflightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct ClusterScheduler {
    cfg: SchedulerConfig,
    kv_redline: f64,
    global_inflight: Arc<AtomicUsize>,
    queues: Mutex<QueueState>,
    notify: Arc<Notify>,
}

impl ClusterScheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        Self::new_with_kv_redline(cfg, 0.90)
    }

    pub fn new_with_kv_redline(cfg: SchedulerConfig, kv_redline: f64) -> Self {
        Self {
            cfg,
            kv_redline,
            global_inflight: Arc::new(AtomicUsize::new(0)),
            queues: Mutex::new(QueueState::new()),
            notify: Arc::new(Notify::new()),
        }
    }

    pub fn global_inflight_count(&self) -> usize {
        self.global_inflight.load(Ordering::Acquire)
    }

    /// Instant sub-millisecond pre-admission concurrency gate (`429 + Retry-After: 1`).
    pub fn try_acquire_global_inflight(&self) -> Result<GlobalInflightGuard, ShedError> {
        let cap = self.cfg.max_total_inflight;
        if cap == 0 {
            self.global_inflight.fetch_add(1, Ordering::AcqRel);
            return Ok(GlobalInflightGuard {
                counter: Arc::clone(&self.global_inflight),
            });
        }
        let mut cur = self.global_inflight.load(Ordering::Acquire);
        loop {
            if cur >= cap {
                let depth = self.queues.lock().total();
                return Err(ShedError {
                    status: 429,
                    retry_after_secs: 1,
                    queue_depth: depth,
                    reason: "global_concurrency_limit",
                    message: format!(
                        "gateway concurrency limit reached ({cur}/{cap}); retry after 1s"
                    ),
                });
            }
            match self.global_inflight.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(GlobalInflightGuard {
                        counter: Arc::clone(&self.global_inflight),
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    pub fn queue_depths(&self) -> QueueDepths {
        self.queues.lock().depths()
    }

    pub fn notify_waiters(&self) {
        self.notify.notify_waiters();
    }

    pub fn direct_permit(
        &self,
        guard: InflightGuard,
        waited: Duration,
        effective_priority: Priority,
    ) -> DispatchPermit {
        DispatchPermit {
            guard: Some(guard),
            waited,
            effective_priority,
            notify: Arc::clone(&self.notify),
        }
    }

    /// Bounded admission for `direct_retry_override` paths (P1-4): enforces `draining`,
    /// `kv_redline`, `max_concurrency`, and `prefill_cap` atomically under the backend lock so
    /// transient failover retries can never stampede past hard capacity ceilings.
    pub fn try_acquire_retry(
        &self,
        registry: &BackendRegistry,
        backend_id: &str,
        priority: Priority,
        est_new_tokens: usize,
    ) -> Result<DispatchPermit, ShedError> {
        let Some(rt) = registry.get(backend_id) else {
            return Err(ShedError {
                status: 503,
                retry_after_secs: 1,
                queue_depth: self.queues.lock().total(),
                reason: "backend_missing",
                message: format!("backend '{backend_id}' not found"),
            });
        };
        let now_ms = now_epoch_ms();
        let radix_stale_ms = registry.radix_digest_stale_ms();
        let is_long_prefill = est_new_tokens > LONG_PREFILL_TOKENS_THRESHOLD;
        let kv_redline = self.kv_redline;

        enum RetryReject {
            Draining,
            KvRedline,
            MaxConcurrency,
            PrefillCap,
        }

        match rt.try_acquire_inflight_atomic(
            now_ms,
            radix_stale_ms,
            is_long_prefill,
            |snap| {
                if snap.draining {
                    return Err(RetryReject::Draining);
                }
                if !snap.kv_pool_utilization.is_finite() || snap.kv_pool_utilization >= kv_redline {
                    return Err(RetryReject::KvRedline);
                }
                if snap.effective_inflight >= snap.max_concurrency.max(1) {
                    return Err(RetryReject::MaxConcurrency);
                }
                if is_long_prefill && snap.effective_prefilling >= snap.prefill_cap.max(1) {
                    return Err(RetryReject::PrefillCap);
                }
                Ok(())
            },
        ) {
            Ok(guard) => Ok(DispatchPermit {
                guard: Some(guard),
                waited: Duration::ZERO,
                effective_priority: priority,
                notify: Arc::clone(&self.notify),
            }),
            Err(RetryReject::Draining) => Err(ShedError {
                status: 503,
                retry_after_secs: 1,
                queue_depth: self.queues.lock().total(),
                reason: "retry_backend_draining",
                message: format!("retry rejected: backend '{backend_id}' is draining"),
            }),
            Err(RetryReject::KvRedline) => Err(ShedError {
                status: 429,
                retry_after_secs: 2,
                queue_depth: self.queues.lock().total(),
                reason: "retry_kv_redline",
                message: format!("retry rejected: backend '{backend_id}' at KV redline"),
            }),
            Err(RetryReject::MaxConcurrency) => Err(ShedError {
                status: 429,
                retry_after_secs: 1,
                queue_depth: self.queues.lock().total(),
                reason: "retry_max_concurrency",
                message: format!("retry rejected: backend '{backend_id}' at max_concurrency"),
            }),
            Err(RetryReject::PrefillCap) => Err(ShedError {
                status: 429,
                retry_after_secs: 2,
                queue_depth: self.queues.lock().total(),
                reason: "retry_prefill_cap",
                message: format!("retry rejected: backend '{backend_id}' at prefill_cap"),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire(
        &self,
        registry: &BackendRegistry,
        backend_id: &str,
        tenant_id: &str,
        session_key: &str,
        priority: Priority,
        est_new_tokens: usize,
        tenant_max_queue: usize,
        max_wait_override_ms: Option<u64>,
    ) -> Result<DispatchPermit, ShedError> {
        let start = Instant::now();
        let max_wait = Duration::from_millis(
            max_wait_override_ms
                .unwrap_or(self.cfg.default_queue_wait_ms)
                .max(10),
        );
        let eff_tenant_cap = tenant_max_queue.min(self.cfg.max_tenant_queue).max(1);
        let kv_redline = self.kv_redline;
        let radix_stale_ms = registry.radix_digest_stale_ms();
        let is_long_prefill = est_new_tokens > LONG_PREFILL_TOKENS_THRESHOLD;

        // Atomic fast-path admission when this backend's queue is empty (no cross-backend HoL
        // and no check-then-act burst over-admission).
        let ticket_id = {
            let mut q = self.queues.lock();
            if q.backend_is_empty(backend_id) {
                if let Some(rt) = registry.get(backend_id) {
                    let now_ms = now_epoch_ms();
                    let fast_res = rt.try_acquire_inflight_atomic(
                        now_ms,
                        radix_stale_ms,
                        is_long_prefill,
                        |snap| {
                            let wm = evaluate_watermark_with_kv(snap, kv_redline);
                            if wm == Watermark::DrainingOrOpen {
                                return Err(Watermark::DrainingOrOpen);
                            }
                            if can_admit(wm, priority, est_new_tokens, snap) {
                                Ok(())
                            } else {
                                Err(wm)
                            }
                        },
                    );
                    match fast_res {
                        Ok(guard) => {
                            return Ok(DispatchPermit {
                                guard: Some(guard),
                                waited: Instant::now().duration_since(start),
                                effective_priority: priority,
                                notify: Arc::clone(&self.notify),
                            });
                        }
                        Err(Watermark::DrainingOrOpen) => {
                            return Err(ShedError {
                                status: 503,
                                retry_after_secs: 1,
                                queue_depth: q.total(),
                                reason: "backend_draining_or_open",
                                message: format!("backend '{backend_id}' is draining or unavailable"),
                            });
                        }
                        Err(_) => {}
                    }
                } else {
                    return Err(ShedError {
                        status: 503,
                        retry_after_secs: 1,
                        queue_depth: q.total(),
                        reason: "backend_missing",
                        message: format!("backend '{backend_id}' not found"),
                    });
                }
            }

            // Enqueue with bounded global & per-tenant caps.
            let total = q.total();
            if total >= self.cfg.max_cluster_queue {
                let retry_after = ((total / 64) as u64).clamp(1, 10);
                return Err(ShedError {
                    status: 429,
                    retry_after_secs: retry_after,
                    queue_depth: total,
                    reason: "cluster_queue_full",
                    message: format!(
                        "cluster queue full ({total}/{}); retry after {retry_after}s",
                        self.cfg.max_cluster_queue
                    ),
                });
            }
            let t_cnt = q.tenant_counts.get(tenant_id).copied().unwrap_or(0);
            if t_cnt >= eff_tenant_cap {
                let retry_after = ((t_cnt / 32) as u64).clamp(1, 10);
                return Err(ShedError {
                    status: 429,
                    retry_after_secs: retry_after,
                    queue_depth: total,
                    reason: "tenant_queue_full",
                    message: format!(
                        "tenant queue full ({t_cnt}/{eff_tenant_cap}); retry after {retry_after}s"
                    ),
                });
            }
            q.enqueue(
                backend_id,
                tenant_id.to_string(),
                session_key.to_string(),
                priority,
                est_new_tokens,
                start,
            )
        };

        let mut cleanup = TicketCleanup {
            scheduler: self,
            backend_id: backend_id.to_string(),
            id: ticket_id,
            tenant_id: tenant_id.to_string(),
            session_key: session_key.to_string(),
            priority,
            active: true,
        };

        loop {
            let now_instant = Instant::now();
            if now_instant.duration_since(start) >= max_wait {
                let depth = self.queues.lock().total();
                return Err(ShedError {
                    status: 429,
                    retry_after_secs: 2,
                    queue_depth: depth,
                    reason: "queue_timeout",
                    message: format!(
                        "queue wait exceeded {}ms; retry after 2s",
                        max_wait.as_millis()
                    ),
                });
            }

            enum AttemptOutcome {
                Admitted(DispatchPermit),
                Fail(ShedError),
                Wait,
            }

            let outcome = {
                let mut q = self.queues.lock();
                if let Some(rt) = registry.get(backend_id) {
                    let now_ms = now_epoch_ms();
                    let mut chosen_prio: Option<Priority> = None;
                    let res = rt.try_acquire_inflight_atomic(
                        now_ms,
                        radix_stale_ms,
                        is_long_prefill,
                        |snap| {
                            let wm = evaluate_watermark_with_kv(snap, kv_redline);
                            if wm == Watermark::DrainingOrOpen {
                                return Err(Watermark::DrainingOrOpen);
                            }
                            let next_opt = q.by_backend.get(backend_id).and_then(|bq| {
                                bq.next_admissible(wm, snap, self.cfg.aging_promote_ms, now_instant)
                            });
                            match next_opt {
                                Some((nid, eff_p)) if nid == ticket_id => {
                                    chosen_prio = Some(eff_p);
                                    Ok(())
                                }
                                _ => Err(wm),
                            }
                        },
                    );
                    match res {
                        Ok(guard) => {
                            q.remove(backend_id, ticket_id, tenant_id, session_key, priority);
                            if priority == Priority::Interactive {
                                if let Some(bq) = q.by_backend.get_mut(backend_id) {
                                    bq.rotate_interactive_session(session_key);
                                }
                            }
                            cleanup.active = false;
                            let waited = Instant::now().duration_since(start);
                            AttemptOutcome::Admitted(DispatchPermit {
                                guard: Some(guard),
                                waited,
                                effective_priority: chosen_prio.unwrap_or(priority),
                                notify: Arc::clone(&self.notify),
                            })
                        }
                        Err(Watermark::DrainingOrOpen) => AttemptOutcome::Fail(ShedError {
                            status: 503,
                            retry_after_secs: 1,
                            queue_depth: q.total(),
                            reason: "backend_draining_or_open",
                            message: format!("backend '{backend_id}' is draining or unavailable"),
                        }),
                        Err(_) => AttemptOutcome::Wait,
                    }
                } else {
                    AttemptOutcome::Fail(ShedError {
                        status: 503,
                        retry_after_secs: 1,
                        queue_depth: q.total(),
                        reason: "backend_missing",
                        message: format!("backend '{backend_id}' not found"),
                    })
                }
            };

            match outcome {
                AttemptOutcome::Admitted(permit) => {
                    self.notify.notify_waiters();
                    return Ok(permit);
                }
                AttemptOutcome::Fail(err) => return Err(err),
                AttemptOutcome::Wait => {}
            }

            let notified = self.notify.notified();
            let remain = max_wait.saturating_sub(Instant::now().duration_since(start));
            let sleep_cap = remain.min(Duration::from_millis(50));
            let _ = tokio::time::timeout(sleep_cap, notified).await;
        }
    }
}

struct TicketCleanup<'a> {
    scheduler: &'a ClusterScheduler,
    backend_id: String,
    id: u64,
    tenant_id: String,
    session_key: String,
    priority: Priority,
    active: bool,
}

impl Drop for TicketCleanup<'_> {
    fn drop(&mut self) {
        if self.active {
            self.scheduler.queues.lock().remove(
                &self.backend_id,
                self.id,
                &self.tenant_id,
                &self.session_key,
                self.priority,
            );
            self.scheduler.notify.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendConfig, BackendKind, DiscoveryConfig, ThinkingParamStyle};

    fn mk_cfg(id: &str, max_c: usize, sweet: usize, pf_cap: usize) -> BackendConfig {
        BackendConfig {
            id: id.into(),
            base_url: format!("http://127.0.0.1:{}", 18080 + id.len()),
            kind: BackendKind::G2mDsv41,
            models: vec!["dsv41".into()],
            virtual_groups: vec![],
            thinking_param_style: ThinkingParamStyle::G2m,
            max_concurrency: Some(max_c),
            sweet_cap: Some(sweet),
            prefill_cap: Some(pf_cap),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
            supports_video: Some(false),
            supports_function_calling: Some(true),
            supports_guided_decoding: Some(true),
            peer_shm_group: None,
            prefill_tps: Some(10_000.0),
            remote: false,
            api_key_env: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn snap_with(
        eff: usize,
        sweet: usize,
        max_c: usize,
        kv: f64,
        pf: usize,
        pf_cap: usize,
        draining: bool,
        recent_429: bool,
    ) -> BackendSnapshot {
        let cfg = mk_cfg("b1", max_c, sweet, pf_cap);
        let mut s = BackendSnapshot::from_config(&cfg);
        s.effective_inflight = eff;
        s.kv_pool_utilization = kv;
        s.prefilling_requests = pf;
        s.draining = draining;
        s.healthy = !draining;
        s.ready_ok = !draining;
        s.recent_429 = recent_429;
        s
    }

    #[test]
    fn exhaustive_watermark_truth_table() {
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.2, 0, 2, false, false)), Watermark::Green);
        assert_eq!(evaluate_watermark(&snap_with(10, 10, 16, 0.2, 0, 2, false, false)), Watermark::Yellow);
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.85, 0, 2, false, false)), Watermark::Yellow);
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.2, 2, 2, false, false)), Watermark::Yellow);
        assert_eq!(evaluate_watermark(&snap_with(16, 10, 16, 0.2, 0, 2, false, false)), Watermark::Red);
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.90, 0, 2, false, false)), Watermark::Red);
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.2, 0, 2, false, true)), Watermark::Red);
        assert_eq!(evaluate_watermark(&snap_with(0, 10, 16, 0.2, 0, 2, true, false)), Watermark::DrainingOrOpen);

        // ready_ok == false must evaluate to DrainingOrOpen even if healthy flag wasn't cleared
        let mut not_ready = snap_with(0, 10, 16, 0.2, 0, 2, false, false);
        not_ready.ready_ok = false;
        assert_eq!(evaluate_watermark(&not_ready), Watermark::DrainingOrOpen);

        let yellow = snap_with(10, 10, 16, 0.5, 0, 2, false, false);
        assert!(can_admit(Watermark::Yellow, Priority::Express, 512, &yellow));
        assert!(can_admit(Watermark::Yellow, Priority::Interactive, 2048, &yellow));
        assert!(!can_admit(Watermark::Yellow, Priority::Interactive, 16_384, &yellow));
        assert!(!can_admit(Watermark::Yellow, Priority::Batch, 128, &yellow));

        // Express 25% reserve: at eff=14 of max=16 (reserve=2), Interactive pauses while Express passes
        let yellow_near_cap = snap_with(14, 10, 16, 0.5, 0, 2, false, false);
        assert!(can_admit(Watermark::Yellow, Priority::Express, 512, &yellow_near_cap));
        assert!(!can_admit(Watermark::Yellow, Priority::Interactive, 512, &yellow_near_cap));
    }

    #[test]
    fn priority_classification_respects_tenant_ceiling() {
        let cfg = SchedulerConfig::default();
        assert_eq!(
            classify_priority(Priority::Interactive, Priority::Express, 256, None, &cfg),
            Priority::Express
        );
        // Tenant capped at Interactive cannot self-promote to Express
        assert_eq!(
            classify_priority(Priority::Express, Priority::Interactive, 256, None, &cfg),
            Priority::Interactive
        );
        assert_eq!(
            classify_priority(Priority::Batch, Priority::Express, 100, None, &cfg),
            Priority::Batch
        );
    }

    #[test]
    fn aging_promotes_starved_batch_ticket_without_yellow_deadlock() {
        let mut bq = BackendQueue::default();
        let t0 = Instant::now();
        let batch_id = 1;
        let express_id = 2;
        bq.enqueue(
            "s1".into(),
            QueuedTicket {
                id: batch_id,
                priority: Priority::Batch,
                est_new_tokens: 16_384,
                enqueued_at: t0,
            },
        );
        bq.enqueue(
            "s2".into(),
            QueuedTicket {
                id: express_id,
                priority: Priority::Express,
                est_new_tokens: 256,
                enqueued_at: t0 + Duration::from_secs(20),
            },
        );

        let green = snap_with(0, 10, 16, 0.2, 0, 2, false, false);
        // Before aging: Express wins
        assert_eq!(
            bq.next_admissible(Watermark::Green, &green, 15_000, t0 + Duration::from_secs(2)),
            Some((express_id, Priority::Express))
        );
        // After aging in Green: Batch promoted to Interactive wins over Express
        assert_eq!(
            bq.next_admissible(Watermark::Green, &green, 15_000, t0 + Duration::from_secs(21)),
            Some((batch_id, Priority::Interactive))
        );

        // Under Yellow (eff=10, sweet=10, max=16): large aged Batch (16384 > 8192) at 21s
        // promotes to Interactive which Yellow blocks, so Express MUST NOT deadlock!
        let yellow = snap_with(10, 10, 16, 0.5, 0, 2, false, false);
        assert_eq!(
            bq.next_admissible(Watermark::Yellow, &yellow, 15_000, t0 + Duration::from_secs(21)),
            Some((express_id, Priority::Express))
        );
        // Once Batch hits 2*aging (30s+), it promotes to Express and gets admitted even in Yellow!
        assert_eq!(
            bq.next_admissible(Watermark::Yellow, &yellow, 15_000, t0 + Duration::from_secs(31)),
            Some((batch_id, Priority::Express))
        );
    }

    #[tokio::test]
    async fn atomic_burst_never_exceeds_backend_max_concurrency_and_no_cross_backend_hol() {
        let reg = Arc::new(BackendRegistry::new(
            vec![mk_cfg("b_busy", 2, 2, 2), mk_cfg("b_idle", 2, 2, 2)],
            DiscoveryConfig::default(),
            "127.0.0.1:8090",
        ));
        let sched = Arc::new(ClusterScheduler::new(SchedulerConfig {
            max_cluster_queue: 64,
            max_tenant_queue: 64,
            default_queue_wait_ms: 2000,
            ..Default::default()
        }));

        // 1. Saturate b_busy (2 slots) + enqueue a waiter on b_busy
        let p1 = sched
            .acquire(&reg, "b_busy", "t1", "s1", Priority::Interactive, 100, 32, Some(1000))
            .await
            .unwrap();
        let p2 = sched
            .acquire(&reg, "b_busy", "t1", "s1", Priority::Interactive, 100, 32, Some(1000))
            .await
            .unwrap();
        assert_eq!(reg.get("b_busy").unwrap().snapshot(now_epoch_ms()).effective_inflight, 2);

        let reg_w = Arc::clone(&reg);
        let sched_w = Arc::clone(&sched);
        let waiter = tokio::spawn(async move {
            sched_w
                .acquire(&reg_w, "b_busy", "t1", "s1", Priority::Interactive, 100, 32, Some(1500))
                .await
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(sched.queue_depths().total(), 1);

        // 2. Request targeting b_idle MUST admit immediately without cross-backend HoL blocking!
        let t_idle = Instant::now();
        let p_idle = sched
            .acquire(&reg, "b_idle", "t2", "s2", Priority::Interactive, 100, 32, Some(1000))
            .await
            .unwrap();
        assert!(
            t_idle.elapsed() < Duration::from_millis(100),
            "idle backend must not be HoL-blocked by saturated peer (took {:?})",
            t_idle.elapsed()
        );
        drop(p_idle);
        drop(p1);
        drop(p2);
        let p3 = waiter.await.unwrap().unwrap();
        drop(p3);

        // 3. Atomic burst test: 16 concurrent tasks hit max_concurrency=2 backend simultaneously
        let max_seen = Arc::new(AtomicUsize::new(0));
        let cur_active = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for i in 0..16 {
            let r = Arc::clone(&reg);
            let s = Arc::clone(&sched);
            let ca = Arc::clone(&cur_active);
            let ms = Arc::clone(&max_seen);
            handles.push(tokio::spawn(async move {
                let permit = s
                    .acquire(
                        &r,
                        "b_busy",
                        "burst_t",
                        &format!("s_{i}"),
                        Priority::Interactive,
                        100,
                        64,
                        Some(2000),
                    )
                    .await
                    .unwrap();
                let now_c = ca.fetch_add(1, Ordering::SeqCst) + 1;
                ms.fetch_max(now_c, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(10)).await;
                ca.fetch_sub(1, Ordering::SeqCst);
                drop(permit);
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert!(
            max_seen.load(Ordering::SeqCst) <= 2,
            "atomic admission must strictly cap inflight <= max_concurrency (2), saw {}",
            max_seen.load(Ordering::SeqCst)
        );
        assert_eq!(reg.get("b_busy").unwrap().snapshot(now_epoch_ms()).gw_dispatched_inflight, 0);
    }

    #[test]
    fn global_inflight_gate_sheds_with_retry_after_1_and_releases_on_drop() {
        let cfg = SchedulerConfig {
            max_total_inflight: 2,
            ..Default::default()
        };
        let sched = ClusterScheduler::new(cfg);
        let g1 = sched.try_acquire_global_inflight().unwrap();
        let g2 = sched.try_acquire_global_inflight().unwrap();
        assert_eq!(sched.global_inflight_count(), 2);

        let err = sched.try_acquire_global_inflight().err().unwrap();
        assert_eq!(err.status, 429);
        assert_eq!(err.retry_after_secs, 1);
        assert_eq!(err.reason, "global_concurrency_limit");

        drop(g1);
        assert_eq!(sched.global_inflight_count(), 1);
        let g3 = sched.try_acquire_global_inflight().unwrap();
        assert_eq!(sched.global_inflight_count(), 2);
        drop(g2);
        drop(g3);
        assert_eq!(sched.global_inflight_count(), 0);
    }

    #[tokio::test]
    async fn long_prefill_lane_holds_cold_burst_and_prevents_express_hol() {
        // Simulates a single-DP backend (dp_groups=1 -> prefill_cap=1, max_concurrency=16).
        // Even before any /health poll occurs (prefilling_requests=0), gateway's local
        // gw_active_long_prefills MUST immediately hold extra 256K cold prefills in the
        // gateway queue while admitting short Express requests in <50ms without HoL blocking.
        let reg = Arc::new(BackendRegistry::new(
            vec![mk_cfg("dp1", 16, 12, 1)],
            DiscoveryConfig::default(),
            "127.0.0.1:8092",
        ));
        let sched = Arc::new(ClusterScheduler::new(SchedulerConfig {
            max_cluster_queue: 64,
            max_tenant_queue: 64,
            default_queue_wait_ms: 5000,
            aging_promote_ms: 40,
            ..Default::default()
        }));

        // 1. First 256K cold request acquires immediately and saturates prefill_cap=1.
        let p_long1 = sched
            .acquire(&reg, "dp1", "t1", "s_l1", Priority::Interactive, 250_000, 32, Some(2000))
            .await
            .unwrap();
        let snap1 = reg.get("dp1").unwrap().snapshot(now_epoch_ms());
        assert_eq!(snap1.effective_prefilling, 1);
        assert_eq!(evaluate_watermark(&snap1), Watermark::Yellow);

        // 2. Second & third 256K cold requests arrive immediately in the same ms -> MUST queue
        //    (and even after 2*aging_promote_ms = 80ms, must stay queued while prefill lane is full).
        let (r2, s2) = (Arc::clone(&reg), Arc::clone(&sched));
        let h_long2 = tokio::spawn(async move {
            s2.acquire(&r2, "dp1", "t1", "s_l2", Priority::Interactive, 250_000, 32, Some(2000))
                .await
        });
        let (r3, s3) = (Arc::clone(&reg), Arc::clone(&sched));
        let h_long3 = tokio::spawn(async move {
            s3.acquire(&r3, "dp1", "t1", "s_l3", Priority::Interactive, 250_000, 32, Some(2000))
                .await
        });

        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(
            sched.queue_depths().interactive,
            2,
            "extra 256K cold prefills must remain held in gateway queue while prefill_cap=1 is busy"
        );
        assert_eq!(reg.get("dp1").unwrap().snapshot(now_epoch_ms()).effective_inflight, 1);

        // 3. Short Express request (1,300 tokens) arrives mid-prefill -> MUST bypass immediately!
        let t_short = Instant::now();
        let p_short = sched
            .acquire(&reg, "dp1", "t1", "s_short", Priority::Express, 1_300, 32, Some(1000))
            .await
            .unwrap();
        assert!(
            t_short.elapsed() < Duration::from_millis(80),
            "short Express request must bypass queued 256K prefills (took {:?})",
            t_short.elapsed()
        );
        // Short request does NOT occupy the long-prefill lane.
        assert_eq!(reg.get("dp1").unwrap().snapshot(now_epoch_ms()).effective_prefilling, 1);
        drop(p_short);

        // 4. First 256K enters decode -> mark_prefill_done() immediately frees the prefill lane
        //    even while p_long1 is still decoding (holding inflight=1)!
        p_long1.mark_prefill_done();
        let p_long2 = tokio::time::timeout(Duration::from_millis(200), h_long2)
            .await
            .expect("second 256K must wake immediately after first enters decode")
            .unwrap()
            .unwrap();
        // Now long1 is decoding + long2 is prefilling -> inflight=2, effective_prefilling=1, long3 still queued!
        let snap2 = reg.get("dp1").unwrap().snapshot(now_epoch_ms());
        assert_eq!(snap2.effective_inflight, 2);
        assert_eq!(snap2.effective_prefilling, 1);
        assert_eq!(sched.queue_depths().interactive, 1);

        // 5. Dropping permits (including without explicit mark_prefill_done) must release cleanly.
        drop(p_long2);
        let p_long3 = tokio::time::timeout(Duration::from_millis(200), h_long3)
            .await
            .expect("third 256K must wake after second drops")
            .unwrap()
            .unwrap();
        drop(p_long1);
        drop(p_long3);
        let snap_end = reg.get("dp1").unwrap().snapshot(now_epoch_ms());
        assert_eq!(snap_end.effective_inflight, 0);
        assert_eq!(snap_end.effective_prefilling, 0);
    }

    #[tokio::test]
    async fn p1_4_dispatch_permit_drop_releases_inflight_before_notify() {
        // P1-4 prove-red/prove-green: Dropping a DispatchPermit MUST decrement the backend
        // inflight guard BEFORE notify_waiters() fires; otherwise a woken waiter sees Red
        // and stalls for the full 50ms fallback polling timeout!
        let reg = Arc::new(BackendRegistry::new(
            vec![mk_cfg("b1", 1, 1, 1)],
            DiscoveryConfig::default(),
            "127.0.0.1:0",
        ));
        let sched = Arc::new(ClusterScheduler::new(SchedulerConfig {
            max_cluster_queue: 16,
            max_tenant_queue: 16,
            default_queue_wait_ms: 2000,
            ..Default::default()
        }));

        let p1 = sched
            .acquire(&reg, "b1", "t1", "s1", Priority::Express, 100, 16, Some(1000))
            .await
            .unwrap();
        let (r2, s2) = (Arc::clone(&reg), Arc::clone(&sched));
        let h2 = tokio::spawn(async move {
            s2.acquire(&r2, "b1", "t1", "s2", Priority::Express, 100, 16, Some(1000))
                .await
        });

        // Wait until waiter 2 is parked on self.notify.notified().
        for _ in 0..50 {
            if sched.queue_depths().express == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(sched.queue_depths().express, 1);
        tokio::time::sleep(Duration::from_millis(5)).await;

        let t_drop = Instant::now();
        drop(p1);
        let p2 = h2.await.unwrap().unwrap();
        let wake_elapsed = t_drop.elapsed();
        drop(p2);
        assert!(
            wake_elapsed < Duration::from_millis(25),
            "P1-4: waiter stalled {:?} (>=25ms) because notify_waiters() fired before InflightGuard dropped!",
            wake_elapsed
        );
    }

    #[test]
    fn p1_4_try_acquire_retry_enforces_kv_redline_max_concurrency_and_prefill_cap() {
        let reg = Arc::new(BackendRegistry::new(
            vec![mk_cfg("b1", 2, 2, 1)],
            DiscoveryConfig::default(),
            "127.0.0.1:0",
        ));
        let sched = ClusterScheduler::new_with_kv_redline(SchedulerConfig::default(), 0.90);

        // 1. Healthy backend under caps: retry acquires cleanly and tracks long prefill lane.
        let p1 = sched
            .try_acquire_retry(&reg, "b1", Priority::Interactive, 20_000)
            .expect("healthy retry under caps must succeed");
        // 2. Second long-prefill retry hits prefill_cap=1 -> 429 retry_prefill_cap.
        let err_pf = sched
            .try_acquire_retry(&reg, "b1", Priority::Interactive, 20_000)
            .err()
            .expect("retry must respect prefill_cap");
        assert_eq!(err_pf.status, 429);
        assert_eq!(err_pf.reason, "retry_prefill_cap");

        // 3. Short retry fits under max_concurrency=2; third retry hits max_concurrency=2 -> 429.
        let p2 = sched
            .try_acquire_retry(&reg, "b1", Priority::Express, 100)
            .expect("short retry within max_concurrency must succeed");
        let err_mc = sched
            .try_acquire_retry(&reg, "b1", Priority::Express, 100)
            .err()
            .expect("retry must respect max_concurrency");
        assert_eq!(err_mc.status, 429);
        assert_eq!(err_mc.reason, "retry_max_concurrency");
        drop(p1);
        drop(p2);

        // 4. KV redline >= 0.90 (and NaN fail-closed) -> 429 retry_kv_redline.
        reg.get("b1").unwrap().set_kv_utilization_for_test(0.92);
        let err_kv = sched
            .try_acquire_retry(&reg, "b1", Priority::Express, 100)
            .err()
            .expect("retry must respect kv_redline");
        assert_eq!(err_kv.status, 429);
        assert_eq!(err_kv.reason, "retry_kv_redline");

        reg.get("b1").unwrap().set_kv_utilization_for_test(f64::NAN);
        let err_nan = sched
            .try_acquire_retry(&reg, "b1", Priority::Express, 100)
            .err()
            .expect("retry must fail closed on NaN kv_pool_utilization");
        assert_eq!(err_nan.status, 429);
        assert_eq!(err_nan.reason, "retry_kv_redline");

        // 5. Draining backend -> 503 retry_backend_draining.
        reg.get("b1").unwrap().set_kv_utilization_for_test(0.10);
        reg.mark_draining("b1");
        let err_dr = sched
            .try_acquire_retry(&reg, "b1", Priority::Express, 100)
            .err()
            .expect("retry must respect draining");
        assert_eq!(err_dr.status, 503);
        assert_eq!(err_dr.reason, "retry_backend_draining");
    }
}
